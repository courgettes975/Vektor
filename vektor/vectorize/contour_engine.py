"""Moteur de vectorisation par contours sous-pixel (6 modes).

Pipeline commun :  image -> masque(s) mou(s) -> contours -> simplification /
ajustement de Bezier -> modele vectoriel.  Le mode CAO ajoute la
reconnaissance de primitives (lignes, arcs, cercles, ellipses).
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from ..geometry.bezier import fit_polyline
from ..geometry.recognize import Recognized, recognize_chain
from ..geometry.simplify import eps_from_percent, rdp
from ..geometry import cadclean
from ..geometry.skeleton import smooth_chain, thin, trace_skeleton
from ..imaging.preprocess import to_gray
from ..model.document import (ArcShape, CircleShape, Document, EllipseShape, Layer, LineShape, Node, PathShape,
                              PolylineShape, Shape, Style, SubPath)
from .base import MODES, VectorizeContext, VectorizeParams, VectorizerEngine, now, register_engine
from .tracing import odd, ring_to_subpath, trace_mask

GAIN = 1.2          # pente du masque mou (niveaux de gris -> 0..255) autour du seuil
MIN_TOL_PX = 0.75   # la precision d'une image raster ne depasse pas ~0.5-0.75 px


def hex_color(rgb) -> str:
    return "#%02x%02x%02x" % (int(rgb[0]), int(rgb[1]), int(rgb[2]))


def extend_free_ends(ch, half: float) -> np.ndarray:
    """Le squelette est raccourci d'~la demi-largeur du trait aux extremites libres : on le prolonge."""
    pts = ch.pts
    if half < 0.5 or len(pts) < 3:
        return pts
    k = min(6, len(pts) - 1)
    out = pts
    if ch.free_start:
        d = pts[0] - pts[k]
        nrm = float(np.hypot(*d))
        if nrm > 1e-9:
            out = np.vstack([[pts[0] + d / nrm * half], out])
    if ch.free_end:
        d = pts[-1] - pts[-1 - k]
        nrm = float(np.hypot(*d))
        if nrm > 1e-9:
            out = np.vstack([out, [pts[-1] + d / nrm * half]])
    return out


class _Acc:
    """Accumulateur de statistiques de calcul."""

    def __init__(self) -> None:
        self.points_before = 0.0
        self.contours = 0
        self.dimensions: list = []


class ContourEngine(VectorizerEngine):
    name = "contour"
    label = "Contours sous-pixel (OpenCV + Bezier)"
    modes = MODES

    # ------------------------------------------------------------------ API
    def vectorize(self, rgba: np.ndarray, params: VectorizeParams, ctx: VectorizeContext) -> Document:
        t0 = now()
        ctx.step("Preparation", 0.0)
        H0, W0 = rgba.shape[:2]
        f = 1.0
        work = rgba
        if params.max_dimension and max(H0, W0) > params.max_dimension:
            f = params.max_dimension / float(max(H0, W0))
            work = cv2.resize(rgba, (max(1, round(W0 * f)), max(1, round(H0 * f))), interpolation=cv2.INTER_AREA)
        acc = _Acc()
        mode = params.mode if params.mode in MODES else "bw"
        h, w = work.shape[:2]
        diag = math.hypot(w, h)
        eps = eps_from_percent(params.simplification, diag)
        sigma = params.smoothing / 100.0 * 2.5

        if mode == "bw":
            layers = self._bw(work, params, ctx, acc, eps, sigma, lineart=False)
        elif mode == "lineart":
            layers = self._bw(work, params, ctx, acc, eps, sigma, lineart=True)
        elif mode == "color":
            layers = self._color(work, params, ctx, acc, eps, sigma, logo=False)
        elif mode == "logo":
            layers = self._color(work, params, ctx, acc, eps, sigma, logo=True)
        elif mode == "contours":
            layers = self._contours(work, params, ctx, acc, eps, sigma)
        else:
            layers = self._cad(work, params, ctx, acc, eps, sigma)

        ctx.step("Finalisation", 0.97)
        if f != 1.0:
            inv = 1.0 / f
            for layer in layers:
                layer.shapes = [s.scaled(inv) for s in layer.shapes]
            acc.points_before /= f
        layers = [l for l in layers if l.shapes]
        doc = Document(float(W0), float(H0), layers, ctx.unit, ctx.units_per_px, ctx.unit != "px")
        st = doc.stats()
        doc.meta.update({
            "engine": self.name, "mode": mode, "points_before": int(round(acc.points_before)),
            "points_after": st.nodes, "paths": st.paths, "contours": acc.contours,
            "time_s": round(now() - t0, 3), "scale_factor": f,
        })
        if acc.dimensions:
            k = 1.0 / f if f else 1.0
            doc.meta["dimensions"] = [{"p0": [d.p0[0] * k, d.p0[1] * k], "p1": [d.p1[0] * k, d.p1[1] * k],
                                       "length_px": d.length_px * k,
                                       "length": round(d.length_px * k * ctx.units_per_px, 4), "unit": ctx.unit} for d in acc.dimensions]
        ctx.step("Termine", 1.0)
        return doc

    # ------------------------------------------------------------------ masques
    def _ink_soft(self, gray: np.ndarray, alpha: np.ndarray, p: VectorizeParams, lineart: bool) -> np.ndarray:
        """Masque mou 0..255 de l'« encre » (zones a vectoriser)."""
        g = gray
        if lineart:
            k = odd(max(9, min(gray.shape) // 40))
            bg = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            bg = cv2.GaussianBlur(bg, (0, 0), max(4.0, k / 2.0))
            g = np.clip(gray.astype(np.float32) / np.maximum(bg.astype(np.float32), 1.0) * 235.0, 0, 255).astype(np.uint8)
        if p.threshold_mode == "adaptive":
            soft = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                         cv2.THRESH_BINARY_INV if not p.invert else cv2.THRESH_BINARY,
                                         odd(max(3, p.adaptive_block)), float(p.adaptive_c))
        else:
            if p.threshold_mode == "manual":
                t = float(p.threshold)
            else:
                if int(g.max()) - int(g.min()) < 8:
                    t = 128.0
                else:
                    t, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            diff = (t - g.astype(np.float32)) if not p.invert else (g.astype(np.float32) - t)
            soft = np.clip(128.0 + diff * GAIN, 0, 255).astype(np.uint8)
        return np.minimum(soft, alpha)

    # ------------------------------------------------------------------ N&B / line art
    def _bw(self, work, p, ctx, acc, eps, sigma, lineart) -> list[Layer]:
        ctx.step("Niveaux de gris et seuillage", 0.05)
        gray = to_gray(work, background=0 if p.invert else 255)
        alpha = work[..., 3]
        soft = self._ink_soft(gray, alpha, p, lineart)
        if lineart and p.centerline:
            return [self._centerline_layer(soft, p, ctx, acc, eps)]
        ctx.step("Detection des contours", 0.25)
        regions, raw = trace_mask(soft, sigma, p.min_area, check=ctx.token.check)
        acc.points_before += raw
        shapes = self._regions_to_shapes(regions, "#000000", p, ctx, eps, 0.35, 0.92)
        return [Layer("Lineart" if lineart else "Noir", shapes, color="#000000")]

    def _regions_to_shapes(self, regions, color, p, ctx, eps, f0, f1) -> list[Shape]:
        shapes: list[Shape] = []
        n = max(len(regions), 1)
        style = Style(fill=color, stroke=None, fill_rule="evenodd")
        for k, rings in enumerate(regions):
            if k % 16 == 0:
                ctx.step(f"Ajustement des courbes ({k}/{n})", f0 + (f1 - f0) * k / n)
            subs = []
            for ring in rings:
                sp = ring_to_subpath(ring, True, eps, p.curve_fit, p.corner_threshold, p.simplify_algo)
                if sp is not None:
                    subs.append(sp)
            if subs:
                shapes.append(PathShape(style=style, subpaths=tuple(subs)))
        return shapes

    def _centerline_layer(self, soft, p, ctx, acc, eps) -> Layer:
        binary = soft >= 128
        ctx.step("Squelettisation", 0.3)
        sk = thin(binary, ctx.token.check)
        dist = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 3)
        width = float(np.median(dist[sk]) * 2) if sk.any() else 1.0
        chains = trace_skeleton(sk, min_spur=int(width * 1.5) + 2)
        shapes = self._chains_to_paths(chains, max(eps, 0.6), p, ctx, acc, Style(None, "#000000", max(width, 0.5)), 0.5, 0.92, width / 2.0)
        return Layer("Lignes centrales", shapes, color="#000000")

    def _chains_to_paths(self, chains, eps, p, ctx, acc, style, f0, f1, half_ext: float = 0.0) -> list[Shape]:
        shapes: list[Shape] = []
        n = max(len(chains), 1)
        min_len = max(3.0, p.min_thickness * 2.0)
        for k, ch in enumerate(chains):
            pts, closed = ch.pts, ch.closed
            if k % 16 == 0:
                ctx.step(f"Ajustement des traits ({k}/{n})", f0 + (f1 - f0) * k / n)
            if len(pts) < min_len and not closed:
                continue
            pts = extend_free_ends(ch, half_ext) if half_ext else pts
            acc.points_before += len(pts)
            acc.contours += 1
            pts = pts + 0.5
            if closed and len(pts) < 4:
                continue
            sp = ring_to_subpath(pts, closed, eps, p.curve_fit, p.corner_threshold, p.simplify_algo)
            if sp is not None:
                shapes.append(PathShape(style=style, subpaths=(sp,)))
        return shapes

    # ------------------------------------------------------------------ couleurs / logo
    @staticmethod
    def _quantize(work: np.ndarray, k: int, merge_de: float, snap: bool, ctx: VectorizeContext):
        rgb = work[..., :3]
        opaque = work[..., 3] >= 128
        h, w = opaque.shape
        labels = np.full((h, w), -1, dtype=np.int32)
        if not opaque.any():
            return labels, np.zeros((0, 3), np.uint8)
        pre = cv2.medianBlur(rgb, 3) if min(h, w) >= 8 else rgb
        lab = cv2.cvtColor(pre, cv2.COLOR_RGB2LAB).astype(np.float32)
        pix = lab[opaque]
        rng = np.random.default_rng(1234)
        sample = pix if len(pix) <= 150_000 else pix[rng.choice(len(pix), 150_000, replace=False)]
        k = max(1, min(int(k), len(sample)))
        cv2.setRNGSeed(1234)
        if k == 1:
            centers = sample.mean(axis=0, keepdims=True).astype(np.float32)
        else:
            crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.5)
            _, _, centers = cv2.kmeans(sample, k, None, crit, 3, cv2.KMEANS_PP_CENTERS)
        ctx.token.check()
        # affectation de tous les pixels (par blocs pour limiter la memoire)
        out = np.empty(len(pix), dtype=np.int32)
        for i in range(0, len(pix), 100_000):
            d = ((pix[i:i + 100_000, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            out[i:i + 100_000] = d.argmin(axis=1)
        # fusion des couleurs quasi identiques (distance Lab)
        remap = np.arange(len(centers))
        merged = True
        cc = centers.copy()
        while merged and len(cc) > 1:
            merged = False
            alive = [i for i in range(len(cc)) if remap[i] == i]
            best, pair = merge_de, None
            for a_i, a in enumerate(alive):
                for b in alive[a_i + 1:]:
                    dd = float(np.sqrt(((cc[a] - cc[b]) ** 2).sum()))
                    if dd < best:
                        best, pair = dd, (a, b)
            if pair:
                a, b = pair
                remap[remap == b] = a
                merged = True
        out = remap[out]
        uniq, inv = np.unique(out, return_inverse=True)
        labels[opaque] = inv.astype(np.int32)
        # couleur finale = moyenne RGB des pixels de la classe
        rgbp = rgb[opaque].astype(np.float64)
        cnt = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        cols = np.stack([np.bincount(inv, weights=rgbp[:, c], minlength=len(uniq)) / np.maximum(cnt, 1) for c in range(3)], axis=1)
        cols = np.clip(np.round(cols), 0, 255).astype(np.uint8)
        if snap:
            for i, c in enumerate(cols):
                if c.max() <= 28:
                    cols[i] = (0, 0, 0)
                elif c.min() >= 228:
                    cols[i] = (255, 255, 255)
        return labels, cols

    def _color(self, work, p, ctx, acc, eps, sigma, logo: bool) -> list[Layer]:
        ctx.step("Quantification des couleurs", 0.05)
        k = max(2, min(int(p.max_colors), 64))
        merge = 14.0 if logo else 6.0
        labels, cols = self._quantize(work, k, merge, logo, ctx)
        if logo:
            sigma = max(sigma, 0.5)
            eps = max(eps, 0.7)
        if len(cols) == 0:
            return []
        areas = np.bincount(labels[labels >= 0], minlength=len(cols))
        order = np.argsort(-areas)  # du plus grand au plus petit : le plus grand sert de fond
        rank_of = np.empty(len(cols), dtype=np.int32)
        rank_of[order] = np.arange(len(cols))
        rank_map = np.where(labels >= 0, rank_of[np.maximum(labels, 0)], -1)
        layers: list[Layer] = []
        min_area = max(p.min_area, 8.0) if logo else p.min_area
        n = len(order)
        for r, lab_id in enumerate(order):
            ctx.step(f"Couleur {r + 1}/{n}", 0.15 + 0.8 * r / n)
            m = (rank_map >= r) if p.stacked else (rank_map == r)
            m = m.astype(np.uint8) * 255
            x, y, bw, bh = cv2.boundingRect(m)
            if bw == 0 or bh == 0:
                continue
            x0, y0 = max(x - 2, 0), max(y - 2, 0)
            x1, y1 = min(x + bw + 2, m.shape[1]), min(y + bh + 2, m.shape[0])
            crop = m[y0:y1, x0:x1]
            regions, raw = trace_mask(crop, sigma, min_area, origin=(x0, y0), check=ctx.token.check)
            acc.points_before += raw
            color = hex_color(cols[lab_id])
            shapes = self._regions_to_shapes(regions, color, p, ctx, eps, 0.15, 0.95)
            if shapes:
                acc.contours += len(regions)
                layers.append(Layer(f"Couleur {r + 1} ({color})", shapes, color=color))
        return layers

    # ------------------------------------------------------------------ contours (aretes)
    def _contours(self, work, p, ctx, acc, eps, sigma) -> list[Layer]:
        ctx.step("Detection des aretes", 0.1)
        gray = to_gray(work)
        alpha = work[..., 3]
        g = cv2.GaussianBlur(gray, (0, 0), 0.6 + sigma)
        edges = cv2.Canny(g, p.edge_low, p.edge_high)
        if (alpha < 255).any():
            edges |= cv2.Canny(alpha, 50, 150)
            edges[alpha < 8] = 0
        gap = int(p.close_gap)
        if gap >= 1:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * gap + 1, 2 * gap + 1))
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, k)
        ctx.step("Squelettisation", 0.3)
        sk = thin(edges > 0, ctx.token.check)
        chains = trace_skeleton(sk, min_spur=3)
        style = Style(None, "#000000", max(p.stroke_width, 0.1))
        shapes = self._chains_to_paths(chains, max(eps, 0.6), p, ctx, acc, style, 0.5, 0.95)
        return [Layer("Contours", shapes, color="#000000")]

    # ------------------------------------------------------------------ CAO
    def _cad(self, work, p, ctx, acc, eps, sigma) -> list[Layer]:
        ctx.step("Seuillage", 0.05)
        sigma = min(sigma, 0.2)  # un flou important arrondit les sommets aigus et fausse les droites
        gray = to_gray(work, background=0 if p.invert else 255)
        alpha = work[..., 3]
        soft = self._ink_soft(gray, alpha, p, lineart=False)
        binary = soft >= 128
        h, w = binary.shape
        diag = math.hypot(w, h)
        tol = max(p.geometry_tolerance / max(ctx.units_per_px, 1e-12), MIN_TOL_PX)
        stroke_w = max(p.stroke_width, 0.1)
        style = Style(None, "#000000", stroke_w)
        ctx.step("Squelettisation", 0.15)
        if not binary.any():
            return []
        binary8 = binary.astype(np.uint8)
        # petites taches ignorees
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binary8, connectivity=8)
        keep = stats[:, cv2.CC_STAT_AREA] >= max(p.min_area, 1)
        keep[0] = False
        binary8 = keep[lab].astype(np.uint8)
        binary = binary8 > 0
        n, lab, stats, _ = cv2.connectedComponentsWithStats(binary8, connectivity=8)
        sk = thin(binary, ctx.token.check)
        dist_map = cv2.distanceTransform(binary.astype(np.uint8), cv2.DIST_L2, 3)
        areas = stats[:, cv2.CC_STAT_AREA].astype(np.float64)
        sklen = np.bincount(lab[sk], minlength=n).astype(np.float64)
        width = areas / np.maximum(sklen, 1.0)
        thin_limit = p.thin_limit if p.thin_limit > 0 else max(8.0, 0.006 * diag)
        is_thin = (width <= thin_limit) & (sklen > 0)
        is_thin[0] = False
        ctx.step("Suivi des traits", 0.35)
        shapes: list[Shape] = []
        med_w = float(np.median(width[is_thin])) if is_thin.any() else 3.0
        chains = trace_skeleton(sk & is_thin[lab], min_spur=int(min(thin_limit, med_w * 1.5)) + 2,
                                bridge_len=int(4 * med_w) + 4)
        items: list[tuple] = []
        for ch in chains:
            if len(ch.pts) < 3 and not ch.closed:
                continue
            acc.points_before += len(ch.pts)
            xi, yi = int(ch.pts[0][0]), int(ch.pts[0][1])
            half = float(width[lab[yi, xi]]) / 2.0 if lab[yi, xi] > 0 else med_w / 2.0
            pts_s = smooth_chain(extend_free_ends(ch, half), ch.closed, 1.5)
            items.append((pts_s + 0.5, ch.closed, (None, None)))
        thick = ((~is_thin[lab]) & (lab > 0)).astype(np.uint8) * 255
        if thick.any():
            ctx.step("Contours des surfaces", 0.5)
            regions, raw = trace_mask(thick, max(sigma, 0.3), p.min_area, check=ctx.token.check)
            acc.points_before += raw
            for rings in regions:
                for ring in rings:
                    items.append((rdp(ring, 0.1, True) if len(ring) > 16 else ring, True, (None, None)))
        acc.contours += len(items)
        total = max(len(items), 1)
        cotes: list[Shape] = []
        for k, (pts, closed, flags) in enumerate(items):
            if k % 8 == 0:
                ctx.step(f"Reconnaissance geometrique ({k}/{total})", 0.55 + 0.4 * k / total)
            shapes.extend(self._chain_to_shapes(pts, closed, tol, eps, p, style))
        ctx.step("Jonctions, pointilles, cotes", 0.96)
        if p.detect_dimensions:
            shapes, cotes, dims = cadclean.dimensions_from_blobs(shapes, dist_map, med_w / 2.0, tol)
            acc.dimensions.extend(dims)
        if p.snap_junctions:
            shapes, _ = cadclean.snap_junctions(shapes, max(4.0 * tol, 2.0 * med_w + 2.0))
        if p.detect_dashes:
            shapes, _ = cadclean.merge_dashes(shapes, tol)
        layers = [Layer("CAO", shapes, color="#000000")]
        if cotes:
            layers.append(Layer("Cotes", cotes, color="#000000"))
        return layers

    def _chain_to_shapes(self, pts, closed, tol, eps, p, style) -> list[Shape]:
        if not p.detect_shapes:
            sp = ring_to_subpath(pts, closed, max(eps, tol * 0.6), p.curve_fit, p.corner_threshold, p.simplify_algo)
            return [PathShape(style=style, subpaths=(sp,))] if sp else []
        rec = recognize_chain(pts, closed, tol)
        if rec is None:
            return []
        if rec.kind == "circle":
            cx, cy, r = rec.circle
            return [CircleShape(style=style, c=(cx, cy), r=r)]
        if rec.kind == "ellipse":
            (cx, cy), rx, ry, rot = rec.ellipse
            return [EllipseShape(style=style, c=(cx, cy), rx=rx, ry=ry, rot=rot)]
        prims = rec.prims
        # trait « libre » (courbe quelconque) : beaucoup de petites primitives -> spline de Bezier
        if len(prims) >= 6 and len(rec.pts) / len(prims) < 10:
            sp = fit_polyline(rec.pts, closed, max(tol * 0.8, 0.5), p.corner_threshold)
            return [PathShape(style=style, subpaths=(sp,))]
        out: list[Shape] = []
        run: list[np.ndarray] = []

        def flush(is_closed_run: bool = False) -> None:
            nonlocal run
            if len(run) >= 2:
                if len(run) == 2 and not is_closed_run:
                    out.append(LineShape(style=style, p0=tuple(map(float, run[0])), p1=tuple(map(float, run[1]))))
                else:
                    out.append(PolylineShape(style=style, points=tuple((float(a), float(b)) for a, b in run), closed=is_closed_run))
            run = []

        if closed and all(pr.kind == "line" for pr in prims) and len(prims) >= 3:
            run = [pr.p0 for pr in prims]
            flush(True)
            return out
        for pr in prims:
            if pr.kind == "line":
                if not run:
                    run = [pr.p0]
                run.append(pr.p1)
            else:
                flush()
                out.append(ArcShape(style=style, c=(float(pr.center[0]), float(pr.center[1])), r=float(pr.r),
                                    start=float(pr.a0), sweep=float(pr.sweep)))
        flush()
        return out


register_engine(ContourEngine())
