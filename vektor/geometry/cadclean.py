"""Nettoyage CAO apres reconnaissance : jonctions exactes, traits pointilles/tiretes, cotes (lignes de cote + fleches).

Toutes les distances sont en pixels du document.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Optional

import numpy as np

from ..model.document import LineShape, PolylineShape, Shape, Style

SIN_MIN = math.sin(math.radians(12.0))      # angle minimal entre deux droites pour definir une intersection


# ---------------------------------------------------------------------------- jonctions
@dataclass
class _End:
    shape: int
    vertex: int          # indice du sommet (0 ou dernier pour une polyligne ; 0/1 pour une ligne)
    p: np.ndarray
    u: np.ndarray        # direction unitaire (de l'interieur du segment vers l'extremite)


def _segments(shapes: list[Shape]):
    A, B, owner = [], [], []
    for i, s in enumerate(shapes):
        if isinstance(s, LineShape):
            A.append(s.p0)
            B.append(s.p1)
            owner.append(i)
        elif isinstance(s, PolylineShape):
            pts = s.points
            n = len(pts)
            for k in range(n - 1):
                A.append(pts[k])
                B.append(pts[k + 1])
                owner.append(i)
            if s.closed and n > 2:
                A.append(pts[-1])
                B.append(pts[0])
                owner.append(i)
    return np.array(A, float).reshape(-1, 2), np.array(B, float).reshape(-1, 2), np.array(owner, int)


def _ends(shapes: list[Shape]) -> list[_End]:
    out: list[_End] = []
    for i, s in enumerate(shapes):
        if isinstance(s, LineShape):
            p0, p1 = np.array(s.p0), np.array(s.p1)
            d = p1 - p0
            n = float(np.hypot(*d))
            if n > 1e-9:
                out.append(_End(i, 0, p0, -d / n))
                out.append(_End(i, 1, p1, d / n))
        elif isinstance(s, PolylineShape) and not s.closed and len(s.points) >= 2:
            pts = [np.array(p) for p in s.points]
            for v, a, b in ((0, pts[1], pts[0]), (len(pts) - 1, pts[-2], pts[-1])):
                d = b - a
                n = float(np.hypot(*d))
                if n > 1e-9:
                    out.append(_End(i, v, b, d / n))
    return out


def snap_junctions(shapes: list[Shape], max_snap: float) -> tuple[list[Shape], int]:
    """Prolonge / raccourcit les extremites libres jusqu'a l'intersection exacte avec la droite voisine
    (jonctions en T et en L). Renvoie (formes, nombre d'extremites ajustees)."""
    A, B, owner = _segments(shapes)
    if len(A) < 2:
        return shapes, 0
    D = B - A
    L = np.hypot(D[:, 0], D[:, 1])
    L = np.maximum(L, 1e-12)
    U = D / L[:, None]
    new_pts: dict[tuple[int, int], tuple[float, float]] = {}
    for e in _ends(shapes):
        mask = owner != e.shape
        if not mask.any():
            continue
        # intersection de (P + t u) avec (A + s d) : t = cross(A-P, d)/cross(u, d) ; s = cross(A-P, u)/cross(u, d)
        cr = e.u[0] * D[:, 1] - e.u[1] * D[:, 0]
        sin = np.abs(cr) / L
        ok = mask & (sin >= SIN_MIN)
        if not ok.any():
            continue
        AP = A - e.p
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (AP[:, 0] * D[:, 1] - AP[:, 1] * D[:, 0]) / cr
            s = (AP[:, 0] * e.u[1] - AP[:, 1] * e.u[0]) / cr
        slack = max_snap / L
        ok &= np.isfinite(t) & (np.abs(t) <= max_snap) & (s >= -slack) & (s <= 1 + slack)
        if not ok.any():
            continue
        j = int(np.flatnonzero(ok)[np.argmin(np.abs(t[ok]))])
        x = e.p + e.u * t[j]
        if abs(t[j]) > 1e-6:
            new_pts[(e.shape, e.vertex)] = (float(x[0]), float(x[1]))
    if not new_pts:
        return shapes, 0
    out = list(shapes)
    for (si, v), pt in new_pts.items():
        s = out[si]
        if isinstance(s, LineShape):
            out[si] = replace(s, p0=pt) if v == 0 else replace(s, p1=pt)
        else:
            pts = list(s.points)
            pts[v] = pt
            out[si] = replace(s, points=tuple(pts))
    return out, len(new_pts)


# ---------------------------------------------------------------------------- pointilles
def merge_dashes(shapes: list[Shape], tol: float, max_dash: float = 80.0, min_count: int = 3) -> tuple[list[Shape], int]:
    """Regroupe des series de petits segments alignes et regulierement espaces en une seule ligne tiretee."""
    cand = [(i, s) for i, s in enumerate(shapes)
            if isinstance(s, LineShape) and not s.style.dash and 2 * tol <= math.dist(s.p0, s.p1) <= max_dash]
    if len(cand) < min_count:
        return shapes, 0
    info = []
    for i, s in cand:
        d = np.array(s.p1) - np.array(s.p0)
        n = float(np.hypot(*d))
        th = math.atan2(d[1], d[0]) % math.pi
        mid = (np.array(s.p0) + np.array(s.p1)) / 2
        info.append((i, th, mid, n))
    info.sort(key=lambda t: t[1])
    # clusters d'angle (chaines a 3 degres)
    clusters: list[list] = []
    for it in info:
        if clusters and it[1] - clusters[-1][-1][1] < math.radians(3.0):
            clusters[-1].append(it)
        else:
            clusters.append([it])
    if len(clusters) > 1 and clusters[0][0][1] + math.pi - clusters[-1][-1][1] < math.radians(3.0):
        clusters[0] = clusters.pop() + clusters[0]
    remove: set[int] = set()
    adds: list[LineShape] = []
    for cl in clusters:
        if len(cl) < min_count:
            continue
        th = float(np.mean([c[1] if abs(c[1] - cl[0][1]) < 1.6 else c[1] - math.pi for c in cl]))
        u = np.array([math.cos(th), math.sin(th)])
        nrm = np.array([-u[1], u[0]])
        rows = sorted(((float(np.dot(c[2], nrm)), float(np.dot(c[2], u)), c) for c in cl), key=lambda r: r[0])
        # sous-clusters par distance a l'origine (meme droite : ecart <= tol + 1)
        groups: list[list] = []
        for r in rows:
            if groups and r[0] - groups[-1][-1][0] <= tol + 1.0:
                groups[-1].append(r)
            else:
                groups.append([r])
        for g in groups:
            g.sort(key=lambda r: r[1])
            chain: list = []
            for r in g + [None]:
                if r is not None and chain:
                    prev = chain[-1]
                    gap = (r[1] - r[2][3] / 2) - (prev[1] + prev[2][3] / 2)
                    ref = max(prev[2][3], r[2][3])
                    if -tol <= gap <= max(3.5 * ref, 12.0):
                        chain.append(r)
                        continue
                if len(chain) >= min_count:
                    lens = [c[2][3] for c in chain]
                    gaps = [(chain[k + 1][1] - chain[k + 1][2][3] / 2) - (chain[k][1] + chain[k][2][3] / 2) for k in range(len(chain) - 1)]
                    md, mg = float(np.median(lens)), float(np.median(gaps))
                    regular = all(abs(v - md) <= 0.45 * md + tol for v in lens) and all(abs(v - mg) <= 0.5 * max(mg, 1.0) + 1.5 * tol for v in gaps) and mg > 0.15 * md
                    if regular:
                        t0 = chain[0][1] - chain[0][2][3] / 2
                        t1 = chain[-1][1] + chain[-1][2][3] / 2
                        off = float(np.mean([c[0] for c in chain]))
                        p0, p1 = u * t0 + nrm * off, u * t1 + nrm * off
                        base = shapes[chain[0][2][0]]
                        adds.append(LineShape(p0=(float(p0[0]), float(p0[1])), p1=(float(p1[0]), float(p1[1])),
                                              style=replace(base.style, dash=(round(md, 2), round(max(mg, 0.5), 2)))))
                        remove.update(c[2][0] for c in chain)
                chain = [r] if r is not None else []
    if not adds:
        return shapes, 0
    return [s for i, s in enumerate(shapes) if i not in remove] + adds, len(adds)


# ---------------------------------------------------------------------------- cotes
@dataclass
class Dimension:
    p0: tuple[float, float]
    p1: tuple[float, float]
    length_px: float


def _end_blob(dist: np.ndarray, end: np.ndarray, direction: np.ndarray, thr: float, radius: float = 34.0):
    """Tache epaisse (demi-largeur >= thr) au voisinage de l'extremite ``end`` d'une ligne, ou None."""
    import cv2
    H, W = dist.shape
    x0, y0 = max(int(end[0] - radius), 0), max(int(end[1] - radius), 0)
    x1, y1 = min(int(end[0] + radius) + 1, W), min(int(end[1] + radius) + 1, H)
    if x1 - x0 < 3 or y1 - y0 < 3:
        return None
    win = (dist[y0:y1, x0:x1] >= thr).astype(np.uint8)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(win, connectivity=8)
    nrm = np.array([-direction[1], direction[0]])
    best, bd = None, 1e9
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 4:
            continue
        c = cent[k] + np.array([x0, y0]) + 0.5
        rel = c - end
        along, across = float(np.dot(rel, direction)), abs(float(np.dot(rel, nrm)))
        if across <= 4.0 and -radius * 0.6 <= along <= radius * 0.6 and abs(along) < bd:
            best, bd = k, abs(along)
    if best is None:
        return None
    ys, xs = np.nonzero(lab == best)
    pts = np.c_[xs + x0, ys + y0].astype(float) + 0.5
    return pts, float(dist[ys + y0, xs + x0].max())


def dimensions_from_blobs(shapes: list[Shape], dist: np.ndarray, med_half: float, tol: float,
                          max_arrow: float = 60.0) -> tuple[list[Shape], list[Shape], list[Dimension]]:
    """Detecte les cotes : une ligne dont les DEUX extremites portent une fleche pleine.

    Une fleche pleine est une tache compacte ou la demi-largeur locale (carte de distance) depasse nettement
    celle du trait *le long de cette ligne*. Les pointes sont deduites de la forme de la tache (precision de
    quelques pixels). Renvoie (formes restantes, formes de cote [ligne + 2 fleches], cotes)."""
    out_shapes: list[Shape] = []
    dims: list[Dimension] = []
    consumed: set[int] = set()
    H, W = dist.shape
    for i, s in enumerate(shapes):
        if not isinstance(s, LineShape):
            continue
        p0, p1 = np.array(s.p0), np.array(s.p1)
        L = float(np.hypot(*(p1 - p0)))
        if L < 25.0:
            continue
        u = (p1 - p0) / L
        ts = np.linspace(0.25, 0.75, 15)
        vals = []
        for t in ts:
            q = p0 + (p1 - p0) * t
            x, y = int(q[0]), int(q[1])
            if 0 <= x < W and 0 <= y < H:
                vals.append(float(dist[y, x]))
        if not vals:
            continue
        local = float(np.median(vals))
        thr = max(1.6 * local, local + 0.8, 1.9)
        found = []
        for end, direction in ((p0, -u), (p1, u)):
            found.append(_end_blob(dist, end, direction, thr))
        if found[0] is None or found[1] is None:
            continue
        tips, specs = [], []
        for (end, direction), (pts, md) in zip(((p0, -u), (p1, u)), found):
            proj = (pts - end) @ direction
            far, near = float(proj.max()), float(proj.min())
            lb = far - near
            extra = lb * thr / max(md - thr, 0.4 * thr) if md > thr * 1.05 else 0.0
            extra = min(0.6 * extra, 1.5 * lb)
            tip = end + direction * (far + extra)
            specs.append((lb + extra, md + 0.5, direction, tip))
            tips.append(tip)
        consumed.add(i)
        out_shapes.append(replace(s, p0=(float(tips[0][0]), float(tips[0][1])), p1=(float(tips[1][0]), float(tips[1][1]))))
        for alen, hw, direction, tip in specs:
            nn = np.array([-direction[1], direction[0]])
            base = tip - direction * alen
            tri = (tuple(map(float, tip)), tuple(map(float, base + nn * hw)), tuple(map(float, base - nn * hw)))
            out_shapes.append(PolylineShape(points=tri, closed=True, style=Style(s.style.stroke, s.style.stroke, s.style.stroke_width)))
        dims.append(Dimension((float(tips[0][0]), float(tips[0][1])), (float(tips[1][0]), float(tips[1][1])), float(np.hypot(*(tips[1] - tips[0])))))
    if not dims:
        return shapes, [], []
    return [s for i, s in enumerate(shapes) if i not in consumed], out_shapes, dims
