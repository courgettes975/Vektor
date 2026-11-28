"""Reconnaissance de primitives geometriques (ligne, polyligne, arc, cercle,
ellipse) sur des chaines de points denses.  Utilise par le mode CAO / DXF.

Toutes les distances sont en pixels ; ``tol`` est la tolerance geometrique
(ecart maximal entre les points d'origine et la primitive ajustee).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .simplify import densify, rdp_indices

MIN_ARC_PTS = 7
SEG_TIGHTEN = 0.6  # decoupage avec une tolerance plus serree, puis fusion a la tolerance utilisateur


# --------------------------------------------------------------------------
# Ajustements
# --------------------------------------------------------------------------
def robust_dev(devs: np.ndarray) -> float:
    """Ecart « efficace » : <= tol  <=>  97 % des points dans tol et max <= 1.8 tol.

    Le squelette / le contour d'un raster oscille de ~0.5 px (crenelage) : un critere sur le
    maximum seul fragmenterait les primitives."""
    if len(devs) == 0:
        return 0.0
    return float(max(np.percentile(devs, 97), devs.max() / 1.8))


def fit_line(P: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Droite des moindres carres totaux : (centroide, direction unitaire, ecart max)."""
    c = P.mean(axis=0)
    Q = P - c
    cov = Q.T @ Q
    w, v = np.linalg.eigh(cov)
    d = v[:, 1]
    nrm = np.array([-d[1], d[0]])
    return c, d, robust_dev(np.abs(Q @ nrm))


def fit_circle(P: np.ndarray) -> tuple[float, float, float, float]:
    """Cercle par moindres carres geometriques : (cx, cy, r, ecart max)."""
    m = P.mean(axis=0)
    x, y = P[:, 0] - m[0], P[:, 1] - m[1]
    A = np.c_[2 * x, 2 * y, np.ones(len(x))]
    b = x * x + y * y
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except np.linalg.LinAlgError:
        return (float(m[0]), float(m[1]), 0.0, math.inf)
    a, bb = sol[0], sol[1]
    r = math.sqrt(max(sol[2] + a * a + bb * bb, 1e-12))
    # raffinement Gauss-Newton sur la distance geometrique
    for _ in range(6):
        dx, dy = x - a, y - bb
        d = np.hypot(dx, dy)
        d = np.where(d < 1e-12, 1e-12, d)
        J = np.c_[-dx / d, -dy / d, -np.ones(len(x))]
        res = d - r
        try:
            step, *_ = np.linalg.lstsq(J, -res, rcond=None)
        except np.linalg.LinAlgError:
            break
        a, bb, r = a + step[0], bb + step[1], r + step[2]
        if float(np.max(np.abs(step))) < 1e-7:
            break
    dev = robust_dev(np.abs(np.hypot(x - a, y - bb) - r))
    return (float(a + m[0]), float(bb + m[1]), float(abs(r)), dev)


def fit_ellipse(P: np.ndarray) -> Optional[tuple[tuple[float, float], float, float, float, np.ndarray]]:
    """Ellipse (centre, rx, ry, rot_deg, ecarts approx. par point) via OpenCV ; rx >= ry."""
    if len(P) < 8:
        return None
    try:
        (cx, cy), (w, h), ang = cv2.fitEllipse(P.astype(np.float32).reshape(-1, 1, 2))
    except cv2.error:
        return None
    rx, ry = w / 2.0, h / 2.0
    if rx < ry:
        rx, ry = ry, rx
        ang += 90.0
    if ry < 1e-6:
        return None
    a = math.radians(ang)
    ca, sa = math.cos(a), math.sin(a)
    dx, dy = P[:, 0] - cx, P[:, 1] - cy
    lx, ly = dx * ca + dy * sa, -dx * sa + dy * ca
    q = np.sqrt((lx / rx) ** 2 + (ly / ry) ** 2)
    r_loc = np.hypot(lx, ly)
    devs = np.abs(r_loc * (1 - 1 / np.where(q < 1e-9, 1e-9, q)))
    return ((float(cx), float(cy)), float(rx), float(ry), float(ang % 180.0), devs)


# --------------------------------------------------------------------------
# Resultat
# --------------------------------------------------------------------------
@dataclass
class Prim:
    kind: str                       # 'line' | 'arc' | 'curve'
    i0: int
    i1: int
    p0: Optional[np.ndarray] = None  # extremites (line)
    p1: Optional[np.ndarray] = None
    line_c: Optional[np.ndarray] = None
    line_d: Optional[np.ndarray] = None
    center: Optional[np.ndarray] = None  # arc
    r: float = 0.0
    a0: float = 0.0                  # deg
    sweep: float = 0.0               # deg (signe)


@dataclass
class Recognized:
    """Resultat de la reconnaissance d'une chaine."""
    kind: str                        # 'circle' | 'ellipse' | 'chain'
    circle: Optional[tuple[float, float, float]] = None
    ellipse: Optional[tuple[tuple[float, float], float, float, float]] = None
    prims: list[Prim] = field(default_factory=list)
    closed: bool = False
    pts: Optional[np.ndarray] = None  # chaine (eventuellement tournee) a laquelle les indices se rapportent


# --------------------------------------------------------------------------
def accept_devs(devs: np.ndarray, tol: float) -> bool:
    """Critere robuste pour un ajustement global : 97 % des points dans ``tol`` et max <= 1.8 tol
    (le crenelage d'un raster non anticrenele fait osciller le bord de ~0.5 px)."""
    return float(np.percentile(devs, 97)) <= tol and float(devs.max()) <= 1.8 * tol


def _reach(i: int, n: int, ok, first: int) -> int:
    """Plus grand j tel que ok(i, j) ; ``first`` = premier j candidat deja valide."""
    lo = first
    step = 2
    hi = None
    while True:
        nj = min(n - 1, lo + step)
        if nj == lo:
            return lo
        if ok(i, nj):
            lo = nj
            if nj == n - 1:
                return lo
            step *= 2
        else:
            hi = nj
            break
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if ok(i, mid):
            lo = mid
        else:
            hi = mid
    return lo


def _arc_sweep(P: np.ndarray, cx: float, cy: float) -> tuple[float, float]:
    ang = np.unwrap(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
    return math.degrees(float(ang[0])), math.degrees(float(ang[-1] - ang[0]))


def _segment(P: np.ndarray, tol: float, allow_arc: bool) -> list[Prim]:
    """Decoupage glouton d'une chaine ouverte en lignes / arcs."""
    n = len(P)
    prims: list[Prim] = []
    rmin = max(3.0 * tol, 4.0)

    def line_ok(i: int, j: int) -> bool:
        return fit_line(P[i: j + 1])[2] <= tol

    def arc_ok(i: int, j: int) -> bool:
        cx, cy, r, dev = fit_circle(P[i: j + 1])
        return dev <= tol and rmin <= r <= 2000 * max(tol, 1.0)

    i = 0
    while i < n - 1:
        jl = _reach(i, n, line_ok, i + 1)
        ja = i
        if allow_arc and n - i > MIN_ARC_PTS and jl < n - 1:
            first = min(i + MIN_ARC_PTS, n - 1)
            if arc_ok(i, first):
                ja = _reach(i, n, arc_ok, first)
        if ja > jl + max(3, (jl - i) // 4):
            cx, cy, r, _ = fit_circle(P[i: ja + 1])
            a0, sw = _arc_sweep(P[i: ja + 1], cx, cy)
            chord = float(np.hypot(*(P[ja] - P[i])))
            sag = r - math.sqrt(max(r * r - (chord / 2) ** 2, 0.0)) if r > chord / 2 else r
            arc_len = abs(math.radians(sw)) * r
            if abs(sw) >= 8.0 and sag >= 1.2 * tol and arc_len >= max(12.0, 10.0 * tol):
                prims.append(Prim("arc", i, ja, center=np.array([cx, cy]), r=r, a0=a0, sweep=sw))
                i = ja
                continue
        c, d, _ = fit_line(P[i: jl + 1])
        p0 = c + d * float(np.dot(P[i] - c, d))
        p1 = c + d * float(np.dot(P[jl] - c, d))
        prims.append(Prim("line", i, jl, p0=p0, p1=p1, line_c=c, line_d=d))
        i = jl
    return prims


def _merge_adjacent(P: np.ndarray, prims: list[Prim], tol: float) -> list[Prim]:
    changed = True
    while changed and len(prims) > 1:
        changed = False
        for k in range(len(prims) - 1):
            a, b = prims[k], prims[k + 1]
            if a.kind != b.kind:
                # une courte queue de ligne au bout d'un arc appartient a l'arc
                arc, ln = (a, b) if a.kind == "arc" else (b, a)
                if float(np.hypot(*(ln.p1 - ln.p0))) < max(20.0, 6.0 * tol):
                    seg = P[a.i0: b.i1 + 1]
                    cx, cy, r, dev = fit_circle(seg)
                    if dev <= 1.3 * tol and abs(r - arc.r) < 0.15 * arc.r + tol:
                        a0, sw = _arc_sweep(seg, cx, cy)
                        prims[k: k + 2] = [Prim("arc", a.i0, b.i1, center=np.array([cx, cy]), r=r, a0=a0, sweep=sw)]
                        changed = True
                        break
                continue
            seg = P[a.i0: b.i1 + 1]
            if a.kind == "line":
                c, d, dev = fit_line(seg)
                cosang = abs(float(np.dot(a.line_d, b.line_d)))
                if dev <= tol or (cosang > 0.9994 and dev <= 1.6 * tol):
                    prims[k: k + 2] = [Prim("line", a.i0, b.i1, p0=c + d * float(np.dot(P[a.i0] - c, d)),
                                            p1=c + d * float(np.dot(P[b.i1] - c, d)), line_c=c, line_d=d)]
                    changed = True
                    break
            else:
                cx, cy, r, dev = fit_circle(seg)
                if dev <= tol:
                    a0, sw = _arc_sweep(seg, cx, cy)
                    prims[k: k + 2] = [Prim("arc", a.i0, b.i1, center=np.array([cx, cy]), r=r, a0=a0, sweep=sw)]
                    changed = True
                    break
    return prims


def _line_prim(P: np.ndarray, i0: int, i1: int) -> Prim:
    c, d, _ = fit_line(P[i0: i1 + 1])
    return Prim("line", i0, i1, p0=c + d * float(np.dot(P[i0] - c, d)), p1=c + d * float(np.dot(P[i1] - c, d)),
                line_c=c, line_d=d)


def _arc_prim(P: np.ndarray, i0: int, i1: int) -> Prim:
    cx, cy, r, _ = fit_circle(P[i0: i1 + 1])
    a0, sw = _arc_sweep(P[i0: i1 + 1], cx, cy)
    return Prim("arc", i0, i1, center=np.array([cx, cy]), r=r, a0=a0, sweep=sw)


def _sse_line(seg: np.ndarray) -> tuple[float, float]:
    c, d, dev = fit_line(seg)
    q = seg - c
    nrm = np.array([-d[1], d[0]])
    return float(np.sum((q @ nrm) ** 2)), dev


def _sse_circle(seg: np.ndarray) -> tuple[float, float]:
    cx, cy, r, dev = fit_circle(seg)
    d = np.hypot(seg[:, 0] - cx, seg[:, 1] - cy) - r
    return float(np.sum(d * d)), dev


def _demote_small_arcs(P: np.ndarray, prims: list[Prim], tol: float) -> None:
    """Un « arc » minuscule (coin arrondi par le squelette, bruit) est en realite un segment."""
    for k, pr in enumerate(prims):
        if pr.kind == "arc" and abs(math.radians(pr.sweep)) * pr.r < max(8.0, 6.0 * tol):
            prims[k] = _line_prim(P, pr.i0, pr.i1)


def _drop_corner_stubs(prims: list[Prim], closed: bool, tol: float) -> list[Prim]:
    """Supprime les mini-segments qui arrondissent un coin (artefact du squelette) entre deux lignes."""
    lim = max(5.0 * tol, 6.0)
    changed = True
    while changed and len(prims) > 2:
        changed = False
        m = len(prims)
        for k in range(m):
            p = prims[k]
            if p.kind != "line" or float(np.hypot(*(p.p1 - p.p0))) >= lim:
                continue
            if not closed and (k == 0 or k == m - 1):
                continue
            a, b = prims[k - 1], prims[(k + 1) % m]
            if a.kind == "line" and b.kind == "line" and a is not b:
                del prims[k]
                changed = True
                break
    return prims


def _optimize_boundaries(P: np.ndarray, prims: list[Prim], tol: float, window: int = 24) -> None:
    """Deplace chaque jonction entre primitives voisines la ou l'erreur quadratique totale est minimale.

    Le decoupage glouton « mange » le debut des courbes (une droite suit un arc
    sur plusieurs pixels tant que l'ecart reste < tol) : cette passe restitue
    les vraies jonctions (tangence ligne/arc).
    """
    for k in range(len(prims) - 1):
        a, b = prims[k], prims[k + 1]
        lo = max(a.i0 + 3, a.i1 - window)
        hi = min(b.i1 - 3, a.i1 + window)
        if hi < lo:
            continue
        best_j, best = a.i1, math.inf
        for j in range(lo, hi + 1):
            sa, da = _sse_line(P[a.i0: j + 1]) if a.kind == "line" else _sse_circle(P[a.i0: j + 1])
            sb, db = _sse_line(P[j: b.i1 + 1]) if b.kind == "line" else _sse_circle(P[j: b.i1 + 1])
            if da > tol or db > tol:
                continue
            if sa + sb < best:
                best, best_j = sa + sb, j
        if best_j != a.i1:
            a.i1 = best_j
            b.i0 = best_j
    for k, p in enumerate(prims):
        prims[k] = _line_prim(P, p.i0, p.i1) if p.kind == "line" else _arc_prim(P, p.i0, p.i1)


def _line_intersection(c1, d1, c2, d2) -> Optional[np.ndarray]:
    den = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(den) < 1e-6:
        return None
    t = ((c2[0] - c1[0]) * d2[1] - (c2[1] - c1[1]) * d2[0]) / den
    return c1 + d1 * t


def _arc_end(p: Prim, at_end: bool) -> np.ndarray:
    ang = math.radians(p.a0 + (p.sweep if at_end else 0.0))
    return p.center + p.r * np.array([math.cos(ang), math.sin(ang)])


def _fix_junctions(P: np.ndarray, prims: list[Prim], closed: bool, tol: float) -> None:
    """Rend les extremites des primitives voisines coincidentes."""
    m = len(prims)
    pairs = [(k, k + 1) for k in range(m - 1)] + ([(m - 1, 0)] if closed and m > 1 else [])
    for ka, kb in pairs:
        a, b = prims[ka], prims[kb]
        if a.kind == "line" and b.kind == "line":
            x = _line_intersection(a.line_c, a.line_d, b.line_c, b.line_d)
            mid = (a.p1 + b.p0) / 2.0
            if x is not None and float(np.hypot(*(x - mid))) <= max(4 * tol + 2.0, 12.0):
                a.p1 = x
                b.p0 = x
            else:
                a.p1 = b.p0 = mid
        elif a.kind == "line" and b.kind == "arc":
            a.p1 = _arc_end(b, False)
        elif a.kind == "arc" and b.kind == "line":
            b.p0 = _arc_end(a, True)


def recognize_chain(pts: np.ndarray, closed: bool, tol: float, allow_arc: bool = True,
                    allow_ellipse: bool = True, tighten: float = SEG_TIGHTEN) -> Optional[Recognized]:
    """Analyse une chaine de points denses.

    Renvoie un cercle / une ellipse complets si la chaine fermee s'y ajuste
    dans la tolerance, sinon une suite de primitives (lignes, arcs).
    """
    P = np.asarray(pts, dtype=float)
    if closed and len(P) > 1 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    if len(P) < 2:
        return None
    P = densify(P, closed, 1.0)
    n = len(P)
    if closed and n >= 8:
        cx, cy, r, dev = fit_circle(P)
        cdevs = np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r)
        if accept_devs(cdevs, tol) and r >= max(2.0 * tol, 2.5):
            ang = np.sort(np.arctan2(P[:, 1] - cy, P[:, 0] - cx))
            gaps = np.diff(np.concatenate([ang, ang[:1] + 2 * math.pi]))
            if float(gaps.max()) < math.radians(60):
                return Recognized("circle", circle=(cx, cy, r), closed=True, pts=P)
        if allow_ellipse:
            el = fit_ellipse(P)
            if el is not None:
                (ex, ey), rx, ry, rot, edevs = el
                if accept_devs(edevs, tol) and ry >= max(2.0 * tol, 2.5) and rx / ry > 1.04:
                    return Recognized("ellipse", ellipse=((ex, ey), rx, ry, rot), closed=True, pts=P)
    # -- decoupage en primitives -----------------------------------------
    if closed:
        verts = rdp_indices(P, max(tol, 0.5), True)
        start = 0
        best = 70.0
        if len(verts) >= 3:
            for k, vi in enumerate(verts):
                a, b, c = P[verts[k - 1]], P[vi], P[verts[(k + 1) % len(verts)]]
                v1, v2 = b - a, c - b
                l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
                if l1 < 1e-9 or l2 < 1e-9:
                    continue
                ang = math.degrees(math.acos(max(-1, min(1, float(np.dot(v1, v2)) / (l1 * l2)))))
                if ang > best:
                    best, start = ang, int(vi)
        corner_start = best > 70.0
        Q = np.vstack([np.roll(P, -start, axis=0), np.roll(P, -start, axis=0)[:1]])
        prims = _segment(Q, tol * tighten, allow_arc)
        if not corner_start and len(prims) > 1:
            j0 = prims[0].i1  # premiere jonction reelle -> nouvelle origine
            Q = np.vstack([np.roll(Q[:-1], -j0, axis=0), np.roll(Q[:-1], -j0, axis=0)[:1]])
            prims = _segment(Q, tol * tighten, allow_arc)
        prims = _merge_adjacent(Q, prims, tol)
        _optimize_boundaries(Q, prims, tol)
        prims = _merge_adjacent(Q, prims, tol)
        _demote_small_arcs(Q, prims, tol)
        prims = _merge_adjacent(Q, prims, tol)
        prims = _drop_corner_stubs(prims, True, tol)
        _fix_junctions(Q, prims, True, tol)
        return Recognized("chain", prims=prims, closed=True, pts=Q)
    prims = _segment(P, tol * tighten, allow_arc)
    prims = _merge_adjacent(P, prims, tol)
    _optimize_boundaries(P, prims, tol)
    prims = _merge_adjacent(P, prims, tol)
    _demote_small_arcs(P, prims, tol)
    prims = _merge_adjacent(P, prims, tol)
    prims = _drop_corner_stubs(prims, False, tol)
    _fix_junctions(P, prims, False, tol)
    return Recognized("chain", prims=prims, closed=False, pts=P)
