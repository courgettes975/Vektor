"""Ajustement de courbes de Bezier cubiques (algorithme de Schneider) et
conversion d'un contour dense en :class:`SubPath` (avec detection de coins)."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from ..model.document import Node, SubPath
from .simplify import densify, rdp_indices

MAX_REPARAM = 4


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.hypot(v[0], v[1]))
    return v / n if n > 1e-12 else np.array([1.0, 0.0])


def _chord_params(pts: np.ndarray) -> np.ndarray:
    d = np.hypot(*(np.diff(pts, axis=0).T))
    u = np.concatenate([[0.0], np.cumsum(d)])
    return u / u[-1] if u[-1] > 0 else np.linspace(0, 1, len(pts))


def _eval(ctrl: np.ndarray, t: np.ndarray) -> np.ndarray:
    mt = 1 - t
    return (
        (mt ** 3)[:, None] * ctrl[0] + (3 * mt * mt * t)[:, None] * ctrl[1]
        + (3 * mt * t * t)[:, None] * ctrl[2] + (t ** 3)[:, None] * ctrl[3]
    )


def _generate(pts, u, t1, t2) -> np.ndarray:
    p0, p3 = pts[0], pts[-1]
    mt = 1 - u
    b0, b1, b2, b3 = mt ** 3, 3 * mt * mt * u, 3 * mt * u * u, u ** 3
    a1 = t1[None, :] * b1[:, None]
    a2 = t2[None, :] * b2[:, None]
    c00 = float(np.sum(a1 * a1))
    c01 = float(np.sum(a1 * a2))
    c11 = float(np.sum(a2 * a2))
    tmp = pts - (p0[None, :] * (b0 + b1)[:, None] + p3[None, :] * (b2 + b3)[:, None])
    x0 = float(np.sum(a1 * tmp))
    x1 = float(np.sum(a2 * tmp))
    det = c00 * c11 - c01 * c01
    seg = float(np.hypot(*(p3 - p0)))
    if abs(det) > 1e-12:
        al1 = (x0 * c11 - x1 * c01) / det
        al2 = (c00 * x1 - c01 * x0) / det
    else:
        al1 = al2 = 0.0
    if al1 < 1e-6 * seg or al2 < 1e-6 * seg:
        al1 = al2 = seg / 3.0
    return np.array([p0, p0 + t1 * al1, p3 + t2 * al2, p3])


def _reparam(ctrl, pts, u) -> np.ndarray:
    d1 = 3 * (ctrl[1:] - ctrl[:-1])
    d2 = 2 * (d1[1:] - d1[:-1])
    mt = 1 - u
    q = _eval(ctrl, u)
    q1 = (mt * mt)[:, None] * d1[0] + (2 * mt * u)[:, None] * d1[1] + (u * u)[:, None] * d1[2]
    q2 = mt[:, None] * d2[0] + u[:, None] * d2[1]
    diff = q - pts
    num = np.sum(diff * q1, axis=1)
    den = np.sum(q1 * q1, axis=1) + np.sum(diff * q2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        nu = np.where(np.abs(den) > 1e-12, u - num / den, u)
    return np.clip(nu, 0.0, 1.0)


def _max_err(ctrl, pts, u) -> tuple[float, int]:
    d = np.sum((_eval(ctrl, u) - pts) ** 2, axis=1)
    k = int(np.argmax(d))
    return float(d[k]), k


def fit_cubic(pts: np.ndarray, t1: np.ndarray, t2: np.ndarray, err: float, depth: int = 0) -> list[np.ndarray]:
    """Ajuste une suite de cubiques (liste de 4 points de controle) sur ``pts``.

    ``t1`` : tangente unitaire au debut (vers l'interieur), ``t2`` : tangente
    unitaire a la fin pointant *vers l'arriere* (vers l'interieur du segment).
    ``err`` : distance maximale admise (pixels).
    """
    n = len(pts)
    if n == 2:
        dist = float(np.hypot(*(pts[1] - pts[0]))) / 3.0
        return [np.array([pts[0], pts[0] + t1 * dist, pts[1] + t2 * dist, pts[1]])]
    err2 = err * err
    u = _chord_params(pts)
    ctrl = _generate(pts, u, t1, t2)
    me, split = _max_err(ctrl, pts, u)
    if me < err2:
        return [ctrl]
    if me < err2 * 16:
        for _ in range(MAX_REPARAM):
            u = _reparam(ctrl, pts, u)
            ctrl = _generate(pts, u, t1, t2)
            me, split = _max_err(ctrl, pts, u)
            if me < err2:
                return [ctrl]
    if depth > 40:
        return [ctrl]
    split = min(max(split, 1), n - 2)
    tc = _unit(pts[split - 1] - pts[split + 1])
    return fit_cubic(pts[: split + 1], t1, tc, err, depth + 1) + fit_cubic(pts[split:], -tc, t2, err, depth + 1)


# --------------------------------------------------------------------------
def _tangent(pts: np.ndarray, i: int, direction: int, span: float) -> np.ndarray:
    """Tangente en ``pts[i]`` en regardant ``direction`` (+1/-1) sur ~``span`` px."""
    n = len(pts)
    j, acc = i, 0.0
    while 0 <= j + direction < n and acc < span:
        acc += float(np.hypot(*(pts[j + direction] - pts[j])))
        j += direction
        if j - i == direction * 8:
            break
    return _unit(pts[j] - pts[i])


def _is_straight(piece: np.ndarray, tol: float) -> bool:
    a, b = piece[0], piece[-1]
    d = b - a
    ln = float(np.hypot(*d))
    if ln < 1e-9:
        return False
    dist = np.abs((piece[:, 0] - a[0]) * d[1] - (piece[:, 1] - a[1]) * d[0]) / ln
    return float(dist.max()) <= tol


def find_corners(pts: np.ndarray, closed: bool, eps: float, angle_deg: float) -> list[int]:
    """Indices de coins : sommets Douglas-Peucker ou la direction tourne de plus de ``angle_deg``."""
    n = len(pts)
    if n < 4:
        return []
    verts = rdp_indices(pts, eps, closed)
    if len(verts) < 3:
        return []
    span = max(2.5, 3.0 * eps)
    ext = np.vstack([pts, pts, pts]) if closed else pts
    base = n if closed else 0
    cum = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(ext, axis=0).T))])
    last = len(ext) - 1
    out: list = []
    for i in verts:
        i = int(i)
        if not closed and (i == 0 or i == n - 1):
            continue
        j = i + base
        back = max(int(np.searchsorted(cum, max(cum[j] - span, 0.0), side="right")) - 1, 0)
        fwd = int(min(np.searchsorted(cum, cum[j] + span, side="left"), last))
        v1 = ext[j] - ext[back]
        v2 = ext[fwd] - ext[j]
        l1, l2 = float(np.hypot(*v1)), float(np.hypot(*v2))
        if l1 < 1e-9 or l2 < 1e-9:
            continue
        cosang = float(np.dot(v1, v2) / (l1 * l2))
        ang = math.degrees(math.acos(max(-1.0, min(1.0, cosang))))
        if ang >= angle_deg:
            out.append((i, ang, float(cum[j])))
    # suppression des coins trop proches (garde le plus aigu)
    kept: list[tuple[int, float, float]] = []
    for c in out:
        if kept and c[2] - kept[-1][2] < 2.0 * span:
            if c[1] > kept[-1][1]:
                kept[-1] = c
            continue
        kept.append(c)
    return [c[0] for c in kept]


def _nodes_from_pieces(pieces: list, closed: bool) -> list[Node]:
    """pieces : liste de ('L', p0, p3) ou ('C', ctrl[4])."""
    nodes: list[Node] = []
    for pc in pieces:
        if pc[0] == "L":
            p0, p3 = pc[1], pc[2]
            if not nodes:
                nodes.append(Node((float(p0[0]), float(p0[1]))))
            nodes.append(Node((float(p3[0]), float(p3[1]))))
        else:
            c = pc[1]
            if not nodes:
                nodes.append(Node((float(c[0][0]), float(c[0][1]))))
            last = nodes[-1]
            nodes[-1] = Node(last.pos, last.cin, (float(c[1][0]), float(c[1][1])))
            nodes.append(Node((float(c[3][0]), float(c[3][1])), (float(c[2][0]), float(c[2][1])), None))
    if closed and len(nodes) > 1:
        f, l = nodes[0], nodes[-1]
        if math.hypot(f.pos[0] - l.pos[0], f.pos[1] - l.pos[1]) < 1e-6:
            nodes[0] = Node(f.pos, l.cin, f.cout)
            nodes.pop()
    return nodes


def fit_polyline(pts: np.ndarray, closed: bool, error: float, corner_deg: float = 55.0,
                 corner_eps: Optional[float] = None) -> SubPath:
    """Convertit un contour dense en SubPath de Bezier (avec coins nets)."""
    pts = np.asarray(pts, dtype=float)
    if closed and len(pts) > 1 and np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]
    n = len(pts)
    if n < 3:
        return SubPath(tuple(Node((float(p[0]), float(p[1]))) for p in pts), closed and n > 2)
    # l'erreur n'etant mesuree qu'aux points de donnees, on garantit un echantillonnage dense
    # (sinon une cubique pourrait osciller entre deux sommets tres espaces)
    pts = densify(pts, closed, max(1.5, error * 1.5))
    n = len(pts)
    ceps = corner_eps if corner_eps is not None else max(0.5, error * 0.6)
    corners = find_corners(pts, closed, ceps, corner_deg)
    pieces: list = []

    def fit_piece(piece: np.ndarray, start_tan: Optional[np.ndarray], end_tan: Optional[np.ndarray]) -> None:
        if len(piece) < 2:
            return
        if len(piece) == 2 or _is_straight(piece, max(error, 0.05)):
            pieces.append(("L", piece[0], piece[-1]))
            return
        if len(piece) <= 4:  # trop peu de points pour une courbe : segments droits
            for a, b in zip(piece[:-1], piece[1:]):
                pieces.append(("L", a, b))
            return
        t1 = start_tan if start_tan is not None else _tangent(piece, 0, 1, max(2.5, error * 3))
        t2 = end_tan if end_tan is not None else _tangent(piece, len(piece) - 1, -1, max(2.5, error * 3))
        for c in fit_cubic(piece, t1, t2, error):
            pieces.append(("C", c))

    if closed:
        if not corners:
            # contour lisse : un seul morceau ferme, tangentes continues au point 0
            ring = np.vstack([pts, pts[:1]])
            span = max(2.5, error * 3)
            t_start = _unit(pts[_idx_at(pts, 0, 1, span)] - pts[_idx_at(pts, 0, -1, span)])
            fit_piece(ring, t_start, -t_start)
        else:
            k = len(corners)
            for a in range(k):
                i0, i1 = corners[a], corners[(a + 1) % k]
                if i1 > i0:
                    piece = pts[i0: i1 + 1]
                else:
                    piece = np.vstack([pts[i0:], pts[: i1 + 1]])
                if k == 1:
                    piece = np.vstack([pts[i0:], pts[: i0 + 1]])
                fit_piece(piece, None, None)
    else:
        bounds = [0] + corners + [n - 1]
        for a in range(len(bounds) - 1):
            fit_piece(pts[bounds[a]: bounds[a + 1] + 1], None, None)
    nodes = _nodes_from_pieces(pieces, closed)
    sp = SubPath(tuple(nodes), closed)
    if not _fit_is_sane(sp, pts, closed, error):
        v = pts[rdp_indices(pts, max(error, 0.3), closed)]
        return SubPath(tuple(Node((float(x), float(y))) for x, y in v), closed)
    return sp


def _fit_is_sane(sp: SubPath, pts: np.ndarray, closed: bool, error: float) -> bool:
    """Filet de securite : l'ajustement ne doit jamais s'ecarter franchement du contour d'origine."""
    flat = np.array(sp.flatten(max(error * 0.5, 0.05)))
    if len(flat) < 2:
        return False
    sample = pts[:: max(1, len(pts) // 150)]
    a = flat
    b = np.roll(flat, -1, axis=0) if closed else flat[1:]
    if not closed:
        a = flat[:-1]
    d = b - a
    den = np.maximum((d ** 2).sum(axis=1), 1e-12)
    worst = 0.0
    for p in sample:
        u = np.clip(((p[0] - a[:, 0]) * d[:, 0] + (p[1] - a[:, 1]) * d[:, 1]) / den, 0, 1)
        dist = np.hypot(a[:, 0] + d[:, 0] * u - p[0], a[:, 1] + d[:, 1] * u - p[1]).min()
        worst = max(worst, float(dist))
    if worst > max(3.0 * error, 2.0):
        return False
    # sens inverse : la courbe ne doit pas faire d'excursions loin du contour
    q = flat[:: max(1, len(flat) // 150)]
    A = pts
    B = np.roll(pts, -1, axis=0) if closed else pts[1:]
    if not closed:
        A = pts[:-1]
    D = B - A
    DEN = np.maximum((D ** 2).sum(axis=1), 1e-12)
    worst2 = 0.0
    for p in q:
        u = np.clip(((p[0] - A[:, 0]) * D[:, 0] + (p[1] - A[:, 1]) * D[:, 1]) / DEN, 0, 1)
        dist = np.hypot(A[:, 0] + D[:, 0] * u - p[0], A[:, 1] + D[:, 1] * u - p[1]).min()
        worst2 = max(worst2, float(dist))
    return worst2 <= max(3.0 * error, 2.0)


def _idx_at(pts: np.ndarray, i: int, direction: int, span: float) -> int:
    n = len(pts)
    acc, j = 0.0, i
    for _ in range(n):
        nj = (j + direction) % n
        acc += float(np.hypot(*(pts[nj] - pts[j])))
        j = nj
        if acc >= span:
            break
    return j
