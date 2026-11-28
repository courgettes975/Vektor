"""Simplification de polylignes : Douglas-Peucker et Visvalingam-Whyatt."""
from __future__ import annotations

import heapq
import math

import numpy as np

MIN_EPS_PX = 0.15


def eps_from_percent(percent: float, diagonal: float) -> float:
    """Convertit le curseur de simplification (0..100 %) en tolerance en pixels.

    0 %   -> 0.15 px  (tres fidele)
    25 %  -> ~1 px (leger)
    50 %  -> ~2-4 px (equilibre, selon la taille de l'image)
    100 % -> max(1.5 px, 1.2 % de la diagonale) (simplification maximale)
    """
    p = min(max(percent, 0.0), 100.0) / 100.0
    e_max = max(1.5, 0.012 * diagonal)
    return MIN_EPS_PX + (p ** 1.5) * (e_max - MIN_EPS_PX)


def _perp_dist(seg: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    ln = math.hypot(d[0], d[1])
    if ln < 1e-12:
        return np.hypot(seg[:, 0] - a[0], seg[:, 1] - a[1])
    return np.abs((seg[:, 0] - a[0]) * d[1] - (seg[:, 1] - a[1]) * d[0]) / ln


def _rdp_open(pts: np.ndarray, eps: float) -> np.ndarray:
    n = len(pts)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        s, e = stack.pop()
        if e <= s + 1:
            continue
        d = _perp_dist(pts[s + 1:e], pts[s], pts[e])
        k = int(np.argmax(d))
        if d[k] > eps:
            m = s + 1 + k
            keep[m] = True
            stack.append((s, m))
            stack.append((m, e))
    return np.flatnonzero(keep)


def rdp_indices(pts: np.ndarray, eps: float, closed: bool = False) -> np.ndarray:
    """Indices des sommets conserves par Douglas-Peucker."""
    n = len(pts)
    if n <= 2:
        return np.arange(n)
    if not closed:
        return _rdp_open(pts, eps)
    # contour ferme : on coupe en 0 et au point le plus eloigne de 0
    far = int(np.argmax(np.hypot(pts[:, 0] - pts[0, 0], pts[:, 1] - pts[0, 1])))
    if far == 0:
        return np.array([0])
    first = _rdp_open(pts[: far + 1], eps)
    ring2 = np.vstack([pts[far:], pts[:1]])
    second = _rdp_open(ring2, eps)
    idx2 = (second + far) % n
    return np.unique(np.concatenate([first, idx2]))


def rdp(pts: np.ndarray, eps: float, closed: bool = False) -> np.ndarray:
    return pts[rdp_indices(pts, eps, closed)]


def _tri_area(a, b, c) -> float:
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) / 2.0


def visvalingam(pts: np.ndarray, min_area: float, closed: bool = False) -> np.ndarray:
    """Visvalingam-Whyatt : supprime iterativement le point de plus petite aire."""
    n = len(pts)
    min_keep = 3 if closed else 2
    if n <= min_keep:
        return pts
    prev = list(range(-1, n - 1))
    nxt = list(range(1, n + 1))
    if closed:
        prev[0], nxt[n - 1] = n - 1, 0
    alive = [True] * n
    ver = [0] * n
    heap: list[tuple[float, int, int]] = []

    def area(i: int) -> float:
        p, q = prev[i], nxt[i]
        if p < 0 or q >= n:
            return math.inf
        return _tri_area(pts[p], pts[i], pts[q])

    for i in range(n):
        heapq.heappush(heap, (area(i), i, 0))
    count = n
    while heap and count > min_keep:
        a, i, v = heapq.heappop(heap)
        if not alive[i] or v != ver[i]:
            continue
        if a >= min_area:
            break
        alive[i] = False
        count -= 1
        p, q = prev[i], nxt[i]
        if p >= 0 and q < n:
            nxt[p], prev[q] = q, p
        for j in (p, q):
            if 0 <= j < n and alive[j]:
                ver[j] += 1
                heapq.heappush(heap, (area(j), j, ver[j]))
    return pts[np.flatnonzero(alive)]


def simplify(pts: np.ndarray, eps: float, closed: bool = False, algo: str = "rdp") -> np.ndarray:
    if algo == "visvalingam":
        return visvalingam(pts, eps * eps, closed)
    return rdp(pts, eps, closed)


def densify(P: np.ndarray, closed: bool, step: float = 1.0) -> np.ndarray:
    """Insere des points pour que deux points consecutifs soient distants de <= ``step`` (mesure d'ecart fiable)."""
    Q = np.vstack([P, P[:1]]) if closed else P
    seg = np.hypot(*np.diff(Q, axis=0).T)
    cnt = np.maximum(1, np.ceil(seg / step)).astype(int)
    if (cnt == 1).all():
        return P
    out = []
    for i in range(len(Q) - 1):
        k = cnt[i]
        if k == 1:
            out.append(Q[i][None, :])
        else:
            t = (np.arange(k) / k)[:, None]
            out.append(Q[i] + (Q[i + 1] - Q[i]) * t)
    if not closed:
        out.append(Q[-1][None, :])
    return np.vstack(out)
