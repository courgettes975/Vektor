"""Squelettisation (Zhang-Suen vectorise) et suivi du squelette en chaines de points."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


def _neighbors(img: np.ndarray):
    p = np.pad(img, 1)
    return (p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:], p[2:, 2:], p[2:, 1:-1], p[2:, :-2], p[1:-1, :-2], p[:-2, :-2])


def thin(mask: np.ndarray, cancel: Optional[Callable[[], None]] = None, max_iter: int = 400) -> np.ndarray:
    """Zhang-Suen : renvoie le squelette (bool) d'un masque binaire."""
    img = (mask > 0).astype(np.uint8)
    if not img.any():
        return img.astype(bool)
    for _ in range(max_iter):
        changed = False
        for step in (0, 1):
            P2, P3, P4, P5, P6, P7, P8, P9 = _neighbors(img)
            B = P2 + P3 + P4 + P5 + P6 + P7 + P8 + P9
            seq = (P2, P3, P4, P5, P6, P7, P8, P9, P2)
            A = sum(((seq[i] == 0) & (seq[i + 1] == 1)).astype(np.uint8) for i in range(8))
            if step == 0:
                c = ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0)
            else:
                c = ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            m = (img == 1) & (B >= 2) & (B <= 6) & (A == 1) & c
            if m.any():
                img[m] = 0
                changed = True
        if cancel:
            cancel()
        if not changed:
            break
    return _remove_corner_pixels(img.astype(bool))


def _build_removable_table() -> np.ndarray:
    """table[masque 8 bits du voisinage] = vrai si le pixel central est « simple » (sa suppression
    conserve la connexite 8 de ses voisins) et n'est pas une extremite."""
    adj = [[False] * 8 for _ in range(8)]
    for i in range(8):
        adj[i][(i + 1) % 8] = adj[(i + 1) % 8][i] = True
        if i % 2 == 0:  # voisins 4-connexes (N,E,S,O) : diagonale mutuelle
            adj[i][(i + 2) % 8] = adj[(i + 2) % 8][i] = True
    table = np.zeros(256, dtype=bool)
    for m in range(256):
        cells = [i for i in range(8) if m >> i & 1]
        if len(cells) < 2:
            continue
        seen = {cells[0]}
        stack = [cells[0]]
        while stack:
            c = stack.pop()
            for d in cells:
                if d not in seen and adj[c][d]:
                    seen.add(d)
                    stack.append(d)
        table[m] = len(seen) == len(cells)
    return table


_REMOVABLE = _build_removable_table()


def _remove_corner_pixels(sk: np.ndarray) -> np.ndarray:
    """Amincit le squelette a 1 pixel de large (degre 2 sur les traits simples)."""
    img = np.pad(sk.astype(np.uint8), 1)
    H, W = sk.shape
    yy, xx = np.mgrid[0:H, 0:W]
    for _ in range(8):
        changed = False
        for oy in (0, 1):
            for ox in (0, 1):
                ring = _neighbors(img[1:-1, 1:-1])
                code = np.zeros((H, W), dtype=np.int32)
                for i, r in enumerate(ring):
                    code |= r.astype(np.int32) << i
                rem = (img[1:-1, 1:-1] == 1) & _REMOVABLE[code] & ((yy % 2) == oy) & ((xx % 2) == ox)
                if rem.any():
                    inner = img[1:-1, 1:-1]
                    inner[rem] = 0
                    changed = True
        if not changed:
            break
    return img[1:-1, 1:-1].astype(bool)


@dataclass
class Chain:
    pts: np.ndarray           # (N, 2) x, y en indices de pixels
    closed: bool = False
    free_start: bool = False  # extremite libre (pas une jonction) : le squelette y est raccourci
    free_end: bool = False


def _dir_from_end(path: list[int], end: int, xs, ys, k: int = 14) -> np.ndarray:
    """Direction de la branche en s'eloignant de la jonction (on saute les premiers pixels, deformes)."""
    seq = path if end == 0 else path[::-1]
    j = min(k, len(seq) - 1)
    i0 = min(4, j - 1) if j > 2 else 0
    v = np.array([xs[seq[j]] - xs[seq[i0]], ys[seq[j]] - ys[seq[i0]]], dtype=float)
    n = float(np.hypot(*v))
    return v / n if n > 1e-9 else v


def trace_skeleton(sk: np.ndarray, min_spur: int = 0, merge_junctions: bool = True,
                   straight_deg: float = 28.0, bridge_len: int = 0) -> list[Chain]:
    """Suit un squelette 1 px et renvoie des chaines.

    * les branches parasites courtes (< ``min_spur`` px) sont elaguees ;
    * aux jonctions, les branches quasi alignees (ecart < ``straight_deg``) sont raccordees
      pour que les traits droits qui se croisent restent continus.
    """
    ys, xs = np.nonzero(sk)
    n = len(xs)
    if n == 0:
        return []
    idx = -np.ones(sk.shape, dtype=np.int64)
    idx[ys, xs] = np.arange(n)
    H, W = sk.shape
    nbrs: list[list[int]] = [[] for _ in range(n)]
    for dy, dx in ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)):
        y2, x2 = ys + dy, xs + dx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        j = np.full(n, -1, dtype=np.int64)
        j[ok] = idx[y2[ok], x2[ok]]
        for i in np.flatnonzero(j >= 0):
            nbrs[int(i)].append(int(j[i]))
    deg = np.array([len(v) for v in nbrs])
    visited: set[tuple[int, int]] = set()
    paths: list[list[int]] = []
    closed_paths: list[list[int]] = []

    def mark(a: int, b: int) -> None:
        visited.add((a, b) if a < b else (b, a))

    def seen(a: int, b: int) -> bool:
        return ((a, b) if a < b else (b, a)) in visited

    for start in np.flatnonzero(deg != 2):
        start = int(start)
        for m in nbrs[start]:
            if seen(start, m):
                continue
            path = [start, m]
            mark(start, m)
            prev, cur = start, m
            while deg[cur] == 2:
                nxt = nbrs[cur][0] if nbrs[cur][0] != prev else nbrs[cur][1]
                if seen(cur, nxt):
                    break
                mark(cur, nxt)
                path.append(nxt)
                prev, cur = cur, nxt
            paths.append(path)
    for s in range(n):
        if deg[s] != 2 or all(seen(s, m) for m in nbrs[s]):
            continue
        path = [s]
        prev, cur = -1, s
        while True:
            cand = [m for m in nbrs[cur] if m != prev and not seen(cur, m)]
            if not cand:
                break
            nxt = cand[0]
            mark(cur, nxt)
            if nxt == s:
                break
            path.append(nxt)
            prev, cur = cur, nxt
        closed_paths.append(path)

    # --- elagage des branches parasites (extremite libre -> jonction) ---------------
    if min_spur:
        keep = []
        for p in paths:
            d0, d1 = deg[p[0]], deg[p[-1]]
            if len(p) < min_spur and ((d0 == 1 and d1 >= 3) or (d1 == 1 and d0 >= 3)):
                continue
            keep.append(p)
        paths = keep

    # --- amas de jonctions et raccord des branches alignees -----------------------
    cluster: dict[int, int] = {}
    cid = 0
    for j in np.flatnonzero(deg >= 3):
        j = int(j)
        if j in cluster:
            continue
        stack = [j]
        cluster[j] = cid
        while stack:
            c = stack.pop()
            for m in nbrs[c]:
                if deg[m] >= 3 and m not in cluster:
                    cluster[m] = cid
                    stack.append(m)
        cid += 1

    link: dict[tuple[int, int], tuple[int, int]] = {}
    drop: set[int] = set()
    if bridge_len and cluster:
        # un croisement oblique donne deux jonctions en T reliees par un court « pont » : on les fusionne
        parent = list(range(cid))

        def find(a: int) -> int:
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for p in paths:
            c0, c1 = cluster.get(p[0]), cluster.get(p[-1])
            if c0 is not None and c1 is not None and c0 != c1 and len(p) <= bridge_len:
                parent[find(c0)] = find(c1)
        cluster = {node: find(c) for node, c in cluster.items()}
    if merge_junctions and cluster:
        arms: dict[int, list[tuple[int, int]]] = {}
        for pi, p in enumerate(paths):
            c0, c1 = cluster.get(p[0]), cluster.get(p[-1])
            if c0 is not None and c0 == c1 and (len(p) <= 5 or (bridge_len and len(p) <= bridge_len)):
                drop.add(pi)  # arete interne d'un amas de jonction
                continue
            if c0 is not None:
                arms.setdefault(c0, []).append((pi, 0))
            if c1 is not None:
                arms.setdefault(c1, []).append((pi, 1))
        cos_lim = -math.cos(math.radians(straight_deg))
        for c, lst in arms.items():
            dirs = {a: _dir_from_end(paths[a[0]], a[1], xs, ys) for a in lst}
            cands = []
            for i in range(len(lst)):
                for j in range(i + 1, len(lst)):
                    a, b = lst[i], lst[j]
                    if a[0] == b[0]:
                        continue
                    dot = float(np.dot(dirs[a], dirs[b]))
                    if dot < cos_lim:
                        cands.append((dot, a, b))
            cands.sort(key=lambda t: t[0])
            used: set[tuple[int, int]] = set()
            for dot, a, b in cands:
                if a in used or b in used:
                    continue
                used.add(a)
                used.add(b)
                link[a] = b
                link[b] = a

    chains: list[Chain] = []

    def free(pi_end: tuple[int, int]) -> bool:
        pi, e = pi_end
        node = paths[pi][0 if e == 0 else -1]
        return bool(deg[node] == 1)

    visited_p: set[int] = set()

    def walk(pid: int, end: int) -> Chain:
        pts_ids: list[int] = []
        start_free = free((pid, end))
        cur_pid, cur_end = pid, end
        closed = False
        end_free = False
        while True:
            visited_p.add(cur_pid)
            seq = paths[cur_pid] if cur_end == 0 else paths[cur_pid][::-1]
            if pts_ids and seq[0] == pts_ids[-1]:
                seq = seq[1:]
            pts_ids.extend(seq)
            other = 1 - cur_end
            nxt = link.get((cur_pid, other))
            if nxt is None:
                end_free = free((cur_pid, other))
                break
            if nxt[0] in visited_p:
                closed = nxt[0] == pid
                break
            cur_pid, cur_end = nxt
        return Chain(np.c_[xs[pts_ids], ys[pts_ids]].astype(float), closed, start_free and not closed, end_free and not closed)

    for pi in range(len(paths)):
        if pi in drop or pi in visited_p:
            continue
        if (pi, 0) not in link:
            chains.append(walk(pi, 0))
        elif (pi, 1) not in link:
            chains.append(walk(pi, 1))
    for pi in range(len(paths)):  # boucles entierement raccordees
        if pi not in drop and pi not in visited_p:
            chains.append(walk(pi, 0))
    for path in closed_paths:
        chains.append(Chain(np.c_[xs[path], ys[path]].astype(float), True))
    return [c for c in chains if len(c.pts) >= 2]


def smooth_chain(pts: np.ndarray, closed: bool, sigma: float = 1.5) -> np.ndarray:
    """Lissage gaussien le long de la chaine : supprime le crenelage de +-0.5 px du squelette.

    Les extremites libres restent fixes (reflexion impaire) ; sigma est en pixels (nombre de points)."""
    n = len(pts)
    if sigma <= 0 or n < 5:
        return pts
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    out = np.empty_like(pts, dtype=float)
    for c in range(2):
        v = pts[:, c].astype(float)
        if closed:
            pad = np.concatenate([v[-r:], v, v[:r]]) if n > r else np.pad(v, r, mode="wrap")
        else:
            left = 2 * v[0] - v[1:r + 1][::-1] if n > r else np.full(r, v[0])
            right = 2 * v[-1] - v[-r - 1:-1][::-1] if n > r else np.full(r, v[-1])
            pad = np.concatenate([left, v, right])
        out[:, c] = np.convolve(pad, k, mode="valid")[: n]
    return out
