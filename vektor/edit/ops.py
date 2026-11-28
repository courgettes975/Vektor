"""Operations d'edition vectorielle (sans dependance Qt, donc testables).

Toutes les fonctions modifient le :class:`Document` *passe en argument* ; l'appelant
(la :class:`~vektor.session.Session`) lui donne un instantane et l'inscrit dans
l'historique Undo/Redo.  Les formes etant immuables, les fonctions les remplacent
par de nouvelles instances.
"""
from __future__ import annotations

import math
from dataclasses import replace
from typing import Iterable, Optional, Sequence

import numpy as np

from ..model.document import (Document, Gradient, Layer, Node, PathShape, Point, Shape, Style, SubPath, new_id)


# --------------------------------------------------------------------------
# Acces
# --------------------------------------------------------------------------
def _locate(doc: Document, shape_id: str) -> tuple[Layer, int]:
    found = doc.find(shape_id)
    if found is None:
        raise KeyError(shape_id)
    return found


def _replace(doc: Document, shape_id: str, new: Optional[Shape]) -> None:
    layer, i = _locate(doc, shape_id)
    if new is None:
        del layer.shapes[i]
    else:
        layer.shapes[i] = new


def ensure_path(doc: Document, shape_id: str) -> PathShape:
    """Convertit la forme en PathShape (necessaire pour editer ses noeuds)."""
    layer, i = _locate(doc, shape_id)
    s = layer.shapes[i]
    if isinstance(s, PathShape):
        return s
    p = s.to_path()
    layer.shapes[i] = p
    return p


# --------------------------------------------------------------------------
# Formes
# --------------------------------------------------------------------------
def delete_shapes(doc: Document, ids: Iterable[str]) -> int:
    ids = set(ids)
    n = 0
    for layer in doc.layers:
        keep = [s for s in layer.shapes if s.id not in ids]
        n += len(layer.shapes) - len(keep)
        layer.shapes = keep
    return n


def move_shapes(doc: Document, ids: Iterable[str], dx: float, dy: float) -> None:
    for sid in list(ids):
        layer, i = _locate(doc, sid)
        layer.shapes[i] = layer.shapes[i].translated(dx, dy)


def set_style(doc: Document, ids: Iterable[str], style: Style) -> None:
    for sid in list(ids):
        layer, i = _locate(doc, sid)
        layer.shapes[i] = layer.shapes[i].with_style(style)


def set_gradient(doc: Document, ids: Iterable[str], color0: str, color1: str, angle_deg: float = 0.0) -> int:
    """Remplit chaque forme avec un degrade lineaire color0 -> color1 le long de ``angle_deg`` (0 = gauche -> droite,
    90 = haut -> bas dans le repere de l'image), calcule sur la boite englobante de la forme."""
    import math
    n = 0
    a = math.radians(angle_deg)
    ux, uy = math.cos(a), math.sin(a)
    for sid in list(ids):
        layer, i = _locate(doc, sid)
        s = layer.shapes[i]
        x0, y0, x1, y1 = s.bbox()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = (abs((x1 - x0) * ux) + abs((y1 - y0) * uy)) / 2 or 1.0
        g = Gradient(cx - ux * half, cy - uy * half, cx + ux * half, cy + uy * half, ((0.0, color0), (1.0, color1)))
        layer.shapes[i] = s.with_style(replace(s.style, fill=color0, gradient=g))
        n += 1
    return n


def clear_gradient(doc: Document, ids: Iterable[str]) -> int:
    n = 0
    for sid in list(ids):
        layer, i = _locate(doc, sid)
        s = layer.shapes[i]
        if s.style.gradient is not None:
            layer.shapes[i] = s.with_style(replace(s.style, gradient=None))
            n += 1
    return n


# --------------------------------------------------------------------------
# Noeuds
# --------------------------------------------------------------------------
def _set_subpath(doc: Document, shape_id: str, sub: int, new_sp: Optional[SubPath]) -> None:
    p = ensure_path(doc, shape_id)
    sps = list(p.subpaths)
    if new_sp is None or len(new_sp.nodes) == 0:
        del sps[sub]
    else:
        sps[sub] = new_sp
    if not sps:
        _replace(doc, shape_id, None)
    else:
        _replace(doc, shape_id, replace(p, subpaths=tuple(sps)))


def move_node(doc: Document, shape_id: str, sub: int, node: int, pos: Point, with_handles: bool = True) -> None:
    p = ensure_path(doc, shape_id)
    sp = p.subpaths[sub]
    n = sp.nodes[node]
    dx, dy = pos[0] - n.pos[0], pos[1] - n.pos[1]
    if with_handles:
        new = n.translated(dx, dy)
    else:
        new = Node(pos, n.cin, n.cout)
    nodes = list(sp.nodes)
    nodes[node] = new
    _set_subpath(doc, shape_id, sub, SubPath(tuple(nodes), sp.closed))


def move_handle(doc: Document, shape_id: str, sub: int, node: int, which: str, pos: Point,
                mirror: bool = False) -> None:
    """Deplace la poignee 'in' ou 'out' ; ``mirror`` garde l'autre poignee symetrique (noeud lisse)."""
    p = ensure_path(doc, shape_id)
    sp = p.subpaths[sub]
    n = sp.nodes[node]
    if which == "in":
        new = Node(n.pos, pos, n.cout)
        if mirror and n.cout is not None:
            new = Node(n.pos, pos, (2 * n.pos[0] - pos[0], 2 * n.pos[1] - pos[1]))
    else:
        new = Node(n.pos, n.cin, pos)
        if mirror and n.cin is not None:
            new = Node(n.pos, (2 * n.pos[0] - pos[0], 2 * n.pos[1] - pos[1]), pos)
    nodes = list(sp.nodes)
    nodes[node] = new
    _set_subpath(doc, shape_id, sub, SubPath(tuple(nodes), sp.closed))


def delete_node(doc: Document, shape_id: str, sub: int, node: int) -> None:
    p = ensure_path(doc, shape_id)
    sp = p.subpaths[sub]
    nodes = list(sp.nodes)
    del nodes[node]
    min_nodes = 3 if sp.closed else 2
    if len(nodes) < 2 or (sp.closed and len(nodes) < 2):
        _set_subpath(doc, shape_id, sub, None)
        return
    closed = sp.closed and len(nodes) >= 3
    _set_subpath(doc, shape_id, sub, SubPath(tuple(nodes), closed))


def _split_cubic(p0, c1, c2, p3, t):
    def lerp(a, b):
        return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)

    a, b, c = lerp(p0, c1), lerp(c1, c2), lerp(c2, p3)
    d, e = lerp(a, b), lerp(b, c)
    m = lerp(d, e)
    return (p0, a, d, m), (m, e, c, p3)


def add_node(doc: Document, shape_id: str, sub: int, seg: int, t: float = 0.5) -> None:
    """Insere un noeud sur le segment ``seg`` (entre noeud seg et seg+1) au parametre ``t``."""
    p = ensure_path(doc, shape_id)
    sp = p.subpaths[sub]
    nodes = list(sp.nodes)
    n = len(nodes)
    i0, i1 = seg, (seg + 1) % n
    a, b = nodes[i0], nodes[i1]
    if SubPath.is_line(a, b):
        pos = (a.pos[0] + (b.pos[0] - a.pos[0]) * t, a.pos[1] + (b.pos[1] - a.pos[1]) * t)
        new = Node(pos)
    else:
        l, r = _split_cubic(a.pos, a.cout or a.pos, b.cin or b.pos, b.pos, t)
        nodes[i0] = Node(a.pos, a.cin, l[1])
        nodes[i1] = Node(b.pos, r[2], b.cout)
        new = Node(l[3], l[2], r[1])
    nodes.insert(i0 + 1, new)
    _set_subpath(doc, shape_id, sub, SubPath(tuple(nodes), sp.closed))


def nearest_on_shape(shape: Shape, pt: Point) -> tuple[int, int, float, float]:
    """(sous-chemin, segment, t, distance) du point le plus proche sur les segments de la forme."""
    path = shape.to_path()
    best = (0, 0, 0.0, math.inf)
    for si, sp in enumerate(path.subpaths):
        pairs = list(sp.segment_pairs())
        for k, (a, b) in enumerate(pairs):
            if SubPath.is_line(a, b):
                pts = [a.pos, b.pos]
            else:
                from ..model.document import flatten_cubic
                pts = [a.pos] + flatten_cubic(a.pos, a.cout or a.pos, b.cin or b.pos, b.pos, 0.3)
            # distance a la polyligne, avec parametre approximatif
            total = 0.0
            lens = []
            for q0, q1 in zip(pts, pts[1:]):
                lens.append(math.hypot(q1[0] - q0[0], q1[1] - q0[1]))
            total = sum(lens) or 1.0
            acc = 0.0
            for (q0, q1), ln in zip(zip(pts, pts[1:]), lens):
                dx, dy = q1[0] - q0[0], q1[1] - q0[1]
                den = dx * dx + dy * dy
                u = 0.0 if den < 1e-12 else max(0.0, min(1.0, ((pt[0] - q0[0]) * dx + (pt[1] - q0[1]) * dy) / den))
                cx, cy = q0[0] + dx * u, q0[1] + dy * u
                d = math.hypot(pt[0] - cx, pt[1] - cy)
                if d < best[3]:
                    best = (si, k, (acc + ln * u) / total, d)
                acc += ln
    return best


def add_node_at(doc: Document, shape_id: str, pt: Point) -> bool:
    layer, i = _locate(doc, shape_id)
    si, seg, t, _ = nearest_on_shape(layer.shapes[i], pt)
    t = min(max(t, 0.02), 0.98)
    add_node(doc, shape_id, si, seg, t)
    return True


def close_path(doc: Document, shape_id: str, sub: int = 0) -> None:
    p = ensure_path(doc, shape_id)
    sp = p.subpaths[sub]
    if len(sp.nodes) >= 3:
        _set_subpath(doc, shape_id, sub, SubPath(sp.nodes, True))


def open_path(doc: Document, shape_id: str, sub: int = 0) -> None:
    p = ensure_path(doc, shape_id)
    sp = p.subpaths[sub]
    _set_subpath(doc, shape_id, sub, SubPath(sp.nodes, False))


# --------------------------------------------------------------------------
# Fusion / separation
# --------------------------------------------------------------------------
def _join_open(subs: list[SubPath], tol: float) -> list[SubPath]:
    """Raccorde les sous-chemins ouverts dont les extremites sont a moins de ``tol``."""
    subs = list(subs)

    def ends(sp: SubPath):
        return sp.nodes[0].pos, sp.nodes[-1].pos

    def rev(sp: SubPath) -> SubPath:
        return SubPath(tuple(Node(n.pos, n.cout, n.cin) for n in reversed(sp.nodes)), sp.closed)

    changed = True
    while changed:
        changed = False
        for i in range(len(subs)):
            if subs[i].closed:
                continue
            for j in range(len(subs)):
                if i == j or subs[j].closed:
                    continue
                a0, a1 = ends(subs[i])
                b0, b1 = ends(subs[j])
                for flip_a, flip_b, pa, pb in ((False, False, a1, b0), (False, True, a1, b1), (True, False, a0, b0), (True, True, a0, b1)):
                    if math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= tol:
                        A = rev(subs[i]) if flip_a else subs[i]
                        B = rev(subs[j]) if flip_b else subs[j]
                        # A finit ou B commence : on fusionne les deux noeuds
                        last, first = A.nodes[-1], B.nodes[0]
                        mid = Node(last.pos, last.cin, first.cout)
                        nodes = A.nodes[:-1] + (mid,) + B.nodes[1:]
                        new = SubPath(nodes, False)
                        subs = [s for k, s in enumerate(subs) if k not in (i, j)] + [new]
                        changed = True
                        break
                if changed:
                    break
            if changed:
                break
    # un chemin dont les extremites se touchent devient ferme
    out = []
    for s in subs:
        if not s.closed and len(s.nodes) >= 3 and math.hypot(s.nodes[0].pos[0] - s.nodes[-1].pos[0], s.nodes[0].pos[1] - s.nodes[-1].pos[1]) <= tol:
            f, l = s.nodes[0], s.nodes[-1]
            nodes = (Node(f.pos, l.cin, f.cout),) + s.nodes[1:-1]
            out.append(SubPath(nodes, True))
        else:
            out.append(s)
    return out


def merge_shapes(doc: Document, ids: Sequence[str], join_tol: float = 1.5) -> Optional[str]:
    """Fusionne les formes en un seul PathShape (premiere forme = style/calque). Renvoie le nouvel id."""
    ids = list(ids)
    if len(ids) < 2:
        return None
    first_layer, first_idx = _locate(doc, ids[0])
    base = first_layer.shapes[first_idx]
    subs: list[SubPath] = []
    for sid in ids:
        layer, i = _locate(doc, sid)
        subs.extend(layer.shapes[i].to_path().subpaths)
    subs = _join_open(subs, join_tol)
    merged = PathShape(id=base.id, style=base.style, subpaths=tuple(subs))
    delete_shapes(doc, ids[1:])
    layer, i = _locate(doc, base.id)
    layer.shapes[i] = merged
    return merged.id


def split_shape(doc: Document, shape_id: str) -> list[str]:
    """Separe un chemin compose en une forme par sous-chemin."""
    layer, i = _locate(doc, shape_id)
    s = layer.shapes[i].to_path()
    if len(s.subpaths) < 2:
        return [shape_id]
    news = [PathShape(style=s.style, subpaths=(sp,)) for sp in s.subpaths]
    news[0] = replace(news[0], id=shape_id)
    layer.shapes[i:i + 1] = news
    return [n.id for n in news]


# --------------------------------------------------------------------------
# Calques
# --------------------------------------------------------------------------
def add_layer(doc: Document, name: str = "Calque") -> Layer:
    layer = Layer(name)
    doc.layers.append(layer)
    return layer


def rename_layer(doc: Document, layer_id: str, name: str) -> None:
    l = doc.get_layer(layer_id)
    if l and name.strip():
        l.name = name.strip()


def set_layer_flag(doc: Document, layer_id: str, visible: Optional[bool] = None, locked: Optional[bool] = None) -> None:
    l = doc.get_layer(layer_id)
    if l:
        if visible is not None:
            l.visible = visible
        if locked is not None:
            l.locked = locked


def delete_layer(doc: Document, layer_id: str) -> None:
    doc.layers = [l for l in doc.layers if l.id != layer_id]


def move_layer(doc: Document, layer_id: str, delta: int) -> None:
    idx = next((i for i, l in enumerate(doc.layers) if l.id == layer_id), None)
    if idx is None:
        return
    j = min(max(idx + delta, 0), len(doc.layers) - 1)
    doc.layers.insert(j, doc.layers.pop(idx))


def move_shapes_to_layer(doc: Document, ids: Iterable[str], layer_id: str) -> None:
    target = doc.get_layer(layer_id)
    if target is None:
        return
    moving: list[Shape] = []
    ids = set(ids)
    for layer in doc.layers:
        keep = []
        for s in layer.shapes:
            (moving if s.id in ids else keep).append(s)
        layer.shapes = keep
    target.shapes.extend(moving)


def split_layer_by_color(doc: Document, layer_id: str) -> int:
    """Cree un calque par couleur (remplissage, sinon trait) a partir d'un calque. Renvoie le nombre de calques crees."""
    idx = next((i for i, l in enumerate(doc.layers) if l.id == layer_id), None)
    if idx is None:
        return 0
    layer = doc.layers[idx]
    groups: dict[str, list[Shape]] = {}
    for s in layer.shapes:
        groups.setdefault((s.style.fill or s.style.stroke or "#000000").lower(), []).append(s)
    if len(groups) < 2:
        return 0
    new = [Layer(f"{layer.name} {c}", shapes, layer.visible, layer.locked, color=c) for c, shapes in groups.items()]
    doc.layers[idx:idx + 1] = new
    return len(new)


# --------------------------------------------------------------------------
# Selection / test de proximite
# --------------------------------------------------------------------------
def _dist_polyline(pts: np.ndarray, p: Point, closed: bool) -> float:
    if len(pts) == 0:
        return math.inf
    if len(pts) == 1:
        return float(math.hypot(pts[0, 0] - p[0], pts[0, 1] - p[1]))
    a = pts
    b = np.roll(pts, -1, axis=0) if closed else pts[1:]
    if not closed:
        a = pts[:-1]
    d = b - a
    den = np.maximum((d ** 2).sum(axis=1), 1e-12)
    u = np.clip(((p[0] - a[:, 0]) * d[:, 0] + (p[1] - a[:, 1]) * d[:, 1]) / den, 0, 1)
    cx, cy = a[:, 0] + d[:, 0] * u, a[:, 1] + d[:, 1] * u
    return float(np.min(np.hypot(cx - p[0], cy - p[1])))


def _inside_evenodd(polys: list[np.ndarray], p: Point) -> bool:
    inside = False
    x, y = p
    for pts in polys:
        n = len(pts)
        if n < 3:
            continue
        xs, ys = pts[:, 0], pts[:, 1]
        xs2, ys2 = np.roll(xs, -1), np.roll(ys, -1)
        cond = ((ys > y) != (ys2 > y))
        with np.errstate(divide="ignore", invalid="ignore"):
            xint = (xs2 - xs) * (y - ys) / (ys2 - ys) + xs
        crossings = int(np.count_nonzero(cond & (x < xint)))
        if crossings % 2 == 1:
            inside = not inside
    return inside


def hit_shape(shape: Shape, p: Point, tol: float) -> bool:
    x0, y0, x1, y1 = shape.bbox()
    pad = tol + shape.style.stroke_width
    if not (x0 - pad <= p[0] <= x1 + pad and y0 - pad <= p[1] <= y1 + pad):
        return False
    lines = [(np.array(pts, dtype=float), closed) for pts, closed in shape.polylines(max(tol * 0.25, 0.1))]
    if shape.style.fill and _inside_evenodd([pts for pts, c in lines if c], p):
        return True
    reach = tol + (shape.style.stroke_width / 2.0 if shape.style.stroke else 0.0)
    return any(_dist_polyline(pts, p, c) <= reach for pts, c in lines)


def hit_test(doc: Document, p: Point, tol: float, include_locked: bool = False) -> Optional[str]:
    """Id de la forme la plus haute sous ``p`` (calques visibles et non verrouilles)."""
    for layer in reversed(doc.layers):
        if not layer.visible or (layer.locked and not include_locked):
            continue
        for s in reversed(layer.shapes):
            if hit_shape(s, p, tol):
                return s.id
    return None


def shapes_in_rect(doc: Document, rect: tuple[float, float, float, float]) -> list[str]:
    x0, y0, x1, y1 = rect
    out = []
    for layer in doc.layers:
        if not layer.visible or layer.locked:
            continue
        for s in layer.shapes:
            b = s.bbox()
            if b[0] >= x0 and b[1] >= y0 and b[2] <= x1 and b[3] <= y1:
                out.append(s.id)
    return out


def pick_node(shape: Shape, p: Point, tol: float) -> Optional[tuple[int, int, str]]:
    """(sous-chemin, noeud, 'pos'|'in'|'out') le plus proche de ``p`` (dans ``tol``), poignees comprises."""
    best, res = tol, None
    for si, sp in enumerate(shape.to_path().subpaths):
        for ni, n in enumerate(sp.nodes):
            for kind, q in (("pos", n.pos), ("in", n.cin), ("out", n.cout)):
                if q is None:
                    continue
                d = math.hypot(q[0] - p[0], q[1] - p[1])
                if d < best or (d <= best and kind == "pos"):
                    best, res = d, (si, ni, kind)
    return res
