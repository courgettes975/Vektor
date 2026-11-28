"""Modele vectoriel interne, independant de tout format d'export.

Document
 +- Layer (calque)
 |   +- PathShape      (sous-chemins a noeuds + poignees de Bezier)
 |   +- PolylineShape  (polyligne ouverte ou polygone ferme)
 |   +- LineShape
 |   +- CircleShape / EllipseShape / ArcShape
 +- meta (dict)

Convention : coordonnees en *pixels de l'image de travail*, origine en haut a
gauche, axe Y vers le bas (les pixels couvrent [i, i+1]).  L'echelle
(``units_per_px``) est portee par le document ; les exporteurs l'appliquent.

Les formes sont **immuables** (dataclasses gelees) : toute edition cree de
nouveaux objets, ce qui rend l'historique Undo/Redo bon marche et fiable.

Un chemin est represente par des *noeuds* (position + poignee entrante +
poignee sortante).  Cette representation est equivalente a la suite de
commandes MoveTo / LineTo / CubicTo / QuadTo / ClosePath (voir
:meth:`SubPath.from_commands` / :meth:`SubPath.commands`) mais rend l'edition
de noeuds triviale.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Iterable, Iterator, Optional, Sequence

Point = tuple[float, float]
BBox = tuple[float, float, float, float]

KAPPA = 0.5522847498307936  # approximation d'un quart de cercle par une cubique


def new_id() -> str:
    return uuid.uuid4().hex[:10]


def _p(p: Sequence[float]) -> Point:
    return (float(p[0]), float(p[1]))


# --------------------------------------------------------------------------
# Style
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Gradient:
    """Degrade lineaire (coordonnees du document) : de (x0, y0) a (x1, y1), arrets (offset 0..1, '#rrggbb')."""
    x0: float
    y0: float
    x1: float
    y1: float
    stops: tuple[tuple[float, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {"p": [self.x0, self.y0, self.x1, self.y1], "stops": [[o, c] for o, c in self.stops]}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Gradient":
        x0, y0, x1, y1 = d["p"]
        return Gradient(float(x0), float(y0), float(x1), float(y1), tuple((float(o), str(c)) for o, c in d["stops"]))

    def translated(self, dx: float, dy: float) -> "Gradient":
        return Gradient(self.x0 + dx, self.y0 + dy, self.x1 + dx, self.y1 + dy, self.stops)

    def scaled(self, k: float) -> "Gradient":
        return Gradient(self.x0 * k, self.y0 * k, self.x1 * k, self.y1 * k, self.stops)


@dataclass(frozen=True)
class Style:
    fill: Optional[str] = None
    stroke: Optional[str] = None
    stroke_width: float = 1.0
    fill_rule: str = "evenodd"
    gradient: Optional[Gradient] = None   # si present, remplace la couleur unie ``fill`` (conservee comme repli)
    dash: Optional[tuple[float, ...]] = None  # motif de trait (trait, vide, ...) en px du document : pointilles / tirets

    def to_dict(self) -> dict[str, Any]:
        d = {"fill": self.fill, "stroke": self.stroke, "stroke_width": self.stroke_width, "fill_rule": self.fill_rule}
        if self.gradient is not None:
            d["gradient"] = self.gradient.to_dict()
        if self.dash:
            d["dash"] = list(self.dash)
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Style":
        g = d.get("gradient")
        return Style(d.get("fill"), d.get("stroke"), float(d.get("stroke_width", 1.0)), d.get("fill_rule", "evenodd"),
                     Gradient.from_dict(g) if g else None, tuple(float(v) for v in d["dash"]) if d.get("dash") else None)


FILL_BLACK = Style(fill="#000000", stroke=None)
STROKE_BLACK = Style(fill=None, stroke="#000000", stroke_width=1.0)


# --------------------------------------------------------------------------
# Noeuds et sous-chemins
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Node:
    pos: Point
    cin: Optional[Point] = None   # poignee entrante (absolue)
    cout: Optional[Point] = None  # poignee sortante (absolue)

    def translated(self, dx: float, dy: float) -> "Node":
        def mv(q: Optional[Point]) -> Optional[Point]:
            return None if q is None else (q[0] + dx, q[1] + dy)

        return Node((self.pos[0] + dx, self.pos[1] + dy), mv(self.cin), mv(self.cout))

    def scaled(self, s: float) -> "Node":
        def mv(q: Optional[Point]) -> Optional[Point]:
            return None if q is None else (q[0] * s, q[1] * s)

        return Node((self.pos[0] * s, self.pos[1] * s), mv(self.cin), mv(self.cout))

    @property
    def node_type(self) -> str:
        """'corner' (sans poignee), 'smooth' (poignees alignees) ou 'cusp'."""
        if self.cin is None and self.cout is None:
            return "corner"
        if self.cin is not None and self.cout is not None:
            a = (self.pos[0] - self.cin[0], self.pos[1] - self.cin[1])
            b = (self.cout[0] - self.pos[0], self.cout[1] - self.pos[1])
            la, lb = math.hypot(*a), math.hypot(*b)
            if la > 1e-9 and lb > 1e-9 and (a[0] * b[1] - a[1] * b[0]) / (la * lb) < 1e-3 and (a[0] * b[0] + a[1] * b[1]) > 0:
                return "smooth"
        return "cusp"


def flatten_cubic(p0: Point, c1: Point, c2: Point, p3: Point, tol: float) -> list[Point]:
    """Points de la cubique (sans p0) avec erreur de corde <= ``tol``."""
    ddx1, ddy1 = p0[0] - 2 * c1[0] + c2[0], p0[1] - 2 * c1[1] + c2[1]
    ddx2, ddy2 = c1[0] - 2 * c2[0] + p3[0], c1[1] - 2 * c2[1] + p3[1]
    dd = max(math.hypot(ddx1, ddy1), math.hypot(ddx2, ddy2))
    n = max(1, min(256, int(math.ceil(math.sqrt(0.75 * dd / max(tol, 1e-9))))))
    out: list[Point] = []
    for i in range(1, n + 1):
        t = i / n
        mt = 1 - t
        a, b, c, d = mt ** 3, 3 * mt * mt * t, 3 * mt * t * t, t ** 3
        out.append((a * p0[0] + b * c1[0] + c * c2[0] + d * p3[0], a * p0[1] + b * c1[1] + c * c2[1] + d * p3[1]))
    return out


@dataclass(frozen=True)
class SubPath:
    nodes: tuple[Node, ...]
    closed: bool = False

    # -- parcours ---------------------------------------------------------
    def segment_pairs(self) -> Iterator[tuple[Node, Node]]:
        n = len(self.nodes)
        for i in range(n - 1):
            yield self.nodes[i], self.nodes[i + 1]
        if self.closed and n > 1:
            yield self.nodes[-1], self.nodes[0]

    @staticmethod
    def is_line(a: Node, b: Node) -> bool:
        return a.cout is None and b.cin is None

    def commands(self) -> Iterator[tuple]:
        """Suite de commandes ('M',p) ('L',p) ('C',c1,c2,p) ('Z',)."""
        if not self.nodes:
            return
        yield ("M", self.nodes[0].pos)
        for a, b in self.segment_pairs():
            if self.is_line(a, b):
                if self.closed and b is self.nodes[0] and a is self.nodes[-1]:
                    continue  # le 'Z' ferme la ligne
                yield ("L", b.pos)
            else:
                yield ("C", a.cout or a.pos, b.cin or b.pos, b.pos)
        if self.closed:
            yield ("Z",)

    @staticmethod
    def from_commands(cmds: Iterable[tuple]) -> "SubPath":
        """Construit un sous-chemin depuis M/L/C/Q/Z (Q converti en cubique)."""
        nodes: list[Node] = []
        closed = False
        for c in cmds:
            op = c[0]
            if op == "M":
                nodes = [Node(_p(c[1]))]
            elif op == "L":
                nodes.append(Node(_p(c[1])))
            elif op == "C":
                last = nodes[-1]
                nodes[-1] = replace(last, cout=_p(c[1]))
                nodes.append(Node(_p(c[3]), cin=_p(c[2])))
            elif op == "Q":
                last = nodes[-1]
                p0, q, p1 = last.pos, _p(c[1]), _p(c[2])
                c1 = (p0[0] + 2 / 3 * (q[0] - p0[0]), p0[1] + 2 / 3 * (q[1] - p0[1]))
                c2 = (p1[0] + 2 / 3 * (q[0] - p1[0]), p1[1] + 2 / 3 * (q[1] - p1[1]))
                nodes[-1] = replace(last, cout=c1)
                nodes.append(Node(p1, cin=c2))
            elif op == "Z":
                closed = True
        if closed and len(nodes) > 1:
            f, l = nodes[0], nodes[-1]
            if math.hypot(f.pos[0] - l.pos[0], f.pos[1] - l.pos[1]) < 1e-9:
                nodes[0] = replace(f, cin=l.cin)
                nodes.pop()
        return SubPath(tuple(nodes), closed)

    def flatten(self, tol: float = 0.25) -> list[Point]:
        """Polyligne approchant le sous-chemin (si ferme, le dernier point != premier)."""
        if not self.nodes:
            return []
        pts: list[Point] = [self.nodes[0].pos]
        pairs = list(self.segment_pairs())
        for k, (a, b) in enumerate(pairs):
            last_closing = self.closed and k == len(pairs) - 1
            if self.is_line(a, b):
                if not last_closing:
                    pts.append(b.pos)
            else:
                seg = flatten_cubic(a.pos, a.cout or a.pos, b.cin or b.pos, b.pos, tol)
                pts.extend(seg[:-1] if last_closing else seg)
        return pts

    # -- transformations ----------------------------------------------------
    def translated(self, dx: float, dy: float) -> "SubPath":
        return SubPath(tuple(n.translated(dx, dy) for n in self.nodes), self.closed)

    def scaled(self, s: float) -> "SubPath":
        return SubPath(tuple(n.scaled(s) for n in self.nodes), self.closed)

    def bbox(self) -> Optional[BBox]:
        pts = self.flatten(0.5)
        if not pts:
            return None
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return (min(xs), min(ys), max(xs), max(ys))

    def to_dict(self) -> dict[str, Any]:
        return {
            "closed": self.closed,
            "nodes": [[n.pos, n.cin, n.cout] for n in self.nodes],
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "SubPath":
        def q(v: Any) -> Optional[Point]:
            return None if v is None else _p(v)

        return SubPath(tuple(Node(_p(n[0]), q(n[1]), q(n[2])) for n in d["nodes"]), bool(d.get("closed", False)))


def polygon_area(pts: Sequence[Point]) -> float:
    s = 0.0
    n = len(pts)
    for i in range(n):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % n]
        s += x0 * y1 - x1 * y0
    return s / 2.0


# --------------------------------------------------------------------------
# Formes
# --------------------------------------------------------------------------
_REGISTRY: dict[str, type["Shape"]] = {}


def _register(cls: type["Shape"]) -> type["Shape"]:
    _REGISTRY[cls.kind] = cls
    return cls


@dataclass(frozen=True, kw_only=True)
class Shape:
    id: str = field(default_factory=new_id)
    style: Style = FILL_BLACK
    kind: ClassVar[str] = "shape"

    # interface commune -------------------------------------------------
    def type_name(self) -> str:
        return self.kind

    def translated(self, dx: float, dy: float) -> "Shape":
        raise NotImplementedError

    def scaled(self, s: float) -> "Shape":
        raise NotImplementedError

    def node_count(self) -> int:
        raise NotImplementedError

    def to_path(self) -> "PathShape":
        raise NotImplementedError

    def polylines(self, tol: float = 0.25) -> list[tuple[list[Point], bool]]:
        """Contours aplatis [(points, ferme)] pour test de proximite / bbox."""
        return [(sp.flatten(tol), sp.closed) for sp in self.to_path().subpaths]

    def bbox(self) -> BBox:
        xs: list[float] = []
        ys: list[float] = []
        for pts, _ in self.polylines(0.5):
            xs.extend(p[0] for p in pts)
            ys.extend(p[1] for p in pts)
        if not xs:
            return (0.0, 0.0, 0.0, 0.0)
        return (min(xs), min(ys), max(xs), max(ys))

    def with_style(self, style: Style) -> "Shape":
        return replace(self, style=style)

    def _fix_gradient(self, dx: float = 0.0, dy: float = 0.0, k: float = 1.0) -> "Shape":
        st = self.style
        if st.gradient is None and not st.dash:
            return self
        g2 = None if st.gradient is None else (st.gradient.translated(dx, dy) if k == 1.0 else st.gradient.scaled(k))
        d2 = tuple(v * k for v in st.dash) if st.dash else st.dash
        return replace(self, style=replace(st, gradient=g2, dash=d2))

    def _data(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_dict(self) -> dict[str, Any]:
        d = {"kind": self.kind, "id": self.id, "style": self.style.to_dict()}
        d.update(self._data())
        return d

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Shape":
        cls = _REGISTRY[d["kind"]]
        return cls._from_data(d, d.get("id") or new_id(), Style.from_dict(d.get("style", {})))

    @classmethod
    def _from_data(cls, d: dict[str, Any], id_: str, style: Style) -> "Shape":
        raise NotImplementedError


@_register
@dataclass(frozen=True, kw_only=True)
class PathShape(Shape):
    subpaths: tuple[SubPath, ...] = ()
    kind: ClassVar[str] = "path"

    def translated(self, dx, dy):
        return replace(self, subpaths=tuple(s.translated(dx, dy) for s in self.subpaths))._fix_gradient(dx, dy)

    def scaled(self, s):
        return replace(self, subpaths=tuple(sp.scaled(s) for sp in self.subpaths))._fix_gradient(0.0, 0.0, s)

    def node_count(self):
        return sum(len(s.nodes) for s in self.subpaths)

    def to_path(self):
        return self

    def _data(self):
        return {"subpaths": [s.to_dict() for s in self.subpaths]}

    @classmethod
    def _from_data(cls, d, id_, style):
        return cls(id=id_, style=style, subpaths=tuple(SubPath.from_dict(s) for s in d["subpaths"]))


@_register
@dataclass(frozen=True, kw_only=True)
class PolylineShape(Shape):
    """Polyligne (ouverte) ou polygone (ferme)."""
    points: tuple[Point, ...] = ()
    closed: bool = False
    kind: ClassVar[str] = "polyline"

    def type_name(self):
        return "polygon" if self.closed else "polyline"

    def translated(self, dx, dy):
        return replace(self, points=tuple((x + dx, y + dy) for x, y in self.points))._fix_gradient(dx, dy)

    def scaled(self, s):
        return replace(self, points=tuple((x * s, y * s) for x, y in self.points))._fix_gradient(0.0, 0.0, s)

    def node_count(self):
        return len(self.points)

    def to_path(self):
        return PathShape(id=self.id, style=self.style, subpaths=(SubPath(tuple(Node(p) for p in self.points), self.closed),))

    def _data(self):
        return {"points": [list(p) for p in self.points], "closed": self.closed}

    @classmethod
    def _from_data(cls, d, id_, style):
        return cls(id=id_, style=style, points=tuple(_p(p) for p in d["points"]), closed=bool(d.get("closed", False)))


@_register
@dataclass(frozen=True, kw_only=True)
class LineShape(Shape):
    p0: Point = (0.0, 0.0)
    p1: Point = (0.0, 0.0)
    kind: ClassVar[str] = "line"

    def translated(self, dx, dy):
        return replace(self, p0=(self.p0[0] + dx, self.p0[1] + dy), p1=(self.p1[0] + dx, self.p1[1] + dy))._fix_gradient(dx, dy)

    def scaled(self, s):
        return replace(self, p0=(self.p0[0] * s, self.p0[1] * s), p1=(self.p1[0] * s, self.p1[1] * s))._fix_gradient(0.0, 0.0, s)

    def node_count(self):
        return 2

    def to_path(self):
        return PathShape(id=self.id, style=self.style, subpaths=(SubPath((Node(self.p0), Node(self.p1)), False),))

    def _data(self):
        return {"p0": list(self.p0), "p1": list(self.p1)}

    @classmethod
    def _from_data(cls, d, id_, style):
        return cls(id=id_, style=style, p0=_p(d["p0"]), p1=_p(d["p1"]))


@_register
@dataclass(frozen=True, kw_only=True)
class EllipseShape(Shape):
    c: Point = (0.0, 0.0)
    rx: float = 1.0
    ry: float = 1.0
    rot: float = 0.0  # degres, sens de l'axe Y du document
    kind: ClassVar[str] = "ellipse"

    def translated(self, dx, dy):
        return replace(self, c=(self.c[0] + dx, self.c[1] + dy))._fix_gradient(dx, dy)

    def scaled(self, s):
        return replace(self, c=(self.c[0] * s, self.c[1] * s), rx=self.rx * s, ry=self.ry * s)._fix_gradient(0.0, 0.0, s)

    def node_count(self):
        return 1

    def to_path(self):
        cr, sr = math.cos(math.radians(self.rot)), math.sin(math.radians(self.rot))

        def tf(x: float, y: float) -> Point:
            return (self.c[0] + x * cr - y * sr, self.c[1] + x * sr + y * cr)

        rx, ry, k = self.rx, self.ry, KAPPA
        pts = [(rx, 0, 0, -k * ry, 0, k * ry), (0, ry, k * rx, 0, -k * rx, 0), (-rx, 0, 0, k * ry, 0, -k * ry), (0, -ry, -k * rx, 0, k * rx, 0)]
        nodes = []
        for x, y, ix, iy, ox, oy in pts:
            nodes.append(Node(tf(x, y), tf(x + ix, y + iy), tf(x + ox, y + oy)))
        return PathShape(id=self.id, style=self.style, subpaths=(SubPath(tuple(nodes), True),))

    def _data(self):
        return {"c": list(self.c), "rx": self.rx, "ry": self.ry, "rot": self.rot}

    @classmethod
    def _from_data(cls, d, id_, style):
        return cls(id=id_, style=style, c=_p(d["c"]), rx=float(d["rx"]), ry=float(d["ry"]), rot=float(d.get("rot", 0.0)))


@_register
@dataclass(frozen=True, kw_only=True)
class CircleShape(Shape):
    c: Point = (0.0, 0.0)
    r: float = 1.0
    kind: ClassVar[str] = "circle"

    def translated(self, dx, dy):
        return replace(self, c=(self.c[0] + dx, self.c[1] + dy))._fix_gradient(dx, dy)

    def scaled(self, s):
        return replace(self, c=(self.c[0] * s, self.c[1] * s), r=self.r * s)._fix_gradient(0.0, 0.0, s)

    def node_count(self):
        return 1

    def to_path(self):
        return EllipseShape(id=self.id, style=self.style, c=self.c, rx=self.r, ry=self.r).to_path()

    def _data(self):
        return {"c": list(self.c), "r": self.r}

    @classmethod
    def _from_data(cls, d, id_, style):
        return cls(id=id_, style=style, c=_p(d["c"]), r=float(d["r"]))


@_register
@dataclass(frozen=True, kw_only=True)
class ArcShape(Shape):
    """Arc de cercle : angles en degres dans le repere du document (Y vers le bas).

    Le point au parametre ``a`` est ``c + r*(cos a, sin a)`` ; l'arc va de
    ``start`` a ``start + sweep`` (``sweep`` signe).
    """
    c: Point = (0.0, 0.0)
    r: float = 1.0
    start: float = 0.0
    sweep: float = 90.0
    kind: ClassVar[str] = "arc"

    def point_at(self, deg: float) -> Point:
        a = math.radians(deg)
        return (self.c[0] + self.r * math.cos(a), self.c[1] + self.r * math.sin(a))

    @property
    def start_point(self) -> Point:
        return self.point_at(self.start)

    @property
    def end_point(self) -> Point:
        return self.point_at(self.start + self.sweep)

    def translated(self, dx, dy):
        return replace(self, c=(self.c[0] + dx, self.c[1] + dy))._fix_gradient(dx, dy)

    def scaled(self, s):
        return replace(self, c=(self.c[0] * s, self.c[1] * s), r=self.r * s)._fix_gradient(0.0, 0.0, s)

    def node_count(self):
        return 2

    def to_path(self):
        n = max(1, int(math.ceil(abs(self.sweep) / 90.0 - 1e-9)))
        step = math.radians(self.sweep) / n
        k = 4.0 / 3.0 * math.tan(step / 4.0)
        a0 = math.radians(self.start)
        cx, cy, r = self.c[0], self.c[1], self.r
        nodes: list[Node] = []
        for i in range(n + 1):
            a = a0 + i * step
            ca, sa = math.cos(a), math.sin(a)
            pos = (cx + r * ca, cy + r * sa)
            tang = (-sa * r * k, ca * r * k)  # direction de parcours
            cin = None if i == 0 else (pos[0] - tang[0], pos[1] - tang[1])
            cout = None if i == n else (pos[0] + tang[0], pos[1] + tang[1])
            nodes.append(Node(pos, cin, cout))
        return PathShape(id=self.id, style=self.style, subpaths=(SubPath(tuple(nodes), False),))

    def _data(self):
        return {"c": list(self.c), "r": self.r, "start": self.start, "sweep": self.sweep}

    @classmethod
    def _from_data(cls, d, id_, style):
        return cls(id=id_, style=style, c=_p(d["c"]), r=float(d["r"]), start=float(d["start"]), sweep=float(d["sweep"]))


# --------------------------------------------------------------------------
# Calque / Document
# --------------------------------------------------------------------------
@dataclass
class Layer:
    name: str
    shapes: list[Shape] = field(default_factory=list)
    visible: bool = True
    locked: bool = False
    id: str = field(default_factory=new_id)
    color: Optional[str] = None  # couleur representative (info)

    def copy(self) -> "Layer":
        return Layer(self.name, list(self.shapes), self.visible, self.locked, self.id, self.color)

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "visible": self.visible, "locked": self.locked, "color": self.color,
                "shapes": [s.to_dict() for s in self.shapes]}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Layer":
        return Layer(d["name"], [Shape.from_dict(s) for s in d.get("shapes", [])], bool(d.get("visible", True)),
                     bool(d.get("locked", False)), d.get("id") or new_id(), d.get("color"))


@dataclass
class DocStats:
    paths: int = 0
    nodes: int = 0
    colors: int = 0
    by_kind: dict[str, int] = field(default_factory=dict)


@dataclass
class Document:
    width: float
    height: float
    layers: list[Layer] = field(default_factory=list)
    unit: str = "px"
    units_per_px: float = 1.0
    calibrated: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    # -- acces ----------------------------------------------------------------
    def snapshot(self) -> "Document":
        """Copie bon marche : les formes (immuables) sont partagees."""
        return Document(self.width, self.height, [l.copy() for l in self.layers], self.unit, self.units_per_px,
                        self.calibrated, dict(self.meta))

    def all_shapes(self, visible_only: bool = False) -> Iterator[tuple[Layer, Shape]]:
        for layer in self.layers:
            if visible_only and not layer.visible:
                continue
            for s in layer.shapes:
                yield layer, s

    def find(self, shape_id: str) -> Optional[tuple[Layer, int]]:
        for layer in self.layers:
            for i, s in enumerate(layer.shapes):
                if s.id == shape_id:
                    return layer, i
        return None

    def get_layer(self, layer_id: str) -> Optional[Layer]:
        for l in self.layers:
            if l.id == layer_id:
                return l
        return None

    def shape_count(self) -> int:
        return sum(len(l.shapes) for l in self.layers)

    def stats(self) -> DocStats:
        st = DocStats()
        colors: set[str] = set()
        for _, s in self.all_shapes():
            st.paths += 1
            st.nodes += s.node_count()
            st.by_kind[s.type_name()] = st.by_kind.get(s.type_name(), 0) + 1
            c = s.style.fill or s.style.stroke
            if c:
                colors.add(c.lower())
        st.colors = len(colors)
        return st

    def bbox(self) -> Optional[BBox]:
        boxes = [s.bbox() for _, s in self.all_shapes(True)]
        if not boxes:
            return None
        return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))

    # -- serialisation -----------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {"width": self.width, "height": self.height, "unit": self.unit, "units_per_px": self.units_per_px,
                "calibrated": self.calibrated, "meta": self.meta, "layers": [l.to_dict() for l in self.layers]}

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "Document":
        return Document(float(d["width"]), float(d["height"]), [Layer.from_dict(l) for l in d.get("layers", [])],
                        d.get("unit", "px"), float(d.get("units_per_px", 1.0)), bool(d.get("calibrated", False)),
                        dict(d.get("meta", {})))
