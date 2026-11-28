"""Generation d'images de reference (formes geometriques connues) pour les tests et l'auto-test.

Les formes sont dessinees a haute resolution (PIL, coordonnees flottantes) puis reduites par moyenne
de surface : l'image obtenue est anticrenelee et la geometrie *theorique* est connue a ~0.1 px pres
(coordonnees en « bord de pixel », comme le modele vectoriel de Vektor).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

SS = 8  # facteur de sur-echantillonnage


@dataclass
class Reference:
    name: str
    rgba: np.ndarray
    truth: list[dict[str, Any]] = field(default_factory=list)   # geometrie theorique (px)


class _Canvas:
    def __init__(self, w: int, h: int, bg=(255, 255, 255), transparent: bool = False) -> None:
        self.w, self.h = w, h
        self.bg = bg
        self.transparent = transparent
        self.img = Image.new("RGBA", (w * SS, h * SS), (*bg, 0 if transparent else 255))
        self.d = ImageDraw.Draw(self.img)

    def poly(self, pts, fill):
        self.d.polygon([(x * SS, y * SS) for x, y in pts], fill=(*fill, 255))

    def circle(self, c, r, fill):
        self.d.ellipse([(c[0] - r) * SS, (c[1] - r) * SS, (c[0] + r) * SS - 1, (c[1] + r) * SS - 1], fill=(*fill, 255))

    def line(self, p0, p1, width, fill):
        self.d.line([(p0[0] * SS, p0[1] * SS), (p1[0] * SS, p1[1] * SS)], fill=(*fill, 255), width=int(width * SS))

    def rgba(self) -> np.ndarray:
        small = self.img.resize((self.w, self.h), Image.BOX)
        return np.array(small, dtype=np.uint8)


def _ellipse_pts(c, rx, ry, rot_deg, n=720):
    a = math.radians(rot_deg)
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    x, y = rx * np.cos(t), ry * np.sin(t)
    return list(zip(c[0] + x * math.cos(a) - y * math.sin(a), c[1] + x * math.sin(a) + y * math.cos(a)))


def square() -> Reference:
    c = _Canvas(400, 300)
    c.poly([(100, 60), (220, 60), (220, 180), (100, 180)], (0, 0, 0))
    return Reference("square", c.rgba(), [{"kind": "polygon", "pts": [(100, 60), (220, 60), (220, 180), (100, 180)]}])


def rectangle() -> Reference:
    c = _Canvas(400, 300)
    pts = [(60, 80), (280, 80), (280, 190), (60, 190)]
    c.poly(pts, (0, 0, 0))
    return Reference("rectangle", c.rgba(), [{"kind": "polygon", "pts": pts}])


def triangle() -> Reference:
    c = _Canvas(400, 300)
    pts = [(200, 40), (320, 240), (80, 240)]
    c.poly(pts, (0, 0, 0))
    return Reference("triangle", c.rgba(), [{"kind": "polygon", "pts": pts}])


def circle() -> Reference:
    c = _Canvas(400, 300)
    c.circle((200, 150), 90, (0, 0, 0))
    return Reference("circle", c.rgba(), [{"kind": "circle", "c": (200, 150), "r": 90}])


def ellipse() -> Reference:
    c = _Canvas(400, 300)
    c.poly(_ellipse_pts((200, 150), 130, 60, 25), (0, 0, 0))
    return Reference("ellipse", c.rgba(), [{"kind": "ellipse", "c": (200, 150), "rx": 130, "ry": 60, "rot": 25}])


def lines() -> Reference:
    c = _Canvas(400, 300)
    segs = [((40, 40), (360, 60)), ((60, 250), (340, 120)), ((200, 30), (200, 270))]
    for p0, p1 in segs:
        c.line(p0, p1, 3, (0, 0, 0))
    return Reference("lines", c.rgba(), [{"kind": "line", "p0": a, "p1": b} for a, b in segs])


def arcs() -> Reference:
    """Deux arcs epais (traits de 5 px)."""
    c = _Canvas(400, 300)
    truth = []
    for (cx, cy), r, a0, a1 in (((120, 150), 80, -60, 120), ((300, 160), 60, 30, 250)):
        n = 120
        t = np.radians(np.linspace(a0, a1, n))
        outer = [(cx + (r + 2.5) * math.cos(a), cy + (r + 2.5) * math.sin(a)) for a in t]
        inner = [(cx + (r - 2.5) * math.cos(a), cy + (r - 2.5) * math.sin(a)) for a in t[::-1]]
        c.poly(outer + inner, (0, 0, 0))
        truth.append({"kind": "arc", "c": (cx, cy), "r": r, "a0": a0, "a1": a1})
    return Reference("arcs", c.rgba(), truth)


def ring() -> Reference:
    """Cercle dessine en trait (epaisseur 4 px)."""
    c = _Canvas(400, 300)
    c.circle((200, 150), 100, (0, 0, 0))
    c.circle((200, 150), 96, (255, 255, 255))
    return Reference("ring", c.rgba(), [{"kind": "circle", "c": (200, 150), "r": 98}])


def rect_outline() -> Reference:
    c = _Canvas(400, 300)
    c.poly([(60, 60), (340, 60), (340, 240), (60, 240)], (0, 0, 0))
    c.poly([(64, 64), (336, 64), (336, 236), (64, 236)], (255, 255, 255))
    return Reference("rect_outline", c.rgba(), [{"kind": "polygon", "pts": [(62, 62), (338, 62), (338, 238), (62, 238)]}])


def holes() -> Reference:
    """Plaque rectangulaire percee de deux trous ronds."""
    c = _Canvas(400, 300)
    c.poly([(40, 40), (360, 40), (360, 260), (40, 260)], (0, 0, 0))
    c.circle((130, 150), 40, (255, 255, 255))
    c.circle((280, 150), 25, (255, 255, 255))
    return Reference("holes", c.rgba(), [
        {"kind": "polygon", "pts": [(40, 40), (360, 40), (360, 260), (40, 260)]},
        {"kind": "circle", "c": (130, 150), "r": 40}, {"kind": "circle", "c": (280, 150), "r": 25}])


def logo_color() -> Reference:
    """Logo a 3 couleurs sur fond blanc."""
    c = _Canvas(400, 300)
    c.circle((150, 150), 100, (220, 40, 40))
    c.poly([(150, 70), (290, 230), (150, 230)], (30, 70, 200))
    c.circle((240, 120), 35, (250, 200, 30))
    return Reference("logo_color", c.rgba())


def transparent_logo() -> Reference:
    c = _Canvas(300, 300, transparent=True)
    c.circle((150, 150), 100, (20, 120, 60))
    c.circle((150, 150), 40, (255, 255, 255))
    arr = c.rgba()
    arr[(arr[..., :3] > 250).all(axis=2) & (arr[..., 3] > 0)] = (255, 255, 255, 0)
    return Reference("transparent_logo", arr, [{"kind": "circle", "c": (150, 150), "r": 100}])


def monochrome() -> Reference:
    c = _Canvas(200, 200)
    c.poly([(30, 30), (170, 30), (170, 170), (30, 170)], (0, 0, 0))
    arr = c.rgba()
    arr[..., :3] = np.where(arr[..., :1] > 127, 255, 0)
    return Reference("monochrome", arr, [{"kind": "polygon", "pts": [(30, 30), (170, 30), (170, 170), (30, 170)]}])


def tiny() -> Reference:
    c = _Canvas(16, 16)
    c.circle((8, 8), 5, (0, 0, 0))
    return Reference("tiny", c.rgba(), [{"kind": "circle", "c": (8, 8), "r": 5}])


def blank() -> Reference:
    return Reference("blank", np.full((120, 160, 4), 255, np.uint8))


def large(size: int = 3000) -> Reference:
    c = _Canvas(size, size // 2)
    c.circle((size // 2, size // 4), size // 5, (0, 0, 0))
    c.poly([(100, 100), (500, 100), (500, 400), (100, 400)], (0, 0, 0))
    return Reference("large", c.rgba(), [{"kind": "circle", "c": (size // 2, size // 4), "r": size // 5}])


def open_contours() -> Reference:
    """Traits ouverts (polyligne en « Z » + arc ouvert)."""
    c = _Canvas(400, 300)
    pts = [(50, 60), (250, 60), (80, 220), (300, 220)]
    for a, b in zip(pts, pts[1:]):
        c.line(a, b, 4, (0, 0, 0))
    return Reference("open_contours", c.rgba(), [{"kind": "polyline", "pts": pts}])


GENERATORS: dict[str, Callable[[], Reference]] = {
    f.__name__: f for f in (square, rectangle, triangle, circle, ellipse, lines, arcs, ring, rect_outline, holes,
                            logo_color, transparent_logo, monochrome, tiny, blank, open_contours)
}
# (junctions, dashed, dimension : ajoutes plus bas, enregistres en fin de module)


def all_references() -> list[Reference]:
    return [g() for g in GENERATORS.values()]


def junctions() -> Reference:
    """Un T (trait qui s'arrete contre un autre sans le toucher exactement) et un L (deux traits proches de se rejoindre)."""
    c = _Canvas(400, 300)
    c.line((40, 80), (360, 80), 3, (0, 0, 0))            # barre horizontale
    c.line((200, 80), (200, 250), 3, (0, 0, 0))          # montant du T (touche la barre)
    c.line((60, 150), (60, 240), 3, (0, 0, 0))           # L : vertical s'arrete a y=240
    c.line((60, 240), (140, 240), 3, (0, 0, 0))
    return Reference("junctions", c.rgba(), [{"kind": "tee", "p": (200, 80)}, {"kind": "corner", "p": (60, 240)}])


def dashed() -> Reference:
    """Ligne en tirets (20 px / 10 px) et ligne pleine."""
    c = _Canvas(400, 200)
    x = 20.0
    while x + 20 <= 380:
        c.line((x, 60), (x + 20, 60), 3, (0, 0, 0))
        x += 30
    c.line((20, 140), (380, 140), 3, (0, 0, 0))
    return Reference("dashed", c.rgba(), [{"kind": "dashed", "p0": (20, 60), "p1": (380, 60) , "dash": 20, "gap": 10}])


def dimension() -> Reference:
    """Piece rectangulaire avec une ligne de cote a deux fleches pleines (longueur 280 px)."""
    c = _Canvas(400, 260)
    c.poly([(60, 60), (340, 60), (340, 150), (60, 150)], (0, 0, 0))
    c.poly([(64, 64), (336, 64), (336, 146), (64, 146)], (255, 255, 255))
    y = 210
    c.line((60 + 12, y), (340 - 12, y), 2, (0, 0, 0))
    c.poly([(60, y), (60 + 16, y - 5), (60 + 16, y + 5)], (0, 0, 0))
    c.poly([(340, y), (340 - 16, y - 5), (340 - 16, y + 5)], (0, 0, 0))
    c.line((60, 150), (60, y + 8), 2, (0, 0, 0))
    c.line((340, 150), (340, y + 8), 2, (0, 0, 0))
    return Reference("dimension", c.rgba(), [{"kind": "dimension", "p0": (60, y), "p1": (340, y), "length": 280}])


GENERATORS.update({f.__name__: f for f in (junctions, dashed, dimension)})
