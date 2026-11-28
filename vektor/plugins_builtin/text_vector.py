"""Texte -> vecteur : contours de glyphes (fontTools) convertis en chemins de Bezier editables.

Limites : pas de crenage (kerning), pas de ligatures ni de mise en forme complexe (arabe, indic...).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont

from ..model.document import Layer, Node, PathShape, Style, SubPath
from ..plugins import Tool, ToolContext, ToolCancelled

FONT_DIRS = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts", Path("/usr/share/fonts"), Path("/Library/Fonts"),
             Path.home() / ".fonts"]
PREFERRED = ("arial.ttf", "segoeui.ttf", "calibri.ttf", "DejaVuSans.ttf", "Arial.ttf", "Helvetica.ttc")


def find_default_font() -> Optional[Path]:
    for d in FONT_DIRS:
        if not d.is_dir():
            continue
        for name in PREFERRED:
            if (d / name).exists():
                return d / name
        for f in d.rglob("*.ttf"):
            return f
    return None


class _Pen(BasePen):
    """Collecte M / L / C / Z en coordonnees du document (axe Y inverse, echelle appliquee)."""

    def __init__(self, glyphset, sx: float, ox: float, oy: float) -> None:
        super().__init__(glyphset)
        self.sx, self.ox, self.oy = sx, ox, oy
        self.subs: list[list[tuple]] = []

    def _p(self, pt):
        return (self.ox + pt[0] * self.sx, self.oy - pt[1] * self.sx)

    def _moveTo(self, pt):
        self.subs.append([("M", self._p(pt))])

    def _lineTo(self, pt):
        self.subs[-1].append(("L", self._p(pt)))

    def _curveToOne(self, p1, p2, p3):
        self.subs[-1].append(("C", self._p(p1), self._p(p2), self._p(p3)))

    def _qCurveToOne(self, p1, p2):
        self.subs[-1].append(("Q", self._p(p1), self._p(p2)))

    def _closePath(self):
        if self.subs and self.subs[-1][-1][0] != "Z":
            self.subs[-1].append(("Z",))

    def _endPath(self):
        pass


def text_width(text: str, font_path: str, size: float) -> float:
    f = TTFont(str(font_path), fontNumber=0)
    cmap, hmtx, upm = f.getBestCmap(), f["hmtx"], f["head"].unitsPerEm
    return sum(hmtx[cmap.get(ord(ch), ".notdef")][0] for ch in text) * size / upm


def text_to_shapes(text: str, font_path: str, size: float, origin: tuple[float, float] = (0.0, 0.0),
                   style: Style = Style(fill="#000000", stroke=None)) -> list[PathShape]:
    """Un PathShape par caractere visible. ``origin`` = debut de la ligne de base ; ``size`` = hauteur d'em en pixels."""
    font = TTFont(str(font_path), fontNumber=0)
    gs, cmap, hmtx = font.getGlyphSet(), font.getBestCmap(), font["hmtx"]
    scale = size / font["head"].unitsPerEm
    x = origin[0]
    out: list[PathShape] = []
    for line_no, line in enumerate(text.split("\n")):
        x = origin[0]
        y = origin[1] + line_no * size * 1.2
        for ch in line:
            name = cmap.get(ord(ch), ".notdef")
            pen = _Pen(gs, scale, x, y)
            gs[name].draw(pen)
            subs = [SubPath.from_commands(c) for c in pen.subs if len(c) >= 2]
            subs = [s for s in subs if len(s.nodes) >= 2]
            if subs:
                out.append(PathShape(style=style, subpaths=tuple(subs)))
            x += hmtx[name][0] * scale
    return out


def _run(session, ctx: ToolContext) -> str:
    text = ctx.ask_text("Texte vers vecteur", "Texte a convertir :", "Vektor")
    if not text:
        raise ToolCancelled()
    font = find_default_font()
    custom = ctx.ask_file("Police (TTF/OTF) - Annuler = police par defaut", "Polices (*.ttf *.otf)")
    if custom:
        font = Path(custom)
    if font is None:
        return "Aucune police TrueType trouvee : choisissez un fichier .ttf."
    size = float(ctx.ask_text("Texte vers vecteur", "Hauteur d'em (pixels du document) :", "48") or 48)
    session.ensure_document()
    doc = session.document
    shapes = text_to_shapes(text, str(font), size, (doc.width * 0.1, doc.height * 0.5))

    def add(d):
        layer = next((l for l in d.layers if l.name == "Texte"), None)
        if layer is None:
            layer = Layer("Texte")
            d.layers.append(layer)
        layer.shapes.extend(shapes)

    session.edit("Texte vers vecteur", add)
    return f"{len(shapes)} glyphes vectorises ({Path(font).name}). Ils sont dans le calque « Texte »."


def register(api) -> None:
    api.register_tool(Tool("text_to_vector", "Texte vers vecteur...", "Ajoute un texte sous forme de contours vectoriels.", _run))
