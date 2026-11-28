"""Export PDF *vectoriel* (reportlab) : chemins, remplissages et traits natifs, aucune image raster."""
from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Optional

from reportlab.lib.colors import Color
from reportlab.pdfgen import canvas as rl_canvas

from .. import __version__
from ..model.document import Document, Shape

MM_PER_UNIT = {"px": 25.4 / 96.0, "mm": 1.0, "cm": 10.0, "in": 25.4}
PT_PER_MM = 72.0 / 25.4

PAGE_SIZES_MM: dict[str, tuple[float, float]] = {
    "A0": (841.0, 1189.0), "A1": (594.0, 841.0), "A2": (420.0, 594.0), "A3": (297.0, 420.0),
    "A4": (210.0, 297.0), "Letter": (215.9, 279.4),
}


@dataclass
class PdfOptions:
    page: str = "A4"                              # A0..A4, Letter, Custom
    landscape: bool = False
    custom_mm: tuple[float, float] = (210.0, 297.0)
    fit: str = "fit"                              # fit = adapter a la page | actual = taille reelle
    center: bool = True
    margin_mm: float = 10.0


def mm_per_px(doc: Document) -> float:
    return doc.units_per_px * MM_PER_UNIT.get(doc.unit, MM_PER_UNIT["px"])


def _color(hexstr: str) -> Color:
    h = hexstr.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return Color(int(h[0:2], 16) / 255.0, int(h[2:4], 16) / 255.0, int(h[4:6], 16) / 255.0)


def page_geometry(doc: Document, o: PdfOptions) -> tuple[float, float, float, float, float]:
    """(largeur_page_mm, hauteur_page_mm, echelle_mm_par_px, x0_mm, y0_mm) ; y0 mesure depuis le haut."""
    pw, ph = o.custom_mm if o.page == "Custom" else PAGE_SIZES_MM.get(o.page, PAGE_SIZES_MM["A4"])
    if o.landscape and pw < ph:
        pw, ph = ph, pw
    k = mm_per_px(doc)
    cw, ch = doc.width * k, doc.height * k
    m = max(o.margin_mm, 0.0)
    aw, ah = max(pw - 2 * m, 1.0), max(ph - 2 * m, 1.0)
    if o.fit == "fit":
        k = k * min(aw / cw, ah / ch)
        cw, ch = doc.width * k, doc.height * k
    x0 = m + ((aw - cw) / 2.0 if o.center else 0.0)
    y0 = m + ((ah - ch) / 2.0 if o.center else 0.0)
    return pw, ph, k, x0, y0


def export_pdf(doc: Document, opts: Optional[PdfOptions] = None) -> bytes:
    o = opts or PdfOptions()
    pw, ph, k, x0, y0 = page_geometry(doc, o)
    buf = io.BytesIO()
    c = rl_canvas.Canvas(buf, pagesize=(pw * PT_PER_MM, ph * PT_PER_MM), pageCompression=1)
    c.setTitle("Vektor vectorisation")
    c.setCreator(f"Vektor {__version__}")
    c.setAuthor("Vektor")
    # repere document (pixels, Y vers le bas) -> points PDF
    kp = k * PT_PER_MM
    c.saveState()
    c.translate(x0 * PT_PER_MM, (ph - y0) * PT_PER_MM)
    c.scale(kp, -kp)
    c.setLineJoin(1)
    c.setLineCap(1)
    for layer in doc.layers:
        if not layer.visible:
            continue
        for s in layer.shapes:
            _draw_shape(c, s)
    c.restoreState()
    c.showPage()
    c.save()
    return buf.getvalue()


def _draw_shape(c: rl_canvas.Canvas, s: Shape) -> None:
    st = s.style
    if not st.fill and not st.stroke:
        return
    path = c.beginPath()
    for sp in s.to_path().subpaths:
        for cmd in sp.commands():
            op = cmd[0]
            if op == "M":
                path.moveTo(*cmd[1])
            elif op == "L":
                path.lineTo(*cmd[1])
            elif op == "C":
                path.curveTo(cmd[1][0], cmd[1][1], cmd[2][0], cmd[2][1], cmd[3][0], cmd[3][1])
            else:
                path.close()
    if st.gradient is not None and st.fill is not None:
        g = st.gradient
        c.saveState()
        c.clipPath(path, stroke=0, fill=0, fillMode=0 if st.fill_rule == "evenodd" else 1)
        stops = sorted(g.stops)
        c.linearGradient(g.x0, g.y0, g.x1, g.y1, [_color(col) for _, col in stops], [o for o, _ in stops], extend=True)
        c.restoreState()
        if st.stroke:
            c.setStrokeColor(_color(st.stroke))
            c.setLineWidth(max(st.stroke_width, 0.01))
            c.drawPath(path, stroke=1, fill=0)
        return
    if st.fill:
        c.setFillColor(_color(st.fill))
    if st.stroke:
        c.setStrokeColor(_color(st.stroke))
        c.setLineWidth(max(st.stroke_width, 0.01))
        c.setDash(list(st.dash) if st.dash else [])
    fill_mode = 0 if st.fill_rule == "evenodd" else 1  # FILL_EVEN_ODD = 0, FILL_NON_ZERO = 1
    c.drawPath(path, stroke=1 if st.stroke else 0, fill=1 if st.fill else 0, fillMode=fill_mode)
