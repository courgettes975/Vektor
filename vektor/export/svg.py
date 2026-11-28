"""Export SVG editable (path, line, polyline, polygon, circle, ellipse, groupes)."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable, Optional
from xml.sax.saxutils import escape, quoteattr

from .. import __version__
from ..model.document import (ArcShape, CircleShape, Document, EllipseShape, Layer, LineShape, PathShape,
                              PolylineShape, Shape, Style, SubPath)

UNIT_SUFFIX = {"px": "", "mm": "mm", "cm": "cm", "in": "in"}


@dataclass
class SvgOptions:
    optimize: bool = True       # precision reduite, elements vides supprimes, pas de metadonnees, styles factorises
    precision: int = 2          # decimales
    metadata: bool = True       # ignore si optimize=True


class _Fmt:
    def __init__(self, precision: int) -> None:
        self.p = max(0, min(6, precision))

    def n(self, v: float) -> str:
        s = f"{v:.{self.p}f}"
        if "." in s:
            s = s.rstrip("0").rstrip(".")
        return "0" if s in ("-0", "") else s

    def pt(self, p) -> str:
        return f"{self.n(p[0])} {self.n(p[1])}"


def _subpath_d(sp: SubPath, f: _Fmt, optimize: bool) -> str:
    parts: list[str] = []
    last_key: Optional[str] = None
    for cmd in sp.commands():
        op = cmd[0]
        if op == "M":
            parts.append("M" + f.pt(cmd[1]))
            last_key = f.pt(cmd[1])
        elif op == "L":
            key = f.pt(cmd[1])
            if optimize and key == last_key:
                continue
            parts.append("L" + key)
            last_key = key
        elif op == "C":
            parts.append("C" + f.pt(cmd[1]) + " " + f.pt(cmd[2]) + " " + f.pt(cmd[3]))
            last_key = f.pt(cmd[3])
        else:
            parts.append("Z")
    return "".join(parts)


def _style_attrs(st: Style, f: _Fmt, multi_subpath: bool = False, inherit: Optional[Style] = None,
                 defs: Optional[dict] = None) -> str:
    out = []
    fill = st.fill or "none"
    if st.gradient is not None and defs is not None:
        fill = f"url(#{defs.setdefault(st.gradient, 'grad%d' % len(defs))})"
    stroke = st.stroke or "none"
    if inherit is None or inherit.fill != st.fill or inherit.gradient != st.gradient:
        out.append(f'fill="{fill}"')
    if inherit is None or inherit.stroke != st.stroke:
        out.append(f'stroke="{stroke}"')
    if st.stroke and (inherit is None or inherit.stroke_width != st.stroke_width or inherit.stroke != st.stroke):
        out.append(f'stroke-width="{f.n(st.stroke_width)}"')
        if inherit is None:
            out.append('stroke-linejoin="round" stroke-linecap="round"')
        if st.dash and (inherit is None or inherit.dash != st.dash):
            out.append('stroke-dasharray="%s"' % " ".join(f.n(v) for v in st.dash))
    if st.fill and st.fill_rule == "evenodd" and (inherit is None or inherit.fill_rule != st.fill_rule):
        out.append('fill-rule="evenodd"')
    return " ".join(out)


def _arc_path(a: ArcShape, f: _Fmt) -> str:
    sweep = max(-359.999, min(359.999, a.sweep))
    segs = max(1, int(math.ceil(abs(sweep) / 180.0 - 1e-9)))
    step = sweep / segs
    d = "M" + f.pt(a.point_at(a.start))
    for i in range(segs):
        end = a.point_at(a.start + step * (i + 1))
        d += f"A{f.n(a.r)} {f.n(a.r)} 0 {1 if abs(step) > 180 else 0} {1 if step > 0 else 0} {f.pt(end)}"
    return d


def _shape_element(s: Shape, f: _Fmt, opt: bool, inherit: Optional[Style], defs: Optional[dict] = None) -> Optional[str]:
    st = _style_attrs(s.style, f, inherit=inherit, defs=defs)
    sp = (" " + st) if st else ""
    if isinstance(s, PathShape):
        d = "".join(_subpath_d(sp_, f, opt) for sp_ in s.subpaths if sp_.nodes)
        if not d or (opt and "L" not in d and "C" not in d):
            return None
        return f'<path d="{d}"{sp}/>'
    if isinstance(s, PolylineShape):
        if len(s.points) < 2:
            return None
        pts = list(s.points)
        if opt:
            dd = [pts[0]]
            for q in pts[1:]:
                if f.pt(q) != f.pt(dd[-1]):
                    dd.append(q)
            pts = dd
            if len(pts) < 2:
                return None
        tag = "polygon" if s.closed else "polyline"
        return f'<{tag} points="{" ".join(f.pt(q) for q in pts)}"{sp}/>'
    if isinstance(s, LineShape):
        return f'<line x1="{f.n(s.p0[0])}" y1="{f.n(s.p0[1])}" x2="{f.n(s.p1[0])}" y2="{f.n(s.p1[1])}"{sp}/>'
    if isinstance(s, CircleShape):
        return f'<circle cx="{f.n(s.c[0])}" cy="{f.n(s.c[1])}" r="{f.n(s.r)}"{sp}/>'
    if isinstance(s, EllipseShape):
        tr = f' transform="rotate({f.n(s.rot)} {f.n(s.c[0])} {f.n(s.c[1])})"' if abs(s.rot) > 1e-9 else ""
        return f'<ellipse cx="{f.n(s.c[0])}" cy="{f.n(s.c[1])}" rx="{f.n(s.rx)}" ry="{f.n(s.ry)}"{tr}{sp}/>'
    if isinstance(s, ArcShape):
        return f'<path d="{_arc_path(s, f)}"{sp}/>'
    return None


def _layer_id(name: str, idx: int) -> str:
    s = re.sub(r"[^A-Za-z0-9_\-]+", "_", name).strip("_") or "layer"
    if not re.match(r"[A-Za-z_]", s):
        s = "_" + s
    return f"{s}_{idx}"


def document_to_svg(doc: Document, opts: Optional[SvgOptions] = None) -> str:
    opts = opts or SvgOptions()
    f = _Fmt(opts.precision if opts.optimize else max(opts.precision, 3))
    suf = UNIT_SUFFIX.get(doc.unit, "")
    wv = doc.width * doc.units_per_px
    hv = doc.height * doc.units_per_px
    lines: list[str] = []
    lines.append('<?xml version="1.0" encoding="UTF-8"?>')
    lines.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" '
        f'width="{_Fmt(4).n(wv)}{suf}" height="{_Fmt(4).n(hv)}{suf}" viewBox="0 0 {_Fmt(3).n(doc.width)} {_Fmt(3).n(doc.height)}" version="1.1">')
    if opts.metadata and not opts.optimize:
        st = doc.stats()
        lines.append(f"<title>Vektor vectorisation</title>")
        lines.append(f"<desc>Cree avec Vektor {__version__} - mode {escape(str(doc.meta.get('mode', '?')))} - "
                     f"{st.paths} formes, {st.nodes} noeuds</desc>")
    defs: dict = {}
    defs_at = len(lines)
    for i, layer in enumerate(doc.layers):
        if not layer.shapes:
            if opts.optimize:
                continue
        shared: Optional[Style] = None
        if opts.optimize and layer.shapes and all(s.style == layer.shapes[0].style for s in layer.shapes):
            shared = layer.shapes[0].style
        attrs = f'id="{_layer_id(layer.name, i)}" inkscape:groupmode="layer" inkscape:label={quoteattr(layer.name)}'
        if not layer.visible:
            attrs += ' style="display:none"'
        if shared is not None:
            attrs += " " + _style_attrs(shared, f, defs=defs)
            if shared.stroke:
                pass
        body: list[str] = []
        for s in layer.shapes:
            el = _shape_element(s, f, opts.optimize, shared, defs)
            if el:
                body.append("  " + el)
        if not body and opts.optimize:
            continue
        lines.append(f"<g {attrs}>")
        lines.extend(body)
        lines.append("</g>")
    if defs:
        d = ["<defs>"]
        for g, gid in defs.items():
            d.append(f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{f.n(g.x0)}" y1="{f.n(g.y0)}" '
                     f'x2="{f.n(g.x1)}" y2="{f.n(g.y1)}">')
            for off, col in g.stops:
                d.append(f'<stop offset="{f.n(off)}" stop-color="{col}"/>')
            d.append("</linearGradient>")
        d.append("</defs>")
        lines[defs_at:defs_at] = d
    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def export_svg(doc: Document, opts: Optional[SvgOptions] = None) -> bytes:
    return document_to_svg(doc, opts).encode("utf-8")
