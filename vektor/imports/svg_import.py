"""Import SVG -> Document (chemins, formes de base, groupes/calques, couleurs, degrades lineaires, transformations).

Non pris en charge (signale dans ``doc.meta['import_warnings']``) : texte, images, masques / clips, filtres,
motifs, degrades radiaux (remplaces par la couleur du premier arret), ``<use>`` / ``<symbol>``.
"""
from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Optional

from ..model.document import (CircleShape, Document, EllipseShape, Gradient, Layer, LineShape, Node, PathShape,
                              PolylineShape, Style, SubPath)

Affine = tuple[float, float, float, float, float, float]
IDENT: Affine = (1, 0, 0, 1, 0, 0)
NAMED = {"black": "#000000", "white": "#ffffff", "red": "#ff0000", "green": "#008000", "lime": "#00ff00", "blue": "#0000ff",
         "yellow": "#ffff00", "cyan": "#00ffff", "aqua": "#00ffff", "magenta": "#ff00ff", "fuchsia": "#ff00ff",
         "gray": "#808080", "grey": "#808080", "silver": "#c0c0c0", "maroon": "#800000", "olive": "#808000", "purple": "#800080",
         "teal": "#008080", "navy": "#000080", "orange": "#ffa500", "brown": "#a52a2a", "pink": "#ffc0cb"}
UNIT_PX = {"px": 1.0, "": 1.0, "pt": 96 / 72, "pc": 16.0, "mm": 96 / 25.4, "cm": 96 / 2.54, "in": 96.0}
NUM = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def mul(m: Affine, n: Affine) -> Affine:
    """m puis n (n applique en premier) : m * n."""
    a, b, c, d, e, f = m
    A, B, C, D, E, F = n
    return (a * A + c * B, b * A + d * B, a * C + c * D, b * C + d * D, a * E + c * F + e, b * E + d * F + f)


def apply(m: Affine, x: float, y: float) -> tuple[float, float]:
    return (m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5])


def parse_transform(s: Optional[str]) -> Affine:
    m = IDENT
    if not s:
        return m
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", s):
        v = [float(x) for x in NUM.findall(args)]
        if name == "translate":
            t: Affine = (1, 0, 0, 1, v[0], v[1] if len(v) > 1 else 0.0)
        elif name == "scale":
            t = (v[0], 0, 0, v[1] if len(v) > 1 else v[0], 0, 0)
        elif name == "rotate":
            a = math.radians(v[0])
            r: Affine = (math.cos(a), math.sin(a), -math.sin(a), math.cos(a), 0, 0)
            if len(v) >= 3:
                t = mul(mul((1, 0, 0, 1, v[1], v[2]), r), (1, 0, 0, 1, -v[1], -v[2]))
            else:
                t = r
        elif name == "matrix" and len(v) == 6:
            t = (v[0], v[1], v[2], v[3], v[4], v[5])
        elif name == "skewX":
            t = (1, 0, math.tan(math.radians(v[0])), 1, 0, 0)
        elif name == "skewY":
            t = (1, math.tan(math.radians(v[0])), 0, 1, 0, 0)
        else:
            continue
        m = mul(m, t)
    return m


def parse_color(s: Optional[str]) -> Optional[str]:
    if s is None:
        return None
    s = s.strip().lower()
    if s in ("none", "transparent", ""):
        return None
    if s in NAMED:
        return NAMED[s]
    if s.startswith("#"):
        h = s[1:]
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return "#" + h[:6] if len(h) >= 6 else None
    m = re.match(r"rgb\(([^)]*)\)", s)
    if m:
        parts = [p.strip() for p in m.group(1).split(",")]
        vals = []
        for p in parts[:3]:
            vals.append(round(float(p[:-1]) * 2.55) if p.endswith("%") else round(float(p)))
        return "#%02x%02x%02x" % tuple(max(0, min(255, v)) for v in vals)
    return "#000000"


def length(s: Optional[str], default: float = 0.0) -> float:
    if s is None:
        return default
    m = re.match(r"\s*([-+]?[\d.]+(?:[eE][-+]?\d+)?)\s*([a-z%]*)", s)
    if not m:
        return default
    return float(m.group(1)) * UNIT_PX.get(m.group(2), 1.0)


# ---------------------------------------------------------------------------- chemins
def _arc_to_cubics(x1, y1, rx, ry, phi, fa, fs, x2, y2):
    if rx == 0 or ry == 0 or (x1 == x2 and y1 == y2):
        return [((x1, y1), (x2, y2), (x2, y2), (x2, y2))] if (x1, y1) != (x2, y2) else []
    rx, ry = abs(rx), abs(ry)
    cp, sp = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (x1 - x2) / 2, (y1 - y2) / 2
    x1p, y1p = cp * dx + sp * dy, -sp * dx + cp * dy
    lam = (x1p / rx) ** 2 + (y1p / ry) ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx * rx * ry * ry - rx * rx * y1p * y1p - ry * ry * x1p * x1p
    den = rx * rx * y1p * y1p + ry * ry * x1p * x1p
    co = math.sqrt(max(num / den, 0)) * (-1 if fa == fs else 1) if den else 0
    cxp, cyp = co * rx * y1p / ry, -co * ry * x1p / rx
    cx, cy = cp * cxp - sp * cyp + (x1 + x2) / 2, sp * cxp + cp * cyp + (y1 + y2) / 2

    def ang(ux, uy, vx, vy):
        a = math.atan2(ux * vy - uy * vx, ux * vx + uy * vy)
        return a

    t1 = ang(1, 0, (x1p - cxp) / rx, (y1p - cyp) / ry)
    dt = ang((x1p - cxp) / rx, (y1p - cyp) / ry, (-x1p - cxp) / rx, (-y1p - cyp) / ry)
    if not fs and dt > 0:
        dt -= 2 * math.pi
    elif fs and dt < 0:
        dt += 2 * math.pi
    n = max(1, int(math.ceil(abs(dt) / (math.pi / 2) - 1e-9)))
    step = dt / n
    k = 4 / 3 * math.tan(step / 4)
    out = []
    t = t1
    for _ in range(n):
        c1, s1, c2, s2 = math.cos(t), math.sin(t), math.cos(t + step), math.sin(t + step)

        def pt(ux, uy):
            return (cp * rx * ux - sp * ry * uy + cx, sp * rx * ux + cp * ry * uy + cy)

        p0 = pt(c1, s1)
        p3 = pt(c2, s2)
        p1 = pt(c1 - k * s1, s1 + k * c1)
        p2 = pt(c2 + k * s2, s2 - k * c2)
        out.append((p0, p1, p2, p3))
        t += step
    return out


def parse_path(d: str) -> list[list[tuple]]:
    """Renvoie une liste de sous-chemins : [('M',p), ('L',p), ('C',c1,c2,p), ('Z',)] (coordonnees absolues)."""
    toks = re.findall(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", d)
    i = 0
    subs: list[list[tuple]] = []
    cur: list[tuple] = []
    x = y = sx = sy = 0.0
    last_c: Optional[tuple[float, float]] = None
    last_q: Optional[tuple[float, float]] = None
    cmd = ""

    def num() -> float:
        nonlocal i
        v = float(toks[i])
        i += 1
        return v

    def flag() -> int:
        nonlocal i
        t = toks[i]
        if len(t) > 1 and t[0] in "01" and not t.startswith(("0.", "1.")):
            toks[i] = t[1:]
            return int(t[0])
        i += 1
        return int(float(t))

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                if cur:
                    cur.append(("Z",))
                    subs.append(cur)
                    cur = []
                x, y = sx, sy
                last_c = last_q = None
                continue
        rel = cmd.islower()
        c = cmd.upper()
        if c == "M":
            nx, ny = num(), num()
            if rel:
                nx, ny = x + nx, y + ny
            if cur:
                subs.append(cur)
            cur = [("M", (nx, ny))]
            x, y, sx, sy = nx, ny, nx, ny
            cmd = "l" if rel else "L"
            last_c = last_q = None
        elif c == "L":
            nx, ny = num(), num()
            if rel:
                nx, ny = x + nx, y + ny
            if not cur:
                cur = [("M", (x, y))]
            cur.append(("L", (nx, ny)))
            x, y = nx, ny
            last_c = last_q = None
        elif c in "HV":
            v = num()
            nx, ny = (x + v if rel else v, y) if c == "H" else (x, y + v if rel else v)
            if not cur:
                cur = [("M", (x, y))]
            cur.append(("L", (nx, ny)))
            x, y = nx, ny
            last_c = last_q = None
        elif c in "CS":
            if c == "C":
                x1, y1 = num(), num()
                if rel:
                    x1, y1 = x + x1, y + y1
            else:
                x1, y1 = (2 * x - last_c[0], 2 * y - last_c[1]) if last_c else (x, y)
            x2, y2, nx, ny = num(), num(), num(), num()
            if rel:
                x2, y2, nx, ny = x + x2, y + y2, x + nx, y + ny
            if not cur:
                cur = [("M", (x, y))]
            cur.append(("C", (x1, y1), (x2, y2), (nx, ny)))
            last_c, last_q = (x2, y2), None
            x, y = nx, ny
        elif c in "QT":
            if c == "Q":
                qx, qy = num(), num()
                if rel:
                    qx, qy = x + qx, y + qy
            else:
                qx, qy = (2 * x - last_q[0], 2 * y - last_q[1]) if last_q else (x, y)
            nx, ny = num(), num()
            if rel:
                nx, ny = x + nx, y + ny
            if not cur:
                cur = [("M", (x, y))]
            cur.append(("Q", (qx, qy), (nx, ny)))
            last_q, last_c = (qx, qy), None
            x, y = nx, ny
        elif c == "A":
            rx, ry, phi = num(), num(), num()
            fa, fs = flag(), flag()
            nx, ny = num(), num()
            if rel:
                nx, ny = x + nx, y + ny
            if not cur:
                cur = [("M", (x, y))]
            segs = _arc_to_cubics(x, y, rx, ry, phi, fa, fs, nx, ny)
            if not segs:
                cur.append(("L", (nx, ny)))
            for p0, p1, p2, p3 in segs:
                cur.append(("C", p1, p2, p3))
            x, y = nx, ny
            last_c = last_q = None
        else:
            i += 1
    if cur:
        subs.append(cur)
    return subs


def _tf_cmds(cmds: list[tuple], m: Affine) -> list[tuple]:
    out = []
    for c in cmds:
        if c[0] == "Z":
            out.append(c)
        else:
            out.append((c[0],) + tuple(apply(m, *p) for p in c[1:]))
    return out


# ---------------------------------------------------------------------------- import
@dataclass
class _Ctx:
    gradients: dict[str, ET.Element] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _strip(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _style_of(el: ET.Element, parent: dict) -> dict:
    st = dict(parent)
    for k in ("fill", "stroke", "stroke-width", "fill-rule", "opacity", "fill-opacity", "display", "stop-color"):
        if el.get(k) is not None:
            st[k] = el.get(k)
    for decl in (el.get("style") or "").split(";"):
        if ":" in decl:
            k, v = decl.split(":", 1)
            st[k.strip()] = v.strip()
    return st


def _gradient(ref: str, ctx: _Ctx, bbox, m_bbox: Affine, m_user: Affine) -> Optional[Gradient]:
    mm = re.match(r"url\(#([^)]+)\)", ref.strip())
    if not mm or mm.group(1) not in ctx.gradients:
        return None
    el = ctx.gradients[mm.group(1)]
    if _strip(el.tag) != "linearGradient":
        return None
    stops_el = el
    if not [c for c in el if _strip(c.tag) == "stop"]:
        href = el.get("{http://www.w3.org/1999/xlink}href") or el.get("href")
        if href and href.lstrip("#") in ctx.gradients:
            stops_el = ctx.gradients[href.lstrip("#")]
    stops = []
    for s in (c for c in stops_el if _strip(c.tag) == "stop"):
        st = _style_of(s, {})
        off = s.get("offset", "0")
        o = float(off[:-1]) / 100 if off.endswith("%") else float(off)
        col = parse_color(st.get("stop-color", "#000000")) or "#000000"
        stops.append((min(max(o, 0.0), 1.0), col))
    if len(stops) < 2:
        return None

    def coord(name: str, default: str) -> float:
        v = el.get(name, default)
        return float(v[:-1]) / 100 if v.endswith("%") else float(v)

    x1, y1, x2, y2 = coord("x1", "0"), coord("y1", "0"), coord("x2", "1"), coord("y2", "0")
    gt = parse_transform(el.get("gradientTransform"))
    if el.get("gradientUnits", "objectBoundingBox") == "objectBoundingBox":
        bx0, by0, bx1, by1 = bbox
        w, h = bx1 - bx0, by1 - by0
        x1, y1, x2, y2 = bx0 + x1 * w, by0 + y1 * h, bx0 + x2 * w, by0 + y2 * h
        mat = mul(m_bbox, gt)
    else:
        mat = mul(m_user, gt)
    p1, p2 = apply(mat, x1, y1), apply(mat, x2, y2)
    return Gradient(p1[0], p1[1], p2[0], p2[1], tuple(stops))


def _emit(el: ET.Element, m: Affine, st: dict, ctx: _Ctx, out: list) -> None:
    tag = _strip(el.tag)
    if st.get("display") == "none":
        return
    fill = st.get("fill", "#000000")
    stroke = st.get("stroke", "none")
    fill_ref = fill if fill.startswith("url(") else None
    fcol = parse_color(fill) if not fill_ref else None
    scol = parse_color(stroke)
    sw = length(st.get("stroke-width"), 1.0) * math.sqrt(abs(m[0] * m[3] - m[1] * m[2])) if scol else 1.0
    rule = "evenodd" if st.get("fill-rule") == "evenodd" else "nonzero"
    cmds: list[list[tuple]] = []
    shape = None
    if tag == "path":
        cmds = [_tf_cmds(s, m) for s in parse_path(el.get("d", ""))]
    elif tag == "rect":
        x, y, w, h = (length(el.get(k)) for k in ("x", "y", "width", "height"))
        rx = length(el.get("rx")) or length(el.get("ry"))
        ry = length(el.get("ry")) or rx
        if rx > 0 and ry > 0:
            rx, ry = min(rx, w / 2), min(ry, h / 2)
            d = (f"M{x + rx},{y} H{x + w - rx} A{rx},{ry} 0 0 1 {x + w},{y + ry} V{y + h - ry} A{rx},{ry} 0 0 1 {x + w - rx},{y + h} "
                 f"H{x + rx} A{rx},{ry} 0 0 1 {x},{y + h - ry} V{y + ry} A{rx},{ry} 0 0 1 {x + rx},{y} Z")
            cmds = [_tf_cmds(s, m) for s in parse_path(d)]
        else:
            cmds = [_tf_cmds([("M", (x, y)), ("L", (x + w, y)), ("L", (x + w, y + h)), ("L", (x, y + h)), ("Z",)], m)]
    elif tag in ("circle", "ellipse"):
        cx, cy = length(el.get("cx")), length(el.get("cy"))
        rx = length(el.get("r")) if tag == "circle" else length(el.get("rx"))
        ry = rx if tag == "circle" else length(el.get("ry"))
        a, b, c, d_, _, _ = m
        if abs(b) < 1e-9 and abs(c) < 1e-9 and rx > 0 and ry > 0:   # pas de rotation/cisaillement : primitive exacte
            ctr = apply(m, cx, cy)
            srx, sry = rx * abs(a), ry * abs(d_)
            style = Style(fcol, scol, sw, rule)
            shape = (CircleShape(c=ctr, r=srx, style=style) if abs(srx - sry) < 1e-9
                     else EllipseShape(c=ctr, rx=srx, ry=sry, rot=0.0, style=style))
            if fill_ref:
                shape = _with_gradient(shape, fill_ref, ctx, (cx - rx, cy - ry, cx + rx, cy + ry), m, m)
            out.append(shape)
            return
        d = f"M{cx - rx},{cy} A{rx},{ry} 0 1 0 {cx + rx},{cy} A{rx},{ry} 0 1 0 {cx - rx},{cy} Z"
        cmds = [_tf_cmds(s, m) for s in parse_path(d)]
    elif tag == "line":
        p0 = apply(m, length(el.get("x1")), length(el.get("y1")))
        p1 = apply(m, length(el.get("x2")), length(el.get("y2")))
        out.append(LineShape(p0=p0, p1=p1, style=Style(None, scol or "#000000", sw)))
        return
    elif tag in ("polyline", "polygon"):
        nums = [float(v) for v in NUM.findall(el.get("points", ""))]
        pts = [apply(m, nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
        if len(pts) >= 2:
            sh = PolylineShape(points=tuple(pts), closed=tag == "polygon", style=Style(fcol if tag == "polygon" else None, scol, sw, rule))
            if fill_ref and tag == "polygon":
                xs, ys = [p[0] for p in pts], [p[1] for p in pts]
                sh = _with_gradient(sh, fill_ref, ctx, (min(xs), min(ys), max(xs), max(ys)), IDENT, m)
            out.append(sh)
        return
    elif tag in ("text", "tspan", "image", "use", "foreignObject"):
        ctx.warnings.append(f"<{tag}> ignore")
        return
    else:
        return
    subpaths = []
    for sub in cmds:
        sp = SubPath.from_commands(sub)
        if len(sp.nodes) >= 2:
            subpaths.append(sp)
    if not subpaths:
        return
    style = Style(fcol, scol, sw, rule)
    ps = PathShape(subpaths=tuple(subpaths), style=style)
    if fill_ref:
        pts = [q for sp in subpaths for q in sp.flatten(1.0)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        ps = _with_gradient(ps, fill_ref, ctx, (min(xs), min(ys), max(xs), max(ys)), IDENT, m)
    out.append(ps)


def _with_gradient(shape, ref: str, ctx: _Ctx, bbox, m_bbox: Affine, m_user: Affine):
    """Ajoute un degrade lineaire a ``shape`` (repli : couleur du premier arret)."""
    from dataclasses import replace
    g = _gradient(ref, ctx, bbox, m_bbox, m_user)
    if g is None:
        mm = re.match(r"url\(#([^)]+)\)", ref.strip())
        el = ctx.gradients.get(mm.group(1)) if mm else None
        first = next((c for c in el if _strip(c.tag) == "stop"), None) if el is not None else None
        col = parse_color(_style_of(first, {}).get("stop-color")) if first is not None else None
        ctx.warnings.append("degrade non supporte -> couleur unie")
        return replace(shape, style=replace(shape.style, fill=col or "#808080"))
    return replace(shape, style=replace(shape.style, fill=g.stops[0][1], gradient=g))


def _walk(el: ET.Element, m: Affine, parent_style: dict, ctx: _Ctx, out: list) -> None:
    tag = _strip(el.tag)
    if tag in ("defs", "metadata", "title", "desc", "style", "linearGradient", "radialGradient", "clipPath", "mask", "pattern", "symbol"):
        if tag in ("clipPath", "mask", "pattern"):
            ctx.warnings.append(f"<{tag}> ignore")
        return
    st = _style_of(el, parent_style)
    mm = mul(m, parse_transform(el.get("transform")))
    if tag in ("g", "svg", "a"):
        for ch in el:
            _walk(ch, mm, st, ctx, out)
        return
    _emit(el, mm, st, ctx, out)


def import_svg(path_or_bytes) -> Document:
    if isinstance(path_or_bytes, (bytes, bytearray)):
        root = ET.fromstring(bytes(path_or_bytes))
    else:
        with open(path_or_bytes, "rb") as fh:
            root = ET.fromstring(fh.read())
    if _strip(root.tag) != "svg":
        raise ValueError("Ce fichier n'est pas un SVG.")
    ctx = _Ctx()
    for el in root.iter():
        if _strip(el.tag) in ("linearGradient", "radialGradient") and el.get("id"):
            ctx.gradients[el.get("id")] = el
    vb = [float(v) for v in NUM.findall(root.get("viewBox", ""))]
    wattr, hattr = root.get("width"), root.get("height")
    if len(vb) == 4:
        vx, vy, vw, vh = vb
    else:
        vx = vy = 0.0
        vw, vh = length(wattr, 100.0), length(hattr, 100.0)
    unit, upp = "px", 1.0
    if wattr and re.search(r"(mm|cm|in)\s*$", wattr):
        u = re.search(r"(mm|cm|in)\s*$", wattr).group(1)
        unit = u
        upp = (length(wattr) / UNIT_PX[u]) / vw if vw else 1.0
    base: Affine = (1, 0, 0, 1, -vx, -vy)
    layers: list[Layer] = []
    loose: list = []
    for ch in root:
        tag = _strip(ch.tag)
        if tag == "g" and ch.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer" or (tag == "g" and len(root) > 1 and False):
            shapes: list = []
            _walk(ch, base, {}, ctx, shapes)
            if shapes:
                lay = Layer(ch.get("{http://www.inkscape.org/namespaces/inkscape}label") or ch.get("id") or "Calque", shapes)
                if "display:none" in (ch.get("style") or "").replace(" ", ""):
                    lay.visible = False
                layers.append(lay)
        else:
            _walk(ch, base, {}, ctx, loose)
    if loose:
        layers.insert(0, Layer("Import", loose))
    doc = Document(vw, vh, layers, unit, upp, unit != "px")
    doc.meta.update({"mode": "import", "engine": "svg", "import_warnings": sorted(set(ctx.warnings))})
    doc.meta["points_before"] = doc.stats().nodes
    return doc
