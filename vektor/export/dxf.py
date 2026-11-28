"""Export DXF (ezdxf) : LINE, LWPOLYLINE/POLYLINE, ARC, CIRCLE, ELLIPSE, SPLINE.

Le modele vectoriel est d'abord converti en une liste d'*entites CAO*
(:class:`CadEntity`) independante d'ezdxf : elle sert a la fois a l'export
et a l'apercu DXF (statistiques + rendu).

Remarques :
* Les remplissages ne sont pas exportes (le DXF n'en a pas sans HATCH) : seuls les
  contours le sont.
* Axe Y inverse (image : Y vers le bas -> CAO : Y vers le haut).
* Un document non calibre (pixels) est converti a 96 DPI -> mm : les dimensions
  ne sont alors qu'indicatives.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

import ezdxf
from ezdxf import units as ezunits

from ..model.document import (ArcShape, CircleShape, Document, EllipseShape, LineShape, PathShape, PolylineShape,
                              Shape, SubPath)
from .fileio import safe_layer_name

MM_PER_UNIT = {"px": 25.4 / 96.0, "mm": 1.0, "cm": 10.0, "in": 25.4}
OUT_UNITS = {"mm": ("mm", ezunits.MM), "cm": ("cm", ezunits.CM), "in": ("in", ezunits.IN)}
VERSIONS = ("R12", "R2000", "R2004", "R2007", "R2010", "R2013", "R2018")
KINDS = ("LINE", "LWPOLYLINE", "POLYLINE", "CIRCLE", "ARC", "ELLIPSE", "SPLINE", "HATCH")


@dataclass
class DxfOptions:
    version: str = "R2010"
    units: str = "mm"            # unite de sortie du DXF : mm | cm | in
    scale_ratio: float = 1.0     # 1:N -> la geometrie est multipliee par 1/N
    curves: str = "spline"       # spline | polyline
    tolerance: float = 0.1       # tolerance d'approximation (unites de sortie) pour les polylignes
    min_segments: int = 1
    hatch: bool = False          # ajoute un HATCH (remplissage uni ou degrade) pour les formes remplies (ignore en R12)


@dataclass
class CadEntity:
    kind: str                    # voir KINDS
    layer: str
    color: str                   # '#rrggbb'
    data: dict[str, Any] = field(default_factory=dict)


def out_factor(doc: Document, o: DxfOptions) -> float:
    """Facteur pixel-document -> unite de sortie (echelle du dessin comprise)."""
    mm = doc.units_per_px * MM_PER_UNIT.get(doc.unit, MM_PER_UNIT["px"])
    to_out = mm / MM_PER_UNIT[o.units]
    return to_out / max(o.scale_ratio, 1e-9)


def _bezier_knots(n: int) -> list[float]:
    k = [0.0] * 4
    for i in range(1, n):
        k += [float(i)] * 3
    k += [float(n)] * 4
    return k


def _split_runs(sp: SubPath):
    """Decoupe un sous-chemin en suites ('lines', [pts]) / ('curves', [(p0,c1,c2,p3), ...])."""
    runs: list[tuple[str, list]] = []
    for a, b in sp.segment_pairs():
        if SubPath.is_line(a, b):
            if runs and runs[-1][0] == "lines":
                runs[-1][1].append(b.pos)
            else:
                runs.append(("lines", [a.pos, b.pos]))
        else:
            seg = (a.pos, a.cout or a.pos, b.cin or b.pos, b.pos)
            if runs and runs[-1][0] == "curves":
                runs[-1][1].append(seg)
            else:
                runs.append(("curves", [seg]))
    return runs


def build_entities(doc: Document, o: Optional[DxfOptions] = None) -> list[CadEntity]:
    o = o or DxfOptions()
    k = out_factor(doc, o)
    H = doc.height
    legacy = o.version == "R12"
    tol_px = max(o.tolerance / max(k, 1e-12), 1e-4)
    out: list[CadEntity] = []

    def X(p) -> tuple[float, float]:
        return (p[0] * k, (H - p[1]) * k)

    for layer in doc.layers:
        if not layer.visible:
            continue
        lname = safe_layer_name(layer.name, 31 if legacy else 255)
        for s in layer.shapes:
            color = s.style.stroke or s.style.fill or "#000000"
            dash = tuple(v * k for v in s.style.dash) if s.style.dash else None
            ent = lambda kind, **d: out.append(CadEntity(kind, lname, color, dict(d, dash=dash) if dash else d))  # noqa: E731
            if o.hatch and not legacy and s.style.fill:
                paths = [[X(p) for p in sp.flatten(tol_px)] for sp in s.to_path().subpaths if len(sp.nodes) >= 3]
                if paths:
                    g = s.style.gradient
                    gd = None
                    if g is not None and len(g.stops) >= 2:
                        gd = (g.stops[0][1], g.stops[-1][1], math.degrees(math.atan2(-(g.y1 - g.y0), g.x1 - g.x0)))
                    out.append(CadEntity("HATCH", lname, s.style.fill, {"paths": paths, "gradient": gd}))
            if isinstance(s, LineShape):
                ent("LINE", p0=X(s.p0), p1=X(s.p1))
            elif isinstance(s, PolylineShape):
                if len(s.points) >= 2:
                    ent("POLYLINE" if legacy else "LWPOLYLINE", points=[X(p) for p in s.points], closed=s.closed)
            elif isinstance(s, CircleShape):
                ent("CIRCLE", center=X(s.c), radius=s.r * k)
            elif isinstance(s, ArcShape):
                a, sw = s.start, s.sweep
                if abs(sw) >= 359.99:
                    ent("CIRCLE", center=X(s.c), radius=s.r * k)
                else:
                    s0, e0 = (-a - sw, -a) if sw > 0 else (-a, -a - sw)
                    ent("ARC", center=X(s.c), radius=s.r * k, start=s0 % 360.0, end=e0 % 360.0)
            elif isinstance(s, EllipseShape):
                rx, ry, rot = s.rx, s.ry, s.rot
                if ry > rx:
                    rx, ry, rot = ry, rx, rot + 90.0
                if legacy:
                    pts = [X(p) for p in s.to_path().subpaths[0].flatten(tol_px)]
                    ent("POLYLINE", points=pts, closed=True)
                else:
                    ra = math.radians(rot)
                    ent("ELLIPSE", center=X(s.c), major=(rx * math.cos(ra) * k, -rx * math.sin(ra) * k),
                        ratio=ry / rx if rx > 0 else 1.0)
            elif isinstance(s, PathShape):
                for sp in s.subpaths:
                    _path_entities(sp, o, k, tol_px, legacy, X, ent)
    return out


def _path_entities(sp: SubPath, o: DxfOptions, k: float, tol_px: float, legacy: bool, X, ent) -> None:
    if len(sp.nodes) < 2:
        return
    poly_kind = "POLYLINE" if legacy else "LWPOLYLINE"
    runs = _split_runs(sp)
    has_curve = any(r[0] == "curves" for r in runs)
    if not has_curve:
        pts = [X(p) for p in (n.pos for n in sp.nodes)]
        ent(poly_kind, points=pts, closed=sp.closed)
        return
    if o.curves == "polyline" or legacy:
        pts = [X(p) for p in sp.flatten(tol_px)]
        if len(pts) >= 2:
            ent(poly_kind, points=pts, closed=sp.closed)
        return
    # splines : une entite par suite de cubiques, polylignes pour les segments droits
    for kind, items in runs:
        if kind == "lines":
            ent(poly_kind, points=[X(p) for p in items], closed=False)
        else:
            cps = [X(items[0][0])]
            for p0, c1, c2, p3 in items:
                cps += [X(c1), X(c2), X(p3)]
            ent("SPLINE", control_points=cps, knots=_bezier_knots(len(items)), degree=3)


def entity_stats(entities: list[CadEntity]) -> dict[str, int]:
    st = {k: 0 for k in ("LINE", "LWPOLYLINE", "CIRCLE", "ARC", "ELLIPSE", "SPLINE", "HATCH")}
    for e in entities:
        key = "LWPOLYLINE" if e.kind == "POLYLINE" else e.kind
        st[key] = st.get(key, 0) + 1
    return st


# ---------------------------------------------------------------------------
_ACI = {1: (255, 0, 0), 2: (255, 255, 0), 3: (0, 255, 0), 4: (0, 255, 255), 5: (0, 0, 255), 6: (255, 0, 255),
        7: (0, 0, 0), 8: (128, 128, 128)}


def norm_hex(hexcolor: str) -> str:
    """'#abc' -> 'aabbcc' ; '#aabbcc' -> 'aabbcc' (sans '#')."""
    h = hexcolor.strip().lstrip("#")
    return "".join(c * 2 for c in h) if len(h) == 3 else h[:6].ljust(6, "0")


def _aci(hexcolor: str) -> int:
    h = norm_hex(hexcolor)
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    best, bd = 7, 1e9
    for idx, (cr, cg, cb) in _ACI.items():
        d = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
        if d < bd:
            best, bd = idx, d
    return best


def write_dxf_entities(entities: list[CadEntity], path: str, o: DxfOptions) -> None:
    version = o.version if o.version in VERSIONS else "R2010"
    dxf = ezdxf.new(version, setup=False)
    dxf.units = OUT_UNITS.get(o.units, OUT_UNITS["mm"])[1]
    dxf.header["$MEASUREMENT"] = 0 if o.units == "in" else 1
    msp = dxf.modelspace()
    true_color = version not in ("R12", "R2000")
    legacy_lt = False
    seen: set[str] = set()
    for e in entities:
        if e.layer not in seen:
            dxf.layers.add(e.layer)
            seen.add(e.layer)
        attr: dict[str, Any] = {"layer": e.layer, "color": _aci(e.color)}
        dash = e.data.get("dash")
        if dash and not legacy_lt:
            nm = "VK_" + "_".join(f"{v:.4g}".replace(".", "p") for v in dash)
            if nm not in dxf.linetypes:
                pat = [sum(dash)] + [(v if i % 2 == 0 else -v) for i, v in enumerate(dash)]
                if len(dash) % 2:
                    pat.append(-dash[-1])
                    pat[0] = sum(dash) + dash[-1]
                dxf.linetypes.add(nm, pattern=pat, description="Vektor")
            attr["linetype"] = nm
        if true_color:
            attr["true_color"] = int(norm_hex(e.color), 16)
        d = e.data
        if e.kind == "LINE":
            msp.add_line((*d["p0"], 0.0), (*d["p1"], 0.0), dxfattribs=attr)
        elif e.kind == "LWPOLYLINE":
            msp.add_lwpolyline(d["points"], close=d["closed"], dxfattribs=attr)
        elif e.kind == "POLYLINE":
            pl = msp.add_polyline2d(d["points"], dxfattribs=attr)
            pl.close(d["closed"])
        elif e.kind == "CIRCLE":
            msp.add_circle((*d["center"], 0.0), d["radius"], dxfattribs=attr)
        elif e.kind == "ARC":
            msp.add_arc((*d["center"], 0.0), d["radius"], d["start"], d["end"], dxfattribs=attr)
        elif e.kind == "ELLIPSE":
            msp.add_ellipse((*d["center"], 0.0), (*d["major"], 0.0), d["ratio"], 0.0, math.tau, dxfattribs=attr)
        elif e.kind == "HATCH":
            a2 = dict(attr)
            col = a2.pop("color")
            h = msp.add_hatch(color=col, dxfattribs=a2)
            for pts in d["paths"]:
                h.paths.add_polyline_path(pts, is_closed=True)
            if d.get("gradient"):
                c1, c2, rot = d["gradient"]
                rgb = lambda c: tuple(int(norm_hex(c)[i:i + 2], 16) for i in (0, 2, 4))  # noqa: E731
                h.set_gradient(rgb(c1), rgb(c2), rotation=rot)
        elif e.kind == "SPLINE":
            sp = msp.add_spline(dxfattribs=attr)
            sp.dxf.degree = d["degree"]
            sp.control_points = [(x, y, 0.0) for x, y in d["control_points"]]
            sp.knots = d["knots"]
    dxf.saveas(path)


def export_dxf(doc: Document, path: str, opts: Optional[DxfOptions] = None) -> dict[str, int]:
    """Ecrit ``path`` (ecrasement a gerer par l'appelant) ; renvoie les statistiques d'entites."""
    o = opts or DxfOptions()
    ents = build_entities(doc, o)
    write_dxf_entities(ents, path, o)
    return entity_stats(ents)
