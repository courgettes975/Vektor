import math
import re
import xml.etree.ElementTree as ET

import ezdxf
import pypdf
import pytest

from vektor.export import ConflictPolicy, DxfOptions, PdfOptions, SvgOptions, export_to_file
from vektor.export.dxf import build_entities, entity_stats, out_factor
from vektor.export.pdf import PAGE_SIZES_MM, page_geometry
from vektor.export.svg import document_to_svg
from vektor.model.document import (ArcShape, CircleShape, Document, EllipseShape, Layer, LineShape, Node, PathShape,
                                   PolylineShape, Style, SubPath)
from vektor.pipeline import ScaleInfo

NS = {"s": "http://www.w3.org/2000/svg"}


def rich_doc(unit="mm", upp=0.5):
    cubic = SubPath((Node((0, 0), None, (10, 0)), Node((20, 10), (20, 0), None), Node((0, 20))), True)
    spline_open = SubPath((Node((50, 50), None, (60, 20)), Node((80, 50), (70, 20), None)), False)
    shapes = [
        PathShape(subpaths=(cubic,), style=Style("#ff0000", None)),
        PathShape(subpaths=(spline_open,), style=Style(None, "#00ff00", 2)),
        LineShape(p0=(0, 0), p1=(100, 50), style=Style(None, "#000000", 1)),
        PolylineShape(points=((0, 0), (30, 0), (30, 30)), closed=True, style=Style(None, "#0000ff")),
        CircleShape(c=(60, 60), r=10, style=Style(None, "#000000")),
        EllipseShape(c=(40, 80), rx=20, ry=10, rot=30, style=Style(None, "#000000")),
        ArcShape(c=(30, 30), r=15, start=-30, sweep=100, style=Style(None, "#000000")),
    ]
    return Document(100, 100, [Layer("Calque A", shapes), Layer("Cachee", [LineShape(p0=(0, 0), p1=(5, 5))], visible=False)],
                    unit, upp, True)


# ------------------------------------------------------------------ SVG
def test_svg_is_valid_xml_with_real_vectors(tmp_path, refs, vec):
    doc = vec(refs["logo_color"].rgba, "color", max_colors=4)
    out, _ = export_to_file(doc, tmp_path / "a.svg", "svg")
    text = out.read_text(encoding="utf-8")
    root = ET.fromstring(text)
    assert root.tag.endswith("svg")
    assert not root.findall(".//s:image", NS) and "base64" not in text and "<image" not in text
    assert len(root.findall(".//s:path", NS)) >= 3
    assert root.get("viewBox") == "0 0 400 300"
    groups = root.findall("s:g", NS)
    assert len(groups) == len(doc.layers)                 # un groupe par couleur
    assert all(g.get("{http://www.inkscape.org/namespaces/inkscape}groupmode") == "layer" for g in groups)


def test_svg_all_primitives_and_units():
    doc = rich_doc()
    root = ET.fromstring(document_to_svg(doc, SvgOptions(optimize=False)))
    for tag in ("path", "line", "polygon", "circle", "ellipse"):
        assert root.findall(f".//s:{tag}", NS), tag
    assert root.get("width") == "50mm" and root.get("height") == "50mm"
    assert root.get("viewBox") == "0 0 100 100"
    # le calque masque est present mais masque
    hidden = [g for g in root.findall("s:g", NS) if "display:none" in (g.get("style") or "")]
    assert len(hidden) == 1


def test_svg_optimize_is_smaller_and_equivalent(refs, vec):
    doc = vec(refs["ellipse"].rgba, "bw")
    big = document_to_svg(doc, SvgOptions(optimize=False, precision=6))
    small = document_to_svg(doc, SvgOptions(optimize=True, precision=1))
    assert len(small) < len(big)
    assert "<desc>" in big and "<desc>" not in small
    ET.fromstring(small)


def test_svg_pixels_have_no_unit_suffix(refs, vec):
    doc = vec(refs["square"].rgba, "bw")
    assert ET.fromstring(document_to_svg(doc)).get("width") == "400"


def test_svg_escapes_layer_names():
    doc = Document(10, 10, [Layer('a<b>&"c', [LineShape(p0=(0, 0), p1=(1, 1))])])
    ET.fromstring(document_to_svg(doc))


def test_svg_arc_flags_roundtrip():
    doc = Document(100, 100, [Layer("x", [ArcShape(c=(50, 50), r=20, start=0, sweep=270, style=Style(None, "#000"))])])
    d = re.search(r' d="([^"]+)"', document_to_svg(doc)).group(1)
    assert d.startswith("M70 50") and "A20 20 0" in d


# ------------------------------------------------------------------ PDF
def test_pdf_is_vector_not_raster(tmp_path, refs, vec):
    doc = vec(refs["logo_color"].rgba, "color", max_colors=4)
    out, _ = export_to_file(doc, tmp_path / "a.pdf", "pdf")
    reader = pypdf.PdfReader(str(out))
    page = reader.pages[0]
    assert len(page.images) == 0
    content = page.get_contents().get_data().decode("latin-1")
    assert re.search(r"\bm\b", content) and re.search(r"\bc\b", content) and re.search(r"\bf\*?\b", content)
    assert "/Image" not in str(page.get("/Resources", {}).get("/XObject", ""))


@pytest.mark.parametrize("name", ["A4", "A3", "A2", "A1", "A0", "Letter"])
@pytest.mark.parametrize("landscape", [False, True])
def test_pdf_page_sizes(tmp_path, name, landscape):
    doc = rich_doc()
    out, _ = export_to_file(doc, tmp_path / f"{name}{landscape}.pdf", "pdf", PdfOptions(page=name, landscape=landscape))
    box = pypdf.PdfReader(str(out)).pages[0].mediabox
    w, h = float(box.width) * 25.4 / 72, float(box.height) * 25.4 / 72
    pw, ph = PAGE_SIZES_MM[name]
    if landscape:
        pw, ph = ph, pw
    assert abs(w - pw) < 0.6 and abs(h - ph) < 0.6


def test_pdf_custom_page_and_actual_size():
    doc = rich_doc(unit="mm", upp=1.0)           # 100 mm x 100 mm
    pw, ph, k, x0, y0 = page_geometry(doc, PdfOptions(page="Custom", custom_mm=(300, 200), fit="actual", margin_mm=0))
    assert (pw, ph) == (300, 200) and abs(k - 1.0) < 1e-9
    assert abs(x0 - 100) < 1e-9 and abs(y0 - 50) < 1e-9            # centre
    pw, ph, k, x0, y0 = page_geometry(doc, PdfOptions(page="Custom", custom_mm=(300, 200), fit="actual", center=False, margin_mm=12))
    assert (x0, y0) == (12, 12)
    pw, ph, k, x0, y0 = page_geometry(doc, PdfOptions(page="A4", fit="fit", margin_mm=10))
    assert abs(doc.width * k - 190) < 1e-6                         # adapte a la largeur utile


def test_pdf_actual_size_dimension_is_exact(tmp_path):
    doc = rich_doc(unit="mm", upp=1.0)
    out, _ = export_to_file(doc, tmp_path / "s.pdf", "pdf", PdfOptions(page="A3", fit="actual", center=False, margin_mm=0))
    content = pypdf.PdfReader(str(out)).pages[0].get_contents().get_data().decode("latin-1")
    cm = re.search(r"([\d.]+) 0 0 (-[\d.]+) ([\d.]+) ([\d.]+) cm", content)
    assert cm and abs(float(cm.group(1)) - 72 / 25.4) < 1e-3       # 1 mm = 2.8346 pt


def test_pdf_handles_every_shape_type(tmp_path):
    out, _ = export_to_file(rich_doc(), tmp_path / "all.pdf", "pdf")
    assert len(pypdf.PdfReader(str(out)).pages) == 1


# ------------------------------------------------------------------ DXF
def read_dxf(path):
    doc = ezdxf.readfile(str(path))
    assert not doc.audit().errors
    return doc


def kinds(doc):
    out = {}
    for e in doc.modelspace():
        out[e.dxftype()] = out.get(e.dxftype(), 0) + 1
    return out


def test_dxf_entities_and_scale(tmp_path):
    doc = rich_doc(unit="mm", upp=0.5)
    out, stats = export_to_file(doc, tmp_path / "a.dxf", "dxf", DxfOptions(curves="spline"))
    d = read_dxf(out)
    k = kinds(d)
    assert k.get("LINE") == 1 and k.get("CIRCLE") == 1 and k.get("ELLIPSE") == 1 and k.get("ARC") == 1
    assert k.get("SPLINE", 0) >= 1 and k.get("LWPOLYLINE", 0) >= 1
    circle = next(e for e in d.modelspace() if e.dxftype() == "CIRCLE")
    assert abs(circle.dxf.radius - 5.0) < 1e-9                    # 10 px * 0.5 mm/px
    assert abs(circle.dxf.center.x - 30.0) < 1e-9 and abs(circle.dxf.center.y - 20.0) < 1e-9   # Y inverse : (100-60)*0.5
    line = next(e for e in d.modelspace() if e.dxftype() == "LINE")
    assert (round(line.dxf.start.y, 6), round(line.dxf.end.y, 6)) == (50.0, 25.0)
    assert d.units == ezdxf.units.MM
    assert stats["CIRCLE"] == 1 and "Cachee" not in {e.dxf.layer for e in d.modelspace()}


def test_dxf_arc_angles_match_geometry(tmp_path):
    arc = ArcShape(c=(50, 50), r=20, start=-30, sweep=100)       # repere image (Y vers le bas)
    doc = Document(100, 100, [Layer("a", [arc])], "mm", 1.0, True)
    out, _ = export_to_file(doc, tmp_path / "arc.dxf", "dxf")
    e = next(iter(read_dxf(out).modelspace()))
    # points de depart / fin de l'arc DXF (CCW de start a end) = points de l'arc source avec Y inverse
    sp, ep = e.start_point, e.end_point
    exp_a, exp_b = arc.start_point, arc.end_point
    pts = {(round(sp.x, 3), round(sp.y, 3)), (round(ep.x, 3), round(ep.y, 3))}
    expected = {(round(exp_a[0], 3), round(100 - exp_a[1], 3)), (round(exp_b[0], 3), round(100 - exp_b[1], 3))}
    assert pts == expected
    # l'arc DXF couvre bien 100 degres
    span = (e.dxf.end_angle - e.dxf.start_angle) % 360
    assert abs(span - 100) < 1e-6


def test_dxf_ellipse_axes(tmp_path):
    doc = Document(100, 100, [Layer("a", [EllipseShape(c=(50, 50), rx=30, ry=10, rot=0)])], "mm", 1.0, True)
    out, _ = export_to_file(doc, tmp_path / "e.dxf", "dxf")
    e = next(iter(read_dxf(out).modelspace()))
    assert abs(e.dxf.ratio - 1 / 3) < 1e-9 and abs(e.dxf.major_axis.x - 30) < 1e-9


@pytest.mark.parametrize("version", ["R12", "R2000", "R2004", "R2007", "R2010", "R2013", "R2018"])
def test_dxf_versions_readable(tmp_path, version):
    out, _ = export_to_file(rich_doc(), tmp_path / f"{version}.dxf", "dxf", DxfOptions(version=version))
    d = read_dxf(out)
    assert d.modelspace().__len__() >= 5
    if version == "R12":
        assert set(kinds(d)) <= {"LINE", "POLYLINE", "CIRCLE", "ARC", "VERTEX", "SEQEND"}   # pas de LWPOLYLINE/SPLINE/ELLIPSE


@pytest.mark.parametrize("units,expected", [("mm", 1.0), ("cm", 0.1), ("in", 1 / 25.4)])
def test_dxf_units(tmp_path, units, expected):
    doc = Document(100, 100, [Layer("a", [CircleShape(c=(50, 50), r=10)])], "mm", 1.0, True)
    out, _ = export_to_file(doc, tmp_path / f"{units}.dxf", "dxf", DxfOptions(units=units))
    c = next(iter(read_dxf(out).modelspace()))
    assert abs(c.dxf.radius - 10 * expected) < 1e-9


@pytest.mark.parametrize("ratio", [1, 2, 5, 10, 3.5])
def test_dxf_drawing_scale(tmp_path, ratio):
    doc = Document(100, 100, [Layer("a", [CircleShape(c=(50, 50), r=10)])], "mm", 1.0, True)
    out, _ = export_to_file(doc, tmp_path / "s.dxf", "dxf", DxfOptions(scale_ratio=ratio))
    c = next(iter(read_dxf(out).modelspace()))
    assert abs(c.dxf.radius - 10 / ratio) < 1e-9


def test_dxf_curve_strategies_and_tolerance(tmp_path):
    cubic = SubPath((Node((0, 0), None, (30, 0)), Node((60, 60), (60, 30), None)), False)
    doc = Document(100, 100, [Layer("a", [PathShape(subpaths=(cubic,), style=Style(None, "#000"))])], "mm", 1.0, True)
    sp = build_entities(doc, DxfOptions(curves="spline"))
    assert [e.kind for e in sp] == ["SPLINE"]
    coarse = build_entities(doc, DxfOptions(curves="polyline", tolerance=1.0))
    fine = build_entities(doc, DxfOptions(curves="polyline", tolerance=0.01))
    assert coarse[0].kind == "LWPOLYLINE" and len(fine[0].data["points"]) > 3 * len(coarse[0].data["points"])
    # le polyligne reste a moins de la tolerance de la vraie courbe
    from vektor.model.document import flatten_cubic
    ref = [(0.0, 0.0)] + flatten_cubic((0, 0), (30, 0), (60, 30), (60, 60), 0.001)
    for x, y in coarse[0].data["points"]:
        y = 100 - y
        assert min(math.hypot(x - a, y - b) for a, b in ref) < 1.0 + 1e-6


def test_dxf_spline_is_valid_bspline(tmp_path):
    cubic = [SubPath((Node((0, 0), None, (10, 0)), Node((20, 10), (20, 0), (20, 20)), Node((40, 40), (30, 40), None)), False)]
    doc = Document(100, 100, [Layer("a", [PathShape(subpaths=tuple(cubic), style=Style(None, "#000"))])], "mm", 1.0, True)
    out, _ = export_to_file(doc, tmp_path / "sp.dxf", "dxf")
    spl = next(iter(read_dxf(out).modelspace()))
    assert spl.dxftype() == "SPLINE" and len(spl.control_points) == 7 and len(spl.knots) == 11
    pts = list(spl.construction_tool().approximate(50))
    assert abs(pts[0][0]) < 1e-9 and abs(pts[-1][0] - 40) < 1e-6


def test_dxf_layers_and_colors(tmp_path, refs, vec):
    doc = vec(refs["logo_color"].rgba, "color", max_colors=4)
    out, _ = export_to_file(doc, tmp_path / "c.dxf", "dxf")
    d = read_dxf(out)
    names = {l.dxf.name for l in d.layers}
    assert len(names - {"0", "Defpoints"}) == len(doc.layers)
    assert any(e.dxf.hasattr("true_color") for e in d.modelspace())


def test_dxf_preview_statistics_match_file(tmp_path):
    doc = rich_doc()
    opts = DxfOptions()
    ents = build_entities(doc, opts)
    stats = entity_stats(ents)
    out, info = export_to_file(doc, tmp_path / "p.dxf", "dxf", opts)
    assert info == stats
    d = read_dxf(out)
    assert sum(stats.values()) == len(d.modelspace())


def test_dxf_geometry_from_vectorised_cad_image(tmp_path, refs, vec):
    doc = vec(refs["holes"].rgba, "cad", scale=ScaleInfo("mm", 0.5, True))
    out, stats = export_to_file(doc, tmp_path / "h.dxf", "dxf")
    d = read_dxf(out)
    radii = sorted(round(e.dxf.radius, 1) for e in d.modelspace() if e.dxftype() == "CIRCLE")
    assert all(abs(a - b) < 0.2 for a, b in zip(radii, [12.5, 20.0])) and len(radii) == 2
    poly = next(e for e in d.modelspace() if e.dxftype() == "LWPOLYLINE")
    xs = [p[0] for p in poly.get_points()]
    assert abs((max(xs) - min(xs)) - 160.0) < 1.0                    # 320 px * 0.5 mm/px


# ------------------------------------------------------------------ fichiers
def test_no_silent_overwrite_and_policies(tmp_path):
    doc = rich_doc()
    p = tmp_path / "x.svg"
    export_to_file(doc, p, "svg")
    with pytest.raises(FileExistsError):
        export_to_file(doc, p, "svg")
    first = p.read_bytes()
    t, _ = export_to_file(doc, p, "svg", policy=ConflictPolicy.ADD_NUMBER)
    assert t.name == "x (1).svg" and p.read_bytes() == first
    t2, _ = export_to_file(doc, p, "svg", policy=ConflictPolicy.ADD_SUFFIX)
    assert t2.name == "x_vector.svg"
    t3, _ = export_to_file(doc, p, "svg", policy=ConflictPolicy.SKIP)
    assert t3 is None
    p.write_text("ancien")
    export_to_file(doc, p, "svg", policy=ConflictPolicy.OVERWRITE)
    assert p.read_text().startswith("<?xml")


def test_failed_dxf_export_leaves_no_partial_file(tmp_path, monkeypatch):
    import vektor.export as ex

    def boom(*a, **k):
        raise RuntimeError("disque plein")

    monkeypatch.setattr(ex, "export_dxf", boom)
    with pytest.raises(RuntimeError):
        export_to_file(rich_doc(), tmp_path / "z.dxf", "dxf")
    assert list(tmp_path.iterdir()) == []


def test_unknown_format_rejected(tmp_path):
    with pytest.raises(ValueError):
        export_to_file(rich_doc(), tmp_path / "a.xyz", "xyz")
