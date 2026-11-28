import io
import re
import xml.etree.ElementTree as ET

import ezdxf
import pypdf

from vektor.export import DxfOptions, PdfOptions, SvgOptions, export_to_file
from vektor.export.dxf import build_entities, entity_stats
from vektor.export.svg import document_to_svg
from vektor.model.document import (CircleShape, Document, Gradient, Layer, Node, PathShape, Shape, Style, SubPath)

GRAD = Gradient(0, 0, 100, 0, ((0.0, "#ff0000"), (1.0, "#0000ff")))


def grad_doc():
    sq = SubPath((Node((0, 0)), Node((100, 0)), Node((100, 50)), Node((0, 50))), True)
    hole = SubPath((Node((30, 10)), Node((60, 10)), Node((60, 40)), Node((30, 40))), True)
    shapes = [PathShape(subpaths=(sq, hole), style=Style("#ff0000", None, gradient=GRAD)),
              CircleShape(c=(150, 25), r=20, style=Style("#00ff00", "#000000"))]
    return Document(200, 60, [Layer("A", shapes)], "mm", 1.0, True)


def test_gradient_roundtrip_and_follows_shape():
    d = grad_doc()
    d2 = Document.from_dict(d.to_dict())
    assert d2.layers[0].shapes[0].style.gradient == GRAD
    moved = d.layers[0].shapes[0].translated(10, 5)
    assert (moved.style.gradient.x0, moved.style.gradient.y0) == (10, 5)
    sc = d.layers[0].shapes[0].scaled(2.0)
    assert sc.style.gradient.x1 == 200


def test_svg_gradient_defs():
    root = ET.fromstring(document_to_svg(grad_doc(), SvgOptions(optimize=False)))
    ns = {"s": "http://www.w3.org/2000/svg"}
    lg = root.findall(".//s:linearGradient", ns)
    assert len(lg) == 1 and len(lg[0].findall("s:stop", ns)) == 2
    gid = lg[0].get("id")
    assert any(p.get("fill") == f"url(#{gid})" for p in root.findall(".//s:path", ns))
    ET.fromstring(document_to_svg(grad_doc(), SvgOptions(optimize=True)))


def test_pdf_gradient_is_vector_shading(tmp_path):
    out, _ = export_to_file(grad_doc(), tmp_path / "g.pdf", "pdf", PdfOptions())
    page = pypdf.PdfReader(str(out)).pages[0]
    assert len(page.images) == 0
    assert "/Shading" in str(page["/Resources"]) or "/Pattern" in str(page["/Resources"]) or " sh" in page.get_contents().get_data().decode("latin-1")


def test_dxf_hatch_solid_and_gradient(tmp_path):
    doc = grad_doc()
    ents = build_entities(doc, DxfOptions(hatch=True))
    assert entity_stats(ents)["HATCH"] == 2
    out, info = export_to_file(doc, tmp_path / "h.dxf", "dxf", DxfOptions(hatch=True))
    d = ezdxf.readfile(str(out))
    assert not d.audit().errors
    hatches = [e for e in d.modelspace() if e.dxftype() == "HATCH"]
    assert len(hatches) == 2
    grad = next(h for h in hatches if h.has_gradient_data) if any(h.has_gradient_data for h in hatches) else None
    assert grad is not None
    assert len(next(h for h in hatches if len(h.paths) == 2).paths) == 2      # contour + trou
    assert info["HATCH"] == 2


def test_dxf_hatch_off_by_default_and_ignored_in_r12(tmp_path):
    assert entity_stats(build_entities(grad_doc(), DxfOptions()))["HATCH"] == 0
    assert entity_stats(build_entities(grad_doc(), DxfOptions(version="R12", hatch=True)))["HATCH"] == 0


def test_set_and_clear_gradient_op():
    from vektor.edit import ops
    d = grad_doc()
    sid = d.layers[0].shapes[1].id          # le cercle (fill vert)
    assert ops.set_gradient(d, [sid], "#ff0000", "#0000ff", 90.0) == 1
    g = d.layers[0].shapes[1].style.gradient
    assert g.x0 == g.x1 or abs(g.x0 - g.x1) < 1e-9
    assert (g.y0, g.y1) == (5.0, 45.0)      # haut -> bas sur la boite du cercle (150,25) r=20
    assert ops.clear_gradient(d, [sid]) == 1 and d.layers[0].shapes[1].style.gradient is None
