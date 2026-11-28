import math
import re
import xml.etree.ElementTree as ET

import ezdxf
import numpy as np
import pytest

from vektor.export import export_to_file
from vektor.geometry.cadclean import merge_dashes, snap_junctions
from vektor.model.document import LineShape, PolylineShape, Style
from vektor.pipeline import ScaleInfo
from vektor.testing.refimages import GENERATORS, dashed, dimension, junctions

for _f in (junctions, dashed, dimension):
    GENERATORS[_f.__name__] = _f


def lines_of(doc, layer=None):
    return [s for l, s in doc.all_shapes() if isinstance(s, LineShape) and (layer is None or l.name == layer)]


# ------------------------------------------------------------------ jonctions
def test_snap_unit_tee_and_corner():
    shapes = [LineShape(p0=(0, 0), p1=(100, 0)), LineShape(p0=(50, 20), p1=(50, 3)),         # T : 3 px trop court
              LineShape(p0=(0, 50), p1=(40, 50)), LineShape(p0=(43, 80), p1=(43, 45))]       # L : se croisent apres l'extremite
    out, n = snap_junctions(shapes, 8.0)
    assert n >= 2
    assert out[1].p1 == pytest.approx((50, 0), abs=1e-6)
    assert out[2].p1 == pytest.approx((43, 50), abs=1e-6)
    assert out[3].p1 == pytest.approx((43, 50), abs=1e-6)


def test_snap_does_not_touch_far_or_parallel_lines():
    shapes = [LineShape(p0=(0, 0), p1=(100, 0)), LineShape(p0=(50, 40), p1=(50, 20)),          # trop loin
              LineShape(p0=(0, 10), p1=(60, 10))]                                                # parallele
    out, n = snap_junctions(shapes, 8.0)
    assert n == 0 and out == shapes


def test_snap_on_real_drawing(refs):
    from tests.conftest import vectorize
    doc = vectorize(GENERATORS["junctions"]().rgba, "cad")
    lines = lines_of(doc)
    bar = next(l for l in lines if abs(l.p0[1] - l.p1[1]) < 1 and abs(l.p0[0] - l.p1[0]) > 200)
    post = next(l for l in lines if abs(l.p0[0] - l.p1[0]) < 1 and max(l.p0[1], l.p1[1]) > 200)
    top = min(post.p0, post.p1, key=lambda p: p[1])
    assert abs(top[1] - bar.p0[1]) < 0.5                       # le montant se termine exactement sur la barre
    ell = [s for _, s in doc.all_shapes() if isinstance(s, PolylineShape)]
    assert len(ell) == 1 and len(ell[0].points) == 3
    corner = ell[0].points[1]
    assert math.dist(corner, (60.5, 240.5)) < 1.5


# ------------------------------------------------------------------ pointilles
def test_merge_dashes_unit():
    dashes = [LineShape(p0=(20 + 30 * i, 5), p1=(40 + 30 * i, 5)) for i in range(6)]
    solid = LineShape(p0=(0, 50), p1=(300, 50))
    out, n = merge_dashes(dashes + [solid], 0.75)
    assert n == 1 and len(out) == 2
    d = next(s for s in out if s.style.dash)
    assert d.p0 == pytest.approx((20, 5), abs=1e-6) and d.p1 == pytest.approx((190, 5), abs=1e-6)
    assert d.style.dash == pytest.approx((20, 10))


def test_irregular_segments_are_not_merged():
    pts = [0, 15, 40, 90, 95, 200]
    shapes = [LineShape(p0=(a, 0), p1=(b, 0)) for a, b in zip(pts[::2], pts[1::2])]
    out, n = merge_dashes(shapes, 0.75)
    assert n == 0


def test_dashed_line_detected_in_image_and_exported(tmp_path):
    from tests.conftest import vectorize
    doc = vectorize(GENERATORS["dashed"]().rgba, "cad", scale=ScaleInfo("mm", 0.5, True))
    dashed_lines = [l for l in lines_of(doc) if l.style.dash]
    solid = [l for l in lines_of(doc) if not l.style.dash]
    assert len(dashed_lines) == 1 and len(solid) == 1
    d = dashed_lines[0]
    assert abs(d.style.dash[0] - 20) < 3 and abs(d.style.dash[1] - 10) < 3
    assert abs(min(d.p0[0], d.p1[0]) - 20) < 2 and abs(max(d.p0[0], d.p1[0]) - 370) < 2
    # SVG : stroke-dasharray ; DXF : type de ligne personnalise ; PDF : lisible
    svg = export_to_file(doc, tmp_path / "d.svg", "svg")[0].read_text(encoding="utf-8")
    assert "stroke-dasharray" in svg
    ET.fromstring(svg)
    dxf = ezdxf.readfile(str(export_to_file(doc, tmp_path / "d.dxf", "dxf")[0]))
    assert not dxf.audit().errors
    lt = [e.dxf.linetype for e in dxf.modelspace() if e.dxftype() == "LINE"]
    custom = [n for n in lt if n.startswith("VK_")]
    assert len(custom) == 1
    export_to_file(doc, tmp_path / "d.pdf", "pdf")


# ------------------------------------------------------------------ cotes
def test_dimension_line_with_arrows_goes_to_cotes_layer():
    from tests.conftest import vectorize
    doc = vectorize(GENERATORS["dimension"]().rgba, "cad", scale=ScaleInfo("mm", 0.5, True))
    names = [l.name for l in doc.layers]
    assert "Cotes" in names
    dims = doc.meta["dimensions"]
    assert len(dims) == 1
    assert abs(dims[0]["length_px"] - 280) < 9
    assert abs(dims[0]["length"] - 140) < 5 and dims[0]["unit"] == "mm"
    cotes = next(l for l in doc.layers if l.name == "Cotes")
    assert sum(isinstance(s, PolylineShape) and s.closed and len(s.points) == 3 for s in cotes.shapes) == 2   # 2 fleches
    assert sum(isinstance(s, LineShape) for s in cotes.shapes) == 1


def test_dimension_detection_can_be_disabled():
    from tests.conftest import vectorize
    doc = vectorize(GENERATORS["dimension"]().rgba, "cad", detect_dimensions=False)
    assert "Cotes" not in [l.name for l in doc.layers] and "dimensions" not in doc.meta


def test_plain_drawings_have_no_false_dimensions(refs):
    from tests.conftest import vectorize
    for n in ("lines", "rect_outline", "holes", "arcs", "open_contours", "junctions"):
        doc = vectorize(GENERATORS[n]().rgba if n in GENERATORS else refs[n].rgba, "cad")
        assert "Cotes" not in [l.name for l in doc.layers], n
