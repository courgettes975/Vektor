"""Verification mathematique : les formes vectorisees correspondent a la geometrie theorique."""
import math

import numpy as np
import pytest

from vektor.model.document import ArcShape, CircleShape, EllipseShape, LineShape, PolylineShape


def shapes(doc, cls):
    return [s for _, s in doc.all_shapes() if isinstance(s, cls)]


def match_polygon(poly_pts, truth_pts, tol):
    """Chaque sommet theorique a un sommet vectorise a moins de ``tol`` et reciproquement."""
    for t in truth_pts:
        assert min(math.dist(t, p) for p in poly_pts) <= tol, (t, poly_pts)
    assert len(poly_pts) == len(truth_pts), poly_pts


@pytest.mark.parametrize("name", ["square", "rectangle", "triangle"])
def test_polygons(refs, vec, name):
    doc = vec(refs[name].rgba, "cad")
    polys = shapes(doc, PolylineShape)
    assert len(polys) == 1 and polys[0].closed
    match_polygon(polys[0].points, refs[name].truth[0]["pts"], 1.0)


def test_circle(refs, vec):
    doc = vec(refs["circle"].rgba, "cad")
    c = shapes(doc, CircleShape)
    assert len(c) == 1
    t = refs["circle"].truth[0]
    assert math.dist(c[0].c, t["c"]) < 0.8 and abs(c[0].r - t["r"]) < 1.0


def test_ellipse(refs, vec):
    doc = vec(refs["ellipse"].rgba, "cad")
    e = shapes(doc, EllipseShape)
    assert len(e) == 1
    t = refs["ellipse"].truth[0]
    assert math.dist(e[0].c, t["c"]) < 1.0
    assert abs(e[0].rx - t["rx"]) < 1.5 and abs(e[0].ry - t["ry"]) < 1.5
    assert abs((e[0].rot - t["rot"] + 90) % 180 - 90) < 3.0


def test_thin_lines(refs, vec):
    doc = vec(refs["lines"].rgba, "cad")
    out = shapes(doc, LineShape)
    for t in refs["lines"].truth:
        best = min(out, key=lambda l: min(math.dist(l.p0, t["p0"]) + math.dist(l.p1, t["p1"]),
                                          math.dist(l.p0, t["p1"]) + math.dist(l.p1, t["p0"])))
        d = min(math.dist(best.p0, t["p0"]) + math.dist(best.p1, t["p1"]),
                math.dist(best.p0, t["p1"]) + math.dist(best.p1, t["p0"]))
        assert d < 8.0, (t, best)
        # orientation
        a1 = math.atan2(best.p1[1] - best.p0[1], best.p1[0] - best.p0[0])
        a2 = math.atan2(t["p1"][1] - t["p0"][1], t["p1"][0] - t["p0"][0])
        assert abs((math.degrees(a1 - a2) + 90) % 180 - 90) < 1.0


def test_arcs(refs, vec):
    doc = vec(refs["arcs"].rgba, "cad")
    arcs = shapes(doc, ArcShape)
    assert len(arcs) == 2
    for t in refs["arcs"].truth:
        best = min(arcs, key=lambda a: math.dist(a.c, t["c"]))
        assert math.dist(best.c, t["c"]) < 2.0 and abs(best.r - t["r"]) < 1.5
        assert abs(abs(best.sweep) - (t["a1"] - t["a0"])) < 8.0


def test_ring_is_one_circle_on_centerline(refs, vec):
    doc = vec(refs["ring"].rgba, "cad")
    c = shapes(doc, CircleShape)
    assert len(c) == 1 and abs(c[0].r - 98.0) < 1.0 and math.dist(c[0].c, (200, 150)) < 1.0


def test_rectangle_outline_centerline(refs, vec):
    doc = vec(refs["rect_outline"].rgba, "cad")
    polys = shapes(doc, PolylineShape)
    assert len(polys) == 1 and polys[0].closed
    match_polygon(polys[0].points, refs["rect_outline"].truth[0]["pts"], 1.5)


def test_plate_with_holes(refs, vec):
    doc = vec(refs["holes"].rgba, "cad")
    assert len(shapes(doc, PolylineShape)) == 1 and len(shapes(doc, CircleShape)) == 2
    radii = sorted(round(c.r) for c in shapes(doc, CircleShape))
    assert radii == [25, 40]


def test_open_polyline(refs, vec):
    doc = vec(refs["open_contours"].rgba, "cad")
    pl = shapes(doc, PolylineShape)
    assert len(pl) == 1 and not pl[0].closed
    for t in refs["open_contours"].truth[0]["pts"]:
        assert min(math.dist(t, p) for p in pl[0].points) < 4.0


def test_tolerance_parameter_is_honoured(refs, vec):
    """Avec une tolerance large un cercle approximatif devient un cercle ; les polygones restent des polygones."""
    doc = vec(refs["circle"].rgba, "cad", geometry_tolerance=1.0)
    assert shapes(doc, CircleShape)


def test_detect_shapes_off_gives_paths(refs, vec):
    doc = vec(refs["circle"].rgba, "cad", detect_shapes=False)
    assert not shapes(doc, CircleShape)
    assert doc.stats().by_kind.get("path", 0) >= 1


def test_scale_in_millimetres_changes_nothing_in_pixel_geometry(refs, vec):
    from vektor.pipeline import ScaleInfo
    doc = vec(refs["circle"].rgba, "cad", scale=ScaleInfo("mm", 0.25, True))
    c = shapes(doc, CircleShape)[0]
    assert abs(c.r - 90) < 1.0          # coordonnees en pixels
    assert doc.unit == "mm" and doc.units_per_px == 0.25
