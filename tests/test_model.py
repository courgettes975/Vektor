import math

from vektor.model.document import (ArcShape, CircleShape, Document, EllipseShape, Layer, LineShape, Node, PathShape,
                                   PolylineShape, Shape, Style, SubPath)
from vektor.model.history import History


def sample_doc():
    sp = SubPath((Node((0, 0), None, (5, 0)), Node((10, 10), (10, 5), None), Node((0, 10))), True)
    shapes = [PathShape(subpaths=(sp,)), PolylineShape(points=((0, 0), (5, 5), (9, 1)), closed=False,
                                                       style=Style(None, "#ff0000", 2)),
              LineShape(p0=(1, 1), p1=(4, 4)), CircleShape(c=(5, 5), r=3), EllipseShape(c=(5, 5), rx=4, ry=2, rot=30),
              ArcShape(c=(0, 0), r=5, start=0, sweep=120)]
    return Document(100, 80, [Layer("L1", shapes)])


def test_roundtrip_serialisation():
    d = sample_doc()
    d2 = Document.from_dict(d.to_dict())
    assert d2.to_dict() == d.to_dict()
    assert [s.kind for _, s in d2.all_shapes()] == ["path", "polyline", "line", "circle", "ellipse", "arc"]


def test_commands_roundtrip_and_quadratic():
    cmds = [("M", (0, 0)), ("L", (10, 0)), ("C", (12, 0), (14, 4), (14, 8)), ("Q", (14, 12), (10, 12)), ("Z",)]
    sp = SubPath.from_commands(cmds)
    assert sp.closed and len(sp.nodes) == 4
    ops = [c[0] for c in sp.commands()]
    assert ops[0] == "M" and ops[-1] == "Z" and "C" in ops
    # une quadratique devient une cubique equivalente : milieu identique
    pts = sp.flatten(0.01)
    assert all(math.isfinite(x) and math.isfinite(y) for x, y in pts)


def test_bbox_and_counts():
    d = sample_doc()
    st = d.stats()
    assert st.paths == 6
    assert st.nodes == 3 + 3 + 2 + 1 + 1 + 2
    bb = CircleShape(c=(10, 10), r=5).bbox()
    assert abs(bb[0] - 5) < 0.1 and abs(bb[2] - 15) < 0.1


def test_arc_to_path_endpoints():
    a = ArcShape(c=(0, 0), r=10, start=0, sweep=270)
    sp = a.to_path().subpaths[0]
    assert sp.nodes[0].pos == (10.0, 0.0)
    ex, ey = sp.nodes[-1].pos
    assert abs(ex) < 1e-9 and abs(ey + 10) < 1e-9  # 270 deg : cos=0, sin=-1


def test_circle_path_is_closed_cubic():
    sp = CircleShape(c=(0, 0), r=10).to_path().subpaths[0]
    assert sp.closed and len(sp.nodes) == 4
    pts = sp.flatten(0.01)
    assert max(abs(math.hypot(x, y) - 10) for x, y in pts) < 0.05


def test_snapshot_is_independent():
    d = sample_doc()
    s = d.snapshot()
    s.layers[0].shapes.pop()
    assert d.shape_count() == 6 and s.shape_count() == 5


def test_history_undo_redo():
    d = sample_doc()
    h = History()
    h.reset(d)
    d2 = d.snapshot()
    d2.layers[0].shapes.pop()
    h.push("suppr", d2)
    assert h.can_undo and not h.can_redo
    back = h.undo()
    assert back.shape_count() == 6
    fwd = h.redo()
    assert fwd.shape_count() == 5
    h.undo()
    d3 = d.snapshot()
    d3.layers[0].shapes.clear()
    h.push("vider", d3)           # une nouvelle action coupe le futur
    assert not h.can_redo


def test_shape_from_dict_unknown_kind_raises():
    import pytest
    with pytest.raises(KeyError):
        Shape.from_dict({"kind": "inconnu"})
