import json
import math
import zipfile

import numpy as np
import pytest
from PIL import Image

from vektor.edit import ops
from vektor.imaging.preprocess import PreprocessParams
from vektor.model.document import (CircleShape, Document, Layer, LineShape, Node, PathShape, PolylineShape, Style,
                                   SubPath)
from vektor.pipeline import ScaleInfo
from vektor.project import ProjectError, read_project
from vektor.session import Session
from vektor.vectorize import CancelToken, Cancelled


def tri_path(closed=True):
    return PathShape(subpaths=(SubPath((Node((0, 0)), Node((100, 0)), Node((50, 80))), closed),))


def make_doc():
    return Document(200, 200, [Layer("A", [tri_path(), CircleShape(c=(150, 150), r=20),
                                           LineShape(p0=(10, 190), p1=(190, 190), style=Style(None, "#000", 2))]),
                               Layer("B", [PolylineShape(points=((0, 100), (50, 100)), closed=False,
                                                         style=Style(None, "#f00", 1))])])


def ids(doc):
    return [s.id for _, s in doc.all_shapes()]


def test_delete_and_move_shapes():
    d = make_doc()
    a, b, c, e = ids(d)
    assert ops.delete_shapes(d, [b]) == 1 and d.shape_count() == 3
    ops.move_shapes(d, [a], 10, -5)
    p = d.layers[0].shapes[0]
    assert p.subpaths[0].nodes[0].pos == (10, -5)


def test_node_move_with_handles_and_delete():
    d = make_doc()
    sid = ids(d)[0]
    ops.move_node(d, sid, 0, 1, (120, 10))
    assert d.layers[0].shapes[0].subpaths[0].nodes[1].pos == (120, 10)
    ops.delete_node(d, sid, 0, 2)
    sp = d.layers[0].shapes[0].subpaths[0]
    assert len(sp.nodes) == 2 and not sp.closed            # 2 noeuds : ne peut plus etre ferme
    ops.delete_node(d, sid, 0, 0)
    assert d.find(sid) is None                              # forme vide supprimee


def test_move_node_of_circle_converts_to_path():
    d = make_doc()
    cid = ids(d)[1]
    ops.move_node(d, cid, 0, 0, (175, 150))
    s = d.layers[0].shapes[1]
    assert isinstance(s, PathShape) and len(s.subpaths[0].nodes) == 4


def test_add_node_on_line_and_curve():
    d = make_doc()
    sid = ids(d)[0]
    ops.add_node(d, sid, 0, 0, 0.5)
    nodes = d.layers[0].shapes[0].subpaths[0].nodes
    assert len(nodes) == 4 and nodes[1].pos == (50, 0)
    # courbe : la forme ne change pas (de Casteljau)
    cid = ids(d)[1]
    before = d.layers[0].shapes[1].to_path().subpaths[0].flatten(0.01)
    ops.add_node(d, cid, 0, 1, 0.5)
    after = d.layers[0].shapes[1].subpaths[0].flatten(0.01)
    assert len(d.layers[0].shapes[1].subpaths[0].nodes) == 5
    for x, y in after:
        assert abs(math.hypot(x - 150, y - 150) - 20) < 0.05


def test_add_node_at_point_picks_nearest_segment():
    d = make_doc()
    sid = ids(d)[0]
    ops.add_node_at(d, sid, (50, 3))
    nodes = d.layers[0].shapes[0].subpaths[0].nodes
    assert len(nodes) == 4 and abs(nodes[1].pos[0] - 50) < 1 and nodes[1].pos[1] == pytest.approx(0, abs=1e-6)


def test_close_open_path():
    d = make_doc()
    pid = ids(d)[3]
    ops.close_path(d, pid)                       # polyligne a 2 points : reste ouverte
    assert not d.find(pid)[0].shapes[0].subpaths[0].closed
    tid = ids(d)[0]
    ops.open_path(d, tid)
    assert not d.layers[0].shapes[0].subpaths[0].closed
    ops.close_path(d, tid)
    assert d.layers[0].shapes[0].subpaths[0].closed


def test_merge_joins_touching_open_paths_and_split():
    a = PathShape(subpaths=(SubPath((Node((0, 0)), Node((10, 0))), False),))
    b = PathShape(subpaths=(SubPath((Node((10.5, 0)), Node((10, 10))), False),))
    c = PathShape(subpaths=(SubPath((Node((50, 50)), Node((60, 60))), False),))
    d = Document(100, 100, [Layer("L", [a, b, c])])
    nid = ops.merge_shapes(d, [a.id, b.id, c.id], join_tol=1.0)
    assert nid == a.id and d.shape_count() == 1
    subs = d.layers[0].shapes[0].subpaths
    assert len(subs) == 2 and sorted(len(s.nodes) for s in subs) == [2, 3]   # a+b fusionnes, c reste
    new_ids = ops.split_shape(d, a.id)
    assert len(new_ids) == 2 and d.shape_count() == 2


def test_merge_closes_loop():
    a = PathShape(subpaths=(SubPath((Node((0, 0)), Node((10, 0)), Node((10, 10))), False),))
    b = PathShape(subpaths=(SubPath((Node((10, 10)), Node((0, 10)), Node((0, 0.2))), False),))
    d = Document(100, 100, [Layer("L", [a, b])])
    ops.merge_shapes(d, [a.id, b.id], join_tol=1.0)
    sp = d.layers[0].shapes[0].subpaths[0]
    assert sp.closed and len(sp.nodes) == 4


def test_layer_operations():
    d = make_doc()
    la, lb = d.layers
    ops.rename_layer(d, la.id, "  Renomme ")
    assert d.layers[0].name == "Renomme"
    ops.set_layer_flag(d, la.id, visible=False, locked=True)
    assert not d.layers[0].visible and d.layers[0].locked
    ops.move_layer(d, la.id, +1)
    assert d.layers[1].id == la.id
    nl = ops.add_layer(d, "C")
    ops.move_shapes_to_layer(d, [ids(d)[0]], nl.id)
    assert len(nl.shapes) == 1
    ops.delete_layer(d, lb.id)
    assert lb.id not in [l.id for l in d.layers]


def test_split_layer_by_color():
    shapes = [PathShape(style=Style("#ff0000"), subpaths=(SubPath((Node((0, 0)), Node((1, 0)), Node((1, 1))), True),)),
              PathShape(style=Style("#00ff00"), subpaths=(SubPath((Node((0, 0)), Node((1, 0)), Node((1, 1))), True),)),
              PathShape(style=Style("#FF0000"), subpaths=(SubPath((Node((5, 5)), Node((6, 5)), Node((6, 6))), True),))]
    d = Document(10, 10, [Layer("Tout", shapes)])
    assert ops.split_layer_by_color(d, d.layers[0].id) == 2
    assert sorted(len(l.shapes) for l in d.layers) == [1, 2]


def test_hit_testing():
    d = make_doc()
    a, circ, line, poly = ids(d)
    assert ops.hit_test(d, (50, 30), 2) == a                 # interieur du triangle (rempli)
    assert ops.hit_test(d, (150, 150), 2) == circ            # interieur du cercle
    assert ops.hit_test(d, (100, 190.5), 2) == line          # sur le trait
    assert ops.hit_test(d, (100, 150), 2) is None
    assert ops.hit_test(d, (25, 101), 2) == poly
    d.layers[1].locked = True
    assert ops.hit_test(d, (25, 101), 2) is None             # calque verrouille
    d.layers[0].visible = False
    assert ops.hit_test(d, (50, 30), 2) is None              # calque masque
    d.layers[0].visible = True
    assert ops.shapes_in_rect(d, (0, 0, 120, 100)) == [a]


def test_pick_node_prefers_anchor_over_handle():
    sp = SubPath((Node((0, 0), None, (10, 0)), Node((20, 20), (20, 10), None)), False)
    s = PathShape(subpaths=(sp,))
    assert ops.pick_node(s, (0.5, 0.5), 3) == (0, 0, "pos")
    assert ops.pick_node(s, (10, 0.5), 3) == (0, 0, "out")
    assert ops.pick_node(s, (50, 50), 3) is None


def test_move_handle_mirror():
    sp = SubPath((Node((0, 0), (-10, 0), (10, 0)), Node((50, 0))), False)
    d = Document(100, 100, [Layer("L", [PathShape(subpaths=(sp,))])])
    sid = d.layers[0].shapes[0].id
    ops.move_handle(d, sid, 0, 0, "out", (0, 10), mirror=True)
    n = d.layers[0].shapes[0].subpaths[0].nodes[0]
    assert n.cout == (0, 10) and n.cin == (0, -10)


# ------------------------------------------------------------------ session
@pytest.fixture
def session(tmp_path, refs):
    s = Session()
    p = tmp_path / "logo.png"
    Image.fromarray(refs["logo_color"].rgba).save(p, dpi=(254, 254))
    s.open_path(p)
    s.vec.mode = "color"
    s.vec.max_colors = 4
    return s


def test_session_vectorize_edit_undo_redo(session):
    session.vectorize()
    n0 = session.document.shape_count()
    sid = next(iter(session.document.all_shapes()))[1].id
    session.edit("Supprimer", lambda d: ops.delete_shapes(d, [sid]))
    assert session.document.shape_count() == n0 - 1
    assert session.undo() and session.document.shape_count() == n0
    assert session.redo() and session.document.shape_count() == n0 - 1
    assert session.undo() and not session.undo()         # on ne depasse pas l'etat initial
    assert session.document.shape_count() == n0


def test_session_scale_calibration(session):
    # DPI 254 -> 0.1 mm / px par defaut
    session.set_unit("mm")
    assert session.scale.units_per_px == pytest.approx(0.1, rel=1e-3) and not session.scale.calibrated
    session.calibrate((0, 0), (200, 0), 100.0, "mm")      # 200 px = 100 mm
    assert session.scale.units_per_px == pytest.approx(0.5) and session.scale.calibrated
    session.set_unit("cm")                               # taille physique conservee
    assert session.scale.units_per_px == pytest.approx(0.05)
    session.set_unit("in")
    assert session.scale.units_per_px == pytest.approx(0.5 / 25.4)
    with pytest.raises(ValueError):
        session.calibrate((5, 5), (5, 5), 10, "mm")
    with pytest.raises(ValueError):
        session.calibrate((0, 0), (5, 5), -1, "mm")
    session.vectorize()
    assert session.document.unit == "in" and session.document.calibrated


def test_calibrated_scale_reaches_dxf(refs, tmp_path):
    s = Session()
    s.open_array(refs["circle"].rgba, "cercle.png")
    s.vec.mode = "cad"
    s.calibrate((0, 0), (200, 0), 100.0, "mm")           # 0.5 mm / px
    s.vectorize()
    out, _ = s.export(tmp_path / "x.dxf", "dxf")
    import ezdxf
    d = ezdxf.readfile(str(out))
    circles = [e for e in d.modelspace() if e.dxftype() == "CIRCLE"]
    assert len(circles) == 1 and abs(circles[0].dxf.radius - 45.0) < 0.6      # 90 px de rayon * 0.5


def test_vectorize_cancel_keeps_previous_document(session):
    session.vectorize()
    before = session.document
    tok = CancelToken()
    tok.cancel()
    with pytest.raises(Cancelled):
        session.vectorize(token=tok)
    assert session.document is before


def test_export_without_vectorization_errors(session, tmp_path):
    with pytest.raises(RuntimeError):
        session.export(tmp_path / "a.svg", "svg")


def test_transform_changes_working_image(session):
    from vektor.imaging.transform import ImageTransform
    session.transform = ImageTransform(rotation=90)
    assert session.working_image().shape[:2] == (400, 300)
    session.vectorize()
    assert session.document.width == 300 and session.document.height == 400


# ------------------------------------------------------------------ projet
def test_project_roundtrip_preserves_everything(session, tmp_path):
    from vektor.imaging.transform import ImageTransform
    session.transform = ImageTransform(crop=(0, 0, 300, 250))
    session.pre = PreprocessParams(brightness=10, remove_background=True)
    session.preset_name = "LOGO"
    session.calibrate((0, 0), (100, 0), 25.0, "mm")
    session.vectorize()
    sid = next(iter(session.document.all_shapes()))[1].id
    session.edit("move", lambda d: ops.move_shapes(d, [sid], 7, 7))
    session.export_settings = {"dxf": {"version": "R2018"}}
    p = tmp_path / "ma sauvegarde é.vektor"
    session.save_project(p)
    s2 = Session()
    s2.load_project(p)
    assert s2.document.to_dict() == session.document.to_dict()
    assert s2.transform == session.transform and s2.pre == session.pre and s2.vec == session.vec
    assert s2.scale == session.scale and s2.preset_name == "LOGO"
    assert s2.export_settings == {"dxf": {"version": "R2018"}}
    assert (s2.source == session.source).all()
    s2.vectorize()                                           # le projet restaure est directement rejouable
    assert s2.document.shape_count() > 0


def test_project_atomic_and_corruption(session, tmp_path):
    p = tmp_path / "p.vektor"
    session.save_project(p)
    good = p.read_bytes()
    session.save_project(p)                                  # reecriture sans fichier temporaire residuel
    assert [f.name for f in tmp_path.iterdir() if f.suffix == ".part"] == []
    bad = tmp_path / "bad.vektor"
    bad.write_bytes(good[: len(good) // 2])
    with pytest.raises(ProjectError):
        read_project(bad)
    notzip = tmp_path / "x.vektor"
    notzip.write_text("pas un zip")
    with pytest.raises(ProjectError):
        read_project(notzip)
    other = tmp_path / "o.vektor"
    with zipfile.ZipFile(other, "w") as z:
        z.writestr("manifest.json", json.dumps({"format": "autre"}))
    with pytest.raises(ProjectError):
        read_project(other)
    future = tmp_path / "f.vektor"
    with zipfile.ZipFile(future, "w") as z:
        z.writestr("manifest.json", json.dumps({"format": "vektor-project", "version": 99, "source": "s.png"}))
    with pytest.raises(ProjectError):
        read_project(future)
