"""Tests de l'interface (Qt hors ecran) : import, vectorisation asynchrone, edition a la souris, undo/redo, calques."""
import time

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("PySide6")
from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl  # noqa: E402
from PySide6.QtGui import QDropEvent, QGuiApplication, QImage  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from vektor.edit import ops  # noqa: E402
from vektor.paths import resolve_paths  # noqa: E402
from vektor.presets import PresetStore  # noqa: E402
from vektor.settings import Settings  # noqa: E402
from vektor.ui.canvas import TOOL_CALIBRATE, TOOL_NODE, VIEW_COMPARE, VIEW_VECTOR  # noqa: E402
from vektor.ui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def win(qapp, refs, tmp_path):
    paths = resolve_paths()
    w = MainWindow(paths, Settings(paths.config / "settings.json"), PresetStore(paths.presets))
    w.resize(1400, 850)
    w.show()
    img = tmp_path / "ré logo.png"
    Image.fromarray(refs["logo_color"].rgba).save(img)
    w.open_path(img)
    yield w
    w.session.dirty = False
    w.close()


def wait(win, timeout=60):
    t = time.time()
    while win._vec_thread is not None and time.time() - t < timeout:
        QApplication.processEvents()
        time.sleep(0.01)
    QApplication.processEvents()
    assert win._vec_thread is None


def vectorize(win, mode="bw"):
    win.session.vec.mode = mode
    win.run_vectorization()
    wait(win)


def scene_click(win, x, y):
    c = win.canvas
    QTest.mouseClick(c.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, c.mapFromScene(QPointF(x, y)))


def drag(win, a, b):
    c = win.canvas
    vp = c.viewport()
    pa, pb = c.mapFromScene(QPointF(*a)), c.mapFromScene(QPointF(*b))
    QTest.mousePress(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pa)
    QTest.mouseMove(vp, (pa + pb) / 2)
    QTest.mouseMove(vp, pb)
    QTest.mouseRelease(vp, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pb)


def shape_by_id(win, sid):
    layer, i = win.session.document.find(sid)
    return layer.shapes[i]


def test_open_image_shows_info(win):
    assert win.session.has_image and "ré logo.png" in win.info.image_box.text()
    assert "400 x 300" in win.info.image_box.text()
    assert not win.btn_export["svg"].isEnabled()


def test_async_vectorization_updates_everything(win):
    vectorize(win, "color")
    s = win.session
    assert s.document is not None and s.document.shape_count() >= 3
    assert win.btn_export["dxf"].isEnabled() and win.btn_export["svg"].isEnabled()
    assert "Paths" in win.info.stats_box.text() and "Reduction" in win.info.stats_box.text()
    assert win.layers.list.count() == len(s.document.layers)
    assert win.tabs.currentIndex() == 2


def test_cancel_does_not_touch_project(win):
    vectorize(win, "bw")
    before = win.session.document
    n_before = before.shape_count()
    big = np.full((2500, 3500, 4), 255, np.uint8)
    rng = np.random.default_rng(1)
    for _ in range(300):
        x, y = rng.integers(0, 3400), rng.integers(0, 2400)
        big[y:y + 60, x:x + 60] = (rng.integers(0, 255), 0, 0, 255)
    sess = win.session
    sess.vec.mode = "color"
    sess.vec.max_colors = 16
    sess.open_array(big, "gros.png")
    # open_array vide le document : on teste donc l'annulation sur l'image chargee
    sess.document = before
    win.run_vectorization()
    time.sleep(0.2)
    win.cancel_vectorization()
    wait(win)
    assert sess.document is before and sess.document.shape_count() == n_before   # aucun changement
    assert "Annule" in win.progress_label.text() or "Termine" in win.progress_label.text()


def test_select_and_drag_shape_with_undo(win):
    vectorize(win, "bw")
    win.canvas.fit()
    win.canvas.set_view_mode(VIEW_VECTOR)
    shape = win.session.document.layers[0].shapes[0]
    x0, y0, x1, y1 = shape.bbox()
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    cand = next(p for p in ((cx, cy), (x0 + 5, cy), (cx, y0 + 5)) if ops.hit_shape(shape, p, 2))
    scene_click(win, *cand)
    assert win.canvas.selected_ids == [shape.id]
    before = shape.bbox()
    drag(win, cand, (cand[0] + 30, cand[1] + 20))
    after = shape_by_id(win, shape.id).bbox()
    assert abs((after[0] - before[0]) - 30) < 3 and abs((after[1] - before[1]) - 20) < 3
    assert win.session.history.can_undo
    win.undo()
    assert abs(shape_by_id(win, shape.id).bbox()[0] - before[0]) < 1e-6
    win.redo()
    assert abs(shape_by_id(win, shape.id).bbox()[0] - after[0]) < 1e-6


def test_delete_with_keyboard_and_undo(win):
    vectorize(win, "bw")
    n = win.session.document.shape_count()
    win.canvas.select([win.session.document.layers[0].shapes[0].id])
    win.canvas.setFocus()
    QTest.keyClick(win.canvas, Qt.Key.Key_Delete)
    assert win.session.document.shape_count() == n - 1
    win.undo()
    assert win.session.document.shape_count() == n


def test_rubber_band_selection(win):
    vectorize(win, "color")
    win.canvas.fit()
    win.canvas.set_view_mode(VIEW_VECTOR)
    drag(win, (-20, -20), (430, 330))
    assert len(win.canvas.selected_ids) >= 3


def test_node_editing_move_and_delete(win):
    vectorize(win, "bw")
    win.canvas.fit()
    win.canvas.set_view_mode(VIEW_VECTOR)
    win.set_tool(TOOL_NODE)
    shape = win.session.document.layers[0].shapes[0]
    win.canvas.select([shape.id])
    sp = shape.to_path().subpaths[0]
    n0 = len(sp.nodes)
    target = sp.nodes[0].pos
    drag(win, target, (target[0] + 25, target[1] + 10))
    cur = shape_by_id(win, shape.id).to_path().subpaths[0]
    assert abs(cur.nodes[0].pos[0] - target[0] - 25) < 3 and abs(cur.nodes[0].pos[1] - target[1] - 10) < 3
    assert len(cur.nodes) == n0
    win.undo()
    assert abs(shape_by_id(win, shape.id).to_path().subpaths[0].nodes[0].pos[0] - target[0]) < 1e-6
    win.canvas._node = (shape.id, 0, 0, "pos")
    win.canvas.delete_selection()
    assert len(shape_by_id(win, shape.id).to_path().subpaths[0].nodes) == n0 - 1
    win.undo()
    assert len(shape_by_id(win, shape.id).to_path().subpaths[0].nodes) == n0


def test_double_click_adds_node(win):
    vectorize(win, "bw")
    win.canvas.fit()
    win.canvas.set_view_mode(VIEW_VECTOR)
    win.set_tool(TOOL_NODE)
    shape = win.session.document.layers[0].shapes[0]
    win.canvas.select([shape.id])
    sp = shape.to_path().subpaths[0]
    n0 = len(sp.nodes)
    a, b = sp.nodes[0].pos, sp.nodes[1].pos
    if sp.is_line(sp.nodes[0], sp.nodes[1]):
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    else:
        from vektor.model.document import flatten_cubic
        pts = flatten_cubic(a, sp.nodes[0].cout or a, sp.nodes[1].cin or b, b, 0.1)
        mid = pts[len(pts) // 2]
    QTest.mouseDClick(win.canvas.viewport(), Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier,
                      win.canvas.mapFromScene(QPointF(*mid)))
    assert len(shape_by_id(win, shape.id).to_path().subpaths[0].nodes) == n0 + 1


def test_compare_slider_drag(win):
    vectorize(win, "bw")
    win.canvas.fit()
    win.tabs.setCurrentIndex(4)
    c = win.canvas
    assert c.view_mode == VIEW_COMPARE
    x0 = c.slider_x
    drag(win, (x0, 150), (x0 + 80, 150))
    assert abs(c.slider_x - (x0 + 80)) < 4
    assert c.vector_item.clip_x == pytest.approx(c.slider_x)


def test_zoom_fit_and_100(win):
    c = win.canvas
    c.fit()
    z = c.transform().m11()
    c.zoom_100()
    assert c.transform().m11() == pytest.approx(1.0)
    c.zoom_by(2.0)
    assert c.transform().m11() == pytest.approx(2.0)
    c.fit()
    assert c.transform().m11() == pytest.approx(z, rel=1e-3)


def test_layers_panel_actions(win):
    vectorize(win, "color")
    s = win.session
    n = len(s.document.layers)
    lid = s.document.layers[1].id
    win.layers.visibilityChanged.emit(lid, False)
    assert not s.document.get_layer(lid).visible
    win.layers.lockToggled.emit(lid)
    assert s.document.get_layer(lid).locked
    win.layers.renamed.emit(lid, "Rouge")
    assert s.document.get_layer(lid).name == "Rouge"
    win.layers.moveRequested.emit(lid, +1)
    assert s.document.layers[2].id == lid
    win.layers.addRequested.emit()
    assert len(s.document.layers) == n + 1
    win.layers.deleteRequested.emit(lid)
    assert s.document.get_layer(lid) is None
    for _ in range(6):
        win.undo()
    assert len(s.document.layers) == n


def test_calibration_tool_sets_scale(win, monkeypatch):
    from PySide6.QtWidgets import QDialog
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Accepted)   # valeurs par defaut : 100 mm
    win.canvas.set_tool(TOOL_CALIBRATE)
    win.canvas.fit()
    scene_click(win, 50, 50)
    scene_click(win, 250, 50)
    sc = win.session.scale
    assert sc.calibrated and sc.unit == "mm" and abs(sc.units_per_px - 0.5) < 0.01       # 200 px = 100 mm
    assert "etalonnee" in win.params.scale_label.text()


def test_drop_file_opens_image(win, tmp_path, refs):
    p = tmp_path / "déposé.png"
    Image.fromarray(refs["circle"].rgba).save(p)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(p))])
    ev = QDropEvent(QPointF(10, 10), Qt.DropAction.CopyAction, mime, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    win.dropEvent(ev)
    assert win.session.name == "déposé.png"


def test_paste_from_clipboard(win):
    img = QImage(64, 48, QImage.Format.Format_RGB32)
    img.fill(0xFF336699)
    QGuiApplication.clipboard().setImage(img)
    win.paste_image()
    assert win.session.info.width == 64 and win.session.info.height == 48
    assert tuple(win.session.source[0, 0][:3]) == (0x33, 0x66, 0x99)


def test_preset_apply_and_user_preset(win, monkeypatch):
    win._apply_preset("DESSIN TECHNIQUE")
    assert win.session.vec.mode == "cad"
    assert win.params.mode_combo.currentData() == "cad"
    win.session.vec.simplification = 77
    from PySide6.QtWidgets import QInputDialog
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: ("Mon réglage", True))
    win.save_preset()
    assert win.store.get("Mon réglage").vec["simplification"] == 77
    win._apply_preset("LOGO")
    assert win.session.vec.mode == "logo"
    win._apply_preset("Mon réglage")
    assert win.session.vec.simplification == 77


def test_param_widgets_drive_session(win):
    win.params.mode_combo.setCurrentIndex(win.params.mode_combo.findData("color"))
    assert win.session.vec.mode == "color"
    row = dict(win.params._vec_widgets)["simplification"]
    row.spin.setValue(60)
    assert win.session.vec.simplification == 60
    assert "60" in win.params.simpl_label.text()
    pre_row = dict(win.params._pre_widgets)["brightness"]
    pre_row.slider.setValue(25)
    assert win.session.pre.brightness == 25
    win._start_preview()
    t = time.time()
    while win._prev_thread is not None and win._prev_thread.isRunning() and time.time() - t < 20:
        QApplication.processEvents()
    QApplication.processEvents()


def test_unit_and_rotation_controls(win):
    vectorize(win, "bw")
    win.change_unit("mm")
    assert win.session.scale.unit == "mm" and "mm" in win.params.scale_label.text()
    win.rotate_image(90)
    assert win.session.document is None and win.session.working_image().shape[:2] == (400, 300)
    win.reset_transform()
    assert win.session.working_image().shape[:2] == (300, 400)


def test_save_and_open_project_via_window(win, tmp_path, monkeypatch):
    vectorize(win, "bw")
    from PySide6.QtWidgets import QFileDialog
    target = tmp_path / "proj.vektor"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, **k: (str(target), ""))
    win.save_project(True)
    assert target.exists() and not win.session.dirty
    n = win.session.document.shape_count()
    win.session.document = None
    win.open_path(target)
    assert win.session.document is not None and win.session.document.shape_count() == n


def test_plugins_menu_and_tool_run(win, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QInputDialog, QMessageBox
    from vektor.plugins import list_tools, load_builtin_plugins
    load_builtin_plugins()
    win2 = type(win)(win.paths, win.settings, win.store)
    labels = [a.text() for top in win2.menuBar().actions() if top.menu() for a in top.menu().actions()]
    assert any("Texte vers vecteur" in t for t in labels) and any("OCR" in t for t in labels)
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: None)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: ("", ""))
    answers = iter([("Test", True), ("40", True)])
    monkeypatch.setattr(QInputDialog, "getText", lambda *a, **k: next(answers))
    tool = next(t for t in list_tools() if t.name == "text_to_vector")
    win.run_tool(tool)
    assert any(l.name == "Texte" for l in win.session.document.layers)
    win2.session.dirty = False
    win2.close()
