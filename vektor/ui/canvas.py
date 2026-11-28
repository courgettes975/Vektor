"""Zone de visualisation et d'edition : image, vecteurs, noeuds, comparaison, outils."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QImage, QLinearGradient, QKeyEvent, QMouseEvent, QPainter, QPainterPath, QPen, QPixmap,
                           QWheelEvent)
from PySide6.QtWidgets import QGraphicsItem, QGraphicsPixmapItem, QGraphicsScene, QGraphicsView

from ..edit import ops
from ..model.document import Document, Shape
from ..session import Session

VIEW_ORIGINAL, VIEW_PROCESSED, VIEW_VECTOR, VIEW_OVERLAY, VIEW_COMPARE = "original", "processed", "vector", "overlay", "compare"
TOOL_HAND, TOOL_SELECT, TOOL_NODE, TOOL_CALIBRATE, TOOL_CROP, TOOL_PERSPECTIVE = (
    "hand", "select", "node", "calibrate", "crop", "perspective")

C_LINE = QColor(0, 140, 255)       # segments droits
C_CURVE = QColor(255, 140, 0)      # segments courbes
C_HANDLE = QColor(150, 150, 150)   # tiges de poignees
C_CTRL = QColor(230, 120, 0)       # points de controle Bezier
C_CORNER = QColor(220, 30, 30)     # noeud d'angle
C_SMOOTH = QColor(30, 170, 60)     # noeud lisse
C_CUSP = QColor(150, 60, 200)      # noeud anguleux avec poignees
C_CLOSED = QColor(0, 180, 180)     # marque de contour ferme
C_SEL = QColor(30, 110, 255)


def ndarray_to_qimage(rgba: np.ndarray) -> QImage:
    rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
    h, w = rgba.shape[:2]
    return QImage(rgba.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()


def shape_to_qpath(s: Shape) -> QPainterPath:
    p = QPainterPath()
    p.setFillRule(Qt.FillRule.OddEvenFill if s.style.fill_rule == "evenodd" else Qt.FillRule.WindingFill)
    for sp in s.to_path().subpaths:
        for cmd in sp.commands():
            op = cmd[0]
            if op == "M":
                p.moveTo(*cmd[1])
            elif op == "L":
                p.lineTo(*cmd[1])
            elif op == "C":
                p.cubicTo(QPointF(*cmd[1]), QPointF(*cmd[2]), QPointF(*cmd[3]))
            else:
                p.closeSubpath()
    return p


class VectorItem(QGraphicsItem):
    """Dessine tout le document (formes, selection, noeuds) en un seul element graphique."""

    def __init__(self) -> None:
        super().__init__()
        self.doc: Optional[Document] = None
        self.show_nodes = False
        self.selected: set[str] = set()
        self.node_sel: Optional[tuple[str, int, int, str]] = None
        self.node_tool = False
        self.white_bg = True
        self.alpha = 1.0
        self.clip_x: Optional[float] = None
        self.zoom = 1.0
        self.drag_offset = (0.0, 0.0)
        self._cache: dict[str, tuple[Shape, QPainterPath, QRectF]] = {}
        self.setZValue(1)

    def set_document(self, doc: Optional[Document]) -> None:
        self.prepareGeometryChange()
        self.doc = doc
        if doc is None:
            self._cache.clear()
        else:
            live = {s.id for _, s in doc.all_shapes()}
            for k in [k for k in self._cache if k not in live]:
                del self._cache[k]
        self.update()

    def boundingRect(self) -> QRectF:
        if self.doc is None:
            return QRectF()
        return QRectF(-5, -5, self.doc.width + 10, self.doc.height + 10)

    def _entry(self, s: Shape) -> tuple[QPainterPath, QRectF]:
        c = self._cache.get(s.id)
        if c is None or c[0] is not s:
            p = shape_to_qpath(s)
            c = (s, p, p.boundingRect())
            self._cache[s.id] = c
        return c[1], c[2]

    def paint(self, painter: QPainter, option, widget=None) -> None:
        if self.doc is None:
            return
        doc = self.doc
        exposed = option.exposedRect
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.save()
        if self.clip_x is not None:
            painter.setClipRect(QRectF(self.clip_x, -5, doc.width + 10, doc.height + 10))
        if self.white_bg:
            painter.fillRect(QRectF(0, 0, doc.width, doc.height), QColor("white"))
        painter.setOpacity(self.alpha)
        minw = 1.0 / max(self.zoom, 1e-6)
        dx, dy = self.drag_offset
        for layer in doc.layers:
            if not layer.visible:
                continue
            for s in layer.shapes:
                path, br = self._entry(s)
                moved = s.id in self.selected and (dx or dy)
                if moved:
                    painter.save()
                    painter.translate(dx, dy)
                pad = s.style.stroke_width
                if exposed.intersects(br.adjusted(-pad, -pad, pad, pad).translated(dx if moved else 0, dy if moved else 0)):
                    st = s.style
                    if st.fill and st.gradient is not None:
                        g = st.gradient
                        lg = QLinearGradient(g.x0, g.y0, g.x1, g.y1)
                        for off, col in g.stops:
                            lg.setColorAt(min(max(off, 0.0), 1.0), QColor(col))
                        painter.setBrush(QBrush(lg))
                    else:
                        painter.setBrush(QBrush(QColor(st.fill)) if st.fill else Qt.BrushStyle.NoBrush)
                    if st.stroke:
                        pen = QPen(QColor(st.stroke), max(st.stroke_width, minw))
                        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                        if st.dash:
                            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                            w = max(st.stroke_width, minw)
                            pen.setDashPattern([max(v / w, 0.01) for v in st.dash] + ([] if len(st.dash) % 2 == 0 else [st.dash[-1] / w]))
                        painter.setPen(pen)
                    else:
                        painter.setPen(Qt.PenStyle.NoPen)
                    painter.drawPath(path)
                if moved:
                    painter.restore()
        painter.restore()
        # selection + noeuds (hors du clip/opacite)
        painter.setOpacity(1.0)
        for layer in doc.layers:
            if not layer.visible:
                continue
            for s in layer.shapes:
                sel = s.id in self.selected
                if not (sel or self.show_nodes):
                    continue
                path, br = self._entry(s)
                off = (dx, dy) if sel else (0.0, 0.0)
                if not exposed.intersects(br.translated(*off).adjusted(-10, -10, 10, 10)):
                    continue
                painter.save()
                painter.translate(*off)
                if sel:
                    pen = QPen(C_SEL, 0)
                    pen.setStyle(Qt.PenStyle.DashLine)
                    painter.setPen(pen)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawPath(path)
                if self.show_nodes or (sel and self.node_tool):
                    self._paint_nodes(painter, s)
                painter.restore()

    def _paint_nodes(self, painter: QPainter, s: Shape) -> None:
        z = max(self.zoom, 1e-6)
        r = 3.5 / z
        for si, sp in enumerate(s.to_path().subpaths):
            for a, b in sp.segment_pairs():
                if sp.is_line(a, b):
                    painter.setPen(QPen(C_LINE, 0))
                    painter.drawLine(QPointF(*a.pos), QPointF(*b.pos))
                else:
                    cp = QPainterPath(QPointF(*a.pos))
                    cp.cubicTo(QPointF(*(a.cout or a.pos)), QPointF(*(b.cin or b.pos)), QPointF(*b.pos))
                    painter.setPen(QPen(C_CURVE, 0))
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.drawPath(cp)
            for ni, n in enumerate(sp.nodes):
                for h in (n.cin, n.cout):
                    if h is None:
                        continue
                    painter.setPen(QPen(C_HANDLE, 0))
                    painter.drawLine(QPointF(*n.pos), QPointF(*h))
                    painter.setPen(QPen(C_CTRL, 0))
                    painter.setBrush(QBrush(C_CTRL))
                    painter.drawEllipse(QPointF(*h), r * 0.7, r * 0.7)
                is_sel = self.node_sel is not None and self.node_sel[:3] == (s.id, si, ni)
                kind = n.node_type
                col = C_CORNER if kind == "corner" else C_SMOOTH if kind == "smooth" else C_CUSP
                painter.setPen(QPen(QColor(255, 255, 255) if not is_sel else QColor(0, 0, 0), 0))
                painter.setBrush(QBrush(QColor(255, 220, 0) if is_sel else col))
                c = QPointF(*n.pos)
                if kind == "smooth":
                    painter.drawEllipse(c, r, r)
                elif kind == "cusp":
                    painter.drawPolygon([QPointF(c.x(), c.y() - r * 1.2), QPointF(c.x() + r * 1.2, c.y()),
                                         QPointF(c.x(), c.y() + r * 1.2), QPointF(c.x() - r * 1.2, c.y())])
                else:
                    painter.drawRect(QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r))
            if sp.closed and sp.nodes:
                painter.setPen(QPen(C_CLOSED, 0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(*sp.nodes[0].pos), r * 2.2, r * 2.2)  # marque du point de depart d'un contour ferme


class CanvasView(QGraphicsView):
    pointsPicked = Signal(object, object)          # outil etalonnage : (x0, y0), (x1, y1)
    cropRequested = Signal(int, int, int, int)
    perspectiveRequested = Signal(object)          # 4 coins
    selectionChanged = Signal()
    documentEdited = Signal()                      # apres une edition validee (historique mis a jour)
    zoomChanged = Signal(float)
    coordsChanged = Signal(str)

    def __init__(self, session: Session, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.setScene(QGraphicsScene(self))
        self.setBackgroundBrush(QBrush(QColor(58, 58, 62)))
        self.setRenderHints(QPainter.RenderHint.Antialiasing | QPainter.RenderHint.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.image_item = QGraphicsPixmapItem()
        self.image_item.setZValue(0)
        self.scene().addItem(self.image_item)
        self.vector_item = VectorItem()
        self.scene().addItem(self.vector_item)
        self.view_mode = VIEW_ORIGINAL
        self.tool = TOOL_SELECT
        self._orig_pix: Optional[QPixmap] = None
        self._proc_pix: Optional[QPixmap] = None
        self._size = (0.0, 0.0)
        self.slider_x = 0.0
        self._drag = None            # etat du geste en cours
        self._space = False
        self._points: list[tuple[float, float]] = []
        self._crop_rect: Optional[QRectF] = None
        self._rubber: Optional[QRectF] = None
        self._node: Optional[tuple[str, int, int, str]] = None

    # ------------------------------------------------------------------ contenu
    def set_working_image(self, rgba: Optional[np.ndarray]) -> None:
        if rgba is None:
            self._orig_pix = None
            self._size = (0.0, 0.0)
        else:
            self._orig_pix = QPixmap.fromImage(ndarray_to_qimage(rgba))
            self._size = (float(rgba.shape[1]), float(rgba.shape[0]))
            self.slider_x = self._size[0] / 2
        self._proc_pix = None
        self._apply_view()
        self.scene().setSceneRect(QRectF(-self._size[0] * 0.5, -self._size[1] * 0.5, self._size[0] * 2, self._size[1] * 2))

    def set_processed_image(self, rgba: Optional[np.ndarray]) -> None:
        if rgba is None:
            self._proc_pix = None
        else:
            self._proc_pix = QPixmap.fromImage(ndarray_to_qimage(rgba))
            self._proc_scale = self._size[0] / max(rgba.shape[1], 1) if self._size[0] else 1.0
        self._apply_view()

    def refresh_document(self) -> None:
        doc = self.session.document
        self.vector_item.set_document(doc)
        ids = {s.id for _, s in doc.all_shapes()} if doc else set()
        before = set(self.vector_item.selected)
        self.vector_item.selected &= ids
        if self.vector_item.selected != before:
            self.selectionChanged.emit()
        if self._node and self._node[0] not in ids:
            self._node = None
            self.vector_item.node_sel = None
        self._apply_view()

    def _apply_view(self) -> None:
        m = self.view_mode
        has_doc = self.session.document is not None
        pix = self._proc_pix if m == VIEW_PROCESSED and self._proc_pix is not None else self._orig_pix
        if pix is not None:
            self.image_item.setPixmap(pix)
            sc = (self._size[0] / pix.width()) if pix.width() else 1.0
            self.image_item.setTransform(self.image_item.transform().fromScale(sc, sc))
        self.image_item.setVisible(m in (VIEW_ORIGINAL, VIEW_PROCESSED, VIEW_OVERLAY, VIEW_COMPARE) and pix is not None)
        v = self.vector_item
        v.setVisible(has_doc and m in (VIEW_VECTOR, VIEW_OVERLAY, VIEW_COMPARE))
        v.white_bg = m in (VIEW_VECTOR, VIEW_COMPARE)
        v.alpha = 0.65 if m == VIEW_OVERLAY else 1.0
        v.clip_x = self.slider_x if m == VIEW_COMPARE else None
        v.node_tool = self.tool == TOOL_NODE
        v.zoom = self.transform().m11()
        v.update()
        self.viewport().update()

    def set_view_mode(self, mode: str) -> None:
        self.view_mode = mode
        self._apply_view()

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self._points.clear()
        self._crop_rect = None
        self._drag = None
        self.vector_item.node_tool = tool == TOOL_NODE
        cursors = {TOOL_HAND: Qt.CursorShape.OpenHandCursor, TOOL_SELECT: Qt.CursorShape.ArrowCursor,
                   TOOL_NODE: Qt.CursorShape.ArrowCursor, TOOL_CALIBRATE: Qt.CursorShape.CrossCursor,
                   TOOL_CROP: Qt.CursorShape.CrossCursor, TOOL_PERSPECTIVE: Qt.CursorShape.CrossCursor}
        self.viewport().setCursor(cursors.get(tool, Qt.CursorShape.ArrowCursor))
        self.vector_item.update()
        self.viewport().update()

    def set_show_nodes(self, on: bool) -> None:
        self.vector_item.show_nodes = on
        self.vector_item.update()

    # ------------------------------------------------------------------ selection
    @property
    def selected_ids(self) -> list[str]:
        return list(self.vector_item.selected)

    def select(self, ids) -> None:
        self.vector_item.selected = set(ids)
        self.vector_item.update()
        self.selectionChanged.emit()

    @property
    def selected_node(self):
        return self._node

    # ------------------------------------------------------------------ zoom
    def fit(self) -> None:
        if self._size[0] > 0:
            self.fitInView(QRectF(0, 0, *self._size), Qt.AspectRatioMode.KeepAspectRatio)
            self._zoom_changed()

    def zoom_100(self) -> None:
        self.resetTransform()
        self._zoom_changed()

    def zoom_by(self, factor: float) -> None:
        z = self.transform().m11() * factor
        if 0.01 < z < 200:
            self.scale(factor, factor)
            self._zoom_changed()

    def _zoom_changed(self) -> None:
        z = self.transform().m11()
        self.vector_item.zoom = z
        self.image_item.setTransformationMode(Qt.TransformationMode.FastTransformation if z >= 3 else Qt.TransformationMode.SmoothTransformation)
        self.vector_item.update()
        self.zoomChanged.emit(z)

    def wheelEvent(self, e: QWheelEvent) -> None:
        self.zoom_by(1.0015 ** e.angleDelta().y())

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)

    # ------------------------------------------------------------------ souris
    def _scene_pos(self, e: QMouseEvent) -> QPointF:
        return self.mapToScene(e.position().toPoint())

    def _tol(self, px: float = 6.0) -> float:
        return px / max(self.transform().m11(), 1e-6)

    def _near_handle(self, e: QMouseEvent) -> bool:
        if self.view_mode != VIEW_COMPARE:
            return False
        x = self.mapFromScene(QPointF(self.slider_x, self._size[1] / 2)).x()
        return abs(e.position().x() - x) < 10

    def mousePressEvent(self, e: QMouseEvent) -> None:
        self.setFocus()
        pos = self._scene_pos(e)
        p = (pos.x(), pos.y())
        if e.button() == Qt.MouseButton.MiddleButton or (e.button() == Qt.MouseButton.LeftButton and (self.tool == TOOL_HAND or self._space)):
            self._drag = ("pan", e.position().toPoint())
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if e.button() != Qt.MouseButton.LeftButton:
            return
        if self._near_handle(e):
            self._drag = ("slider",)
            return
        if self.tool == TOOL_CALIBRATE:
            self._points.append(p)
            if len(self._points) == 2:
                a, b = self._points
                self._points = []
                self.pointsPicked.emit(a, b)
            self.viewport().update()
            return
        if self.tool == TOOL_PERSPECTIVE:
            self._points.append(p)
            if len(self._points) == 4:
                q = self._points
                self._points = []
                self.perspectiveRequested.emit(q)
            self.viewport().update()
            return
        if self.tool == TOOL_CROP:
            self._drag = ("crop", p)
            self._crop_rect = QRectF(pos, pos)
            return
        doc = self.session.document
        if doc is None:
            return
        shift = bool(e.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if self.tool == TOOL_NODE:
            for sid in self.selected_ids:
                found = doc.find(sid)
                if not found:
                    continue
                pk = ops.pick_node(found[0].shapes[found[1]], p, self._tol(8))
                if pk:
                    self._node = (sid, pk[0], pk[1], pk[2])
                    self.vector_item.node_sel = self._node
                    self.session.begin_live()
                    self._drag = ("node", self._node)
                    self.vector_item.update()
                    return
        hit = ops.hit_test(doc, p, self._tol())
        if self.tool == TOOL_NODE:
            self._node = None
            self.vector_item.node_sel = None
            self.select([hit] if hit else [])
            return
        if hit:
            if shift:
                sel = set(self.vector_item.selected)
                sel ^= {hit}
                self.select(sel)
            elif hit not in self.vector_item.selected:
                self.select([hit])
            if hit in self.vector_item.selected:
                self._drag = ("move", p)
        else:
            if not shift:
                self.select([])
            self._drag = ("rubber", p)
            self._rubber = QRectF(pos, pos)

    def mouseMoveEvent(self, e: QMouseEvent) -> None:
        pos = self._scene_pos(e)
        self.coordsChanged.emit(self._coords_text(pos))
        d = self._drag
        if d is None:
            if self.view_mode == VIEW_COMPARE and self._near_handle(e):
                self.viewport().setCursor(Qt.CursorShape.SplitHCursor)
            elif self.tool in (TOOL_SELECT, TOOL_NODE):
                self.viewport().setCursor(Qt.CursorShape.ArrowCursor)
            return
        kind = d[0]
        if kind == "pan":
            delta = e.position().toPoint() - d[1]
            self._drag = ("pan", e.position().toPoint())
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
        elif kind == "slider":
            self.slider_x = min(max(pos.x(), 0.0), self._size[0])
            self.vector_item.clip_x = self.slider_x
            self.vector_item.update()
            self.viewport().update()
        elif kind == "move":
            self.vector_item.drag_offset = (pos.x() - d[1][0], pos.y() - d[1][1])
            self.vector_item.update()
        elif kind == "rubber":
            self._rubber = QRectF(QPointF(*d[1]), pos).normalized()
            self.viewport().update()
        elif kind == "crop":
            self._crop_rect = QRectF(QPointF(*d[1]), pos).normalized()
            self.viewport().update()
        elif kind == "node":
            sid, si, ni, which = d[1]
            if which == "pos":
                ops.move_node(self.session.document, sid, si, ni, (pos.x(), pos.y()))
            else:
                mirror = bool(e.modifiers() & Qt.KeyboardModifier.AltModifier)
                ops.move_handle(self.session.document, sid, si, ni, which, (pos.x(), pos.y()), mirror)
            self.vector_item.set_document(self.session.document)

    def mouseReleaseEvent(self, e: QMouseEvent) -> None:
        d = self._drag
        self._drag = None
        self.viewport().setCursor(Qt.CursorShape.OpenHandCursor if self.tool == TOOL_HAND else Qt.CursorShape.ArrowCursor
                                  if self.tool in (TOOL_SELECT, TOOL_NODE) else Qt.CursorShape.CrossCursor)
        if d is None:
            return
        kind = d[0]
        if kind == "move":
            dx, dy = self.vector_item.drag_offset
            self.vector_item.drag_offset = (0.0, 0.0)
            if (abs(dx) > 1e-6 or abs(dy) > 1e-6) and self.session.document is not None:
                ids = self.selected_ids
                self.session.edit("Deplacer", lambda doc: ops.move_shapes(doc, ids, dx, dy))
                self.refresh_document()
                self.documentEdited.emit()
        elif kind == "node":
            self.session.commit_live("Modifier un noeud")
            self.refresh_document()
            self.documentEdited.emit()
        elif kind == "rubber" and self._rubber is not None and self.session.document is not None:
            r = self._rubber
            self._rubber = None
            if r.width() > 2 and r.height() > 2:
                ids = ops.shapes_in_rect(self.session.document, (r.left(), r.top(), r.right(), r.bottom()))
                if e.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                    ids = list(set(ids) | self.vector_item.selected)
                self.select(ids)
            self.viewport().update()
        elif kind == "crop" and self._crop_rect is not None:
            r = self._crop_rect.intersected(QRectF(0, 0, *self._size))
            self._crop_rect = None
            if r.width() >= 4 and r.height() >= 4:
                self.cropRequested.emit(int(r.x()), int(r.y()), int(r.width()), int(r.height()))
            self.viewport().update()
        self.viewport().update()

    def mouseDoubleClickEvent(self, e: QMouseEvent) -> None:
        doc = self.session.document
        if doc is None or self.tool != TOOL_NODE or not self.selected_ids:
            return super().mouseDoubleClickEvent(e)
        pos = self._scene_pos(e)
        sid = self.selected_ids[0]
        found = doc.find(sid)
        if found:
            p = (pos.x(), pos.y())
            si, seg, t, dist = ops.nearest_on_shape(found[0].shapes[found[1]], p)
            if dist <= self._tol(10):
                self.session.edit("Ajouter un noeud", lambda d: ops.add_node_at(d, sid, p))
                self.refresh_document()
                self.documentEdited.emit()

    # ------------------------------------------------------------------ clavier
    def keyPressEvent(self, e: QKeyEvent) -> None:
        k = e.key()
        if k == Qt.Key.Key_Space:
            self._space = True
            self.viewport().setCursor(Qt.CursorShape.OpenHandCursor)
            return
        if k == Qt.Key.Key_Escape:
            if self._drag and self._drag[0] == "node":
                self.session.abort_live()
                self.refresh_document()
            self._drag = None
            self._points.clear()
            self._crop_rect = None
            self.vector_item.drag_offset = (0.0, 0.0)
            self.viewport().update()
            return
        if k in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selection()
            return
        if self.session.document is not None and self.selected_ids and k in (Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down):
            step = 10.0 if e.modifiers() & Qt.KeyboardModifier.ShiftModifier else 1.0
            dx = {Qt.Key.Key_Left: -step, Qt.Key.Key_Right: step}.get(k, 0.0)
            dy = {Qt.Key.Key_Up: -step, Qt.Key.Key_Down: step}.get(k, 0.0)
            ids = self.selected_ids
            self.session.edit("Deplacer", lambda doc: ops.move_shapes(doc, ids, dx, dy))
            self.refresh_document()
            self.documentEdited.emit()
            return
        super().keyPressEvent(e)

    def keyReleaseEvent(self, e: QKeyEvent) -> None:
        if e.key() == Qt.Key.Key_Space:
            self._space = False
            self.set_tool(self.tool)
            return
        super().keyReleaseEvent(e)

    def delete_selection(self) -> None:
        if self.session.document is None:
            return
        if self.tool == TOOL_NODE and self._node is not None:
            sid, si, ni, _ = self._node
            self.session.edit("Supprimer un noeud", lambda d: ops.delete_node(d, sid, si, ni))
            self._node = None
            self.vector_item.node_sel = None
        elif self.selected_ids:
            ids = self.selected_ids
            self.session.edit("Supprimer", lambda d: ops.delete_shapes(d, ids))
            self.vector_item.selected = set()
            self.selectionChanged.emit()
        else:
            return
        self.refresh_document()
        self.documentEdited.emit()

    # ------------------------------------------------------------------ avant-plan
    def _coords_text(self, pos: QPointF) -> str:
        sc = self.session.scale
        txt = f"x {pos.x():.1f}  y {pos.y():.1f} px"
        if sc.unit != "px":
            txt += f"   ({pos.x() * sc.units_per_px:.2f} ; {pos.y() * sc.units_per_px:.2f}) {sc.unit}"
        return txt

    def drawForeground(self, painter: QPainter, rect: QRectF) -> None:
        z = max(self.transform().m11(), 1e-6)
        if self.view_mode == VIEW_COMPARE and self._size[0] > 0:
            painter.setPen(QPen(QColor(255, 255, 255), 2 / z))
            painter.drawLine(QPointF(self.slider_x, 0), QPointF(self.slider_x, self._size[1]))
            cy = self._size[1] / 2
            r = 14 / z
            painter.setBrush(QBrush(QColor(255, 255, 255)))
            painter.setPen(QPen(QColor(40, 40, 40), 1 / z))
            painter.drawEllipse(QPointF(self.slider_x, cy), r, r)
            painter.setBrush(QBrush(QColor(40, 40, 40)))
            for sgn in (-1, 1):
                painter.drawPolygon([QPointF(self.slider_x + sgn * r * 0.25, cy), QPointF(self.slider_x + sgn * r * 0.7, cy - r * 0.35),
                                     QPointF(self.slider_x + sgn * r * 0.7, cy + r * 0.35)])
        pen = QPen(QColor(255, 60, 60), 2 / z)
        painter.setPen(pen)
        if self.tool in (TOOL_CALIBRATE, TOOL_PERSPECTIVE) and self._points:
            pts = [QPointF(*p) for p in self._points]
            painter.setBrush(QBrush(QColor(255, 60, 60)))
            for q in pts:
                painter.drawEllipse(q, 4 / z, 4 / z)
            for a, b in zip(pts, pts[1:]):
                painter.drawLine(a, b)
        if self._crop_rect is not None:
            painter.setBrush(QBrush(QColor(255, 255, 255, 40)))
            painter.drawRect(self._crop_rect)
        if self._rubber is not None:
            pen = QPen(C_SEL, 1 / z)
            pen.setStyle(Qt.PenStyle.DashLine)
            painter.setPen(pen)
            painter.setBrush(QBrush(QColor(30, 110, 255, 30)))
            painter.drawRect(self._rubber)
