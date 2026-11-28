"""Fenetre principale de Vektor."""
from __future__ import annotations

import dataclasses
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PySide6.QtCore import QByteArray, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QDragEnterEvent, QDropEvent, QImage, QKeySequence
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QDialog, QDockWidget, QDoubleSpinBox, QFileDialog,
                               QFormLayout, QHBoxLayout, QInputDialog, QLabel, QMainWindow, QMessageBox, QProgressBar,
                               QPushButton, QStatusBar, QTabBar, QTabWidget, QToolBar, QVBoxLayout, QWidget)

from .. import __version__
from ..edit import ops
from ..export import ConflictPolicy, DxfOptions, PdfOptions, SvgOptions
from ..imaging.loader import SUPPORTED_EXTENSIONS, ImageLoadError
from ..imaging.preprocess import preprocess
from ..imaging.transform import ImageTransform
from ..log import get_logger, safe_name
from ..paths import AppPaths
from ..pipeline import run_pipeline
from ..presets import Preset, PresetStore
from ..project import PROJECT_EXT, ProjectError
from ..session import Session
from ..settings import Settings
from ..plugins import ToolCancelled, ToolContext, list_tools
from ..vectorize import list_engines
from .canvas import (TOOL_CALIBRATE, TOOL_CROP, TOOL_HAND, TOOL_NODE, TOOL_PERSPECTIVE, TOOL_SELECT, VIEW_COMPARE,
                     VIEW_ORIGINAL, VIEW_OVERLAY, VIEW_PROCESSED, VIEW_VECTOR, CanvasView)
from .dialogs import (BatchDialog, DxfPreviewDialog, LogDialog, PdfDialog, SvgDialog, TextDialog, about_text,
                      ask_conflict, licenses_text)
from .panels import InfoPanel, LayersPanel, ParamsPanel
from .tasks import TaskThread

LOG = get_logger()
IMAGE_FILTER = "Images (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;Tous les fichiers (*)"
VIEWS = [("Original", VIEW_ORIGINAL), ("Pretraitement", VIEW_PROCESSED), ("Vectorise", VIEW_VECTOR),
         ("Superposition", VIEW_OVERLAY), ("Comparaison", VIEW_COMPARE)]


class MainWindow(QMainWindow):
    def __init__(self, paths: AppPaths, settings: Settings, store: PresetStore) -> None:
        super().__init__()
        self.paths, self.settings, self.store = paths, settings, store
        self.session = Session()
        self.setAcceptDrops(True)
        self.resize(1450, 900)
        self._threads: list[TaskThread] = []
        self._vec_thread: Optional[TaskThread] = None
        self._prev_thread: Optional[TaskThread] = None
        self._prev_gen = 0
        self._t0 = 0.0
        self._step = ""
        self._project_path: Optional[Path] = None

        self.canvas = CanvasView(self.session)
        self.params = ParamsPanel(self.session, store)
        self.info = InfoPanel()
        self.layers = LayersPanel()
        self._build_central()
        self._build_docks()
        self._build_actions()
        self._build_menus()
        self._build_toolbar()
        self._connect()
        self.params.reload_presets(settings["last_preset"])
        self._timer = QTimer(self)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._tick)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(300)
        self._preview_timer.timeout.connect(self._start_preview)
        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.setInterval(700)
        self._auto_timer.timeout.connect(self.run_vectorization)
        geo = settings["window"].get("geometry")
        if geo:
            self.restoreGeometry(QByteArray.fromHex(geo.encode()))
        self._apply_preset(settings["last_preset"], initial=True)
        self.refresh_all()

    # ------------------------------------------------------------------ construction
    def _build_central(self) -> None:
        w = QWidget()
        v = QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        v.addWidget(self.canvas, 1)
        self.tabs = QTabBar()
        for label, _ in VIEWS:
            self.tabs.addTab(label)
        self.tabs.setExpanding(False)
        self.tabs.currentChanged.connect(self._view_tab)
        bar = QHBoxLayout()
        bar.setContentsMargins(6, 0, 6, 0)
        bar.addWidget(self.tabs)
        bar.addStretch(1)
        bar.addWidget(QLabel("Exporter :"))
        self.btn_export = {}
        for fmt in ("SVG", "PDF", "DXF"):
            b = QPushButton(fmt)
            b.setMinimumWidth(80)
            b.clicked.connect(lambda _=False, f=fmt.lower(): self.export(f))
            bar.addWidget(b)
            self.btn_export[fmt.lower()] = b
        v.addLayout(bar)
        prog = QHBoxLayout()
        prog.setContentsMargins(6, 0, 6, 4)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress_label = QLabel("Pret")
        self.btn_run = QPushButton("Vectoriser (F5)")
        self.btn_run.clicked.connect(self.run_vectorization)
        self.btn_cancel = QPushButton("Annuler")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_vectorization)
        prog.addWidget(self.btn_run)
        prog.addWidget(self.progress, 1)
        prog.addWidget(self.progress_label, 2)
        prog.addWidget(self.btn_cancel)
        v.addLayout(prog)
        self.setCentralWidget(w)
        sb = QStatusBar()
        self.coords_label = QLabel("")
        self.zoom_label = QLabel("100 %")
        self.hint_label = QLabel("")
        sb.addWidget(self.hint_label, 1)
        sb.addPermanentWidget(self.coords_label)
        sb.addPermanentWidget(self.zoom_label)
        self.setStatusBar(sb)

    def _build_docks(self) -> None:
        d1 = QDockWidget("Parametres", self)
        d1.setObjectName("dock_params")
        d1.setWidget(self.params)
        d1.setMinimumWidth(330)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, d1)
        tabs = QTabWidget()
        tabs.addTab(self.info, "Informations")
        tabs.addTab(self.layers, "Calques")
        d2 = QDockWidget("Informations", self)
        d2.setObjectName("dock_info")
        d2.setWidget(tabs)
        d2.setMinimumWidth(260)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, d2)
        self.docks = (d1, d2)

    def _act(self, text: str, slot, shortcut: str = "", checkable: bool = False, tip: str = "") -> QAction:
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        a.setCheckable(checkable)
        if tip:
            a.setStatusTip(tip)
        a.triggered.connect(slot)
        return a

    def _build_actions(self) -> None:
        A = self._act
        self.a_open = A("Ouvrir une image...", self.open_dialog, "Ctrl+O")
        self.a_paste = A("Coller l'image du presse-papiers", self.paste_image, "Ctrl+V")
        self.a_import = A("Importer un SVG / PDF a retoucher...", self.import_vector_dialog)
        self.a_open_proj = A("Ouvrir un projet...", self.open_project_dialog, "Ctrl+Shift+O")
        self.a_save = A("Enregistrer le projet", self.save_project, "Ctrl+S")
        self.a_save_as = A("Enregistrer le projet sous...", lambda: self.save_project(True), "Ctrl+Shift+S")
        self.a_quit = A("Quitter", self.close, "Ctrl+Q")
        self.a_undo = A("Annuler", self.undo, "Ctrl+Z")
        self.a_redo = A("Retablir", self.redo, "Ctrl+Y")
        self.a_delete = A("Supprimer la selection", self.canvas.delete_selection, "")
        self.a_selall = A("Tout selectionner", self.select_all, "Ctrl+A")
        self.a_grad = A("Appliquer un degrade a la selection...", self.apply_gradient)
        self.a_grad_clear = A("Retirer le degrade de la selection", self.clear_gradient)
        self.a_merge = A("Fusionner les chemins", self.merge_selected)
        self.a_split = A("Separer les chemins", self.split_selected)
        self.a_close = A("Fermer le chemin", lambda: self.path_state(True))
        self.a_open_path = A("Ouvrir le chemin", lambda: self.path_state(False))
        self.a_run = A("Lancer la vectorisation", self.run_vectorization, "F5")
        self.a_cancel = A("Annuler la vectorisation", self.cancel_vectorization, "Esc")
        self.a_dxf = A("Apercu DXF...", lambda: self.export("dxf"))
        self.a_batch = A("Traitement par lot...", self.batch_dialog)
        self.a_log = A("Journal technique...", self.show_log)
        self.a_about = A("A propos", lambda: TextDialog("A propos", about_text(), self).exec())
        self.a_lic = A("Licences des bibliotheques", lambda: TextDialog("Licences", licenses_text(), self).exec())
        self.a_readme = A("Aide / README", self.show_readme)
        self.a_fit = A("Adapter a la fenetre", self.canvas.fit, "0")
        self.a_100 = A("Zoom 100 %", self.canvas.zoom_100, "1")
        self.a_zin = A("Zoom +", lambda: self.canvas.zoom_by(1.25), "Ctrl++")
        self.a_zout = A("Zoom -", lambda: self.canvas.zoom_by(0.8), "Ctrl+-")
        self.a_nodes = A("Afficher les noeuds", self.canvas.set_show_nodes, "N", checkable=True)
        self.a_auto = A("Vectorisation automatique", lambda c: None, "", checkable=True,
                        tip="Relance la vectorisation apres chaque changement de reglage (images <= 1,5 Mpx)")
        self.tool_group = QActionGroup(self)
        self.a_tools = {}
        for text, tool, key in (("Main (deplacer la vue)", TOOL_HAND, "H"), ("Selection / deplacement", TOOL_SELECT, "V"),
                                ("Edition des noeuds", TOOL_NODE, "A")):
            a = self._act(text, lambda _=False, t=tool: self.set_tool(t), key, True)
            self.tool_group.addAction(a)
            self.a_tools[tool] = a
        self.a_tools[TOOL_SELECT].setChecked(True)

    def _build_menus(self) -> None:
        mb = self.menuBar()
        m = mb.addMenu("&Fichier")
        for a in (self.a_open, self.a_paste, self.a_import, self.a_open_proj, self.a_save, self.a_save_as):
            m.addAction(a)
        self.recent_menu = m.addMenu("Fichiers recents")
        m.addSeparator()
        m.addAction(self.a_quit)
        m = mb.addMenu("&Edition")
        for a in (self.a_undo, self.a_redo):
            m.addAction(a)
        m.addSeparator()
        for a in (self.a_selall, self.a_delete, self.a_merge, self.a_split, self.a_close, self.a_open_path, self.a_grad, self.a_grad_clear):
            m.addAction(a)
        m.addSeparator()
        for a in self.a_tools.values():
            m.addAction(a)
        m = mb.addMenu("&Vectorisation")
        m.addAction(self.a_run)
        m.addAction(self.a_cancel)
        m.addAction(self.a_auto)
        engines = list_engines()
        if len(engines) > 1:
            em = m.addMenu("Moteur")
            grp = QActionGroup(self)
            for eng in engines:
                a = self._act(eng.label, lambda _=False, n=eng.name: setattr(self.session.vec, "engine", n), "", True)
                a.setChecked(eng.name == self.session.vec.engine)
                grp.addAction(a)
                em.addAction(a)
        m = mb.addMenu("&Affichage")
        for a in (self.a_fit, self.a_100, self.a_zin, self.a_zout, self.a_nodes):
            m.addAction(a)
        for d in self.docks:
            m.addAction(d.toggleViewAction())
        m = mb.addMenu("E&xport")
        for fmt in ("svg", "pdf"):
            m.addAction(self._act(f"Exporter en {fmt.upper()}...", lambda _=False, f=fmt: self.export(f)))
        m.addAction(self.a_dxf)
        m.addSeparator()
        m.addAction(self.a_batch)
        m = mb.addMenu("&Plugins")
        tools = list_tools()
        for t in tools:
            a = self._act(t.label, lambda _=False, tool=t: self.run_tool(tool))
            a.setStatusTip(t.description)
            m.addAction(a)
        if not tools:
            m.addAction("(aucun plugin)").setEnabled(False)
        m = mb.addMenu("&Aide")
        for a in (self.a_readme, self.a_log, self.a_lic, self.a_about):
            m.addAction(a)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Outils")
        tb.setObjectName("toolbar")
        tb.setIconSize(QSize(16, 16))
        self.addToolBar(tb)
        for a in (self.a_open, self.a_paste, self.a_save):
            tb.addAction(a)
        tb.addSeparator()
        for a in (self.a_undo, self.a_redo):
            tb.addAction(a)
        tb.addSeparator()
        for a in self.a_tools.values():
            tb.addAction(a)
        tb.addAction(self.a_nodes)
        tb.addSeparator()
        for a in (self.a_fit, self.a_100, self.a_zin, self.a_zout):
            tb.addAction(a)
        tb.addSeparator()
        tb.addAction(self.a_run)
        tb.addAction(self.a_auto)

    def _connect(self) -> None:
        p = self.params
        p.preChanged.connect(self._pre_changed)
        p.vecChanged.connect(self._vec_changed)
        p.presetSelected.connect(lambda n: self._apply_preset(n))
        p.savePresetRequested.connect(self.save_preset)
        p.deletePresetRequested.connect(self.delete_preset)
        p.unitChanged.connect(self.change_unit)
        p.calibrateRequested.connect(lambda: self.set_tool(TOOL_CALIBRATE, "Cliquez deux points dont vous connaissez la distance reelle."))
        p.rotateRequested.connect(self.rotate_image)
        p.cropRequested.connect(lambda: self.set_tool(TOOL_CROP, "Tracez le rectangle de recadrage."))
        p.perspectiveRequested.connect(self.start_perspective)
        p.resetTransformRequested.connect(self.reset_transform)
        c = self.canvas
        c.pointsPicked.connect(self.finish_calibration)
        c.cropRequested.connect(self.apply_crop)
        c.perspectiveRequested.connect(self.apply_perspective)
        c.selectionChanged.connect(self._update_actions)
        c.documentEdited.connect(self._doc_edited)
        c.zoomChanged.connect(lambda z: self.zoom_label.setText(f"{z * 100:.0f} %"))
        c.coordsChanged.connect(self.coords_label.setText)
        L = self.layers
        L.visibilityChanged.connect(lambda i, v: self._layer_edit("Visibilite du calque", lambda d: ops.set_layer_flag(d, i, visible=v)))
        L.lockToggled.connect(lambda i: self._layer_edit("Verrouillage", lambda d: ops.set_layer_flag(d, i, locked=not d.get_layer(i).locked)))
        L.renamed.connect(lambda i, n: self._layer_edit("Renommer le calque", lambda d: ops.rename_layer(d, i, n)))
        L.deleteRequested.connect(lambda i: self._layer_edit("Supprimer le calque", lambda d: ops.delete_layer(d, i)))
        L.moveRequested.connect(lambda i, dlt: self._layer_edit("Reordonner", lambda d: ops.move_layer(d, i, dlt)))
        L.splitRequested.connect(lambda i: self._layer_edit("Un calque par couleur", lambda d: ops.split_layer_by_color(d, i)))
        L.addRequested.connect(lambda: self._layer_edit("Nouveau calque", lambda d: ops.add_layer(d, "Calque")))

    # ------------------------------------------------------------------ etat / rafraichissement
    def refresh_all(self, fit: bool = False) -> None:
        s = self.session
        if s.has_image:
            self.canvas.set_working_image(s.working_image())
        else:
            self.canvas.set_working_image(None)
        self.canvas.refresh_document()
        self.info.show_image(s)
        self.info.show_stats(s.document)
        self.layers.show_document(s.document)
        self.params.reload_from_session()
        self._update_actions()
        self._update_title()
        self._rebuild_recent()
        if fit:
            self.canvas.fit()
        self._start_preview()

    def _doc_edited(self) -> None:
        self.info.show_stats(self.session.document)
        self.layers.show_document(self.session.document)
        self._update_actions()
        self._update_title()

    def _update_actions(self) -> None:
        s = self.session
        has_doc = s.document is not None
        self.a_undo.setEnabled(s.history.can_undo)
        self.a_redo.setEnabled(s.history.can_redo)
        self.a_undo.setText("Annuler" + (f" : {s.history.undo_label()}" if s.history.can_undo else ""))
        self.a_redo.setText("Retablir" + (f" : {s.history.redo_label()}" if s.history.can_redo else ""))
        sel = self.canvas.selected_ids
        self.a_delete.setEnabled(bool(sel))
        self.a_merge.setEnabled(len(sel) >= 2)
        self.a_split.setEnabled(bool(sel))
        self.a_close.setEnabled(bool(sel))
        self.a_open_path.setEnabled(bool(sel))
        self.a_grad.setEnabled(bool(sel))
        self.a_grad_clear.setEnabled(bool(sel))
        busy = self._vec_thread is not None
        self.a_run.setEnabled(s.has_image and not busy)
        self.btn_run.setEnabled(s.has_image and not busy)
        self.a_cancel.setEnabled(busy)
        self.btn_cancel.setEnabled(busy)
        for b in self.btn_export.values():
            b.setEnabled(has_doc and not busy)
        self.a_dxf.setEnabled(has_doc)
        self.a_save.setEnabled(s.has_image)
        self.a_save_as.setEnabled(s.has_image)
        self.a_selall.setEnabled(has_doc)

    def _update_title(self) -> None:
        s = self.session
        name = s.name or "Sans titre"
        if self._project_path:
            name += f"  [{self._project_path.name}]"
        self.setWindowTitle(f"Vektor {__version__} - {name}{' *' if s.dirty else ''}")

    def _rebuild_recent(self) -> None:
        self.recent_menu.clear()
        for p in self.settings["recent_files"]:
            if Path(p).exists():
                self.recent_menu.addAction(self._act(Path(p).name, lambda _=False, q=p: self.open_path(Path(q))))
        self.recent_menu.setEnabled(not self.recent_menu.isEmpty())

    def set_hint(self, text: str) -> None:
        self.hint_label.setText(text)

    # ------------------------------------------------------------------ import
    def _confirm_discard(self) -> bool:
        if not self.session.dirty:
            return True
        r = QMessageBox.question(self, "Modifications non enregistrees",
                                 "Le projet contient des modifications non enregistrees. Continuer sans enregistrer ?",
                                 QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel, QMessageBox.StandardButton.Cancel)
        return r == QMessageBox.StandardButton.Yes

    def open_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir une image", self.settings["last_open_dir"], IMAGE_FILTER)
        if path:
            self.open_path(Path(path))

    def import_vector_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Importer un fichier vectoriel", self.settings["last_open_dir"],
                                              "Vecteur (*.svg *.pdf);;Tous les fichiers (*)")
        if path:
            self.open_path(Path(path))

    def open_project_dialog(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Ouvrir un projet", self.settings["last_open_dir"], f"Projet Vektor (*{PROJECT_EXT})")
        if path:
            self.open_path(Path(path))

    def open_path(self, path: Path) -> None:
        if not self._confirm_discard():
            return
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            if path.suffix.lower() in (".svg", ".pdf"):
                self.session.open_vector(path)
                self._project_path = None
                warn = self.session.document.meta.get("import_warnings")
                if warn:
                    QMessageBox.information(self, "Import", "Elements non pris en charge : " + ", ".join(warn))
            elif path.suffix.lower() == PROJECT_EXT:
                self.session.load_project(path)
                self._project_path = path
                self.params.reload_presets(self.session.preset_name)
            else:
                self.session.open_path(path)
                self._project_path = None
        except (ImageLoadError, ProjectError, OSError, ValueError, KeyError) as exc:
            QApplication.restoreOverrideCursor()
            LOG.error("Ouverture impossible (%s) : %s", safe_name(path), exc)
            QMessageBox.critical(self, "Ouverture impossible", str(exc))
            return
        finally:
            if QApplication.overrideCursor():
                QApplication.restoreOverrideCursor()
        self.settings["last_open_dir"] = str(path.parent)
        self.settings.add_recent(str(path))
        self.settings.save()
        self.refresh_all(fit=True)
        self.tabs.setCurrentIndex(2 if self.session.document else 0)
        self.set_hint(self.session.info.summary() if self.session.info else "")

    def paste_image(self) -> None:
        img = QApplication.clipboard().image()
        if img.isNull():
            QMessageBox.information(self, "Presse-papiers", "Le presse-papiers ne contient pas d'image.")
            return
        if not self._confirm_discard():
            return
        img = img.convertToFormat(QImage.Format.Format_RGBA8888)
        w, h = img.width(), img.height()
        ptr = img.constBits()
        arr = np.frombuffer(ptr, dtype=np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine() // 4, 4)[:, :w].copy()
        self.session.open_array(arr, "presse-papiers.png")
        self._project_path = None
        self.refresh_all(fit=True)
        self.tabs.setCurrentIndex(0)

    def dragEnterEvent(self, e: QDragEnterEvent) -> None:
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dropEvent(self, e: QDropEvent) -> None:
        files: list[Path] = []
        for u in e.mimeData().urls():
            if u.isLocalFile():
                p = Path(u.toLocalFile())
                if p.is_dir():
                    from ..batch import collect_images
                    files.extend(collect_images(p))
                elif p.suffix.lower() in SUPPORTED_EXTENSIONS or p.suffix.lower() in (PROJECT_EXT, ".svg", ".pdf"):
                    files.append(p)
        if not files:
            return
        if len(files) == 1:
            self.open_path(files[0])
            return
        box = QMessageBox(self)
        box.setWindowTitle("Plusieurs fichiers")
        box.setText(f"{len(files)} fichiers deposes.")
        b_batch = box.addButton("Traiter par lot", QMessageBox.ButtonRole.AcceptRole)
        b_first = box.addButton("Ouvrir le premier", QMessageBox.ButtonRole.ActionRole)
        box.addButton("Annuler", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is b_batch:
            BatchDialog(self.store, self.params.selected_preset_name() or "LOGO", [f for f in files if f.suffix.lower() in SUPPORTED_EXTENSIONS], self).exec()
        elif box.clickedButton() is b_first:
            self.open_path(files[0])

    # ------------------------------------------------------------------ apercu du pretraitement
    def _pre_changed(self) -> None:
        self._preview_timer.start()
        self._auto_vectorize()

    def _vec_changed(self) -> None:
        self._auto_vectorize()

    def _auto_vectorize(self) -> None:
        s = self.session
        if self.a_auto.isChecked() and s.has_image and s.source.shape[0] * s.source.shape[1] <= 1_500_000:
            self._auto_timer.start()

    def _start_preview(self) -> None:
        s = self.session
        if not s.has_image:
            self.canvas.set_processed_image(None)
            return
        if self._prev_thread is not None:
            self._prev_thread.cancel()
        self._prev_gen += 1
        gen = self._prev_gen
        work = s.working_image()
        pre = dataclasses.replace(s.pre)

        def job(progress, token):
            import cv2
            img = work
            h, w = img.shape[:2]
            if max(h, w) > 1600:
                f = 1600 / max(h, w)
                img = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
            return gen, preprocess(img, pre, token.check)

        t = TaskThread(job)
        t.succeeded.connect(self._preview_done)
        self._prev_thread = t
        self._run_thread(t)

    def _preview_done(self, res) -> None:
        gen, img = res
        if gen == self._prev_gen:
            self.canvas.set_processed_image(img)

    def _run_thread(self, t: TaskThread) -> None:
        self._threads.append(t)
        t.finished.connect(lambda t=t: (self._threads.remove(t) if t in self._threads else None, t.deleteLater()))
        t.start()

    # ------------------------------------------------------------------ vectorisation
    def run_vectorization(self) -> None:
        s = self.session
        if not s.has_image or self._vec_thread is not None:
            return
        src, tr = s.source, dataclasses.replace(s.transform)
        pre, vec, scale = dataclasses.replace(s.pre), dataclasses.replace(s.vec), dataclasses.replace(s.scale)

        def job(progress, token):
            return run_pipeline(src, tr, pre, vec, scale, progress, token)

        t = TaskThread(job)
        t.progress.connect(self._progress)
        t.succeeded.connect(self._vec_done)
        t.failed.connect(self._vec_failed)
        t.cancelled.connect(self._vec_cancelled)
        self._vec_thread = t
        self._t0 = time.perf_counter()
        self._step = "Demarrage"
        self.progress.setValue(0)
        self._timer.start()
        self._update_actions()
        self._run_thread(t)

    def cancel_vectorization(self) -> None:
        if self._vec_thread is not None:
            self._vec_thread.cancel()
            self.progress_label.setText("Annulation...")

    def _progress(self, label: str, frac: float) -> None:
        self._step = label
        self.progress.setValue(int(frac * 1000))

    def _tick(self) -> None:
        if self._vec_thread is not None:
            self.progress_label.setText(f"{self._step}  -  {time.perf_counter() - self._t0:.1f} s")

    def _end_run(self, msg: str) -> None:
        self._vec_thread = None
        self._timer.stop()
        self.progress_label.setText(msg)
        self._update_actions()

    def _vec_done(self, result) -> None:
        self.session.apply_result(result)
        self.session.preset_name = self.params.selected_preset_name()
        self.progress.setValue(1000)
        self._end_run(f"Termine en {time.perf_counter() - self._t0:.2f} s")
        self.canvas.refresh_document()
        self._doc_edited()
        if self.tabs.currentIndex() in (0, 1):
            self.tabs.setCurrentIndex(2)

    def _vec_failed(self, msg: str) -> None:
        self._end_run("Echec")
        QMessageBox.critical(self, "Erreur de vectorisation", msg)

    def _vec_cancelled(self) -> None:
        self.progress.setValue(0)
        self._end_run("Annule - le projet n'a pas ete modifie")

    # ------------------------------------------------------------------ vues / outils
    def _view_tab(self, i: int) -> None:
        mode = VIEWS[i][1]
        self.canvas.set_view_mode(mode)
        if mode == VIEW_PROCESSED:
            self._start_preview()

    def set_tool(self, tool: str, hint: str = "") -> None:
        self.canvas.set_tool(tool)
        if tool in self.a_tools:
            self.a_tools[tool].setChecked(True)
        self.set_hint(hint)
        if tool == TOOL_CROP and self.tabs.currentIndex() not in (0, 1):
            self.tabs.setCurrentIndex(0)

    # ------------------------------------------------------------------ profils
    def _apply_preset(self, name: str, initial: bool = False) -> None:
        if not name or name.startswith("("):
            return
        p = self.store.get(name)
        if p is None:
            return
        self.session.pre = p.preprocess_params()
        self.session.vec = p.vectorize_params()
        self.session.preset_name = p.name
        self.settings["last_preset"] = p.name
        self.params.reload_presets(p.name)
        self.params.reload_from_session()
        if not initial:
            self._start_preview()
            self._auto_vectorize()

    def save_preset(self) -> None:
        name, ok = QInputDialog.getText(self, "Enregistrer le profil", "Nom du profil :")
        if not ok or not name.strip():
            return
        name = name.strip()
        existing = self.store.get(name)
        if existing is not None and existing.builtin is False:
            if QMessageBox.question(self, "Profil existant", f"Remplacer le profil « {name} » ?") != QMessageBox.StandardButton.Yes:
                return
        self.store.save(Preset(name, self.session.pre.to_dict(), self.session.vec.to_dict()))
        self.params.reload_presets(name)
        LOG.info("Profil enregistre : %s", name)

    def delete_preset(self) -> None:
        name = self.params.selected_preset_name()
        p = self.store.get(name) if name else None
        if p is None or p.builtin:
            QMessageBox.information(self, "Profil", "Seuls les profils utilisateur (marques d'une etoile) peuvent etre supprimes.")
            return
        if QMessageBox.question(self, "Supprimer", f"Supprimer le profil « {name} » ?") == QMessageBox.StandardButton.Yes:
            self.store.delete(name)
            self.params.reload_presets()

    # ------------------------------------------------------------------ echelle / geometrie
    def change_unit(self, unit: str) -> None:
        self.session.set_unit(unit)
        self.params.update_scale_label()
        self.info.show_stats(self.session.document)

    def finish_calibration(self, p0, p1) -> None:
        d = QDialog(self)
        d.setWindowTitle("Etalonnage")
        f = QFormLayout(d)
        import math
        f.addRow(QLabel(f"Distance mesuree sur l'image : {math.dist(p0, p1):.1f} px"))
        spin = QDoubleSpinBox()
        spin.setRange(0.001, 1e7)
        spin.setDecimals(3)
        spin.setValue(100.0)
        unit = QComboBox()
        for u in ("mm", "cm", "in"):
            unit.addItem(u)
        h = QHBoxLayout()
        h.addWidget(spin, 1)
        h.addWidget(unit)
        f.addRow("Cette distance correspond a :", h)
        from PySide6.QtWidgets import QDialogButtonBox
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(d.accept)
        bb.rejected.connect(d.reject)
        f.addRow(bb)
        self.set_tool(TOOL_SELECT)
        if d.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.session.calibrate(p0, p1, spin.value(), unit.currentText())
        except ValueError as exc:
            QMessageBox.warning(self, "Etalonnage", str(exc))
            return
        self.params.reload_from_session()
        self.info.show_stats(self.session.document)
        self.set_hint(f"Echelle : 1 px = {self.session.scale.units_per_px:.5g} {self.session.scale.unit}. "
                      "Perspective et deformations de la photo limitent la precision.")

    def _set_transform(self, t: ImageTransform) -> None:
        s = self.session
        if s.document is not None and s.history.can_undo:
            if QMessageBox.question(self, "Modifier l'image", "Cette operation efface le resultat vectoriel modifie. Continuer ?") != QMessageBox.StandardButton.Yes:
                self.params.reload_from_session()
                return
        s.transform = t
        s._work_cache = None
        s.document = None
        s.history.reset(None)
        self.refresh_all(fit=True)

    def rotate_image(self, deg: float) -> None:
        if not self.session.has_image or abs(deg - self.session.transform.rotation) < 1e-9:
            return
        t = dataclasses.replace(self.session.transform, rotation=deg, crop=None)
        self._set_transform(t)

    def apply_crop(self, x: int, y: int, w: int, h: int) -> None:
        old = self.session.transform.crop
        ox, oy = (old[0], old[1]) if old else (0, 0)
        self._set_transform(dataclasses.replace(self.session.transform, crop=(ox + x, oy + y, w, h)))
        self.set_tool(TOOL_SELECT)

    def start_perspective(self) -> None:
        if not self.session.has_image:
            return
        if not self.session.transform.is_identity():
            if QMessageBox.question(self, "Perspective", "La correction de perspective se fait sur l'image d'origine : "
                                    "rotation et recadrage seront retires. Continuer ?") != QMessageBox.StandardButton.Yes:
                return
            self._set_transform(ImageTransform())
        self.tabs.setCurrentIndex(0)
        self.set_tool(TOOL_PERSPECTIVE, "Cliquez les 4 coins de l'objet rectangulaire (dans n'importe quel ordre).")

    def apply_perspective(self, quad) -> None:
        self._set_transform(ImageTransform(perspective=[list(map(float, p)) for p in quad]))
        self.set_tool(TOOL_SELECT)

    def reset_transform(self) -> None:
        if not self.session.transform.is_identity():
            self._set_transform(ImageTransform())

    # ------------------------------------------------------------------ edition
    def undo(self) -> None:
        if self.session.undo():
            self.canvas.refresh_document()
            self._doc_edited()

    def redo(self) -> None:
        if self.session.redo():
            self.canvas.refresh_document()
            self._doc_edited()

    def select_all(self) -> None:
        doc = self.session.document
        if doc:
            self.canvas.select([s.id for l in doc.layers if l.visible and not l.locked for s in l.shapes])

    def _edit(self, label: str, fn) -> None:
        if self.session.document is None:
            return
        self.session.edit(label, fn)
        self.canvas.refresh_document()
        self._doc_edited()

    def _layer_edit(self, label: str, fn) -> None:
        self._edit(label, fn)

    def merge_selected(self) -> None:
        ids = self.canvas.selected_ids
        if len(ids) >= 2:
            res = {}
            self._edit("Fusionner", lambda d: res.update(id=ops.merge_shapes(d, ids)))
            if res.get("id"):
                self.canvas.select([res["id"]])

    def split_selected(self) -> None:
        ids = self.canvas.selected_ids
        out: list[str] = []
        self._edit("Separer", lambda d: [out.extend(ops.split_shape(d, i)) for i in ids])
        self.canvas.select(out)

    def apply_gradient(self) -> None:
        ids = self.canvas.selected_ids
        if not ids:
            return
        from PySide6.QtGui import QColor
        from PySide6.QtWidgets import QColorDialog
        c0 = QColorDialog.getColor(QColor("#ff0000"), self, "Couleur de depart")
        if not c0.isValid():
            return
        c1 = QColorDialog.getColor(QColor("#0000ff"), self, "Couleur d'arrivee")
        if not c1.isValid():
            return
        ang, ok = QInputDialog.getDouble(self, "Degrade", "Angle (0 = gauche -> droite, 90 = haut -> bas) :", 0.0, -360.0, 360.0, 1)
        if ok:
            self._edit("Degrade", lambda d: ops.set_gradient(d, ids, c0.name(), c1.name(), ang))

    def clear_gradient(self) -> None:
        ids = self.canvas.selected_ids
        self._edit("Retirer le degrade", lambda d: ops.clear_gradient(d, ids))

    def path_state(self, close: bool) -> None:
        ids = self.canvas.selected_ids

        def fn(d):
            for i in ids:
                if d.find(i) is None:
                    continue
                n = len(ops.ensure_path(d, i).subpaths)
                for si in range(n):
                    (ops.close_path if close else ops.open_path)(d, i, si)

        self._edit("Fermer le chemin" if close else "Ouvrir le chemin", fn)

    # ------------------------------------------------------------------ export
    def _pick_output(self, fmt: str, title: str, flt: str) -> Optional[tuple[Path, ConflictPolicy]]:
        s = self.session
        start = str(Path(self.settings["last_export_dir"] or ".") / f"{Path(s.name).stem or 'vecteur'}.{fmt}")
        path, _ = QFileDialog.getSaveFileName(self, title, start, flt, options=QFileDialog.Option.DontConfirmOverwrite)
        if not path:
            return None
        p = Path(path)
        if p.suffix.lower() != f".{fmt}":
            p = p.with_name(p.name + f".{fmt}")
        policy = ConflictPolicy.FAIL
        if p.exists():
            chosen = ask_conflict(self, p)
            if chosen is None or chosen is ConflictPolicy.SKIP:
                return None
            policy = chosen
        return p, policy

    def export(self, fmt: str) -> None:
        s = self.session
        if s.document is None:
            QMessageBox.information(self, "Export", "Lancez d'abord la vectorisation.")
            return
        exp = self.settings["export"]
        opts = None
        if fmt == "svg":
            d = SvgDialog(SvgOptions(**exp["svg"]), self)
            if d.exec() != QDialog.DialogCode.Accepted:
                return
            opts = d.options()
            exp["svg"] = {"optimize": opts.optimize, "precision": opts.precision}
        elif fmt == "pdf":
            pe = exp["pdf"]
            d = PdfDialog(PdfOptions(page=pe["page"], landscape=pe["landscape"], fit=pe["fit"], center=pe["center"], margin_mm=pe["margin_mm"]), self)
            if d.exec() != QDialog.DialogCode.Accepted:
                return
            opts = d.options()
            exp["pdf"] = {"page": opts.page, "landscape": opts.landscape, "fit": opts.fit, "center": opts.center, "margin_mm": opts.margin_mm}
        else:
            de = exp["dxf"]
            d = DxfPreviewDialog(s.document, DxfOptions(version=de["version"], units=de["units"], scale_ratio=de["scale"],
                                                        curves=de["curves"], tolerance=de["tolerance"], hatch=de.get("hatch", False)), self)
            if d.exec() != QDialog.DialogCode.Accepted:
                return
            opts = d.options()
            exp["dxf"] = {"version": opts.version, "units": opts.units, "scale": opts.scale_ratio, "curves": opts.curves, "tolerance": opts.tolerance, "hatch": opts.hatch}
        s.export_settings = exp
        names = {"svg": "SVG (*.svg)", "pdf": "PDF (*.pdf)", "dxf": "DXF (*.dxf)"}
        picked = self._pick_output(fmt, f"Exporter en {fmt.upper()}", names[fmt])
        if picked is None:
            return
        path, policy = picked
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            target, info = s.export(path, fmt, opts, policy)
        except Exception as exc:
            QApplication.restoreOverrideCursor()
            LOG.error("Export %s en echec : %s", fmt, exc)
            QMessageBox.critical(self, "Export impossible", str(exc))
            return
        QApplication.restoreOverrideCursor()
        self.settings["last_export_dir"] = str(path.parent)
        self.settings.save()
        if target is not None:
            self.progress_label.setText(f"Exporte : {target.name}")
            self.set_hint(f"{fmt.upper()} enregistre : {target}")

    def batch_dialog(self) -> None:
        BatchDialog(self.store, self.params.selected_preset_name() or self.settings["last_preset"], None, self).exec()

    # ------------------------------------------------------------------ projet
    def save_project(self, save_as: bool = False) -> None:
        s = self.session
        if not s.has_image:
            return
        path = self._project_path
        if save_as or path is None:
            start = str(Path(self.settings["last_open_dir"] or ".") / f"{Path(s.name).stem or 'projet'}{PROJECT_EXT}")
            p, _ = QFileDialog.getSaveFileName(self, "Enregistrer le projet", start, f"Projet Vektor (*{PROJECT_EXT})",
                                               options=QFileDialog.Option.DontConfirmOverwrite)
            if not p:
                return
            path = Path(p)
            if path.suffix.lower() != PROJECT_EXT:
                path = path.with_name(path.name + PROJECT_EXT)
            if path.exists() and path != self._project_path:
                chosen = ask_conflict(self, path)
                if chosen is None or chosen is ConflictPolicy.SKIP:
                    return
                if chosen is ConflictPolicy.ADD_NUMBER:
                    from ..export.fileio import unique_path
                    path = unique_path(path)
        try:
            s.preset_name = self.params.selected_preset_name()
            s.save_project(path)
        except Exception as exc:
            QMessageBox.critical(self, "Enregistrement impossible", str(exc))
            return
        self._project_path = path
        self.settings.add_recent(str(path))
        self._update_title()
        self.set_hint(f"Projet enregistre : {path.name}")

    # ------------------------------------------------------------------ plugins
    def run_tool(self, tool) -> None:
        if not self.session.has_image:
            QMessageBox.information(self, tool.label, "Ouvrez d'abord une image.")
            return
        ctx = ToolContext(
            ask_text=lambda title, label, default="": (lambda r: r[0] if r[1] else None)(QInputDialog.getText(self, title, label, text=default)),
            ask_file=lambda title, flt="": QFileDialog.getOpenFileName(self, title, "", flt)[0] or None,
            ask_dir=lambda title: QFileDialog.getExistingDirectory(self, title) or None,
            info=lambda msg: self.set_hint(msg))
        try:
            QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
            msg = tool.run(self.session, ctx)
        except ToolCancelled:
            return
        except Exception as exc:
            LOG.error("Outil %s en echec : %s", tool.name, exc)
            QMessageBox.critical(self, tool.label, f"{exc.__class__.__name__} : {exc}")
            return
        finally:
            while QApplication.overrideCursor():
                QApplication.restoreOverrideCursor()
        self.canvas.refresh_document()
        self._doc_edited()
        if self.tabs.currentIndex() in (0, 1):
            self.tabs.setCurrentIndex(3)
        LOG.info("Outil %s : %s", tool.name, msg)
        if msg:
            QMessageBox.information(self, tool.label, msg)

    # ------------------------------------------------------------------ aide
    def show_log(self) -> None:
        LogDialog(self.paths.logs, self).exec()

    def show_readme(self) -> None:
        for base in (self.paths.root, Path(__file__).resolve().parent.parent.parent):
            f = base / "README.md"
            if f.exists():
                TextDialog("Aide", f.read_text(encoding="utf-8"), self).exec()
                return
        TextDialog("Aide", about_text(), self).exec()

    # ------------------------------------------------------------------ fermeture
    def closeEvent(self, e) -> None:
        if not self._confirm_discard():
            e.ignore()
            return
        if self._vec_thread:
            self._vec_thread.cancel()
        for t in list(self._threads):
            t.cancel()
            t.wait(3000)
        self.settings["window"]["geometry"] = bytes(self.saveGeometry().toHex()).decode()
        self.settings.save()
        e.accept()
