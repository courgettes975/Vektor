"""Boites de dialogue : export SVG / PDF, apercu DXF, traitement par lot, journal, a propos."""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QPointF, QRectF, Qt, QThread, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QDesktopServices, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit, QMessageBox, QPlainTextEdit,
                               QProgressBar, QPushButton, QRadioButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QTextBrowser, QVBoxLayout, QWidget)

from .. import __version__
from ..batch import BatchOptions, BatchPolicy, BatchReport, collect_images, run_batch
from ..export import ConflictPolicy, DxfOptions, PdfOptions, SvgOptions
from ..export.dxf import VERSIONS, CadEntity, build_entities, entity_stats
from ..export.pdf import PAGE_SIZES_MM
from ..log import memory_lines
from ..model.document import Document
from ..paths import bundle_dir
from ..presets import PresetStore
from .tasks import TaskThread


# ---------------------------------------------------------------------------- conflits
def ask_conflict(parent: QWidget, path: Path) -> Optional[ConflictPolicy]:
    """Demande quoi faire quand ``path`` existe : Renommer / Ecraser / Ignorer / Annuler."""
    box = QMessageBox(parent)
    box.setIcon(QMessageBox.Icon.Warning)
    box.setWindowTitle("Le fichier existe deja")
    box.setText(f"« {path.name} » existe deja.")
    box.setInformativeText("Que voulez-vous faire ?")
    b_ren = box.addButton("Renommer", QMessageBox.ButtonRole.AcceptRole)
    b_over = box.addButton("Ecraser", QMessageBox.ButtonRole.DestructiveRole)
    b_skip = box.addButton("Ignorer", QMessageBox.ButtonRole.RejectRole)
    b_cancel = box.addButton("Annuler", QMessageBox.ButtonRole.RejectRole)
    box.setDefaultButton(b_ren)
    box.exec()
    c = box.clickedButton()
    if c is b_ren:
        return ConflictPolicy.ADD_NUMBER
    if c is b_over:
        return ConflictPolicy.OVERWRITE
    if c is b_skip:
        return ConflictPolicy.SKIP
    return None


# ---------------------------------------------------------------------------- SVG / PDF
class SvgDialog(QDialog):
    def __init__(self, opts: SvgOptions, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export SVG")
        f = QFormLayout(self)
        self.optimize = QCheckBox("Optimiser le SVG")
        self.optimize.setChecked(opts.optimize)
        self.optimize.setToolTip("Precision reduite, elements vides et metadonnees supprimes, styles factorises par calque")
        self.prec = QSpinBox()
        self.prec.setRange(0, 6)
        self.prec.setValue(opts.precision)
        f.addRow(self.optimize)
        f.addRow("Decimales :", self.prec)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def options(self) -> SvgOptions:
        return SvgOptions(optimize=self.optimize.isChecked(), precision=self.prec.value())


class PdfDialog(QDialog):
    def __init__(self, opts: PdfOptions, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Export PDF vectoriel")
        f = QFormLayout(self)
        self.page = QComboBox()
        for n in list(PAGE_SIZES_MM) + ["Custom"]:
            self.page.addItem("Personnalisee" if n == "Custom" else n, n)
        self.page.setCurrentIndex(max(0, self.page.findData(opts.page)))
        self.orient = QComboBox()
        self.orient.addItem("Portrait", False)
        self.orient.addItem("Paysage", True)
        self.orient.setCurrentIndex(1 if opts.landscape else 0)
        self.cw = QDoubleSpinBox()
        self.ch = QDoubleSpinBox()
        for s, v in ((self.cw, opts.custom_mm[0]), (self.ch, opts.custom_mm[1])):
            s.setRange(10, 5000)
            s.setValue(v)
            s.setSuffix(" mm")
        self.fit = QComboBox()
        self.fit.addItem("Adapter a la page", "fit")
        self.fit.addItem("Taille reelle", "actual")
        self.fit.setCurrentIndex(0 if opts.fit == "fit" else 1)
        self.center = QCheckBox("Centrer")
        self.center.setChecked(opts.center)
        self.margin = QDoubleSpinBox()
        self.margin.setRange(0, 200)
        self.margin.setValue(opts.margin_mm)
        self.margin.setSuffix(" mm")
        f.addRow("Format :", self.page)
        f.addRow("Orientation :", self.orient)
        f.addRow("Largeur perso :", self.cw)
        f.addRow("Hauteur perso :", self.ch)
        f.addRow("Mise a l'echelle :", self.fit)
        f.addRow(self.center)
        f.addRow("Marges :", self.margin)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.page.currentIndexChanged.connect(self._sync)
        self._sync()

    def _sync(self) -> None:
        custom = self.page.currentData() == "Custom"
        self.cw.setEnabled(custom)
        self.ch.setEnabled(custom)

    def options(self) -> PdfOptions:
        return PdfOptions(page=self.page.currentData(), landscape=bool(self.orient.currentData()),
                          custom_mm=(self.cw.value(), self.ch.value()), fit=self.fit.currentData(),
                          center=self.center.isChecked(), margin_mm=self.margin.value())


# ---------------------------------------------------------------------------- apercu DXF
ENTITY_COLORS = {"LINE": QColor(40, 110, 230), "LWPOLYLINE": QColor(30, 150, 60), "POLYLINE": QColor(30, 150, 60),
                 "CIRCLE": QColor(220, 50, 50), "ARC": QColor(235, 130, 20), "ELLIPSE": QColor(150, 60, 190),
                 "SPLINE": QColor(0, 150, 150)}


def entity_path(e: CadEntity) -> QPainterPath:
    """Trace de l'entite (coordonnees CAO, Y vers le haut : on inverse a l'affichage)."""
    p = QPainterPath()
    d = e.data
    if e.kind == "LINE":
        p.moveTo(*d["p0"])
        p.lineTo(*d["p1"])
    elif e.kind in ("LWPOLYLINE", "POLYLINE"):
        pts = d["points"]
        p.moveTo(*pts[0])
        for q in pts[1:]:
            p.lineTo(*q)
        if d["closed"]:
            p.closeSubpath()
    elif e.kind == "CIRCLE":
        c, r = d["center"], d["radius"]
        p.addEllipse(QPointF(*c), r, r)
    elif e.kind == "ARC":
        c, r = d["center"], d["radius"]
        a0, a1 = d["start"], d["end"]
        span = (a1 - a0) % 360.0 or 360.0
        n = max(8, int(span / 3))
        for i in range(n + 1):
            a = math.radians(a0 + span * i / n)
            q = (c[0] + r * math.cos(a), c[1] + r * math.sin(a))
            p.moveTo(*q) if i == 0 else p.lineTo(*q)
    elif e.kind == "ELLIPSE":
        c, mj, ratio = d["center"], d["major"], d["ratio"]
        rx = math.hypot(*mj)
        ang = math.atan2(mj[1], mj[0])
        for i in range(97):
            t = 2 * math.pi * i / 96
            x, y = rx * math.cos(t), rx * ratio * math.sin(t)
            q = (c[0] + x * math.cos(ang) - y * math.sin(ang), c[1] + x * math.sin(ang) + y * math.cos(ang))
            p.moveTo(*q) if i == 0 else p.lineTo(*q)
    elif e.kind == "SPLINE":
        from ezdxf.math import BSpline
        bs = BSpline(d["control_points"] and [(x, y, 0.0) for x, y in d["control_points"]], order=d["degree"] + 1, knots=d["knots"])
        pts = list(bs.approximate(max(16, len(d["control_points"]) * 6)))
        p.moveTo(pts[0][0], pts[0][1])
        for q in pts[1:]:
            p.lineTo(q[0], q[1])
    return p


class DxfCanvas(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(420, 320)
        self.entities: list[CadEntity] = []
        self._paths: list[tuple[QPainterPath, QColor]] = []
        self._zoom = 1.0
        self._pan = QPointF(0, 0)
        self._last: Optional[QPointF] = None
        self._fit_pending = True
        self._bounds = QRectF()

    def set_entities(self, ents: list[CadEntity]) -> None:
        self.entities = ents
        self._paths = [(entity_path(e), ENTITY_COLORS.get(e.kind, QColor(0, 0, 0))) for e in ents]
        r = QRectF()
        for p, _ in self._paths:
            r = r.united(p.boundingRect())
        self._bounds = r
        self._fit_pending = True
        self.update()

    def _fit(self) -> None:
        r = self._bounds
        if r.isEmpty() or r.width() <= 0:
            self._zoom, self._pan = 1.0, QPointF(0, 0)
            return
        self._zoom = 0.9 * min(self.width() / max(r.width(), 1e-9), self.height() / max(r.height(), 1e-9))
        c = r.center()
        self._pan = QPointF(self.width() / 2 - c.x() * self._zoom, self.height() / 2 + c.y() * self._zoom)

    def paintEvent(self, e) -> None:
        if self._fit_pending:
            self._fit()
            self._fit_pending = False
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor(30, 30, 34))
        p.translate(self._pan)
        p.scale(self._zoom, -self._zoom)  # Y CAO vers le haut
        for path, col in self._paths:
            pen = QPen(col, 0)
            p.setPen(pen)
            p.drawPath(path)

    def wheelEvent(self, e) -> None:
        f = 1.0015 ** e.angleDelta().y()
        pos = e.position()
        self._pan = pos - (pos - self._pan) * f
        self._zoom *= f
        self.update()

    def mousePressEvent(self, e) -> None:
        self._last = e.position()

    def mouseMoveEvent(self, e) -> None:
        if self._last is not None and e.buttons():
            self._pan += e.position() - self._last
            self._last = e.position()
            self.update()

    def mouseDoubleClickEvent(self, e) -> None:
        self._fit_pending = True
        self.update()


class DxfPreviewDialog(QDialog):
    """Apercu des entites CAO avec statistiques ; permet de regler les options puis d'exporter."""

    def __init__(self, doc: Document, opts: DxfOptions, parent=None) -> None:
        super().__init__(parent)
        self.doc = doc
        self.setWindowTitle("Apercu DXF")
        self.resize(900, 600)
        lay = QHBoxLayout(self)
        self.canvas = DxfCanvas()
        lay.addWidget(self.canvas, 1)
        side = QVBoxLayout()
        lay.addLayout(side)
        form = QFormLayout()
        self.version = QComboBox()
        for v in VERSIONS:
            self.version.addItem(v)
        self.version.setCurrentText(opts.version)
        self.units = QComboBox()
        for u in ("mm", "cm", "in"):
            self.units.addItem(u)
        self.units.setCurrentText(opts.units)
        self.scale = QComboBox()
        for label, ratio in (("1:1", 1.0), ("1:2", 2.0), ("1:5", 5.0), ("1:10", 10.0), ("Personnalisee", 0.0)):
            self.scale.addItem(label, ratio)
        self.custom = QDoubleSpinBox()
        self.custom.setRange(0.001, 100000)
        self.custom.setDecimals(3)
        self.custom.setPrefix("1 : ")
        self.custom.setValue(opts.scale_ratio if opts.scale_ratio not in (1.0, 2.0, 5.0, 10.0) else 1.0)
        idx = self.scale.findData(opts.scale_ratio)
        self.scale.setCurrentIndex(idx if idx >= 0 else 4)
        self.curves = QComboBox()
        self.curves.addItem("SPLINE (courbes exactes)", "spline")
        self.curves.addItem("Approximation par polylignes", "polyline")
        self.curves.setCurrentIndex(0 if opts.curves == "spline" else 1)
        self.tol = QDoubleSpinBox()
        self.tol.setDecimals(3)
        self.tol.setRange(0.001, 100)
        self.tol.setValue(opts.tolerance)
        self.hatch = QCheckBox("Remplissages (HATCH, R2000+)")
        self.hatch.setChecked(opts.hatch)
        form.addRow("Version DXF :", self.version)
        form.addRow("Unites :", self.units)
        form.addRow("Echelle :", self.scale)
        form.addRow("", self.custom)
        form.addRow("Courbes :", self.curves)
        form.addRow("Tolerance :", self.tol)
        form.addRow(self.hatch)
        side.addLayout(form)
        self.table = QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["Entites", "Nombre"])
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        side.addWidget(self.table, 1)
        self.warn = QLabel()
        self.warn.setWordWrap(True)
        side.addWidget(self.warn)
        bb = QDialogButtonBox()
        bb.addButton("Exporter...", QDialogButtonBox.ButtonRole.AcceptRole)
        bb.addButton(QDialogButtonBox.StandardButton.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        side.addWidget(bb)
        for w in (self.version, self.units, self.scale, self.curves):
            w.currentIndexChanged.connect(self.refresh)
        self.custom.valueChanged.connect(self.refresh)
        self.hatch.toggled.connect(self.refresh)
        self.tol.valueChanged.connect(self.refresh)
        self.refresh()

    def options(self) -> DxfOptions:
        ratio = self.scale.currentData()
        return DxfOptions(version=self.version.currentText(), units=self.units.currentText(),
                          scale_ratio=ratio if ratio else self.custom.value(), curves=self.curves.currentData(),
                          tolerance=self.tol.value(), hatch=self.hatch.isChecked())

    def refresh(self) -> None:
        self.custom.setEnabled(not self.scale.currentData())
        self.tol.setEnabled(self.curves.currentData() == "polyline")
        o = self.options()
        ents = build_entities(self.doc, o)
        self.canvas.set_entities(ents)
        st = entity_stats(ents)
        names = (("LINE", "Lines"), ("LWPOLYLINE", "Polylines"), ("CIRCLE", "Circles"), ("ARC", "Arcs"),
                 ("ELLIPSE", "Ellipses"), ("SPLINE", "Splines"), ("HATCH", "Hatches"))
        self.table.setRowCount(len(names) + 1)
        for r, (k, label) in enumerate(names):
            self.table.setItem(r, 0, QTableWidgetItem(label))
            self.table.setItem(r, 1, QTableWidgetItem(str(st.get(k, 0))))
        self.table.setItem(len(names), 0, QTableWidgetItem("Total entities"))
        self.table.setItem(len(names), 1, QTableWidgetItem(str(sum(st.values()))))
        if not self.doc.calibrated:
            self.warn.setText("<b>Attention :</b> l'echelle n'est pas etalonnee. Les dimensions sont indicatives "
                              "(96 DPI par defaut) ; utilisez « Etalonner » pour un DXF a l'echelle reelle.")
        else:
            self.warn.setText("Echelle etalonnee. La precision depend de la perspective et des deformations de l'image source.")


# ---------------------------------------------------------------------------- lot
class BatchDialog(QDialog):
    def __init__(self, store: PresetStore, current_preset: str, files: Optional[list[Path]] = None, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Traitement par lot")
        self.resize(560, 420)
        self.store = store
        self.files = files
        self.thread: Optional[TaskThread] = None
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.src = QLineEdit()
        b1 = QPushButton("Parcourir...")
        b1.clicked.connect(lambda: self._pick(self.src))
        h1 = QHBoxLayout()
        h1.addWidget(self.src, 1)
        h1.addWidget(b1)
        self.dst = QLineEdit()
        b2 = QPushButton("Parcourir...")
        b2.clicked.connect(lambda: self._pick(self.dst))
        h2 = QHBoxLayout()
        h2.addWidget(self.dst, 1)
        h2.addWidget(b2)
        if files:
            self.src.setText(f"{len(files)} fichier(s) deposes")
            self.src.setEnabled(False)
            b1.setEnabled(False)
        self.fmt = QComboBox()
        for f in ("svg", "pdf", "dxf"):
            self.fmt.addItem(f.upper(), f)
        self.preset = QComboBox()
        for p in store.all():
            self.preset.addItem(p.name)
        i = self.preset.findText(current_preset)
        self.preset.setCurrentIndex(max(i, 0))
        self.policy = QComboBox()
        for pol in BatchPolicy:
            self.policy.addItem(pol.value, pol)
        self.workers = QSpinBox()
        self.workers.setRange(1, 64)
        self.workers.setValue(max(1, (os.cpu_count() or 2) // 2))
        self.workers.setToolTip("Nombre d'images traitees en parallele (processus)")
        self.tree = QCheckBox("Conserver l'arborescence")
        self.tree.setChecked(True)
        self.rec = QCheckBox("Inclure les sous-dossiers")
        self.rec.setChecked(True)
        form.addRow("Dossier source :", h1)
        form.addRow("Dossier destination :", h2)
        form.addRow("Format :", self.fmt)
        form.addRow("Profil :", self.preset)
        form.addRow("Si le fichier existe :", self.policy)
        form.addRow("Processus en parallele :", self.workers)
        form.addRow(self.tree)
        form.addRow(self.rec)
        lay.addLayout(form)
        self.bar = QProgressBar()
        self.status = QLabel("")
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        lay.addWidget(self.bar)
        lay.addWidget(self.status)
        lay.addWidget(self.log, 1)
        row = QHBoxLayout()
        self.go = QPushButton("Demarrer")
        self.go.clicked.connect(self.start)
        self.cancel = QPushButton("Annuler le lot")
        self.cancel.setEnabled(False)
        self.cancel.clicked.connect(self._cancel)
        close = QPushButton("Fermer")
        close.clicked.connect(self.close)
        for b in (self.go, self.cancel, close):
            row.addWidget(b)
        lay.addLayout(row)

    def _pick(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choisir un dossier", edit.text())
        if d:
            edit.setText(d)

    def start(self) -> None:
        dst = Path(self.dst.text().strip())
        if not self.dst.text().strip():
            QMessageBox.warning(self, "Lot", "Choisissez un dossier de destination.")
            return
        if self.files:
            src, files = Path(os.path.commonpath([str(f.parent) for f in self.files])), self.files
        else:
            src, files = Path(self.src.text().strip()), None
            if not src.exists():
                QMessageBox.warning(self, "Lot", "Dossier source introuvable.")
                return
        preset = self.store.get(self.preset.currentText())
        opts = BatchOptions(src, dst, self.fmt.currentData(), preset, self.policy.currentData(), self.tree.isChecked(),
                            self.rec.isChecked(), None, files=files, workers=self.workers.value())
        n = len(files) if files else len(collect_images(src, opts.recursive))
        if n == 0:
            QMessageBox.information(self, "Lot", "Aucune image trouvee.")
            return
        self.bar.setRange(0, n)
        self.log.clear()
        self.go.setEnabled(False)
        self.cancel.setEnabled(True)

        def job(progress, token):
            def cb(i: int, total: int, name: str) -> None:
                progress(f"{i}/{total} : {name}", i / max(total, 1))
            return run_batch(opts, cb, token)

        self.thread = TaskThread(job)
        self.thread.progress.connect(self._progress)
        self.thread.succeeded.connect(self._done)
        self.thread.failed.connect(lambda m: self._finish(f"Erreur : {m}"))
        self.thread.cancelled.connect(lambda: self._finish("Lot annule."))
        self.thread.start()

    def _progress(self, label: str, frac: float) -> None:
        self.status.setText(label)
        self.bar.setValue(int(frac * self.bar.maximum()))

    def _done(self, rep: BatchReport) -> None:
        lines = [f"{len(rep.done)} fichier(s) cree(s), {len(rep.skipped)} ignore(s), {len(rep.failed)} echec(s) "
                 f"en {rep.seconds:.1f} s" + (" (annule)" if rep.cancelled else "")]
        lines += [f"ECHEC {n} : {e}" for n, e in rep.failed]
        lines += [f"IGNORE {n}" for n in rep.skipped]
        self.log.setPlainText("\n".join(lines))
        self.bar.setValue(self.bar.maximum())
        self._finish("Termine.")

    def _finish(self, msg: str) -> None:
        self.status.setText(msg)
        self.go.setEnabled(True)
        self.cancel.setEnabled(False)

    def _cancel(self) -> None:
        if self.thread:
            self.thread.cancel()

    def closeEvent(self, e) -> None:
        if self.thread and self.thread.isRunning():
            self.thread.cancel()
            self.thread.wait(5000)
        super().closeEvent(e)


# ---------------------------------------------------------------------------- journal / a propos
class LogDialog(QDialog):
    def __init__(self, log_dir: Path, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Journal technique")
        self.resize(820, 480)
        self.log_dir = log_dir
        lay = QVBoxLayout(self)
        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        lay.addWidget(self.text)
        row = QHBoxLayout()
        r = QPushButton("Actualiser")
        r.clicked.connect(self.refresh)
        c = QPushButton("Copier")
        c.clicked.connect(lambda: (self.text.selectAll(), self.text.copy()))
        o = QPushButton("Ouvrir le dossier des journaux")
        o.clicked.connect(lambda: QDesktopServices.openUrl(__import__("PySide6.QtCore", fromlist=["QUrl"]).QUrl.fromLocalFile(str(self.log_dir))))
        for b in (r, c, o):
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self.refresh()

    def refresh(self) -> None:
        self.text.setPlainText("\n".join(memory_lines()))
        sb = self.text.verticalScrollBar()
        sb.setValue(sb.maximum())


class TextDialog(QDialog):
    def __init__(self, title: str, markdown: str, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(760, 560)
        lay = QVBoxLayout(self)
        tb = QTextBrowser()
        tb.setOpenExternalLinks(False)
        tb.setMarkdown(markdown)
        lay.addWidget(tb)


def about_text() -> str:
    return (f"# Vektor {__version__}\n\nVectorisation locale d'images : raster -> SVG / PDF vectoriel / DXF.\n\n"
            "Tous les traitements sont effectues sur cet ordinateur ; aucune image n'est envoyee vers un service distant.\n\n"
            "Voir **Aide > Licences** pour les bibliotheques tierces.")


def licenses_text() -> str:
    for base in (bundle_dir(), bundle_dir() / "docs", Path(__file__).resolve().parent.parent.parent):
        f = base / "THIRD_PARTY_LICENSES.md"
        if f.exists():
            return f.read_text(encoding="utf-8")
    return "THIRD_PARTY_LICENSES.md introuvable."
