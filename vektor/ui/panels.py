"""Panneaux lateraux : parametres, informations, calques."""
from __future__ import annotations

from typing import Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QInputDialog, QLabel, QListWidget, QListWidgetItem, QPushButton, QScrollArea, QSlider,
                               QSpinBox, QToolButton, QVBoxLayout, QWidget)

from ..model.document import Document
from ..presets import PresetStore
from ..session import UNITS, Session
from ..vectorize import MODE_LABELS, MODES

SIMPLIF_LABELS = ((0, "tres fidele"), (25, "legere"), (50, "equilibree"), (75, "simplifiee"), (100, "maximale"))


def simplification_text(v: float) -> str:
    name = min(SIMPLIF_LABELS, key=lambda t: abs(t[0] - v))[1]
    return f"{v:.0f} %  ({name})"


class _Row(QWidget):
    """Etiquette + curseur + valeur numerique synchronises."""

    changed = Signal(float)

    def __init__(self, label: str, lo: float, hi: float, step: float = 1.0, decimals: int = 0, text_fn=None, tip: str = "") -> None:
        super().__init__()
        self.text_fn = text_fn
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.label = QLabel(label)
        self.label.setMinimumWidth(92)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.mult = 10 ** decimals
        self.slider.setRange(int(round(lo * self.mult)), int(round(hi * self.mult)))
        if decimals:
            self.spin: QWidget = QDoubleSpinBox()
            self.spin.setDecimals(decimals)
        else:
            self.spin = QSpinBox()
        self.spin.setRange(lo, hi)
        self.spin.setSingleStep(step)
        self.spin.setFixedWidth(64)
        lay.addWidget(self.label)
        lay.addWidget(self.slider, 1)
        lay.addWidget(self.spin)
        if tip:
            self.setToolTip(tip)
        self.slider.valueChanged.connect(self._from_slider)
        self.spin.valueChanged.connect(self._from_spin)

    def _from_slider(self, v: int) -> None:
        val = v / self.mult
        self.spin.blockSignals(True)
        self.spin.setValue(val)
        self.spin.blockSignals(False)
        self.changed.emit(val)

    def _from_spin(self, val: float) -> None:
        self.slider.blockSignals(True)
        self.slider.setValue(int(round(val * self.mult)))
        self.slider.blockSignals(False)
        self.changed.emit(float(val))

    def set_value(self, val: float) -> None:
        for w in (self.slider, self.spin):
            w.blockSignals(True)
        self.slider.setValue(int(round(val * self.mult)))
        self.spin.setValue(val)
        for w in (self.slider, self.spin):
            w.blockSignals(False)


class ParamsPanel(QWidget):
    preChanged = Signal()
    vecChanged = Signal()
    modeChanged = Signal()
    presetSelected = Signal(str)
    savePresetRequested = Signal()
    deletePresetRequested = Signal()
    unitChanged = Signal(str)
    calibrateRequested = Signal()
    rotateRequested = Signal(float)
    cropRequested = Signal()
    perspectiveRequested = Signal()
    resetTransformRequested = Signal()

    def __init__(self, session: Session, store: PresetStore, parent=None) -> None:
        super().__init__(parent)
        self.session = session
        self.store = store
        self._pre_widgets: list[tuple[str, object]] = []
        self._vec_widgets: list[tuple[str, object]] = []
        self._vis: dict[str, list[QWidget]] = {}
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QWidget()
        self.lay = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll)
        self._build_profile()
        self._build_vector()
        self._build_pre()
        self._build_geometry()
        self.lay.addStretch(1)
        self.reload_from_session()

    # ---------------------------------------------------------------- construction
    def _group(self, title: str) -> QVBoxLayout:
        g = QGroupBox(title)
        v = QVBoxLayout(g)
        v.setContentsMargins(6, 8, 6, 6)
        self.lay.addWidget(g)
        return v

    def _slider(self, lay, store: list, owner: str, attr: str, label: str, lo, hi, step=1.0, dec=0, text_fn=None,
                tip="", vis: Optional[str] = None) -> _Row:
        r = _Row(label, lo, hi, step, dec, text_fn, tip)
        lay.addWidget(r)
        target = self.session.pre if owner == "pre" else self.session.vec
        sig = self.preChanged if owner == "pre" else self.vecChanged

        def on(v: float, attr=attr, owner=owner, sig=sig) -> None:
            tgt = self.session.pre if owner == "pre" else self.session.vec
            cur = getattr(tgt, attr)
            setattr(tgt, attr, int(v) if isinstance(cur, int) and not isinstance(cur, bool) else float(v))
            self._update_text(attr)
            sig.emit()

        r.changed.connect(on)
        store.append((attr, r))
        if vis:
            for key in vis.split(","):
                self._vis.setdefault(key, []).append(r)
        return r

    def _check(self, lay, store, owner, attr, label, vis: Optional[str] = None, tip="") -> QCheckBox:
        c = QCheckBox(label)
        c.setToolTip(tip)
        lay.addWidget(c)
        sig = self.preChanged if owner == "pre" else self.vecChanged

        def on(v: bool, attr=attr, owner=owner, sig=sig) -> None:
            setattr(self.session.pre if owner == "pre" else self.session.vec, attr, bool(v))
            sig.emit()

        c.toggled.connect(on)
        store.append((attr, c))
        if vis:
            for key in vis.split(","):
                self._vis.setdefault(key, []).append(c)
        return c

    def _combo(self, lay, store, owner, attr, label, items: list[tuple[str, object]], vis: Optional[str] = None, emit_mode=False) -> QComboBox:
        w = QWidget()
        h = QHBoxLayout(w)
        h.setContentsMargins(0, 0, 0, 0)
        lb = QLabel(label)
        lb.setMinimumWidth(92)
        cb = QComboBox()
        for text, data in items:
            cb.addItem(text, data)
        h.addWidget(lb)
        h.addWidget(cb, 1)
        lay.addWidget(w)
        sig = self.preChanged if owner == "pre" else self.vecChanged

        def on(i: int, attr=attr, owner=owner, sig=sig) -> None:
            setattr(self.session.pre if owner == "pre" else self.session.vec, attr, cb.itemData(i))
            if emit_mode:
                self._apply_visibility()
                self.modeChanged.emit()
            sig.emit()

        cb.currentIndexChanged.connect(on)
        store.append((attr, cb))
        if vis:
            for key in vis.split(","):
                self._vis.setdefault(key, []).append(w)
        return cb

    def _build_profile(self) -> None:
        v = self._group("Profil")
        h = QHBoxLayout()
        self.preset_combo = QComboBox()
        self.preset_combo.activated.connect(lambda i: self.presetSelected.emit(self.preset_combo.itemText(i)))
        b1 = QToolButton()
        b1.setText("Enregistrer")
        b1.setToolTip("Enregistrer les reglages actuels comme profil utilisateur")
        b1.clicked.connect(self.savePresetRequested)
        b2 = QToolButton()
        b2.setText("Suppr.")
        b2.setToolTip("Supprimer le profil utilisateur selectionne")
        b2.clicked.connect(self.deletePresetRequested)
        h.addWidget(self.preset_combo, 1)
        h.addWidget(b1)
        h.addWidget(b2)
        v.addLayout(h)

    def _build_vector(self) -> None:
        v = self._group("Vectorisation")
        self.mode_combo = self._combo(v, self._vec_widgets, "vec", "mode", "Mode", [(MODE_LABELS[m], m) for m in MODES], emit_mode=True)
        self._combo(v, self._vec_widgets, "vec", "threshold_mode", "Seuil",
                    [("Automatique (Otsu)", "auto"), ("Manuel", "manual"), ("Adaptatif", "adaptive")], vis="bw,lineart,cad")
        self._slider(v, self._vec_widgets, "vec", "threshold", "Niveau", 0, 255, vis="bw,lineart,cad")
        self._slider(v, self._vec_widgets, "vec", "adaptive_block", "Bloc adapt.", 3, 151, 2, vis="bw,lineart,cad")
        self._slider(v, self._vec_widgets, "vec", "adaptive_c", "C adapt.", -30, 60, 1, 0, vis="bw,lineart,cad")
        self._check(v, self._vec_widgets, "vec", "invert", "Inverser (vectoriser le clair)", vis="bw,lineart,cad")
        self._combo(v, self._vec_widgets, "vec", "max_colors", "Couleurs max", [(str(n), n) for n in (2, 4, 8, 16, 32, 64)], vis="color,logo")
        self._check(v, self._vec_widgets, "vec", "stacked", "Couches empilees (sans trous)", vis="color,logo")
        self._slider(v, self._vec_widgets, "vec", "edge_low", "Aretes bas", 0, 255, vis="contours")
        self._slider(v, self._vec_widgets, "vec", "edge_high", "Aretes haut", 0, 255, vis="contours")
        self._slider(v, self._vec_widgets, "vec", "close_gap", "Fermeture", 0, 10, vis="contours")
        self._slider(v, self._vec_widgets, "vec", "min_thickness", "Epaisseur min.", 0, 20, 0.5, 1, vis="contours")
        self._slider(v, self._vec_widgets, "vec", "stroke_width", "Epaisseur trait", 0.1, 10, 0.1, 1, vis="contours,cad")
        self._check(v, self._vec_widgets, "vec", "centerline", "Lignes centrales (traits fins)", vis="lineart")
        self.simpl = self._slider(v, self._vec_widgets, "vec", "simplification", "Simplification", 0, 100, 5, 0,
                                  tip="0 % = tres fidele, 100 % = simplification maximale")
        self.simpl_label = QLabel()
        v.addWidget(self.simpl_label)
        self._slider(v, self._vec_widgets, "vec", "smoothing", "Lissage", 0, 100, 5, vis="bw,color,logo,contours,lineart")
        self._slider(v, self._vec_widgets, "vec", "min_area", "Taches (px2)", 0, 1000, 1, vis="bw,color,logo,lineart,cad")
        self._check(v, self._vec_widgets, "vec", "curve_fit", "Courbes de Bezier (sinon polylignes)", vis="bw,color,logo,contours,lineart")
        self._slider(v, self._vec_widgets, "vec", "corner_threshold", "Angle de coin", 10, 150, 5, vis="bw,color,logo,contours,lineart")
        self._combo(v, self._vec_widgets, "vec", "simplify_algo", "Algorithme", [("Douglas-Peucker", "rdp"), ("Visvalingam-Whyatt", "visvalingam")],
                    vis="bw,color,logo,lineart")
        self.tol_combo = self._combo(v, self._vec_widgets, "vec", "geometry_tolerance", "Tolerance geom.",
                                     [(f"{t:g}", t) for t in (0.01, 0.05, 0.1, 0.5, 1.0)], vis="cad")
        self.tol_combo.setToolTip("Ecart maximal entre le contour et la primitive (cercle, arc, ligne) dans l'unite du document.\n"
                                  "La precision d'un raster est limitee a ~0,5-0,75 px.")
        self._check(v, self._vec_widgets, "vec", "detect_shapes", "Reconnaitre lignes / arcs / cercles / ellipses", vis="cad")

    def _build_pre(self) -> None:
        v = self._group("Pretraitement")
        S = self._slider
        W = self._pre_widgets
        S(v, W, "pre", "brightness", "Luminosite", -100, 100)
        S(v, W, "pre", "contrast", "Contraste", -100, 100)
        S(v, W, "pre", "gamma", "Gamma", 0.2, 4.0, 0.05, 2)
        S(v, W, "pre", "saturation", "Saturation", -100, 100)
        S(v, W, "pre", "denoise", "Reduction bruit", 0, 30)
        S(v, W, "pre", "gaussian_blur", "Flou gaussien", 0, 10, 0.1, 1)
        S(v, W, "pre", "median_blur", "Flou median", 0, 15, 2)
        S(v, W, "pre", "sharpen", "Nettete", 0, 300, 10)
        self._check(v, W, "pre", "grayscale", "Niveaux de gris")
        self._check(v, W, "pre", "invert", "Inverser les couleurs")
        self._combo(v, W, "pre", "threshold_mode", "Seuillage", [("Aucun", "none"), ("Manuel", "manual"), ("Otsu", "otsu"), ("Adaptatif", "adaptive")])
        S(v, W, "pre", "threshold", "Niveau", 0, 255)
        S(v, W, "pre", "adaptive_block", "Bloc adapt.", 3, 151, 2)
        S(v, W, "pre", "adaptive_c", "C adapt.", -30, 60, 1, 0)
        S(v, W, "pre", "despeckle", "Anti-artefacts", 0, 500, 1, 0, tip="Supprime les taches de moins de N pixels")
        S(v, W, "pre", "morph_close", "Fermeture morph.", 0, 25)
        S(v, W, "pre", "morph_open", "Ouverture morph.", 0, 25)
        self._check(v, W, "pre", "remove_background", "Supprimer le fond (blanc -> transparent)")
        S(v, W, "pre", "bg_tolerance", "Tolerance fond", 1, 120)
        self._check(v, W, "pre", "bg_contiguous", "Seulement le fond relie aux bords")
        b = QPushButton("Reinitialiser le pretraitement")
        b.clicked.connect(self._reset_pre)
        v.addWidget(b)

    def _build_geometry(self) -> None:
        v = self._group("Echelle et geometrie de l'image")
        h = QHBoxLayout()
        h.addWidget(QLabel("Unite"))
        self.unit_combo = QComboBox()
        for u in UNITS:
            self.unit_combo.addItem(u, u)
        self.unit_combo.activated.connect(lambda i: self.unitChanged.emit(self.unit_combo.itemData(i)))
        h.addWidget(self.unit_combo, 1)
        v.addLayout(h)
        self.scale_label = QLabel()
        self.scale_label.setWordWrap(True)
        v.addWidget(self.scale_label)
        b = QPushButton("Etalonner (2 points + distance reelle)")
        b.clicked.connect(self.calibrateRequested)
        v.addWidget(b)
        h2 = QHBoxLayout()
        self.rot_spin = QDoubleSpinBox()
        self.rot_spin.setRange(-180, 180)
        self.rot_spin.setDecimals(1)
        self.rot_spin.setSuffix(" deg")
        self.rot_spin.setKeyboardTracking(False)
        self.rot_spin.valueChanged.connect(lambda x: self.rotateRequested.emit(float(x)))
        h2.addWidget(QLabel("Rotation"))
        h2.addWidget(self.rot_spin, 1)
        for text, delta in (("-90", -90.0), ("+90", 90.0)):
            bb = QToolButton()
            bb.setText(text)
            bb.clicked.connect(lambda _=False, d=delta: self._rot_by(d))
            h2.addWidget(bb)
        v.addLayout(h2)
        h3 = QHBoxLayout()
        bc = QPushButton("Recadrer")
        bc.setToolTip("Tracez un rectangle sur l'image")
        bc.clicked.connect(self.cropRequested)
        bp = QPushButton("Perspective")
        bp.setToolTip("Cliquez les 4 coins d'un objet rectangulaire pour le redresser")
        bp.clicked.connect(self.perspectiveRequested)
        br = QPushButton("Annuler")
        br.setToolTip("Retire rotation, recadrage et perspective")
        br.clicked.connect(self.resetTransformRequested)
        for x in (bc, bp, br):
            h3.addWidget(x)
        v.addLayout(h3)

    # ---------------------------------------------------------------- etat
    def _rot_by(self, d: float) -> None:
        v = self.rot_spin.value() + d
        v = ((v + 180) % 360) - 180
        self.rot_spin.setValue(v)

    def _reset_pre(self) -> None:
        from ..imaging.preprocess import PreprocessParams
        self.session.pre = PreprocessParams()
        self.reload_from_session()
        self.preChanged.emit()

    def _update_text(self, attr: str) -> None:
        if attr == "simplification":
            self.simpl_label.setText("Fidelite : " + simplification_text(self.session.vec.simplification))

    def reload_presets(self, select: str = "") -> None:
        self.preset_combo.blockSignals(True)
        self.preset_combo.clear()
        self.preset_combo.addItem("(personnalise)")
        for p in self.store.all():
            self.preset_combo.addItem(p.name + ("" if p.builtin else "  *"), p.name)
        self.preset_combo.blockSignals(False)
        if select:
            idx = next((i for i in range(self.preset_combo.count()) if self.preset_combo.itemData(i) == select), 0)
            self.preset_combo.setCurrentIndex(idx)

    def selected_preset_name(self) -> str:
        d = self.preset_combo.currentData()
        return d or ""

    def reload_from_session(self) -> None:
        s = self.session
        for attr, w in self._pre_widgets:
            self._push(w, getattr(s.pre, attr))
        for attr, w in self._vec_widgets:
            self._push(w, getattr(s.vec, attr))
        self.unit_combo.blockSignals(True)
        self.unit_combo.setCurrentIndex(max(0, self.unit_combo.findData(s.scale.unit)))
        self.unit_combo.blockSignals(False)
        self.rot_spin.blockSignals(True)
        self.rot_spin.setValue(s.transform.rotation)
        self.rot_spin.blockSignals(False)
        self.update_scale_label()
        self._update_text("simplification")
        self._apply_visibility()

    @staticmethod
    def _push(w, value) -> None:
        w.blockSignals(True)
        try:
            if isinstance(w, _Row):
                w.set_value(float(value))
            elif isinstance(w, QCheckBox):
                w.setChecked(bool(value))
            elif isinstance(w, QComboBox):
                i = w.findData(value)
                if i < 0 and isinstance(value, float):
                    w.addItem(f"{value:g}", value)
                    i = w.findData(value)
                w.setCurrentIndex(max(i, 0))
        finally:
            w.blockSignals(False)

    def update_scale_label(self) -> None:
        sc = self.session.scale
        if sc.unit == "px":
            self.scale_label.setText("Echelle : 1 px = 1 px (non calibree)")
        else:
            state = "etalonnee" if sc.calibrated else "estimee (DPI de l'image ou 96) - non fiable pour la CAO"
            self.scale_label.setText(f"Echelle : 1 px = {sc.units_per_px:.5g} {sc.unit}  [{state}]")

    def _apply_visibility(self) -> None:
        mode = self.session.vec.mode
        for key, widgets in self._vis.items():
            keys_visible = mode in key.split(",") if "," in key else key == mode
        shown: dict[QWidget, bool] = {}
        for key, widgets in self._vis.items():
            for w in widgets:
                shown[w] = shown.get(w, False) or key == mode
        for w, vis in shown.items():
            w.setVisible(vis)


class InfoPanel(QWidget):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self.image_box = QLabel("Aucune image")
        self.image_box.setWordWrap(True)
        self.image_box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.stats_box = QLabel("")
        self.stats_box.setTextFormat(Qt.TextFormat.RichText)
        self.stats_box.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        g1 = QGroupBox("Image")
        QVBoxLayout(g1).addWidget(self.image_box)
        g2 = QGroupBox("Resultat vectoriel")
        QVBoxLayout(g2).addWidget(self.stats_box)
        lay.addWidget(g1)
        lay.addWidget(g2)
        lay.addStretch(1)

    def show_image(self, session: Session) -> None:
        i = session.info
        if i is None:
            self.image_box.setText("Aucune image")
            return
        dpi = f"{i.dpi[0]:.0f} x {i.dpi[1]:.0f}" if i.dpi else "inconnu"
        col = f"{i.n_colors}{'+' if i.n_colors_capped else ''}"
        self.image_box.setText(
            f"<b>{i.name}</b><br>Dimensions : {i.width} x {i.height} px<br>Couleurs (estim.) : {col}<br>"
            f"Canal alpha : {'oui' if i.has_alpha else 'non'}<br>DPI : {dpi}<br>Taille du fichier : {i.file_size / 1024:.1f} Ko<br>Format : {i.fmt}")
        self.image_box.setTextFormat(Qt.TextFormat.RichText)

    def show_stats(self, doc: Optional[Document]) -> None:
        if doc is None:
            self.stats_box.setText("Pas encore de vectorisation.")
            return
        st = doc.stats()
        m = doc.meta
        before, after = m.get("points_before", 0), st.nodes
        red = (1 - after / before) * 100 if before else 0.0
        kinds = ", ".join(f"{k} : {v}" for k, v in sorted(st.by_kind.items()))
        scale = (f"1 px = {doc.units_per_px:.5g} {doc.unit}" if doc.unit != "px" else "pixels") + (" (etalonnee)" if doc.calibrated else "")
        self.stats_box.setText(
            f"<b>Paths : {st.paths}</b><br><b>Nodes : {st.nodes}</b><br><b>Colors : {st.colors}</b><br>"
            f"Calques : {len(doc.layers)}<br>Points avant optimisation : {before}<br>Points apres : {after}<br>"
            f"Reduction : {red:.1f} %<br>Types : {kinds}<br>Mode : {m.get('mode', '?')} - moteur : {m.get('engine', '?')}<br>"
            f"Temps de calcul : {m.get('time_s', 0):.2f} s<br>Echelle : {scale}")


class LayersPanel(QWidget):
    visibilityChanged = Signal(str, bool)
    lockToggled = Signal(str)
    renamed = Signal(str, str)
    deleteRequested = Signal(str)
    moveRequested = Signal(str, int)
    splitRequested = Signal(str)
    addRequested = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self.list = QListWidget()
        self.list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.list.itemChanged.connect(self._item_changed)
        self.list.itemDoubleClicked.connect(self._rename)
        lay.addWidget(self.list)
        row = QHBoxLayout()
        for text, tip, fn in (("+", "Nouveau calque", lambda: self.addRequested.emit()),
                              ("Verr.", "Verrouiller / deverrouiller", lambda: self._cur(self.lockToggled)),
                              ("Suppr.", "Supprimer le calque", lambda: self._cur(self.deleteRequested)),
                              ("Haut", "Monter", lambda: self._move(+1)), ("Bas", "Descendre", lambda: self._move(-1))):
            b = QToolButton()
            b.setText(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: f())
            row.addWidget(b)
        lay.addLayout(row)
        b = QPushButton("Un calque par couleur")
        b.setToolTip("Scinde le calque selectionne en un calque par couleur")
        b.clicked.connect(lambda: self._cur(self.splitRequested))
        lay.addWidget(b)
        self._updating = False

    def _cur(self, sig) -> None:
        it = self.list.currentItem()
        if it:
            sig.emit(it.data(Qt.ItemDataRole.UserRole))

    def _move(self, d: int) -> None:
        it = self.list.currentItem()
        if it:
            self.moveRequested.emit(it.data(Qt.ItemDataRole.UserRole), d)

    def _item_changed(self, it: QListWidgetItem) -> None:
        if not self._updating:
            self.visibilityChanged.emit(it.data(Qt.ItemDataRole.UserRole), it.checkState() == Qt.CheckState.Checked)

    def _rename(self, it: QListWidgetItem) -> None:
        lid = it.data(Qt.ItemDataRole.UserRole)
        name, ok = QInputDialog.getText(self, "Renommer le calque", "Nom :", text=it.data(Qt.ItemDataRole.UserRole + 1))
        if ok and name.strip():
            self.renamed.emit(lid, name.strip())

    def show_document(self, doc: Optional[Document], keep: Optional[str] = None) -> None:
        self._updating = True
        cur = keep or (self.list.currentItem().data(Qt.ItemDataRole.UserRole) if self.list.currentItem() else None)
        self.list.clear()
        if doc is not None:
            for layer in reversed(doc.layers):  # le calque du dessus en premier
                it = QListWidgetItem(("[verrouille] " if layer.locked else "") + f"{layer.name}  ({len(layer.shapes)})")
                it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                it.setCheckState(Qt.CheckState.Checked if layer.visible else Qt.CheckState.Unchecked)
                it.setData(Qt.ItemDataRole.UserRole, layer.id)
                it.setData(Qt.ItemDataRole.UserRole + 1, layer.name)
                self.list.addItem(it)
                if layer.id == cur:
                    self.list.setCurrentItem(it)
        self._updating = False
