"""Session de travail (sans Qt) : image, parametres, resultat vectoriel, historique, projet, journal."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, Optional, Union

import numpy as np

from . import __version__
from .edit import ops
from .export import ConflictPolicy, DxfOptions, PdfOptions, SvgOptions, export_to_file
from .imaging.loader import ImageInfo, encode_png, load_image, load_image_bytes
from .imaging.preprocess import PreprocessParams, preprocess
from .imaging.transform import ImageTransform, apply_transform
from .log import get_logger, safe_name
from .model.document import Document
from .model.history import History
from .pipeline import PipelineResult, ScaleInfo, run_pipeline
from .project import ProjectData, read_project, write_project
from .vectorize import CancelToken, VectorizeParams

LOG = get_logger()
UNITS = ("px", "mm", "cm", "in")
_MM = {"px": 25.4 / 96.0, "mm": 1.0, "cm": 10.0, "in": 25.4}


class Session:
    def __init__(self) -> None:
        self.source: Optional[np.ndarray] = None
        self.source_bytes: bytes = b""
        self.info: Optional[ImageInfo] = None
        self.name: str = ""
        self.transform = ImageTransform()
        self.pre = PreprocessParams()
        self.vec = VectorizeParams()
        self.scale = ScaleInfo()
        self.preset_name = ""
        self.document: Optional[Document] = None
        self.history = History()
        self.dirty = False
        self.export_settings: dict[str, Any] = {}
        self.last_result: Optional[PipelineResult] = None
        self._work_cache: Optional[tuple[str, np.ndarray]] = None
        self._live_backup: Optional[Document] = None

    # ------------------------------------------------------------------ image
    def open_path(self, path: Union[str, Path]) -> ImageInfo:
        rgba, info = load_image(path)
        with open(path, "rb") as fh:
            raw = fh.read()
        self._set_source(rgba, info, raw)
        LOG.info("Image importee : %s - %dx%d px - %s couleurs - alpha=%s", safe_name(path), info.width, info.height,
                 info.n_colors, info.has_alpha)
        return info

    def ensure_document(self) -> Document:
        """Cree un document vide aux dimensions de l'image de travail si necessaire (outils / plugins)."""
        if self.document is None:
            if self.source is None:
                raise RuntimeError("Aucune image")
            h, w = self.working_image().shape[:2]
            self.document = Document(float(w), float(h), [], self.scale.unit, self.scale.units_per_px, self.scale.calibrated)
            self.history.reset(self.document, "Document vide")
        return self.document

    def open_vector(self, path: Union[str, Path]) -> Document:
        """Importe un SVG / PDF existant : le document vectoriel est directement editable et exportable.

        Une image blanche de la taille du document sert de fond (la vectorisation d'une image reste possible mais
        remplacerait le document)."""
        from .imports import import_vector
        doc = import_vector(path)
        w, h = max(1, int(round(doc.width))), max(1, int(round(doc.height)))
        if w * h > 40_000_000:
            raise ValueError("Document trop grand pour l'import.")
        blank = np.full((h, w, 4), 255, np.uint8)
        raw = encode_png(blank)
        name = Path(str(path)).name
        info = ImageInfo(w, h, 1, False, False, None, Path(str(path)).stat().st_size, Path(name).suffix.lstrip(".").upper(), name)
        self._set_source(blank, info, raw)
        self.scale = ScaleInfo(doc.unit, doc.units_per_px, doc.calibrated)
        self.document = doc
        self.history.reset(doc, "Import")
        self.dirty = True
        LOG.info("Import vectoriel : %s - %d formes, %d noeuds%s", safe_name(path), doc.shape_count(), doc.stats().nodes,
                 " - avertissements : " + "; ".join(doc.meta.get("import_warnings", [])) if doc.meta.get("import_warnings") else "")
        return doc

    def open_array(self, rgba: np.ndarray, name: str = "presse-papiers.png") -> ImageInfo:
        from .imaging.loader import estimate_colors
        rgba = np.ascontiguousarray(rgba, dtype=np.uint8)
        raw = encode_png(rgba)
        n, capped = estimate_colors(rgba)
        info = ImageInfo(rgba.shape[1], rgba.shape[0], n, capped, bool((rgba[..., 3] < 255).any()), None, len(raw), "PNG", name)
        self._set_source(rgba, info, raw)
        LOG.info("Image importee : %s - %dx%d px", name, info.width, info.height)
        return info

    def _set_source(self, rgba: np.ndarray, info: ImageInfo, raw: bytes) -> None:
        self.source, self.info, self.source_bytes, self.name = rgba, info, raw, info.name
        self.transform = ImageTransform()
        self.document = None
        self.last_result = None
        self.history.reset(None)
        self._work_cache = None
        self.dirty = False
        self.scale = ScaleInfo(self.scale.unit if self.scale.unit != "px" else "px", 1.0, False)
        self.set_unit(self.scale.unit)

    @property
    def has_image(self) -> bool:
        return self.source is not None

    # ------------------------------------------------------------------ images derivees
    def working_image(self) -> np.ndarray:
        if self.source is None:
            raise RuntimeError("Aucune image")
        key = repr(self.transform.to_dict())
        if self._work_cache is None or self._work_cache[0] != key:
            self._work_cache = (key, apply_transform(self.source, self.transform))
        return self._work_cache[1]

    def preview_processed(self, max_dim: int = 1600) -> np.ndarray:
        """Apercu du pretraitement (sur une version reduite pour rester fluide)."""
        import cv2
        img = self.working_image()
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            f = max_dim / max(h, w)
            img = cv2.resize(img, (max(1, int(w * f)), max(1, int(h * f))), interpolation=cv2.INTER_AREA)
        return preprocess(img, self.pre)

    # ------------------------------------------------------------------ echelle
    def set_unit(self, unit: str) -> None:
        """Change l'unite du document en conservant la taille physique (calibree) ou la valeur par defaut (DPI/96)."""
        if unit not in UNITS:
            raise ValueError(unit)
        if self.scale.calibrated:
            mm_per_px = self.scale.units_per_px * _MM[self.scale.unit]
            self.scale = ScaleInfo(unit, mm_per_px / _MM[unit], True)
        else:
            dpi = (self.info.dpi[0] if self.info and self.info.dpi else 96.0)
            mm_per_px = 25.4 / dpi
            self.scale = ScaleInfo(unit, 1.0 if unit == "px" else mm_per_px / _MM[unit], False)
        self._apply_scale()

    def calibrate(self, p0: tuple[float, float], p1: tuple[float, float], real_distance: float, unit: str) -> float:
        """« Cette distance sur l'image vaut ``real_distance`` ``unit`` » -> echelle. Renvoie unites/px."""
        d_px = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        if d_px < 1e-6 or real_distance <= 0:
            raise ValueError("Distance nulle : choisissez deux points distincts et une longueur positive.")
        if unit == "px":
            raise ValueError("Choisissez une unite physique (mm, cm, in).")
        self.scale = ScaleInfo(unit, real_distance / d_px, True)
        self._apply_scale()
        LOG.info("Echelle etalonnee : %.4f %s/px", self.scale.units_per_px, unit)
        return self.scale.units_per_px

    def _apply_scale(self) -> None:
        if self.document is not None:
            self.document.unit = self.scale.unit
            self.document.units_per_px = self.scale.units_per_px
            self.document.calibrated = self.scale.calibrated

    # ------------------------------------------------------------------ vectorisation
    def vectorize(self, progress: Optional[Callable[[str, float], None]] = None,
                  token: Optional[CancelToken] = None) -> PipelineResult:
        """Calcule le resultat. Le document n'est remplace qu'en cas de succes (annulation sans effet de bord)."""
        if self.source is None:
            raise RuntimeError("Aucune image")
        result = run_pipeline(self.source, self.transform, self.pre, self.vec, self.scale, progress, token)
        self.apply_result(result)
        return result

    def apply_result(self, result: PipelineResult) -> None:
        self.last_result = result
        self.document = result.document
        self.history.reset(self.document, "Vectorisation")
        self.dirty = True
        m = result.document.meta
        before, after = m.get("points_before", 0), m.get("points_after", 0)
        red = (1 - after / before) * 100 if before else 0.0
        LOG.info("Vectorisation : mode=%s moteur=%s contours=%s chemins=%s noeuds %s->%s (-%.0f%%) en %.2fs",
                 m.get("mode"), m.get("engine"), m.get("contours"), m.get("paths"), before, after, red, m.get("time_s", 0))

    # ------------------------------------------------------------------ edition
    def edit(self, label: str, fn: Callable[[Document], Any]) -> Any:
        """Applique ``fn(doc)`` sur un instantane puis l'enregistre dans l'historique."""
        if self.document is None:
            raise RuntimeError("Aucun document")
        new = self.document.snapshot()
        res = fn(new)
        self.document = new
        self.history.push(label, new)
        self.dirty = True
        return res

    # edition « en direct » (glisser un noeud) : un seul point d'historique a la fin du geste
    def begin_live(self) -> None:
        if self.document is not None:
            self._live_backup = self.document.snapshot()

    def commit_live(self, label: str) -> None:
        if self.document is not None:
            self.history.push(label, self.document)
            self.dirty = True
        self._live_backup = None

    def abort_live(self) -> None:
        if getattr(self, "_live_backup", None) is not None:
            self.document = self._live_backup
        self._live_backup = None

    def undo(self) -> bool:
        d = self.history.undo()
        if d is None:
            return False
        self.document = d
        self._apply_scale()
        return True

    def redo(self) -> bool:
        d = self.history.redo()
        if d is None:
            return False
        self.document = d
        self._apply_scale()
        return True

    # ------------------------------------------------------------------ export
    def export(self, path: Union[str, Path], fmt: str, options: Any = None,
               policy: ConflictPolicy = ConflictPolicy.FAIL):
        if self.document is None:
            raise RuntimeError("Rien a exporter : lancez d'abord la vectorisation.")
        t = time.perf_counter()
        target, info = export_to_file(self.document, path, fmt, options, policy)
        if target is not None:
            LOG.info("Export %s : %s (%.2fs)", fmt.upper(), safe_name(target), time.perf_counter() - t)
            if fmt.lower() == "dxf" and not self.scale.calibrated:
                LOG.warning("DXF exporte sans etalonnage d'echelle : dimensions indicatives (96 DPI par defaut).")
        return target, info

    # ------------------------------------------------------------------ projet
    def save_project(self, path: Union[str, Path]) -> None:
        if self.source is None:
            raise RuntimeError("Aucune image")
        write_project(path, ProjectData(self.source_bytes, self.name, self.transform, self.pre, self.vec, self.scale,
                                        self.document, self.preset_name, self.export_settings))
        self.dirty = False
        LOG.info("Projet enregistre : %s", safe_name(path))

    def load_project(self, path: Union[str, Path]) -> None:
        data = read_project(path)
        rgba, info = load_image_bytes(data.source_bytes, data.source_name)
        self._set_source(rgba, info, data.source_bytes)
        self.transform, self.pre, self.vec, self.scale = data.transform, data.pre, data.vec, data.scale
        self.preset_name = data.preset_name
        self.export_settings = data.export_settings
        self.document = data.document
        self.history.reset(self.document, "Projet ouvert")
        self._work_cache = None
        self._apply_scale()
        self.dirty = False
        LOG.info("Projet ouvert : %s", safe_name(path))
