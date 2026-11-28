"""Pipeline complet : transformation -> pretraitement -> vectorisation (sans dependance Qt)."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from .imaging.preprocess import PreprocessParams, preprocess
from .imaging.transform import ImageTransform, apply_transform
from .model.document import Document
from .vectorize import CancelToken, VectorizeContext, VectorizeParams, get_engine


@dataclass
class ScaleInfo:
    unit: str = "px"            # px | mm | cm | in
    units_per_px: float = 1.0
    calibrated: bool = False

    def to_dict(self) -> dict:
        return {"unit": self.unit, "units_per_px": self.units_per_px, "calibrated": self.calibrated}

    @staticmethod
    def from_dict(d: dict) -> "ScaleInfo":
        return ScaleInfo(d.get("unit", "px"), float(d.get("units_per_px", 1.0)), bool(d.get("calibrated", False)))


@dataclass
class PipelineResult:
    document: Document
    working_image: np.ndarray
    processed_image: np.ndarray
    timings: dict[str, float] = field(default_factory=dict)


def run_pipeline(source_rgba: np.ndarray, transform: Optional[ImageTransform], pre: PreprocessParams,
                 vec: VectorizeParams, scale: ScaleInfo,
                 progress: Optional[Callable[[str, float], None]] = None,
                 token: Optional[CancelToken] = None) -> PipelineResult:
    token = token or CancelToken()
    timings: dict[str, float] = {}
    t = time.perf_counter()
    if progress:
        progress("Transformation de l'image", 0.0)
    token.check()
    work = apply_transform(source_rgba, transform)
    timings["transform"] = time.perf_counter() - t
    t = time.perf_counter()
    if progress:
        progress("Pretraitement", 0.02)
    processed = preprocess(work, pre, token.check)
    timings["preprocess"] = time.perf_counter() - t

    def sub(label: str, frac: float) -> None:
        if progress:
            progress(label, 0.05 + 0.95 * frac)

    ctx = VectorizeContext(progress=sub, token=token, units_per_px=scale.units_per_px, unit=scale.unit)
    t = time.perf_counter()
    doc = get_engine(vec.engine).vectorize(processed, vec, ctx)
    timings["vectorize"] = time.perf_counter() - t
    doc.unit = scale.unit
    doc.units_per_px = scale.units_per_px
    doc.calibrated = scale.calibrated
    return PipelineResult(doc, work, processed, timings)
