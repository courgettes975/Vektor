"""Interface des moteurs de vectorisation + registre (extensible par plugins)."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, asdict, fields, field
from typing import Callable, Optional

import numpy as np

from ..model.document import Document

MODES = ("bw", "color", "contours", "lineart", "logo", "cad")
MODE_LABELS = {
    "bw": "Noir et blanc",
    "color": "Couleurs",
    "contours": "Contours",
    "lineart": "Line art",
    "logo": "Logo",
    "cad": "Dessin technique / CAO",
}


class Cancelled(Exception):
    """Levee quand l'utilisateur annule le calcul (le projet n'est pas modifie)."""


class CancelToken:
    def __init__(self) -> None:
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    def check(self) -> None:
        if self._cancelled:
            raise Cancelled()


@dataclass
class VectorizeParams:
    engine: str = "contour"
    mode: str = "bw"
    # --- seuil ---
    threshold_mode: str = "auto"      # auto (Otsu) | manual | adaptive
    threshold: int = 128
    adaptive_block: int = 31
    adaptive_c: float = 10.0
    invert: bool = False              # vectoriser le clair plutot que le sombre
    # --- couleurs ---
    max_colors: int = 8
    stacked: bool = True              # couches empilees (pas de trous entre couleurs)
    # --- qualite ---
    simplification: float = 25.0      # 0..100 %
    smoothing: float = 15.0           # 0..100 %
    min_area: float = 4.0             # px^2 : taches ignorees
    curve_fit: bool = True            # courbes de Bezier (sinon polylignes)
    corner_threshold: float = 55.0    # degres
    simplify_algo: str = "rdp"        # rdp | visvalingam (mode polylignes)
    # --- contours / traits ---
    edge_low: float = 50.0
    edge_high: float = 150.0
    min_thickness: float = 2.0        # longueur minimale (px) d'un trait conserve
    close_gap: int = 2                # fermeture des contours (px)
    stroke_width: float = 1.0
    centerline: bool = False          # line art : lignes centrales plutot que contours remplis
    # --- CAO ---
    geometry_tolerance: float = 0.5   # unites du document
    detect_shapes: bool = True
    thin_limit: float = 0.0           # 0 = auto : largeur max (px) d'un trait traite comme ligne
    snap_junctions: bool = True       # jonctions exactes (T, L) entre traits
    detect_dashes: bool = True        # pointilles / tirets -> une ligne a trait interrompu
    detect_dimensions: bool = True    # lignes de cote (2 fleches) -> calque 'Cotes'
    # --- performance ---
    max_dimension: int = 4000         # redimensionne en interne au-dela (coordonnees conservees)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "VectorizeParams":
        names = {f.name for f in fields(VectorizeParams)}
        return VectorizeParams(**{k: v for k, v in d.items() if k in names})


@dataclass
class VectorizeContext:
    """Contexte d'execution : progression, annulation, echelle."""
    progress: Optional[Callable[[str, float], None]] = None
    token: CancelToken = field(default_factory=CancelToken)
    units_per_px: float = 1.0
    unit: str = "px"

    def step(self, label: str, fraction: float) -> None:
        self.token.check()
        if self.progress:
            self.progress(label, max(0.0, min(1.0, fraction)))


class VectorizerEngine(ABC):
    """Contrat commun a tous les moteurs.

    Un moteur recoit une image RGBA (deja pretraitee) et renvoie un
    :class:`Document`.  Les coordonnees du document sont en pixels de l'image
    recue.  ``meta['points_before']`` doit indiquer le nombre de points bruts.
    """

    name: str = "base"
    label: str = "Moteur"
    modes: tuple[str, ...] = ()

    @abstractmethod
    def vectorize(self, rgba: np.ndarray, params: VectorizeParams, ctx: VectorizeContext) -> Document:
        ...


_ENGINES: dict[str, VectorizerEngine] = {}


def register_engine(engine: VectorizerEngine) -> None:
    _ENGINES[engine.name] = engine


def get_engine(name: str) -> VectorizerEngine:
    if name not in _ENGINES:
        raise KeyError(f"Moteur de vectorisation inconnu : {name}")
    return _ENGINES[name]


def list_engines() -> list[VectorizerEngine]:
    return list(_ENGINES.values())


def now() -> float:
    return time.perf_counter()
