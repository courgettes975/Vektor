"""Profils (presets) integres et utilisateur."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from .imaging.preprocess import PreprocessParams
from .settings import atomic_write_bytes
from .vectorize.base import VectorizeParams


@dataclass
class Preset:
    name: str
    pre: dict = field(default_factory=dict)
    vec: dict = field(default_factory=dict)
    builtin: bool = False
    description: str = ""

    def preprocess_params(self) -> PreprocessParams:
        return PreprocessParams.from_dict(self.pre)

    def vectorize_params(self) -> VectorizeParams:
        return VectorizeParams.from_dict(self.vec)

    def to_dict(self) -> dict:
        return {"name": self.name, "pre": self.pre, "vec": self.vec, "description": self.description, "version": 1}

    @staticmethod
    def from_dict(d: dict, builtin: bool = False) -> "Preset":
        return Preset(str(d["name"]), dict(d.get("pre", {})), dict(d.get("vec", {})), builtin, str(d.get("description", "")))


def _b(name: str, desc: str, vec: dict, pre: Optional[dict] = None) -> Preset:
    return Preset(name, pre or {}, vec, True, desc)


BUILTIN_PRESETS: list[Preset] = [
    _b("LOGO", "Logos a aplats : peu de points, courbes propres",
       {"mode": "logo", "max_colors": 8, "simplification": 30, "smoothing": 25, "min_area": 12, "corner_threshold": 50}),
    _b("SIGNATURE", "Signatures et paraphes (noir sur clair)",
       {"mode": "bw", "threshold_mode": "auto", "simplification": 20, "smoothing": 30, "min_area": 6},
       {"contrast": 15, "despeckle": 4}),
    _b("LINE ART", "Croquis, encre, crayon, schemas",
       {"mode": "lineart", "threshold_mode": "auto", "simplification": 15, "smoothing": 10, "min_area": 3},
       {"median_blur": 3}),
    _b("DESSIN TECHNIQUE", "Plans et dessins techniques pour DXF (lignes, arcs, cercles)",
       {"mode": "cad", "threshold_mode": "auto", "simplification": 10, "smoothing": 5, "min_area": 6,
        "geometry_tolerance": 0.5, "detect_shapes": True, "stroke_width": 1.0}),
    _b("PHOTO COULEUR", "Images riches en couleurs (16 couleurs)",
       {"mode": "color", "max_colors": 16, "simplification": 35, "smoothing": 30, "min_area": 20},
       {"gaussian_blur": 0.8}),
    _b("ICONE", "Pictogrammes et symboles",
       {"mode": "logo", "max_colors": 4, "simplification": 40, "smoothing": 30, "min_area": 10, "corner_threshold": 45}),
    _b("SILHOUETTE", "Formes pleines noires, bords doux",
       {"mode": "bw", "threshold_mode": "auto", "simplification": 35, "smoothing": 35, "min_area": 30}),
]


def builtin_by_name(name: str) -> Optional[Preset]:
    for p in BUILTIN_PRESETS:
        if p.name.lower() == name.lower():
            return p
    return None


def _slug(name: str) -> str:
    s = re.sub(r"[^\w\-]+", "_", name, flags=re.UNICODE).strip("_")
    return s or "profil"


class PresetStore:
    """Profils utilisateur : un fichier JSON par profil dans ``presets/``."""

    def __init__(self, directory: Path) -> None:
        self.dir = directory

    def user_presets(self) -> list[Preset]:
        out: list[Preset] = []
        if self.dir.is_dir():
            for f in sorted(self.dir.glob("*.json")):
                try:
                    out.append(Preset.from_dict(json.loads(f.read_text(encoding="utf-8"))))
                except (OSError, ValueError, KeyError):
                    continue
        return out

    def all(self) -> list[Preset]:
        user = self.user_presets()
        names = {p.name.lower() for p in user}
        return [p for p in BUILTIN_PRESETS if p.name.lower() not in names] + user

    def get(self, name: str) -> Optional[Preset]:
        for p in self.all():
            if p.name.lower() == name.lower():
                return p
        return None

    def save(self, preset: Preset) -> Path:
        path = self.dir / f"{_slug(preset.name)}.json"
        atomic_write_bytes(path, json.dumps(preset.to_dict(), indent=2, ensure_ascii=False).encode("utf-8"))
        return path

    def delete(self, name: str) -> bool:
        for f in self.dir.glob("*.json"):
            try:
                if json.loads(f.read_text(encoding="utf-8")).get("name", "").lower() == name.lower():
                    f.unlink()
                    return True
            except (OSError, ValueError):
                continue
        return False
