"""Reglages utilisateur persistants (JSON, ecritures atomiques)."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

DEFAULTS: dict[str, Any] = {
    "recent_files": [],
    "last_open_dir": "",
    "last_export_dir": "",
    "last_preset": "LOGO",
    "export": {
        "svg": {"optimize": True, "precision": 2},
        "pdf": {"page": "A4", "landscape": False, "fit": "fit", "center": True, "margin_mm": 10.0},
        "dxf": {"version": "R2010", "units": "mm", "scale": 1.0, "curves": "spline", "tolerance": 0.1, "hatch": False},
    },
    # Aucune fonction reseau n'existe dans Vektor ; ce drapeau est reserve a
    # d'eventuelles extensions futures et reste desactive par defaut.
    "cloud_features_enabled": False,
    "window": {},
}


def atomic_write_bytes(path: Path, data: bytes) -> None:
    """Ecrit ``data`` dans ``path`` sans jamais laisser un fichier tronque."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp_", suffix=".part")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


class Settings:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.data: dict[str, Any] = json.loads(json.dumps(DEFAULTS))
        self.load()

    def load(self) -> None:
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self._merge(self.data, loaded)
        except (OSError, ValueError):
            pass

    @staticmethod
    def _merge(dst: dict, src: dict) -> None:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(dst.get(k), dict):
                Settings._merge(dst[k], v)
            else:
                dst[k] = v

    def save(self) -> None:
        try:
            atomic_write_bytes(self.path, json.dumps(self.data, indent=2, ensure_ascii=False).encode("utf-8"))
        except OSError:
            pass

    def add_recent(self, path: str, limit: int = 10) -> None:
        rec = [p for p in self.data["recent_files"] if p != path]
        rec.insert(0, path)
        self.data["recent_files"] = rec[:limit]

    def __getitem__(self, key: str) -> Any:
        return self.data[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self.data[key] = value
