"""Resolution des dossiers de l'application (mode portable ou installe).

Regles :
* ``VEKTOR_HOME`` (variable d'environnement) force le dossier de donnees.
* Si un fichier ``portable.flag`` existe a cote de l'executable (ou a la racine
  du projet en developpement), tout est stocke dans des dossiers *relatifs* a
  l'application : ``config/``, ``presets/``, ``plugins/``, ``logs/``.
* Sinon les donnees utilisateur vont dans ``%APPDATA%/Vektor`` (ou
  ``~/.config/vektor`` hors Windows).
* Si le dossier portable n'est pas inscriptible (ex. cle USB en lecture
  seule), repli automatique sur le dossier utilisateur.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

PORTABLE_FLAG = "portable.flag"


def app_root() -> Path:
    """Dossier de donnees de l'application : en version gelee, l'UNIQUE dossier a cote de l'exe
    (``Vektor_Data``, qui contient aussi les bibliotheques) ; en developpement, la racine du depot."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        return Path(meipass).resolve() if meipass else Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def bundle_dir() -> Path:
    """Dossier des ressources embarquees (PyInstaller ``_MEIPASS`` ou source)."""
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", app_root()))
    return Path(__file__).resolve().parent.parent


def _writable(directory: Path) -> bool:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        probe = directory / ".vektor_write_test"
        probe.write_text("x", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def _user_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(base) / "Vektor"
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "vektor"


@dataclass(frozen=True)
class AppPaths:
    root: Path
    data: Path
    config: Path
    presets: Path
    plugins: Path
    logs: Path
    portable: bool

    def ensure(self) -> "AppPaths":
        for d in (self.config, self.presets, self.plugins, self.logs):
            d.mkdir(parents=True, exist_ok=True)
        return self


def resolve_paths() -> AppPaths:
    root = app_root()
    forced = os.environ.get("VEKTOR_HOME")
    if forced:
        data, portable = Path(forced), False
    elif (root / PORTABLE_FLAG).exists() or os.environ.get("VEKTOR_PORTABLE") == "1":
        data, portable = root, True
        if not _writable(root / "config"):
            data, portable = _user_dir(), False
    else:
        data, portable = _user_dir(), False
    return AppPaths(
        root=root,
        data=data,
        config=data / "config",
        presets=data / "presets",
        plugins=data / "plugins",
        logs=data / "logs",
        portable=portable,
    ).ensure()
