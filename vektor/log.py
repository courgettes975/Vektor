"""Journal technique.

* fichier tournant dans ``logs/vektor.log``
* tampon memoire consultable depuis l'interface (Aide > Journal)

Pour limiter la fuite d'informations, on ne journalise que le *nom* des
fichiers (jamais le chemin complet) - voir :func:`safe_name`.
"""
from __future__ import annotations

import logging
import logging.handlers
import re
from collections import deque
from pathlib import Path
from typing import Deque, Optional

LOGGER_NAME = "vektor"
_FMT = "%(asctime)s | %(levelname)-7s | %(message)s"


class MemoryHandler(logging.Handler):
    """Conserve les derniers enregistrements pour affichage dans l'UI."""

    def __init__(self, capacity: int = 3000) -> None:
        super().__init__()
        self.records: Deque[str] = deque(maxlen=capacity)
        self.setFormatter(logging.Formatter(_FMT))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self.records.append(self.format(record))
        except Exception:  # ne jamais casser l'application pour un log
            pass


_memory = MemoryHandler()
_configured = False


def safe_name(path: object) -> str:
    """Nom de fichier seul (sans dossier) pour le journal."""
    try:
        # Gere aussi les chemins Windows (« \ ») lus sous Linux/macOS.
        return re.split(r"[\\/]", str(path).rstrip("\\/"))[-1] or "?"
    except Exception:
        return "?"


def setup_logging(log_dir: Optional[Path] = None) -> logging.Logger:
    global _configured
    logger = logging.getLogger(LOGGER_NAME)
    if _configured:
        return logger
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(_memory)
    if log_dir is not None:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            fh = logging.handlers.RotatingFileHandler(
                log_dir / "vektor.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
            )
            fh.setFormatter(logging.Formatter(_FMT))
            logger.addHandler(fh)
        except OSError:
            pass
    _configured = True
    return logger


def get_logger() -> logging.Logger:
    return logging.getLogger(LOGGER_NAME)


def memory_lines() -> list[str]:
    return list(_memory.records)
