"""Execution de taches longues hors du thread de l'interface (QThread + jeton d'annulation)."""
from __future__ import annotations

import traceback
from typing import Any, Callable, Optional

from PySide6.QtCore import QThread, Signal

from ..log import get_logger
from ..vectorize import CancelToken, Cancelled

LOG = get_logger()


class TaskThread(QThread):
    """Execute ``fn(progress, token)`` ; ``progress(label, fraction)`` est thread-safe (signal)."""

    progress = Signal(str, float)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, fn: Callable[[Callable[[str, float], None], CancelToken], Any], parent=None) -> None:
        super().__init__(parent)
        self._fn = fn
        self.token = CancelToken()

    def cancel(self) -> None:
        self.token.cancel()

    def run(self) -> None:
        try:
            result = self._fn(lambda label, f: self.progress.emit(label, float(f)), self.token)
        except Cancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # erreur remontee a l'utilisateur, jamais une exception muette dans un thread
            LOG.error("Tache en erreur : %s\n%s", exc, traceback.format_exc())
            self.failed.emit(f"{exc.__class__.__name__} : {exc}")
            return
        if self.token.cancelled:
            self.cancelled.emit()
        else:
            self.succeeded.emit(result)
