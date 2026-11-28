"""Historique Undo/Redo par instantanes (les formes etant immuables, c'est leger)."""
from __future__ import annotations

from typing import Optional

from .document import Document


class History:
    def __init__(self, limit: int = 200) -> None:
        self.limit = limit
        self._stack: list[tuple[str, Document]] = []
        self._pos = -1

    def reset(self, doc: Optional[Document], label: str = "Etat initial") -> None:
        self._stack = []
        self._pos = -1
        if doc is not None:
            self.push(label, doc)

    def push(self, label: str, doc: Document) -> None:
        """Enregistre ``doc`` (instantane) comme nouvel etat courant."""
        del self._stack[self._pos + 1:]
        self._stack.append((label, doc.snapshot()))
        if len(self._stack) > self.limit:
            self._stack.pop(0)
        self._pos = len(self._stack) - 1

    @property
    def can_undo(self) -> bool:
        return self._pos > 0

    @property
    def can_redo(self) -> bool:
        return self._pos < len(self._stack) - 1

    def undo(self) -> Optional[Document]:
        if not self.can_undo:
            return None
        self._pos -= 1
        return self._stack[self._pos][1].snapshot()

    def redo(self) -> Optional[Document]:
        if not self.can_redo:
            return None
        self._pos += 1
        return self._stack[self._pos][1].snapshot()

    def undo_label(self) -> str:
        return self._stack[self._pos][0] if self.can_undo else ""

    def redo_label(self) -> str:
        return self._stack[self._pos + 1][0] if self.can_redo else ""
