"""Import de fichiers vectoriels existants (SVG, PDF) pour les retoucher ou les convertir."""
from __future__ import annotations

from pathlib import Path
from typing import Union

from ..model.document import Document

VECTOR_EXTENSIONS = (".svg", ".pdf")


def is_vector_file(path: Union[str, Path]) -> bool:
    return Path(str(path)).suffix.lower() in VECTOR_EXTENSIONS


def import_vector(path: Union[str, Path]) -> Document:
    ext = Path(str(path)).suffix.lower()
    if ext == ".svg":
        from .svg_import import import_svg
        return import_svg(str(path))
    if ext == ".pdf":
        from .pdf_import import import_pdf
        return import_pdf(path)
    raise ValueError(f"Format vectoriel non pris en charge : {ext}")
