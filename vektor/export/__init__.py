"""Exports : SVG, PDF vectoriel, DXF. Point d'entree unique : :func:`export_to_file`."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Optional, Union

from ..model.document import Document
from .dxf import DxfOptions, export_dxf
from .fileio import ConflictPolicy, resolve_output_path, write_bytes
from .pdf import PdfOptions, export_pdf
from .svg import SvgOptions, export_svg

FORMATS = ("svg", "pdf", "dxf")

__all__ = ["FORMATS", "ConflictPolicy", "DxfOptions", "PdfOptions", "SvgOptions", "export_to_file"]


def export_to_file(doc: Document, path: Union[str, Path], fmt: str, options: Any = None,
                   policy: ConflictPolicy = ConflictPolicy.FAIL) -> tuple[Optional[Path], dict]:
    """Exporte ``doc`` ; ne remplace jamais un fichier existant sans ``ConflictPolicy.OVERWRITE``.

    Renvoie (chemin ecrit ou None si ignore, informations).  Leve FileExistsError si le fichier existe
    et que la politique est FAIL.
    """
    fmt = fmt.lower()
    if fmt not in FORMATS:
        raise ValueError(f"Format inconnu : {fmt}")
    target = resolve_output_path(path, policy)
    if target is None:
        return None, {"skipped": True}
    info: dict = {}
    if fmt == "svg":
        write_bytes(target, export_svg(doc, options or SvgOptions()), ConflictPolicy.OVERWRITE)
    elif fmt == "pdf":
        write_bytes(target, export_pdf(doc, options or PdfOptions()), ConflictPolicy.OVERWRITE)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), prefix=".tmp_", suffix=".dxf")
        os.close(fd)
        try:
            info = export_dxf(doc, tmp, options or DxfOptions())
            os.replace(tmp, target)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)
    return target, info
