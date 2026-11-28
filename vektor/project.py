"""Format projet Vektor (``.vektor`` = archive ZIP).

Contenu :
    manifest.json   version du format / de l'application
    source.<ext>    image d'origine (octets d'origine, ou PNG si issue du presse-papiers)
    state.json      transformation, pretraitement, parametres de vectorisation, echelle,
                    profil, parametres d'export
    document.json   resultat vectoriel (calques, formes, modifications)
La sauvegarde est atomique : un projet existant n'est jamais laisse a moitie ecrit.
"""
from __future__ import annotations

import io
import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Union

from . import __version__
from .imaging.preprocess import PreprocessParams
from .imaging.transform import ImageTransform
from .model.document import Document
from .pipeline import ScaleInfo
from .settings import atomic_write_bytes
from .vectorize.base import VectorizeParams

FORMAT_VERSION = 1
PROJECT_EXT = ".vektor"


class ProjectError(Exception):
    pass


@dataclass
class ProjectData:
    source_bytes: bytes
    source_name: str
    transform: ImageTransform = field(default_factory=ImageTransform)
    pre: PreprocessParams = field(default_factory=PreprocessParams)
    vec: VectorizeParams = field(default_factory=VectorizeParams)
    scale: ScaleInfo = field(default_factory=ScaleInfo)
    document: Optional[Document] = None
    preset_name: str = ""
    export_settings: dict[str, Any] = field(default_factory=dict)


def write_project(path: Union[str, Path], data: ProjectData) -> None:
    buf = io.BytesIO()
    ext = Path(data.source_name).suffix.lower() or ".png"
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps({"format": "vektor-project", "version": FORMAT_VERSION, "app_version": __version__,
                                                "source": f"source{ext}", "source_name": data.source_name}))
        z.writestr(f"source{ext}", data.source_bytes)
        state = {"transform": data.transform.to_dict(), "pre": data.pre.to_dict(), "vec": data.vec.to_dict(),
                 "scale": data.scale.to_dict(), "preset": data.preset_name, "export": data.export_settings}
        z.writestr("state.json", json.dumps(state, ensure_ascii=False))
        if data.document is not None:
            z.writestr("document.json", json.dumps(data.document.to_dict(), ensure_ascii=False))
    atomic_write_bytes(Path(path), buf.getvalue())


def read_project(path: Union[str, Path]) -> ProjectData:
    try:
        with zipfile.ZipFile(path) as z:
            man = json.loads(z.read("manifest.json"))
            if man.get("format") != "vektor-project":
                raise ProjectError("Ce fichier n'est pas un projet Vektor.")
            if int(man.get("version", 0)) > FORMAT_VERSION:
                raise ProjectError("Projet cree avec une version plus recente de Vektor.")
            src = z.read(man["source"])
            state = json.loads(z.read("state.json"))
            doc = Document.from_dict(json.loads(z.read("document.json"))) if "document.json" in z.namelist() else None
    except (zipfile.BadZipFile, KeyError, ValueError, OSError) as exc:
        raise ProjectError(f"Projet illisible ou corrompu ({exc.__class__.__name__}).") from exc
    return ProjectData(
        source_bytes=src, source_name=man.get("source_name", "image"),
        transform=ImageTransform.from_dict(state.get("transform", {})),
        pre=PreprocessParams.from_dict(state.get("pre", {})),
        vec=VectorizeParams.from_dict(state.get("vec", {})),
        scale=ScaleInfo.from_dict(state.get("scale", {})),
        document=doc, preset_name=state.get("preset", ""), export_settings=state.get("export", {}),
    )
