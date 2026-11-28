"""Ecriture securisee : jamais d'ecrasement silencieux, ecriture atomique."""
from __future__ import annotations

import enum
import os
import re
from pathlib import Path
from typing import Optional, Union

from ..settings import atomic_write_bytes


class ConflictPolicy(enum.Enum):
    FAIL = "fail"              # leve FileExistsError (l'interface demande a l'utilisateur)
    OVERWRITE = "overwrite"    # ecraser
    ADD_NUMBER = "add_number"  # fichier (1).svg, fichier (2).svg ...
    ADD_SUFFIX = "add_suffix"  # fichier_vector.svg
    SKIP = "skip"              # ignorer le fichier


def unique_path(path: Path) -> Path:
    """Premier nom libre de la forme ``nom (n).ext``."""
    if not path.exists():
        return path
    stem, suffix = path.stem, path.suffix
    for i in range(1, 100000):
        cand = path.with_name(f"{stem} ({i}){suffix}")
        if not cand.exists():
            return cand
    raise FileExistsError(str(path))


def resolve_output_path(path: Union[str, Path], policy: ConflictPolicy = ConflictPolicy.FAIL,
                        suffix: str = "_vector") -> Optional[Path]:
    """Renvoie le chemin a utiliser, ou ``None`` si le fichier doit etre ignore."""
    p = Path(path)
    if not p.exists():
        return p
    if policy is ConflictPolicy.OVERWRITE:
        return p
    if policy is ConflictPolicy.SKIP:
        return None
    if policy is ConflictPolicy.ADD_NUMBER:
        return unique_path(p)
    if policy is ConflictPolicy.ADD_SUFFIX:
        return unique_path(p.with_name(f"{p.stem}{suffix}{p.suffix}"))
    raise FileExistsError(f"{p.name} existe deja")


def write_bytes(path: Union[str, Path], data: bytes, policy: ConflictPolicy = ConflictPolicy.FAIL) -> Optional[Path]:
    target = resolve_output_path(path, policy)
    if target is None:
        return None
    atomic_write_bytes(target, data)
    return target


_BAD = re.compile(r'[<>/\\":;?*|=`\x00-\x1f]')


def safe_layer_name(name: str, max_len: int = 255) -> str:
    n = _BAD.sub("_", name).strip() or "0"
    return n[:max_len]
