"""Traitement par lot : dossier source -> dossier destination avec un profil."""
from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from .export import ConflictPolicy, export_to_file
from .imaging.loader import ImageLoadError, SUPPORTED_EXTENSIONS, load_image
from .log import get_logger, safe_name
from .pipeline import ScaleInfo, run_pipeline
from .presets import Preset
from .vectorize import Cancelled, CancelToken

LOG = get_logger()


class BatchPolicy(enum.Enum):
    ADD_SUFFIX = "Ajouter un suffixe"
    ADD_NUMBER = "Ajouter un numero"
    SKIP = "Ignorer"
    OVERWRITE_ALL = "Ecraser tous"

    def to_conflict(self) -> ConflictPolicy:
        return {BatchPolicy.ADD_SUFFIX: ConflictPolicy.ADD_SUFFIX, BatchPolicy.ADD_NUMBER: ConflictPolicy.ADD_NUMBER,
                BatchPolicy.SKIP: ConflictPolicy.SKIP, BatchPolicy.OVERWRITE_ALL: ConflictPolicy.OVERWRITE}[self]


@dataclass
class BatchOptions:
    source: Path
    destination: Path
    fmt: str = "svg"
    preset: Optional[Preset] = None
    policy: BatchPolicy = BatchPolicy.ADD_NUMBER
    keep_tree: bool = True
    recursive: bool = True
    export_options: Any = None
    scale: ScaleInfo = field(default_factory=ScaleInfo)
    files: Optional[Sequence[Path]] = None   # liste explicite (glisser-deposer) ; ``source`` sert alors de racine
    workers: int = 1                         # >1 : traitement en parallele (processus) ; 0 = automatique


@dataclass
class BatchReport:
    total: int = 0
    done: list[Path] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)
    cancelled: bool = False
    seconds: float = 0.0


def collect_images(source: Path, recursive: bool = True) -> list[Path]:
    source = Path(source)
    if source.is_file():
        return [source]
    it = source.rglob("*") if recursive else source.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS)


def output_path_for(src: Path, opts: BatchOptions) -> Path:
    root = Path(opts.source)
    if opts.keep_tree and root.is_dir():
        try:
            rel = src.relative_to(root).parent
        except ValueError:
            rel = Path()
    else:
        rel = Path()
    return Path(opts.destination) / rel / f"{src.stem}.{opts.fmt.lower()}"


def _process_one(job: tuple) -> tuple[str, str, str]:
    """Traite un fichier (execute dans un processus de travail). Renvoie (statut, nom, detail)."""
    from .imaging.preprocess import PreprocessParams
    from .vectorize import VectorizeParams
    src, out, fmt, pre_d, vec_d, scale_d, export_options = job
    try:
        rgba, _ = load_image(Path(src))
        res = run_pipeline(rgba, None, PreprocessParams.from_dict(pre_d), VectorizeParams.from_dict(vec_d),
                           ScaleInfo.from_dict(scale_d), None, None)
        target, _ = export_to_file(res.document, out, fmt, export_options, ConflictPolicy.OVERWRITE)
        return ("ok", Path(src).name, str(target))
    except (ImageLoadError, OSError, ValueError, RuntimeError) as exc:
        return ("fail", Path(src).name, str(exc))
    except Exception as exc:
        return ("fail", Path(src).name, f"{exc.__class__.__name__}: {exc}")


def _resolve_targets(files: list[Path], opts: BatchOptions) -> list[Optional[Path]]:
    """Choisit les fichiers de sortie *avant* le calcul (evite toute collision entre processus)."""
    from .export.fileio import resolve_output_path, unique_path
    pol = opts.policy.to_conflict()
    reserved: set[Path] = set()
    out: list[Optional[Path]] = []
    for f in files:
        t = resolve_output_path(output_path_for(f, opts), pol)
        if t is not None and t in reserved:           # deux sources de meme nom vers la meme sortie
            t = unique_path(t) if t.exists() else t.with_name(f"{t.stem}_{len(reserved)}{t.suffix}")
            while t in reserved or t.exists():
                t = t.with_name(f"{t.stem}_{len(reserved)}{t.suffix}")
        if t is not None:
            reserved.add(t)
        out.append(t)
    return out


def _run_parallel(opts: BatchOptions, files: list[Path], pre, vec, progress, token: CancelToken, rep: BatchReport) -> None:
    import os
    from concurrent.futures import ProcessPoolExecutor, as_completed
    workers = opts.workers if opts.workers > 0 else max(1, (os.cpu_count() or 2) // 2)
    targets = _resolve_targets(files, opts)
    jobs = []
    for f, t in zip(files, targets):
        if t is None:
            rep.skipped.append(f.name)
        else:
            jobs.append((str(f), str(t), opts.fmt, pre.to_dict(), vec.to_dict(), opts.scale.to_dict(), opts.export_options))
    done = 0
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_process_one, j): j for j in jobs}
        for fut in as_completed(futs):
            if token.cancelled:
                for g in futs:
                    g.cancel()
                rep.cancelled = True
            try:
                status, name, detail = fut.result()
            except Exception:
                continue  # futur annule
            done += 1
            if status == "ok":
                rep.done.append(Path(detail))
            else:
                rep.failed.append((name, detail))
                LOG.error("Lot : echec pour %s : %s", name, detail)
            if progress:
                progress(done, len(jobs), name)


def run_batch(opts: BatchOptions, progress: Optional[Callable[[int, int, str], None]] = None,
              token: Optional[CancelToken] = None) -> BatchReport:
    token = token or CancelToken()
    files = [Path(f) for f in opts.files] if opts.files is not None else collect_images(opts.source, opts.recursive)
    rep = BatchReport(total=len(files))
    from .imaging.preprocess import PreprocessParams
    from .vectorize import VectorizeParams
    pre = opts.preset.preprocess_params() if opts.preset else PreprocessParams()
    vec = opts.preset.vectorize_params() if opts.preset else VectorizeParams()
    t0 = time.perf_counter()
    LOG.info("Lot : %d fichier(s), profil=%s, format=%s", len(files), opts.preset.name if opts.preset else "defaut", opts.fmt)
    if opts.workers != 1 and len(files) > 1:
        _run_parallel(opts, files, pre, vec, progress, token, rep)
        files = []
    for i, f in enumerate(files):
        if token.cancelled:
            rep.cancelled = True
            break
        if progress:
            progress(i, len(files), f.name)
        try:
            rgba, info = load_image(f)
            res = run_pipeline(rgba, None, pre, vec, opts.scale, None, token)
            out = output_path_for(f, opts)
            target, _ = export_to_file(res.document, out, opts.fmt, opts.export_options, opts.policy.to_conflict())
            if target is None:
                rep.skipped.append(f.name)
            else:
                rep.done.append(target)
        except Cancelled:
            rep.cancelled = True
            break
        except (ImageLoadError, OSError, ValueError, RuntimeError) as exc:
            LOG.error("Lot : echec pour %s : %s", safe_name(f), exc)
            rep.failed.append((f.name, str(exc)))
        except Exception as exc:  # un fichier problematique ne doit pas arreter tout le lot
            LOG.exception("Lot : erreur inattendue pour %s", safe_name(f))
            rep.failed.append((f.name, f"{exc.__class__.__name__}: {exc}"))
    if progress and files:
        progress(len(files), len(files), "")
    rep.seconds = time.perf_counter() - t0
    LOG.info("Lot termine : %d ok, %d ignores, %d echecs en %.1fs", len(rep.done), len(rep.skipped), len(rep.failed), rep.seconds)
    return rep
