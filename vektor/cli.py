"""Ligne de commande (sans Qt) : conversion directe, lot, auto-test.

    Vektor.exe image.png                         -> ouvre l'interface avec cette image
    Vektor.exe --convert in.png out.svg [--preset LOGO] [--mode bw] [--unit mm --dpi 300] [--overwrite]
    Vektor.exe --batch DOSSIER_SRC DOSSIER_DEST --format svg --preset "LOGO" [--policy number]
    Vektor.exe --selftest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from . import __version__
from .batch import BatchOptions, BatchPolicy, run_batch
from .export import ConflictPolicy
from .log import get_logger, setup_logging
from .paths import resolve_paths
from .presets import PresetStore, builtin_by_name
from .session import Session

POLICIES = {"suffix": BatchPolicy.ADD_SUFFIX, "number": BatchPolicy.ADD_NUMBER, "skip": BatchPolicy.SKIP,
            "overwrite": BatchPolicy.OVERWRITE_ALL}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="Vektor", description="Vektor - vectorisation d'images (SVG / PDF / DXF)")
    ap.add_argument("files", nargs="*", help="image(s) ou projet(s) a ouvrir")
    ap.add_argument("--version", action="version", version=f"Vektor {__version__}")
    ap.add_argument("--convert", nargs=2, metavar=("ENTREE", "SORTIE"), help="convertit sans interface")
    ap.add_argument("--batch", nargs=2, metavar=("SOURCE", "DEST"), help="traitement par lot sans interface")
    ap.add_argument("--format", default="svg", choices=("svg", "pdf", "dxf"))
    ap.add_argument("--preset", default=None, help="nom du profil (LOGO, DESSIN TECHNIQUE, ...)")
    ap.add_argument("--mode", default=None, choices=("bw", "color", "contours", "lineart", "logo", "cad"))
    ap.add_argument("--unit", default=None, choices=("px", "mm", "cm", "in"))
    ap.add_argument("--dpi", type=float, default=None, help="DPI a supposer pour l'echelle (sinon celui de l'image)")
    ap.add_argument("--policy", default="number", choices=tuple(POLICIES), help="conflits de noms (lot)")
    ap.add_argument("--overwrite", action="store_true", help="--convert : ecrase la sortie si elle existe")
    ap.add_argument("--workers", type=int, default=1, help="--batch : nombre de processus en parallele (0 = automatique)")
    ap.add_argument("--selftest", action="store_true", help="auto-test (genere des images, vectorise, exporte, verifie)")
    ap.add_argument("--smoke-ui", metavar="PNG", help="demarre l'interface hors ecran, traite une image et capture la fenetre")
    return ap


def _find_preset(name: Optional[str], store: PresetStore):
    if not name:
        return None
    p = store.get(name) or builtin_by_name(name)
    if p is None:
        raise SystemExit(f"Profil inconnu : {name}")
    return p


def run_cli(argv: list[str]) -> Optional[int]:
    """Renvoie un code de sortie si une commande sans interface a ete executee, sinon None."""
    args = build_parser().parse_args(argv)
    paths = resolve_paths()
    setup_logging(paths.logs)
    log = get_logger()
    store = PresetStore(paths.presets)
    if args.selftest:
        from .selftest import run_selftest
        return run_selftest(paths.logs)
    if args.convert:
        src, dst = Path(args.convert[0]), Path(args.convert[1])
        fmt = dst.suffix.lower().lstrip(".") or args.format
        s = Session()
        from .imports import is_vector_file
        if is_vector_file(src):                       # SVG / PDF -> autre format (pas de vectorisation)
            s.open_vector(src)
            if args.unit:
                s.set_unit(args.unit)
            try:
                target, _ = s.export(dst, fmt, None, ConflictPolicy.OVERWRITE if args.overwrite else ConflictPolicy.FAIL)
            except FileExistsError:
                print(f"Erreur : {dst.name} existe deja (utilisez --overwrite).", file=sys.stderr)
                return 2
            print(f"OK : {target}")
            return 0
        s.open_path(src)
        preset = _find_preset(args.preset, store)
        if preset:
            s.pre, s.vec = preset.preprocess_params(), preset.vectorize_params()
        if args.mode:
            s.vec.mode = args.mode
        if args.unit:
            if args.dpi and s.info:
                s.info.dpi = (args.dpi, args.dpi)
            s.set_unit(args.unit)
        s.vectorize()
        try:
            target, _ = s.export(dst, fmt, None, ConflictPolicy.OVERWRITE if args.overwrite else ConflictPolicy.FAIL)
        except FileExistsError:
            print(f"Erreur : {dst.name} existe deja (utilisez --overwrite).", file=sys.stderr)
            return 2
        print(f"OK : {target}")
        return 0
    if args.batch:
        opts = BatchOptions(Path(args.batch[0]), Path(args.batch[1]), args.format, _find_preset(args.preset, store),
                            POLICIES[args.policy], workers=args.workers)
        rep = run_batch(opts, progress=lambda i, n, name: print(f"[{i}/{n}] {name}") if name else None)
        print(f"{len(rep.done)} ok, {len(rep.skipped)} ignores, {len(rep.failed)} echecs")
        for name, err in rep.failed:
            print(f"  echec : {name} : {err}", file=sys.stderr)
        return 0 if not rep.failed else 1
    return None
