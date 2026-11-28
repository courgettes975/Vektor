"""Reconnaissance de symboles par appariement de gabarits (OpenCV matchTemplate, 4 rotations, suppression des doublons).

Ce n'est PAS un reseau de neurones : il retrouve des symboles identiques (a l'echelle pres) a ceux d'une bibliotheque
de gabarits (images PNG/JPG, un fichier par symbole, le nom du fichier = nom du symbole).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..imaging.preprocess import to_gray
from ..model.document import Layer, PolylineShape, Style
from ..plugins import Tool, ToolCancelled, ToolContext


@dataclass
class SymbolMatch:
    name: str
    x: float
    y: float
    w: float
    h: float
    score: float
    rotation: int


def load_templates(folder: Path) -> dict[str, np.ndarray]:
    out = {}
    for f in sorted(Path(folder).glob("*")):
        if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"):
            img = cv2.imdecode(np.fromfile(str(f), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
            if img is not None and img.shape[0] >= 6 and img.shape[1] >= 6:
                out[f.stem] = img
    return out


def find_symbols(gray: np.ndarray, templates: dict[str, np.ndarray], threshold: float = 0.8,
                 rotations: tuple[int, ...] = (0, 90, 180, 270), overlap: float = 0.4) -> list[SymbolMatch]:
    found: list[SymbolMatch] = []
    H, W = gray.shape
    for name, tpl in templates.items():
        seen_shapes = set()
        for rot in rotations:
            t = np.rot90(tpl, k=(rot // 90) % 4).copy()
            key = t.shape
            if t.shape[0] > H or t.shape[1] > W or (rot and key == tpl.shape and np.array_equal(t, tpl)):
                continue
            res = cv2.matchTemplate(gray, t, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(res >= threshold)
            for y, x in zip(ys, xs):
                found.append(SymbolMatch(name, float(x), float(y), float(t.shape[1]), float(t.shape[0]), float(res[y, x]), rot))
    # suppression des non-maxima (meilleur score d'abord)
    found.sort(key=lambda m: -m.score)
    kept: list[SymbolMatch] = []
    for m in found:
        ok = True
        for k in kept:
            ix = max(0.0, min(m.x + m.w, k.x + k.w) - max(m.x, k.x))
            iy = max(0.0, min(m.y + m.h, k.y + k.h) - max(m.y, k.y))
            if ix * iy > overlap * min(m.w * m.h, k.w * k.h):
                ok = False
                break
        if ok:
            kept.append(m)
    return kept


def _run(session, ctx: ToolContext) -> str:
    folder = ctx.ask_dir("Dossier de gabarits de symboles (PNG/JPG)")
    if not folder:
        raise ToolCancelled()
    tpls = load_templates(Path(folder))
    if not tpls:
        return "Aucun gabarit (PNG/JPG) dans ce dossier."
    thr = float(ctx.ask_text("Symboles", "Seuil de correlation (0.5 - 0.99) :", "0.85") or 0.85)
    gray = to_gray(session.working_image())
    matches = find_symbols(gray, tpls, thr)
    session.ensure_document()

    def add(d):
        layer = Layer("Symboles")
        for m in matches:
            layer.shapes.append(PolylineShape(points=((m.x, m.y), (m.x + m.w, m.y), (m.x + m.w, m.y + m.h), (m.x, m.y + m.h)),
                                              closed=True, style=Style(None, "#e00000", 1.5)))
        d.layers.append(layer)
        d.meta["symbols"] = [m.__dict__ for m in matches]

    session.edit("Reconnaissance de symboles", add)
    counts: dict[str, int] = {}
    for m in matches:
        counts[m.name] = counts.get(m.name, 0) + 1
    return f"{len(matches)} symbole(s) trouve(s) : " + (", ".join(f"{k} x{v}" for k, v in counts.items()) or "aucun")


def register(api) -> None:
    api.register_tool(Tool("symbols", "Reconnaitre des symboles (gabarits)...",
                           "Cherche dans l'image les symboles d'une bibliotheque de gabarits.", _run))
