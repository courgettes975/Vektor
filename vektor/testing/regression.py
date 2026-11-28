"""Statistiques de non-regression : vectorisation du corpus de reference et comparaison a une base."""
from __future__ import annotations

import sys
from typing import Any

from shapely.geometry import Polygon
from shapely.ops import unary_union

from ..imaging.preprocess import PreprocessParams
from ..model.document import Document, PathShape
from ..pipeline import ScaleInfo, run_pipeline
from ..vectorize import VectorizeParams
from .refimages import GENERATORS

CORPUS = ["square", "rectangle", "triangle", "circle", "ellipse", "lines", "arcs", "ring", "rect_outline", "holes",
          "logo_color", "transparent_logo", "monochrome", "tiny", "open_contours"]
MODES = ["bw", "color", "contours", "lineart", "logo", "cad"]


def filled_area(doc: Document) -> float:
    """Aire totale (evenodd) des formes remplies (0 si aucune)."""
    total = 0.0
    for _, s in doc.all_shapes():
        if isinstance(s, PathShape) and s.style.fill:
            polys = [Polygon(sp.flatten(0.1)) for sp in s.subpaths if len(sp.nodes) >= 3]
            if not polys:
                continue
            area = polys[0].buffer(0).area - sum(p.buffer(0).area for p in polys[1:])
            total += max(area, 0.0)
    return total


def stats_for(name: str, mode: str) -> dict[str, Any]:
    ref = GENERATORS[name]()
    doc = run_pipeline(ref.rgba, None, PreprocessParams(), VectorizeParams(mode=mode, max_colors=4), ScaleInfo()).document
    st = doc.stats()
    bb = doc.bbox() or (0, 0, 0, 0)
    open_fill = sum(1 for _, s in doc.all_shapes() if s.style.fill and isinstance(s, PathShape)
                    and any(not sp.closed for sp in s.subpaths))
    return {"paths": st.paths, "nodes": st.nodes, "layers": len(doc.layers), "points_before": doc.meta.get("points_before", 0),
            "bbox": [round(v, 1) for v in bb], "area": round(filled_area(doc), 1), "open_filled": open_fill,
            "kinds": dict(sorted(st.by_kind.items()))}


def build_baseline() -> dict[str, dict[str, Any]]:
    return {f"{n}/{m}": stats_for(n, m) for n in CORPUS for m in MODES}


def compare(key: str, cur: dict[str, Any], base: dict[str, Any]) -> list[str]:
    """Liste des regressions detectees (vide si tout va bien)."""
    problems: list[str] = []
    if cur["nodes"] > base["nodes"] * 1.5 + 6:
        problems.append(f"{key}: explosion du nombre de noeuds {base['nodes']} -> {cur['nodes']}")
    if base["paths"] > 0 and cur["paths"] == 0:
        problems.append(f"{key}: plus aucun contour (perte de contours)")
    if cur["paths"] < base["paths"] * 0.6 - 1:
        problems.append(f"{key}: perte de contours {base['paths']} -> {cur['paths']}")
    if cur["paths"] > base["paths"] * 1.6 + 3:
        problems.append(f"{key}: trop de formes {base['paths']} -> {cur['paths']}")
    if base["bbox"] != [0, 0, 0, 0]:
        tol = 3.0
        if any(abs(a - b) > tol for a, b in zip(cur["bbox"], base["bbox"])):
            problems.append(f"{key}: dimensions modifiees {base['bbox']} -> {cur['bbox']}")
    # La reference a ete enregistree sous Windows ; OpenCV donne des ecarts d'aire un peu plus
    # grands sur les autres plateformes (observe : -4 % / +8 % sous macOS ARM) -> tolerance elargie.
    area_tol = 0.03 if sys.platform == "win32" else 0.10
    if base["area"] > 50 and abs(cur["area"] - base["area"]) / base["area"] > area_tol:
        problems.append(f"{key}: aire modifiee {base['area']} -> {cur['area']}")
    if cur["open_filled"] > base["open_filled"]:
        problems.append(f"{key}: formes remplies non fermees ({cur['open_filled']})")
    return problems
