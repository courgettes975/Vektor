"""Extraction de contours sous-pixel a partir de masques + conversion en chemins."""
from __future__ import annotations

import math
from typing import Callable, Optional

import cv2
import numpy as np

from ..geometry.bezier import fit_polyline
from ..geometry.simplify import rdp, simplify
from ..model.document import Node, SubPath

UPSCALE_BUDGET = 9_000_000
UPSCALE_MAX = 6


def upscale_factor(w: int, h: int) -> int:
    return int(min(UPSCALE_MAX, max(1, math.floor(math.sqrt(UPSCALE_BUDGET / max(w * h, 1))))))


def odd(n: int) -> int:
    n = max(1, int(n))
    return n if n % 2 else n + 1


def trace_mask(mask: np.ndarray, sigma: float, min_area: float, origin: tuple[int, int] = (0, 0),
               check: Optional[Callable[[], None]] = None) -> tuple[list[list[np.ndarray]], float]:
    """Contours d'un masque 0..255 (« mou » : les niveaux intermediaires donnent la precision sous-pixel).

    Renvoie ([ [anneau_exterieur, trou1, ...], ... ], nb_points_bruts) ; les points sont en
    coordonnees « bord de pixel » (le pixel i couvre [i, i+1]) decalees de ``origin``.
    """
    h, w = mask.shape[:2]
    s = upscale_factor(w, h)
    m = mask
    if s > 1:
        m = cv2.resize(m, None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
    if sigma > 0:
        m = cv2.GaussianBlur(m, (0, 0), sigma * s)
    b = (m >= 128).astype(np.uint8)
    b = cv2.copyMakeBorder(b, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hier = cv2.findContours(b, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if check:
        check()
    if hier is None or len(contours) == 0:
        return [], 0.0
    hier = hier[0]
    regions: dict[int, list[np.ndarray]] = {}
    raw = 0.0
    thr = min_area * s * s
    ox, oy = origin
    for i, c in enumerate(contours):
        if len(c) < 3 and not (len(c) == 2):
            continue
        if cv2.contourArea(c) < thr and hier[i][3] == -1:
            continue
        parent = int(hier[i][3])
        if parent != -1 and cv2.contourArea(c) < thr:
            continue
        pts = (c[:, 0, :].astype(np.float64) - 1.0 + 0.5) / s
        pts[:, 0] += ox
        pts[:, 1] += oy
        raw += len(c) / s
        if parent == -1:
            regions.setdefault(i, []).insert(0, pts)
        else:
            regions.setdefault(parent, []).append(pts)
    out = [rings for k, rings in sorted(regions.items()) if rings and len(rings[0]) >= 3]
    return out, raw


def ring_to_subpath(ring: np.ndarray, closed: bool, eps: float, curve_fit: bool, corner_deg: float,
                    algo: str = "rdp") -> Optional[SubPath]:
    """Contour dense -> SubPath simplifie (Bezier ou polyligne)."""
    pts = ring
    if len(pts) > 16:
        pts = rdp(pts, min(0.12, eps * 0.5), closed)  # pre-decimation sans perte visible
    if len(pts) < (3 if closed else 2):
        return None
    if curve_fit:
        sp = fit_polyline(pts, closed, eps, corner_deg)
    else:
        q = simplify(pts, eps, closed, algo)
        if len(q) < (3 if closed else 2):
            return None
        sp = SubPath(tuple(Node((float(x), float(y))) for x, y in q), closed)
    if len(sp.nodes) < (2 if not closed else 2):
        return None
    return sp
