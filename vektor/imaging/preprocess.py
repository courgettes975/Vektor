"""Pretraitement d'image avant vectorisation (entree/sortie : RGBA uint8)."""
from __future__ import annotations

from dataclasses import dataclass, asdict, fields
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass
class PreprocessParams:
    # --- couleur ---
    brightness: float = 0.0        # -100..100
    contrast: float = 0.0          # -100..100
    gamma: float = 1.0             # 0.2..4
    saturation: float = 0.0        # -100..100
    grayscale: bool = False
    invert: bool = False
    # --- filtres ---
    denoise: float = 0.0           # 0..30 (force)
    gaussian_blur: float = 0.0     # sigma en px
    median_blur: int = 0           # taille de noyau (impair), 0 = off
    sharpen: float = 0.0           # 0..300 %
    # --- seuillage (apercu binaire) ---
    threshold_mode: str = "none"   # none | manual | otsu | adaptive
    threshold: int = 128
    adaptive_block: int = 31
    adaptive_c: float = 8.0
    # --- nettoyage ---
    despeckle: int = 0             # supprime les taches de moins de N pixels
    morph_close: int = 0           # taille noyau (px)
    morph_open: int = 0
    # --- fond ---
    remove_background: bool = False
    bg_tolerance: float = 30.0     # 0..255 (distance couleur)
    bg_contiguous: bool = True     # seulement le fond connecte aux bords
    bg_color: Optional[tuple[int, int, int]] = None  # None = detection auto aux coins

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["bg_color"] is not None:
            d["bg_color"] = list(d["bg_color"])
        return d

    @staticmethod
    def from_dict(d: dict) -> "PreprocessParams":
        names = {f.name for f in fields(PreprocessParams)}
        kw = {k: v for k, v in d.items() if k in names}
        if kw.get("bg_color") is not None:
            kw["bg_color"] = tuple(int(v) for v in kw["bg_color"])
        return PreprocessParams(**kw)

    def is_identity(self) -> bool:
        return self == PreprocessParams()


def _odd(n: int) -> int:
    n = max(1, int(n))
    return n if n % 2 == 1 else n + 1


def detect_background_color(rgba: np.ndarray) -> tuple[int, int, int]:
    """Couleur de fond = couleur la plus frequente sur le pourtour (quantifiee)."""
    h, w = rgba.shape[:2]
    t = max(1, min(h, w) // 50)
    border = np.concatenate([
        rgba[:t].reshape(-1, 4), rgba[-t:].reshape(-1, 4),
        rgba[:, :t].reshape(-1, 4), rgba[:, -t:].reshape(-1, 4),
    ])
    border = border[border[:, 3] > 127][:, :3]
    if len(border) == 0:
        return (255, 255, 255)
    q = (border // 8).astype(np.int32)
    key = q[:, 0] * 1024 + q[:, 1] * 32 + q[:, 2]
    vals, counts = np.unique(key, return_counts=True)
    top = vals[np.argmax(counts)]
    sel = border[key == top]
    return tuple(int(v) for v in np.median(sel, axis=0))


def remove_background(rgba: np.ndarray, tol: float = 30.0, contiguous: bool = True,
                      color: Optional[tuple[int, int, int]] = None) -> np.ndarray:
    """Rend transparent le fond (blanc par defaut) : alpha doux sur les bords pour limiter les franges."""
    out = rgba.copy()
    bg = np.array(color if color is not None else detect_background_color(rgba), dtype=np.float32)
    rgb = rgba[..., :3].astype(np.float32)
    dist = np.max(np.abs(rgb - bg), axis=2)  # distance de Tchebychev
    tol = max(float(tol), 1.0)
    cand = (dist <= tol).astype(np.uint8)
    if contiguous:
        n, lab = cv2.connectedComponents(cand, connectivity=4)
        if n > 1:
            border_labels = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
            border_labels = border_labels[border_labels > 0]
            region = np.isin(lab, border_labels)
        else:
            region = np.zeros_like(cand, dtype=bool)
    else:
        region = cand.astype(bool)
    near = cv2.dilate(region.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    soft = np.clip((dist - tol) / tol, 0.0, 1.0)  # 0 = fond pur, 1 = objet
    alpha = out[..., 3].astype(np.float32)
    new_alpha = np.where(region, 0.0, np.where(near & (dist < 2 * tol), alpha * soft, alpha))
    out[..., 3] = np.clip(new_alpha, 0, 255).astype(np.uint8)
    return out


def _lut_adjust(rgb: np.ndarray, brightness: float, contrast: float, gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float32) / 255.0
    if abs(gamma - 1.0) > 1e-6:
        x = np.power(x, 1.0 / max(gamma, 0.05))
    c = 1.0 + contrast / 100.0 if contrast >= 0 else 1.0 + contrast / 100.0
    c = max(c, 0.0)
    x = (x - 0.5) * c + 0.5 + brightness / 200.0
    lut = (np.clip(x, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    return cv2.LUT(rgb, lut)


def to_gray(rgba: np.ndarray, background: int = 255) -> np.ndarray:
    """Niveaux de gris, les pixels transparents etant composes sur ``background``."""
    rgb = rgba[..., :3].astype(np.float32)
    g = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    a = rgba[..., 3].astype(np.float32) / 255.0
    return np.clip(g * a + background * (1 - a), 0, 255).astype(np.uint8)


def preprocess(rgba: np.ndarray, p: PreprocessParams, check: Optional[Callable[[], None]] = None) -> np.ndarray:
    """Applique le pretraitement ; renvoie un nouveau tableau RGBA (l'entree n'est pas modifiee)."""
    if p.is_identity():
        return rgba
    chk = check or (lambda: None)
    out = rgba.copy()
    if p.remove_background:
        out = remove_background(out, p.bg_tolerance, p.bg_contiguous, p.bg_color)
    chk()
    alpha = out[..., 3].copy()
    rgb = np.ascontiguousarray(out[..., :3])

    if p.brightness or p.contrast or abs(p.gamma - 1.0) > 1e-6:
        rgb = _lut_adjust(rgb, p.brightness, p.contrast, p.gamma)
    if p.saturation:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + p.saturation / 100.0), 0, 255)
        rgb = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
    chk()
    if p.denoise > 0:
        h = float(p.denoise)
        if rgb.shape[0] * rgb.shape[1] <= 1_500_000:
            rgb = cv2.fastNlMeansDenoisingColored(rgb, None, h, h, 5, 15)
        else:
            rgb = cv2.bilateralFilter(rgb, 7, h * 3, 5)
    if p.median_blur >= 3:
        rgb = cv2.medianBlur(rgb, _odd(p.median_blur))
    if p.gaussian_blur > 0:
        rgb = cv2.GaussianBlur(rgb, (0, 0), p.gaussian_blur)
    if p.sharpen > 0:
        blur = cv2.GaussianBlur(rgb, (0, 0), 1.5)
        rgb = cv2.addWeighted(rgb, 1 + p.sharpen / 100.0, blur, -p.sharpen / 100.0, 0)
    chk()
    if p.grayscale or p.threshold_mode != "none":
        g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
    if p.invert:
        rgb = 255 - rgb
    if p.threshold_mode != "none":
        g = rgb[..., 0]
        if p.threshold_mode == "manual":
            _, b = cv2.threshold(g, int(p.threshold), 255, cv2.THRESH_BINARY)
        elif p.threshold_mode == "otsu":
            _, b = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
        else:
            b = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,
                                      _odd(max(3, p.adaptive_block)), float(p.adaptive_c))
        rgb = cv2.cvtColor(b, cv2.COLOR_GRAY2RGB)
    if p.morph_close >= 2:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.morph_close, p.morph_close))
        # fermeture de l'encre (sombre) = dilatation de l'encre puis erosion : sur image claire, MORPH_OPEN du fond
        rgb = cv2.morphologyEx(rgb, cv2.MORPH_OPEN, k)
    if p.morph_open >= 2:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.morph_open, p.morph_open))
        rgb = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, k)
    if p.despeckle > 0:
        rgb = _despeckle(rgb, alpha, p.despeckle)
    chk()
    out = np.dstack([rgb, alpha])
    return np.ascontiguousarray(out)


def _despeckle(rgb: np.ndarray, alpha: np.ndarray, min_area: int) -> np.ndarray:
    """Efface les taches sombres de moins de ``min_area`` px (remplies avec la couleur claire dominante)."""
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    _, ink = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    n, lab, stats, _ = cv2.connectedComponentsWithStats((ink > 0).astype(np.uint8), connectivity=8)
    small = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < min_area) + 1
    if len(small) == 0:
        return rgb
    mask = np.isin(lab, small).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    bright = g > np.median(g[ink == 0]) - 1 if (ink == 0).any() else None
    fill = np.median(rgb[ink == 0].reshape(-1, 3), axis=0) if (ink == 0).any() else np.array([255, 255, 255])
    out = rgb.copy()
    out[mask > 0] = fill.astype(np.uint8)
    return out
