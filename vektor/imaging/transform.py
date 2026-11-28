"""Transformations geometriques de l'image source : perspective, rotation, recadrage."""
from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict
from typing import Optional, Sequence

import cv2
import numpy as np


@dataclass
class ImageTransform:
    """Ordre d'application : perspective -> rotation -> recadrage."""
    perspective: Optional[list[list[float]]] = None  # 4 coins (x, y) : HG, HD, BD, BG de l'image source
    rotation: float = 0.0                            # degres (sens horaire a l'ecran)
    crop: Optional[tuple[int, int, int, int]] = None  # x, y, w, h dans l'image apres rotation

    def is_identity(self) -> bool:
        return self.perspective is None and abs(self.rotation) < 1e-9 and self.crop is None

    def to_dict(self) -> dict:
        return {"perspective": self.perspective, "rotation": self.rotation, "crop": list(self.crop) if self.crop else None}

    @staticmethod
    def from_dict(d: dict) -> "ImageTransform":
        c = d.get("crop")
        return ImageTransform(d.get("perspective"), float(d.get("rotation", 0.0)), tuple(int(v) for v in c) if c else None)


def order_corners(pts: Sequence[Sequence[float]]) -> np.ndarray:
    """Ordonne 4 points en HG, HD, BD, BG."""
    p = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = p.sum(axis=1)
    d = np.diff(p, axis=1).ravel()
    return np.array([p[np.argmin(s)], p[np.argmin(d)], p[np.argmax(s)], p[np.argmax(d)]], dtype=np.float32)


def correct_perspective(rgba: np.ndarray, corners: Sequence[Sequence[float]]) -> np.ndarray:
    """Redresse le quadrilatere ``corners`` en rectangle (taille deduite des cotes)."""
    q = order_corners(corners)
    w = max(np.hypot(*(q[1] - q[0])), np.hypot(*(q[2] - q[3])))
    h = max(np.hypot(*(q[3] - q[0])), np.hypot(*(q[2] - q[1])))
    w, h = max(int(round(w)), 2), max(int(round(h)), 2)
    dst = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(q, dst)
    # bords transparents plutot que noirs
    return cv2.warpPerspective(rgba, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255, 0))


def rotate(rgba: np.ndarray, degrees: float) -> np.ndarray:
    """Rotation (sens horaire a l'ecran) avec agrandissement de la toile ; fond transparent."""
    if abs(degrees) < 1e-9:
        return rgba
    k = degrees % 360.0
    for q, flag in ((90.0, cv2.ROTATE_90_CLOCKWISE), (180.0, cv2.ROTATE_180), (270.0, cv2.ROTATE_90_COUNTERCLOCKWISE)):
        if abs(k - q) < 1e-9:
            return np.ascontiguousarray(cv2.rotate(rgba, flag))
    h, w = rgba.shape[:2]
    a = math.radians(degrees)
    nw = int(math.ceil(abs(w * math.cos(a)) + abs(h * math.sin(a))))
    nh = int(math.ceil(abs(w * math.sin(a)) + abs(h * math.cos(a))))
    M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), -degrees, 1.0)  # OpenCV : angle positif = anti-horaire
    M[0, 2] += nw / 2.0 - w / 2.0
    M[1, 2] += nh / 2.0 - h / 2.0
    return cv2.warpAffine(rgba, M, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255, 0))


def crop(rgba: np.ndarray, rect: tuple[int, int, int, int]) -> np.ndarray:
    h, w = rgba.shape[:2]
    x, y, cw, ch = rect
    x0, y0 = max(0, min(x, w - 1)), max(0, min(y, h - 1))
    x1, y1 = max(x0 + 1, min(x + cw, w)), max(y0 + 1, min(y + ch, h))
    return np.ascontiguousarray(rgba[y0:y1, x0:x1])


def apply_transform(rgba: np.ndarray, t: Optional[ImageTransform]) -> np.ndarray:
    if t is None or t.is_identity():
        return rgba
    out = rgba
    if t.perspective:
        out = correct_perspective(out, t.perspective)
    if abs(t.rotation) > 1e-9:
        out = rotate(out, t.rotation)
    if t.crop:
        out = crop(out, t.crop)
    return out
