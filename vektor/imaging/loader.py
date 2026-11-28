"""Chargement d'images raster (PNG/JPG/BMP/TIFF/WEBP) -> tableau RGBA uint8."""
from __future__ import annotations

import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")
MAX_PIXELS = 400_000_000  # garde-fou contre les images « bombes de decompression »


class ImageLoadError(Exception):
    """Fichier image illisible, vide ou corrompu (message destine a l'utilisateur)."""


@dataclass
class ImageInfo:
    width: int
    height: int
    n_colors: int
    n_colors_capped: bool
    has_alpha: bool
    dpi: Optional[tuple[float, float]]
    file_size: int
    fmt: str
    name: str

    def summary(self) -> str:
        dpi = f"{self.dpi[0]:.0f}x{self.dpi[1]:.0f} DPI" if self.dpi else "DPI inconnu"
        col = f"{self.n_colors}{'+' if self.n_colors_capped else ''}"
        return (f"{self.width} x {self.height} px - {col} couleurs - alpha : {'oui' if self.has_alpha else 'non'} - "
                f"{dpi} - {self.file_size / 1024:.1f} Ko - {self.fmt}")


def estimate_colors(rgba: np.ndarray, cap: int = 100_000) -> tuple[int, bool]:
    """Nombre de couleurs distinctes (sur un echantillon <= ~512x512), plafonne."""
    h, w = rgba.shape[:2]
    step = max(1, int(max(h, w) // 512))
    sample = rgba[::step, ::step]
    mask = sample[..., 3] > 0
    rgb = sample[..., :3][mask].astype(np.uint32)
    if rgb.size == 0:
        return 0, False
    packed = (rgb[:, 0] << 16) | (rgb[:, 1] << 8) | rgb[:, 2]
    n = int(np.unique(packed).size)
    return min(n, cap), n >= cap


def _to_rgba(img: Image.Image) -> np.ndarray:
    if img.mode in ("P", "PA"):
        img = img.convert("RGBA")
    elif img.mode in ("LA",):
        img = img.convert("RGBA")
    elif img.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        arr = np.asarray(img).astype(np.float64)
        mx = arr.max() if arr.size else 1.0
        arr = arr / (mx if mx > 0 else 1.0) * 255.0
        img = Image.fromarray(arr.astype(np.uint8), "L").convert("RGBA")
    elif img.mode != "RGBA":
        img = img.convert("RGBA")
    return np.ascontiguousarray(np.asarray(img, dtype=np.uint8))


def load_image_bytes(data: bytes, name: str = "image") -> tuple[np.ndarray, ImageInfo]:
    if not data:
        raise ImageLoadError(f"Le fichier « {name} » est vide.")
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise ImageLoadError(f"Impossible de lire « {name} » : fichier corrompu ou format non supporte ({exc.__class__.__name__}).") from exc
    if img.width * img.height > MAX_PIXELS:
        raise ImageLoadError(f"Image trop grande ({img.width}x{img.height}).")
    if img.width < 1 or img.height < 1:
        raise ImageLoadError("Image vide.")
    dpi = None
    raw_dpi = img.info.get("dpi")
    if raw_dpi and len(raw_dpi) >= 2 and float(raw_dpi[0]) > 1 and float(raw_dpi[1]) > 1:
        dpi = (float(raw_dpi[0]), float(raw_dpi[1]))
    fmt = (img.format or "?").upper()
    try:
        img = ImageOps.exif_transpose(img)
    except Exception:
        pass
    has_alpha = "A" in img.getbands() or img.mode == "P" and "transparency" in img.info
    rgba = _to_rgba(img)
    if has_alpha:
        has_alpha = bool((rgba[..., 3] < 255).any())
    n, capped = estimate_colors(rgba)
    info = ImageInfo(rgba.shape[1], rgba.shape[0], n, capped, has_alpha, dpi, len(data), fmt, name)
    return rgba, info


def load_image(path: Union[str, Path]) -> tuple[np.ndarray, ImageInfo]:
    p = Path(path)
    try:
        with open(p, "rb") as fh:  # open() gere correctement les chemins Unicode / avec espaces
            data = fh.read()
    except OSError as exc:
        raise ImageLoadError(f"Impossible d'ouvrir « {p.name} » : {exc.strerror or exc}") from exc
    return load_image_bytes(data, p.name)


def encode_png(rgba: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, format="PNG")
    return buf.getvalue()


def is_supported(path: Union[str, Path]) -> bool:
    return os.path.splitext(str(path))[1].lower() in SUPPORTED_EXTENSIONS
