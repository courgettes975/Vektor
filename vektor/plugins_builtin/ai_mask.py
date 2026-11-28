"""Vectorisation assistee par IA : un modele ONNX *fourni par l'utilisateur* produit un masque (segmentation,
retrait de fond, detourage...) que le moteur de contours convertit en vecteurs.

Aucun modele n'est livre avec Vektor (taille, licences) et ``onnxruntime`` n'est pas inclus : installez-le
(``pip install onnxruntime``) puis placez un fichier ``.onnx`` dans ``plugins/models/`` ou definissez la variable
d'environnement ``VEKTOR_ONNX_MODEL``. Le modele doit accepter une image RGB (N,3,H,W) normalisee (ImageNet) et
renvoyer en premiere sortie un masque (N,1,H,W) ou (N,H,W) en probabilites ou logits.
Selection : Vectorisation > Moteur > « Masque IA (ONNX) », mode « Noir et blanc ».
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..model.document import Document
from ..paths import resolve_paths
from ..vectorize import VectorizeContext, VectorizeParams, VectorizerEngine, get_engine

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def find_model() -> Optional[Path]:
    env = os.environ.get("VEKTOR_ONNX_MODEL")
    if env and Path(env).is_file():
        return Path(env)
    try:
        models = resolve_paths().plugins / "models"
        for f in sorted(models.glob("*.onnx")):
            return f
    except Exception:
        pass
    return None


def predict_mask(rgba: np.ndarray, session) -> np.ndarray:
    """Masque 0..255 (taille de l'image) a partir d'une InferenceSession ONNX."""
    h, w = rgba.shape[:2]
    inp = session.get_inputs()[0]
    shape = inp.shape
    th = shape[2] if len(shape) == 4 and isinstance(shape[2], int) else 320
    tw = shape[3] if len(shape) == 4 and isinstance(shape[3], int) else 320
    rgb = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2BGR)[..., ::-1]
    x = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    x = ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    out = np.asarray(session.run(None, {inp.name: x})[0], dtype=np.float32).reshape(-1, th, tw)[0]
    if out.min() < 0.0 or out.max() > 1.0:       # logits -> probabilites
        out = 1.0 / (1.0 + np.exp(-out))
    return cv2.resize((out * 255).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)


class AiMaskEngine(VectorizerEngine):
    name = "ai_onnx"
    label = "Masque IA (ONNX)"
    modes = ("bw",)
    _session = None

    def _load(self):
        if AiMaskEngine._session is not None:
            return AiMaskEngine._session
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("onnxruntime n'est pas installe (pip install onnxruntime).") from exc
        model = find_model()
        if model is None:
            raise RuntimeError("Aucun modele ONNX : placez un .onnx dans plugins/models/ ou definissez VEKTOR_ONNX_MODEL.")
        AiMaskEngine._session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        return AiMaskEngine._session

    def vectorize(self, rgba: np.ndarray, params: VectorizeParams, ctx: VectorizeContext) -> Document:
        ctx.step("Inference du modele ONNX", 0.05)
        mask = predict_mask(rgba, self._load())
        ctx.step("Vectorisation du masque", 0.5)
        synth = np.dstack([255 - mask, 255 - mask, 255 - mask, np.full_like(mask, 255)])
        import dataclasses
        p = dataclasses.replace(params, engine="contour", mode="bw", threshold_mode="auto", invert=False)
        doc = get_engine("contour").vectorize(synth, p, ctx)
        doc.meta["engine"] = self.name
        return doc


def register(api) -> None:
    api.register_engine(AiMaskEngine())
