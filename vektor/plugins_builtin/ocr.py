"""OCR hors ligne + conversion du texte reconnu en contours vectoriels.

Moteurs (essayes dans l'ordre) :
  1. Windows : moteur OCR integre a Windows 10/11 (Windows.Media.Ocr, via PowerShell) - rien a installer, hors ligne ;
  2. Tesseract : ``tesseract.exe`` dans le PATH ou dans ``<application>/tesseract/`` (a installer par l'utilisateur ;
     non fourni avec Vektor).
Le texte reconnu est ajoute sous forme de glyphes vectoriels (police au choix) positionnes dans la boite du mot.
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from ..model.document import Layer, Style
from ..paths import app_root
from ..plugins import Tool, ToolCancelled, ToolContext
from .text_vector import find_default_font, text_to_shapes, text_width

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

WIN_OCR_SCRIPT = r'''param([string]$ImagePath)
$ErrorActionPreference = "Stop"
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics, ContentType = WindowsRuntime]
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
function Await($op, $type) { $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op)); $t.Wait(-1) | Out-Null; $t.Result }
$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImagePath)) ([Windows.Storage.StorageFile])
$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$eng = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($eng -eq $null) { Write-Output "[]"; exit 0 }
$res = Await ($eng.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
$out = @()
foreach ($l in $res.Lines) { foreach ($w in $l.Words) { $r = $w.BoundingRect; $out += [pscustomobject]@{ text = $w.Text; x = $r.X; y = $r.Y; w = $r.Width; h = $r.Height } } }
if ($out.Count -eq 0) { Write-Output "[]" } else { ConvertTo-Json -InputObject @($out) -Compress }
'''


@dataclass
class Word:
    text: str
    x: float
    y: float
    w: float
    h: float
    conf: float = -1.0


class OcrUnavailable(RuntimeError):
    pass


def parse_windows_json(raw: str) -> list[Word]:
    raw = raw.strip()
    if not raw:
        return []
    data = json.loads(raw)
    if isinstance(data, dict):
        data = [data]
    return [Word(str(d["text"]), float(d["x"]), float(d["y"]), float(d["w"]), float(d["h"])) for d in data if str(d.get("text", "")).strip()]


def parse_tesseract_tsv(tsv: str, min_conf: float = 30.0) -> list[Word]:
    rows = csv.DictReader(io.StringIO(tsv), delimiter="\t", quoting=csv.QUOTE_NONE)
    out = []
    for r in rows:
        try:
            conf = float(r.get("conf", "-1"))
        except ValueError:
            continue
        txt = (r.get("text") or "").strip()
        if txt and conf >= min_conf:
            out.append(Word(txt, float(r["left"]), float(r["top"]), float(r["width"]), float(r["height"]), conf))
    return out


def ocr_windows(png_path: str) -> list[Word]:
    if os.name != "nt":
        raise OcrUnavailable("Moteur OCR Windows indisponible sur ce systeme.")
    ps = shutil.which("powershell.exe") or shutil.which("powershell")
    if not ps:
        raise OcrUnavailable("PowerShell introuvable.")
    with tempfile.TemporaryDirectory() as d:
        script = Path(d) / "ocr.ps1"
        script.write_text(WIN_OCR_SCRIPT, encoding="utf-8")
        p = subprocess.run([ps, "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), png_path],
                           capture_output=True, text=True, timeout=120, creationflags=NO_WINDOW)
    if p.returncode != 0:
        raise OcrUnavailable("OCR Windows en echec : " + (p.stderr or p.stdout)[:300])
    return parse_windows_json(p.stdout)


def find_tesseract() -> Optional[str]:
    local = app_root() / "tesseract" / ("tesseract.exe" if os.name == "nt" else "tesseract")
    if local.exists():
        return str(local)
    return shutil.which("tesseract")


def ocr_tesseract(png_path: str, lang: str = "eng") -> list[Word]:
    exe = find_tesseract()
    if not exe:
        raise OcrUnavailable("Tesseract introuvable (placez tesseract.exe dans le dossier « tesseract » a cote de Vektor.exe ou dans le PATH).")
    p = subprocess.run([exe, png_path, "stdout", "-l", lang, "--psm", "6", "tsv"], capture_output=True, text=True,
                       timeout=300, creationflags=NO_WINDOW)
    if p.returncode != 0:
        raise OcrUnavailable("Tesseract en echec : " + p.stderr[:300])
    return parse_tesseract_tsv(p.stdout)


def recognize(rgba: np.ndarray, backend: str = "auto") -> list[Word]:
    """Reconnait le texte d'une image RGBA. backend : auto | windows | tesseract."""
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
    a = rgba[..., 3] / 255.0
    gray = np.clip(gray * a + 255 * (1 - a), 0, 255).astype(np.uint8)
    scale = 2.0 if max(gray.shape) < 1400 else 1.0           # l'OCR est meilleur sur du texte de >= 20 px
    img = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1.0 else gray
    errors = []
    with tempfile.TemporaryDirectory() as d:
        png = str(Path(d) / "ocr.png")
        cv2.imwrite(png, img)
        order = {"auto": ("windows", "tesseract"), "windows": ("windows",), "tesseract": ("tesseract",)}[backend]
        for b in order:
            try:
                words = ocr_windows(png) if b == "windows" else ocr_tesseract(png)
                return [Word(w.text, w.x / scale, w.y / scale, w.w / scale, w.h / scale, w.conf) for w in words]
            except (OcrUnavailable, subprocess.TimeoutExpired, OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"{b} : {exc}")
    raise OcrUnavailable(" ; ".join(errors))


def words_to_shapes(words: list[Word], font_path: str, style: Style = Style(fill="#000000", stroke=None)):
    """Place chaque mot en glyphes vectoriels : hauteur de capitale ~ 70 % de la boite, largeur ajustee a la boite."""
    shapes = []
    for w in words:
        size = max(w.h * 0.95, 4.0)
        natural = text_width(w.text, font_path, size)
        # la police par defaut n'a pas la largeur exacte du texte d'origine : on etire legerement l'espace (jamais les glyphes)
        shapes.extend(text_to_shapes(w.text, font_path, size * (w.w / natural if 0.6 < w.w / max(natural, 1e-6) < 1.6 else 1.0),
                                     (w.x, w.y + w.h * 0.82), style))
    return shapes


def _run(session, ctx: ToolContext) -> str:
    font = find_default_font()
    if font is None:
        return "Aucune police TrueType trouvee pour tracer le texte."
    try:
        words = recognize(session.working_image())
    except OcrUnavailable as exc:
        return f"OCR indisponible : {exc}"
    if not words:
        return "Aucun texte reconnu."
    shapes = words_to_shapes(words, str(font))
    session.ensure_document()

    def add(d):
        d.layers.append(Layer("Texte OCR", shapes))
        d.meta["ocr_words"] = [w.__dict__ for w in words]

    session.edit("OCR : texte vers vecteur", add)
    return f"{len(words)} mot(s) reconnu(s) et convertis en vecteurs : " + " ".join(w.text for w in words[:20])


def register(api) -> None:
    api.register_tool(Tool("ocr", "OCR : reconnaitre le texte et le vectoriser", "Moteur Windows integre ou Tesseract (hors ligne).", _run))
