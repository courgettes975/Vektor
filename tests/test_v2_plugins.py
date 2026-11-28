import json
import os
import subprocess
import sys
import types

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from vektor.export import export_to_file
from vektor.imaging.preprocess import PreprocessParams
from vektor.model.document import PathShape
from vektor.pipeline import ScaleInfo, run_pipeline
from vektor.plugins import PluginApi, Tool, ToolContext, list_tools, load_builtin_plugins, load_plugins
from vektor.plugins_builtin import ocr as ocrmod
from vektor.plugins_builtin.ai_mask import AiMaskEngine, find_model, predict_mask
from vektor.plugins_builtin.symbols import find_symbols, load_templates
from vektor.plugins_builtin.text_vector import find_default_font, text_to_shapes, text_width
from vektor.session import Session
from vektor.vectorize import VectorizeContext, VectorizeParams, get_engine

FONT = find_default_font()
needs_font = pytest.mark.skipif(FONT is None, reason="aucune police TrueType")


def test_builtin_plugins_register_tools_and_engine():
    assert set(load_builtin_plugins()) == {"text_vector", "ocr", "symbols", "ai_mask"}
    assert {"text_to_vector", "ocr", "symbols"} <= {t.name for t in list_tools()}
    assert get_engine("ai_onnx").label.startswith("Masque IA")


# ------------------------------------------------------------------ texte -> vecteur
@needs_font
def test_text_to_vector_geometry_and_export(tmp_path):
    shapes = text_to_shapes("HOl", str(FONT), 100, (10, 200))
    assert len(shapes) == 3 and all(isinstance(s, PathShape) for s in shapes)
    H, O, l = shapes
    assert len(O.subpaths) == 2 and len(H.subpaths) == 1               # le « O » a un trou
    x0, y0, x1, y1 = H.bbox()
    assert 60 < (y1 - y0) < 80 and abs(y1 - 200) < 1.5                  # hauteur de capitale ~ 0.72 em, sur la ligne de base
    assert x0 > 10 and l.bbox()[0] > O.bbox()[2] - 5                    # avance de chaque glyphe
    w = text_width("HOl", str(FONT), 100)
    assert abs((l.bbox()[2]) - (10 + w)) < 25
    from vektor.model.document import Document, Layer
    doc = Document(400, 300, [Layer("t", shapes)])
    svg = export_to_file(doc, tmp_path / "t.svg", "svg")[0].read_text(encoding="utf-8")
    assert "<path" in svg and "<text" not in svg                       # contours, pas du texte


@needs_font
def test_multiline_and_spaces():
    s = text_to_shapes("A B\nC", str(FONT), 50, (0, 100))
    assert len(s) == 3
    assert s[2].bbox()[3] > s[0].bbox()[3] + 40                         # 2e ligne plus bas


# ------------------------------------------------------------------ OCR
def test_parse_formats():
    words = ocrmod.parse_windows_json('[{"text":"Hello","x":1,"y":2,"w":30,"h":10}]')
    assert words[0].text == "Hello" and words[0].w == 30
    assert ocrmod.parse_windows_json('{"text":"Solo","x":0,"y":0,"w":5,"h":5}')[0].text == "Solo"
    assert ocrmod.parse_windows_json("") == [] and ocrmod.parse_windows_json("[]") == []
    tsv = ("level\tpage_num\tblock_num\tpar_num\tline_num\tword_num\tleft\ttop\twidth\theight\tconf\ttext\n"
           "5\t1\t1\t1\t1\t1\t10\t20\t100\t30\t95.5\tBonjour\n5\t1\t1\t1\t1\t2\t120\t20\t50\t30\t10\tbruit\n"
           "5\t1\t1\t1\t1\t3\t180\t20\t50\t30\t-1\t\n")
    w = ocrmod.parse_tesseract_tsv(tsv)
    assert [x.text for x in w] == ["Bonjour"] and w[0].x == 10 and w[0].conf == 95.5


def test_tesseract_backend_with_fake_executable(monkeypatch):
    monkeypatch.setattr(ocrmod, "find_tesseract", lambda: "tesseract-fake")
    tsv = "level\tleft\ttop\twidth\theight\tconf\ttext\n5\t4\t6\t80\t20\t90\tOK\n"
    seen = {}

    def fake_run(cmd, **kw):
        seen["cmd"] = cmd
        return subprocess.CompletedProcess(cmd, 0, tsv, "")

    monkeypatch.setattr(ocrmod.subprocess, "run", fake_run)
    words = ocrmod.ocr_tesseract("x.png")
    assert words[0].text == "OK" and "tsv" in seen["cmd"] and seen["cmd"][0] == "tesseract-fake"
    monkeypatch.setattr(ocrmod, "find_tesseract", lambda: None)
    with pytest.raises(ocrmod.OcrUnavailable):
        ocrmod.ocr_tesseract("x.png")


@pytest.mark.skipif(os.name != "nt" or FONT is None, reason="moteur OCR Windows")
def test_windows_ocr_end_to_end_to_vectors(tmp_path):
    im = Image.new("RGB", (560, 140), "white")
    ImageDraw.Draw(im).text((30, 35), "Vektor 120 mm", font=ImageFont.truetype(str(FONT), 52), fill="black")
    rgba = np.dstack([np.asarray(im), np.full((140, 560), 255, np.uint8)])
    try:
        words = ocrmod.recognize(rgba, "windows")
    except ocrmod.OcrUnavailable as exc:
        pytest.skip(str(exc))
    text = " ".join(w.text for w in words).lower()
    assert "vektor" in text and "120" in text
    shapes = ocrmod.words_to_shapes(words, str(FONT))
    assert shapes
    xs = [s.bbox()[0] for s in shapes] + [s.bbox()[2] for s in shapes]
    assert min(xs) > 15 and max(xs) < 545                                # glyphes places dans l'image
    ys = [s.bbox()[1] for s in shapes] + [s.bbox()[3] for s in shapes]
    assert min(ys) > 20 and max(ys) < 125


# ------------------------------------------------------------------ symboles
def make_symbol(size=21):
    t = np.full((size, size), 255, np.uint8)
    cv2.rectangle(t, (2, 2), (size - 3, size - 3), 0, 2)
    cv2.line(t, (2, 2), (size - 3, size // 2), 0, 2)        # asymetrique : la rotation est detectable
    return t


def test_find_symbols_positions_rotation_and_no_false_positive():
    tpl = make_symbol()
    img = np.full((200, 300), 255, np.uint8)
    spots = [(20, 20), (100, 30), (200, 120)]
    for x, y in spots:
        img[y:y + 21, x:x + 21] = tpl
    img[150:171, 40:61] = np.rot90(tpl)                      # instance tournee de 90 degres
    found = find_symbols(img, {"vanne": tpl}, 0.9)
    assert len(found) == 4
    got = sorted((m.x, m.y) for m in found)
    assert got == sorted(spots + [(40, 150)])
    assert sum(m.rotation != 0 for m in found) == 1
    assert find_symbols(np.full((100, 100), 255, np.uint8), {"vanne": tpl}, 0.9) == []


def test_symbol_tool_with_headless_context(tmp_path, refs):
    tpl = make_symbol()
    d = tmp_path / "bib"
    d.mkdir()
    cv2.imencode(".png", tpl)[1].tofile(str(d / "vanne é.png"))
    big = np.full((120, 200, 4), 255, np.uint8)
    big[30:51, 40:61, :3] = tpl[..., None]
    s = Session()
    s.open_array(big, "plan.png")
    load_builtin_plugins()
    tool = next(t for t in list_tools() if t.name == "symbols")
    ctx = ToolContext(ask_dir=lambda t: str(d), ask_text=lambda t, l, default="": "0.9")
    msg = tool.run(s, ctx)
    assert "vanne é x1" in msg
    lay = next(l for l in s.document.layers if l.name == "Symboles")
    assert len(lay.shapes) == 1 and s.document.meta["symbols"][0]["name"] == "vanne é"
    assert s.undo()


@needs_font
def test_text_tool_adds_layer_and_undo(refs):
    s = Session()
    s.open_array(refs["square"].rgba, "x.png")
    load_builtin_plugins()
    tool = next(t for t in list_tools() if t.name == "text_to_vector")
    answers = iter(["Plan A", "40"])
    ctx = ToolContext(ask_text=lambda t, l, default="": next(answers), ask_file=lambda t, f="": None)
    msg = tool.run(s, ctx)
    assert "glyphes" in msg
    assert any(l.name == "Texte" and len(l.shapes) == 5 for l in s.document.layers)    # « Plan A » : 5 glyphes visibles
    s.undo()
    assert not any(l.name == "Texte" for l in s.document.layers)


# ------------------------------------------------------------------ IA (ONNX) : modele factice
class _Inp:
    name = "x"
    shape = [1, 3, 64, 64]


class FakeSession:
    def __init__(self, path, providers=None):
        pass

    def get_inputs(self):
        return [_Inp()]

    def run(self, _, feeds):
        x = feeds["x"]
        assert x.shape == (1, 3, 64, 64) and x.dtype == np.float32
        yy, xx = np.mgrid[0:64, 0:64]
        disk = ((xx - 32) ** 2 + (yy - 32) ** 2 < 20 ** 2).astype(np.float32)
        return [(disk * 8 - 4)[None, None]]                    # logits


def test_ai_mask_engine_with_fake_model(tmp_path, monkeypatch):
    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    model = tmp_path / "m.onnx"
    model.write_bytes(b"x")
    monkeypatch.setenv("VEKTOR_ONNX_MODEL", str(model))
    monkeypatch.setattr(AiMaskEngine, "_session", None)
    assert find_model() == model
    img = np.full((200, 200, 4), 200, np.uint8)
    doc = get_engine("ai_onnx").vectorize(img, VectorizeParams(mode="bw"), VectorizeContext())
    assert doc.meta["engine"] == "ai_onnx" and doc.shape_count() == 1
    x0, y0, x1, y1 = doc.bbox()
    assert abs((x0 + x1) / 2 - 100) < 4 and abs((x1 - x0) - 125) < 8          # disque de rayon 20/64 * 200 = 62.5
    m = predict_mask(img, FakeSession(""))
    assert m.shape == (200, 200) and m[100, 100] > 200 and m[5, 5] < 30


def test_ai_mask_clear_errors_without_runtime_or_model(monkeypatch):
    monkeypatch.setattr(AiMaskEngine, "_session", None)
    monkeypatch.delenv("VEKTOR_ONNX_MODEL", raising=False)
    monkeypatch.setitem(sys.modules, "onnxruntime", None)             # import impossible
    with pytest.raises(RuntimeError, match="onnxruntime"):
        get_engine("ai_onnx").vectorize(np.zeros((8, 8, 4), np.uint8), VectorizeParams(mode="bw"), VectorizeContext())
    fake = types.ModuleType("onnxruntime")
    fake.InferenceSession = FakeSession
    monkeypatch.setitem(sys.modules, "onnxruntime", fake)
    with pytest.raises(RuntimeError, match="modele"):
        get_engine("ai_onnx").vectorize(np.zeros((8, 8, 4), np.uint8), VectorizeParams(mode="bw"), VectorizeContext())


# ------------------------------------------------------------------ plugin utilisateur avec outil
def test_user_plugin_can_register_tool(tmp_path):
    d = tmp_path / "plugins"
    d.mkdir()
    (d / "mon_outil.py").write_text(
        "from vektor.plugins import Tool\n"
        "def run(session, ctx):\n    return 'bonjour ' + ctx.ask_text('t', 'l', 'monde')\n"
        "def register(api):\n    api.register_tool(Tool('hello_test', 'Hello', 'desc', run))\n", encoding="utf-8")
    assert load_plugins(d) == ["mon_outil"]
    tool = next(t for t in list_tools() if t.name == "hello_test")
    assert tool.run(None, ToolContext()) == "bonjour monde"
