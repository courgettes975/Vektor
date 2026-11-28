import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from vektor import paths as vpaths
from vektor.batch import BatchOptions, BatchPolicy, collect_images, output_path_for, run_batch
from vektor.log import memory_lines, safe_name, setup_logging
from vektor.plugins import load_plugins
from vektor.presets import BUILTIN_PRESETS, Preset, PresetStore, builtin_by_name
from vektor.settings import Settings
from vektor.vectorize import CancelToken, get_engine, list_engines

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def tree(tmp_path, refs):
    src = tmp_path / "source é"
    (src / "sous dossier").mkdir(parents=True)
    Image.fromarray(refs["square"].rgba[..., :3]).save(src / "a.png")
    Image.fromarray(refs["circle"].rgba[..., :3]).save(src / "b ré.jpg")
    Image.fromarray(refs["ring"].rgba[..., :3]).save(src / "sous dossier" / "c.webp")
    (src / "corrompu.png").write_bytes(b"pas une image")
    (src / "notes.txt").write_text("ignore")
    return src


def test_collect_images_filters_extensions(tree):
    names = sorted(p.name for p in collect_images(tree))
    assert names == ["a.png", "b ré.jpg", "c.webp", "corrompu.png"]
    assert sorted(p.name for p in collect_images(tree, recursive=False)) == ["a.png", "b ré.jpg", "corrompu.png"]


def test_batch_png_to_svg_with_preset_keeps_tree(tree, tmp_path):
    dst = tmp_path / "sortie"
    rep = run_batch(BatchOptions(tree, dst, "svg", builtin_by_name("LOGO"), BatchPolicy.ADD_NUMBER, keep_tree=True))
    assert rep.total == 4 and len(rep.done) == 3 and len(rep.failed) == 1       # le fichier corrompu n'arrete pas le lot
    assert rep.failed[0][0] == "corrompu.png"
    assert (dst / "a.svg").exists() and (dst / "b ré.svg").exists() and (dst / "sous dossier" / "c.svg").exists()
    assert "<path" in (dst / "a.svg").read_text(encoding="utf-8")


def test_batch_flat_output_formats(tree, tmp_path):
    for fmt in ("pdf", "dxf"):
        dst = tmp_path / fmt
        rep = run_batch(BatchOptions(tree, dst, fmt, builtin_by_name("DESSIN TECHNIQUE"), keep_tree=False))
        assert len(rep.done) == 3 and (dst / f"c.{fmt}").exists()


def test_batch_conflict_policies(tree, tmp_path):
    dst = tmp_path / "out"
    base = dict(source=tree, destination=dst, fmt="svg", preset=builtin_by_name("SILHOUETTE"), keep_tree=False)
    run_batch(BatchOptions(**base))
    first = (dst / "a.svg").read_bytes()
    r = run_batch(BatchOptions(**base, policy=BatchPolicy.SKIP))
    assert len(r.skipped) == 3 and len(r.done) == 0
    r = run_batch(BatchOptions(**base, policy=BatchPolicy.ADD_NUMBER))
    assert (dst / "a (1).svg").exists() and (dst / "a.svg").read_bytes() == first
    r = run_batch(BatchOptions(**base, policy=BatchPolicy.ADD_SUFFIX))
    assert (dst / "a_vector.svg").exists()
    (dst / "a.svg").write_text("ancien")
    run_batch(BatchOptions(**base, policy=BatchPolicy.OVERWRITE_ALL))
    assert (dst / "a.svg").read_text(encoding="utf-8").startswith("<?xml")


def test_batch_progress_and_cancel(tree, tmp_path):
    calls = []
    tok = CancelToken()

    def prog(i, n, name):
        calls.append((i, n, name))
        if i == 1:
            tok.cancel()

    rep = run_batch(BatchOptions(tree, tmp_path / "o", "svg"), prog, tok)
    assert rep.cancelled and len(rep.done) < 3
    assert calls[0][1] == 4


def test_batch_explicit_file_list(tree, tmp_path):
    rep = run_batch(BatchOptions(tree, tmp_path / "o2", "svg", files=[tree / "a.png"]))
    assert rep.total == 1 and len(rep.done) == 1


def test_output_path_mapping(tmp_path):
    o = BatchOptions(tmp_path / "s", tmp_path / "d", "dxf", keep_tree=False)
    assert output_path_for(tmp_path / "s" / "x" / "i.png", o) == tmp_path / "d" / "i.dxf"


# ------------------------------------------------------------------ profils
def test_builtin_presets_complete_and_valid():
    names = {p.name for p in BUILTIN_PRESETS}
    assert {"LOGO", "SIGNATURE", "LINE ART", "DESSIN TECHNIQUE", "PHOTO COULEUR", "ICONE", "SILHOUETTE"} <= names
    for p in BUILTIN_PRESETS:
        p.preprocess_params()
        assert p.vectorize_params().mode in ("bw", "color", "contours", "lineart", "logo", "cad")


def test_user_presets_save_load_delete(tmp_path):
    store = PresetStore(tmp_path / "presets")
    assert store.get("LOGO") is not None
    p = Preset("Mon profil é/1", pre={"brightness": 5}, vec={"mode": "bw", "simplification": 40})
    path = store.save(p)
    assert path.exists() and "/" not in path.name
    got = store.get("mon profil é/1")
    assert got.vec["simplification"] == 40 and got.preprocess_params().brightness == 5 and not got.builtin
    assert "Mon profil é/1" in [x.name for x in store.all()]
    # un profil utilisateur du meme nom remplace le profil integre
    store.save(Preset("LOGO", vec={"mode": "bw"}))
    assert store.get("LOGO").vec["mode"] == "bw" and sum(1 for x in store.all() if x.name == "LOGO") == 1
    assert store.delete("Mon profil é/1") and store.get("Mon profil é/1") is None


def test_corrupt_preset_file_ignored(tmp_path):
    d = tmp_path / "presets"
    d.mkdir()
    (d / "x.json").write_text("{pas du json")
    assert PresetStore(d).user_presets() == []


# ------------------------------------------------------------------ portable / reglages / journal
def test_portable_mode_uses_relative_folders(tmp_path, monkeypatch):
    monkeypatch.delenv("VEKTOR_HOME", raising=False)
    app = tmp_path / "cle usb" / "Vektor"
    app.mkdir(parents=True)
    (app / "portable.flag").write_text("")
    monkeypatch.setattr(vpaths, "app_root", lambda: app)
    p = vpaths.resolve_paths()
    assert p.portable and p.config == app / "config" and p.presets == app / "presets"
    assert p.logs == app / "logs" and p.plugins == app / "plugins" and p.config.is_dir()


def test_non_portable_goes_to_user_dir(tmp_path, monkeypatch):
    monkeypatch.delenv("VEKTOR_HOME", raising=False)
    app = tmp_path / "prog"
    app.mkdir()
    monkeypatch.setattr(vpaths, "app_root", lambda: app)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "appdata"))
    p = vpaths.resolve_paths()
    assert not p.portable and str(p.data).startswith(str(tmp_path / "appdata"))


def test_portable_readonly_falls_back(tmp_path, monkeypatch):
    monkeypatch.delenv("VEKTOR_HOME", raising=False)
    app = tmp_path / "ro"
    app.mkdir()
    (app / "portable.flag").write_text("")
    monkeypatch.setattr(vpaths, "app_root", lambda: app)
    monkeypatch.setattr(vpaths, "_writable", lambda d: False)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "appdata"))
    assert not vpaths.resolve_paths().portable


def test_settings_roundtrip_and_corruption(tmp_path):
    f = tmp_path / "cfg" / "settings.json"
    s = Settings(f)
    s.add_recent("a.png")
    s.add_recent("b.png")
    s.add_recent("a.png")
    s["last_preset"] = "SIGNATURE"
    s.save()
    s2 = Settings(f)
    assert s2["recent_files"] == ["a.png", "b.png"] and s2["last_preset"] == "SIGNATURE"
    assert s2["cloud_features_enabled"] is False            # aucune fonction cloud par defaut
    f.write_text("{corrompu")
    assert Settings(f)["last_preset"] == "LOGO"             # retombe sur les valeurs par defaut


def test_logging_hides_directories(tmp_path, refs):
    logger = setup_logging(tmp_path / "logs")
    from vektor.session import Session
    s = Session()
    p = tmp_path / "secret_dir_xyz"
    p.mkdir()
    Image.fromarray(refs["square"].rgba[..., :3]).save(p / "img.png")
    s.open_path(p / "img.png")
    s.vectorize()
    text = "\n".join(memory_lines())
    assert "img.png" in text and "secret_dir_xyz" not in text
    assert "Vectorisation" in text and "noeuds" in text
    assert safe_name(r"C:\Users\moi\doc.png") == "doc.png"


def test_plugin_registers_engine_and_broken_plugin_is_ignored(tmp_path):
    d = tmp_path / "plugins"
    d.mkdir()
    (d / "good.py").write_text(
        "from vektor.vectorize import VectorizerEngine\n"
        "from vektor.model.document import Document\n"
        "class E(VectorizerEngine):\n"
        "    name='plugin_test'; label='T'; modes=('bw',)\n"
        "    def vectorize(self, rgba, params, ctx):\n"
        "        return Document(rgba.shape[1], rgba.shape[0])\n"
        "def register(api):\n    api.register_engine(E())\n")
    (d / "broken.py").write_text("raise RuntimeError('boom')\n")
    (d / "_private.py").write_text("raise RuntimeError('ne doit pas etre charge')\n")
    assert load_plugins(d) == ["good"]
    assert get_engine("plugin_test").label == "T"
    assert "plugin_test" in [e.name for e in list_engines()]
    from vektor.pipeline import ScaleInfo, run_pipeline
    from vektor.vectorize import VectorizeParams
    import numpy as np
    res = run_pipeline(np.zeros((5, 5, 4), np.uint8), None, __import__("vektor.imaging.preprocess", fromlist=["x"]).PreprocessParams(),
                       VectorizeParams(engine="plugin_test"), ScaleInfo())
    assert res.document.width == 5


def run_cli(*args, cwd=ROOT):
    env = dict(os.environ, PYTHONPATH=str(ROOT))
    return subprocess.run([sys.executable, "-c", "import sys; from vektor.cli import run_cli; sys.exit(run_cli(sys.argv[1:]) or 0)", *args],
                          capture_output=True, text=True, cwd=cwd, env=env, timeout=240)


def test_cli_convert_and_overwrite_protection(tmp_path, refs):
    src = tmp_path / "entrée.png"
    Image.fromarray(refs["circle"].rgba[..., :3]).save(src)
    out = tmp_path / "sortie.dxf"
    r = run_cli("--convert", str(src), str(out), "--preset", "DESSIN TECHNIQUE", "--unit", "mm", "--dpi", "254")
    assert r.returncode == 0, r.stderr
    import ezdxf
    c = next(e for e in ezdxf.readfile(str(out)).modelspace() if e.dxftype() == "CIRCLE")
    assert abs(c.dxf.radius - 9.0) < 0.2                   # 90 px a 254 DPI = 9 mm
    r2 = run_cli("--convert", str(src), str(out))
    assert r2.returncode == 2 and "existe deja" in r2.stderr
    assert run_cli("--convert", str(src), str(out), "--overwrite").returncode == 0


def test_cli_batch(tmp_path, refs):
    src = tmp_path / "in"
    src.mkdir()
    Image.fromarray(refs["square"].rgba[..., :3]).save(src / "a.png")
    r = run_cli("--batch", str(src), str(tmp_path / "out"), "--format", "pdf", "--preset", "SILHOUETTE")
    assert r.returncode == 0 and (tmp_path / "out" / "a.pdf").exists()


def test_no_network_modules_imported():
    """Aucune image ne doit pouvoir quitter la machine : le code n'importe pas de client reseau."""
    banned = ("requests", "urllib.request", "http.client", "socket", "httpx", "aiohttp", "ftplib", "smtplib")
    for f in (ROOT / "vektor").rglob("*.py"):
        text = f.read_text(encoding="utf-8")
        for b in banned:
            assert f"import {b}" not in text and f"from {b}" not in text, (f.name, b)
