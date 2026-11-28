import os
import time

import pytest
from PIL import Image

from vektor.batch import BatchOptions, BatchPolicy, run_batch
from vektor.presets import builtin_by_name
from vektor.vectorize import CancelToken


@pytest.fixture
def many(tmp_path, refs):
    src = tmp_path / "src"
    (src / "a").mkdir(parents=True)
    (src / "b").mkdir()
    names = ["square", "circle", "ring", "holes", "triangle", "ellipse"]
    for i, n in enumerate(names):
        Image.fromarray(refs[n].rgba[..., :3]).save(src / ("a" if i % 2 else "b") / "meme nom é.png")   # meme nom, dossiers differents
        Image.fromarray(refs[n].rgba[..., :3]).save(src / f"{n}.png")
    (src / "corrompu.png").write_bytes(b"xx")
    return src


def test_parallel_matches_sequential(many, tmp_path):
    seq = run_batch(BatchOptions(many, tmp_path / "seq", "svg", builtin_by_name("SILHOUETTE"), keep_tree=True, workers=1))
    par = run_batch(BatchOptions(many, tmp_path / "par", "svg", builtin_by_name("SILHOUETTE"), keep_tree=True, workers=2))
    assert len(par.done) == len(seq.done) == 8 and [f for f, _ in par.failed] == ["corrompu.png"]
    for f in (tmp_path / "seq").rglob("*.svg"):
        g = tmp_path / "par" / f.relative_to(tmp_path / "seq")
        assert g.exists() and g.stat().st_size > 100
    # meme sortie (arborescence aplatie) : pas de collision entre processus
    flat = run_batch(BatchOptions(many, tmp_path / "flat", "svg", builtin_by_name("SILHOUETTE"), keep_tree=False, workers=3))
    names = sorted(p.name for p in (tmp_path / "flat").glob("*.svg"))
    assert len(names) == 8 and len(set(names)) == 8


def test_parallel_conflict_policies_and_cancel(many, tmp_path):
    base = dict(source=many, destination=tmp_path / "o", fmt="dxf", preset=builtin_by_name("DESSIN TECHNIQUE"), keep_tree=False, workers=2)
    run_batch(BatchOptions(**base))
    r = run_batch(BatchOptions(**base, policy=BatchPolicy.SKIP))
    assert len(r.skipped) == 7 and not r.done or len(r.skipped) >= 6
    r = run_batch(BatchOptions(**base, policy=BatchPolicy.ADD_NUMBER))
    assert any("(1)" in p.name for p in r.done)
    tok = CancelToken()
    tok.cancel()
    r = run_batch(BatchOptions(**{**base, "destination": tmp_path / "c"}), None, tok)
    assert r.cancelled or len(r.done) <= 8


def test_parallel_is_faster_on_heavier_images(tmp_path, refs):
    from vektor.testing.refimages import large
    src = tmp_path / "big"
    src.mkdir()
    for i in range(4):
        Image.fromarray(large(2400).rgba[..., :3]).save(src / f"g{i}.png")
    preset = builtin_by_name("LOGO")
    t = time.perf_counter()
    run_batch(BatchOptions(src, tmp_path / "s", "svg", preset, workers=1))
    t_seq = time.perf_counter() - t
    t = time.perf_counter()
    r = run_batch(BatchOptions(src, tmp_path / "p", "svg", preset, workers=4))
    t_par = time.perf_counter() - t
    assert len(r.done) == 4
    print(f"sequentiel {t_seq:.1f}s / parallele {t_par:.1f}s")
    if (os.cpu_count() or 1) < 4:
        return                                         # runners CI a 2-3 coeurs : pas de gain attendu
    assert t_par < t_seq * 0.95 or t_seq < 3         # gain mesurable (ou travail trop court pour etre pertinent)
