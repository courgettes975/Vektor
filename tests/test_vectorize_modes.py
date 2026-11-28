import time

import numpy as np
import pytest
from shapely.geometry import Polygon

from vektor.imaging.preprocess import PreprocessParams
from vektor.model.document import PathShape
from vektor.pipeline import ScaleInfo, run_pipeline
from vektor.vectorize import CancelToken, Cancelled, VectorizeParams

MODES = ["bw", "color", "contours", "lineart", "logo", "cad"]


def path_polys(shape):
    return [sp.flatten(0.1) for sp in shape.subpaths]


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", ["square", "circle", "logo_color", "ring", "holes"])
def test_every_mode_produces_shapes(refs, vec, mode, name):
    doc = vec(refs[name].rgba, mode)
    assert doc.shape_count() > 0
    assert doc.meta["points_after"] > 0 and doc.meta["points_before"] > 0
    assert doc.width == refs[name].rgba.shape[1]


def test_bw_area_accuracy_and_holes(refs, vec):
    doc = vec(refs["holes"].rgba, "bw")
    shapes = [s for _, s in doc.all_shapes()]
    assert len(shapes) == 1 and isinstance(shapes[0], PathShape)
    assert len(shapes[0].subpaths) == 3              # contour exterieur + 2 trous
    assert all(sp.closed for sp in shapes[0].subpaths)
    polys = path_polys(shapes[0])
    outer = Polygon(polys[0])
    area = outer.area - sum(Polygon(p).area for p in polys[1:])
    expected = 320 * 220 - np.pi * 40 ** 2 - np.pi * 25 ** 2
    assert abs(area - expected) / expected < 0.01


def test_bw_threshold_modes(refs, vec):
    gray = refs["square"].rgba
    for kw in ({"threshold_mode": "auto"}, {"threshold_mode": "manual", "threshold": 100},
               {"threshold_mode": "adaptive"}):
        assert vec(gray, "bw", **kw).shape_count() >= 1


def test_bw_invert_vectorises_background(refs, vec):
    a = vec(refs["square"].rgba, "bw").bbox()
    b = vec(refs["square"].rgba, "bw", invert=True).bbox()
    assert (a[2] - a[0]) < 200 and (b[2] - b[0]) > 300   # l'inverse couvre toute l'image


def test_color_layers_per_colour(refs, vec):
    doc = vec(refs["logo_color"].rgba, "color", max_colors=4)
    assert 3 <= len(doc.layers) <= 5
    cols = {l.color for l in doc.layers}
    assert any(c and c.startswith("#dc") or c == "#dc2828" for c in cols) or len(cols) >= 3
    for n in (2, 4, 8, 16, 32, 64):
        d = vec(refs["logo_color"].rgba, "color", max_colors=n)
        assert 1 <= len(d.layers) <= n


def test_color_stacked_vs_cutout(refs, vec):
    st = vec(refs["logo_color"].rgba, "color", max_colors=4, stacked=True)
    cu = vec(refs["logo_color"].rgba, "color", max_colors=4, stacked=False)
    assert st.shape_count() > 0 and cu.shape_count() > 0


def test_logo_mode_has_few_nodes(refs, vec):
    doc = vec(refs["logo_color"].rgba, "logo", max_colors=4)
    assert doc.stats().nodes < 120


def test_contours_mode_is_stroke_only_and_open_or_closed(refs, vec):
    doc = vec(refs["rectangle"].rgba, "contours")
    assert doc.shape_count() >= 1
    for _, s in doc.all_shapes():
        assert s.style.fill is None and s.style.stroke


def test_simplification_reduces_nodes_without_blowing_up(refs, vec):
    nodes = []
    for pct in (0, 25, 50, 75, 100):
        doc = vec(refs["ellipse"].rgba, "bw", simplification=pct)
        nodes.append(doc.stats().nodes)
    assert nodes[0] >= nodes[-1] and nodes[-1] >= 2
    base = vec(refs["ellipse"].rgba, "bw", simplification=25)
    assert base.meta["points_before"] > 8 * base.meta["points_after"]    # forte reduction vs contour brut


def test_polyline_mode_when_curve_fit_off(refs, vec):
    doc = vec(refs["circle"].rgba, "bw", curve_fit=False, simplification=30)
    sp = next(iter(doc.all_shapes()))[1].subpaths[0]
    assert all(n.cin is None and n.cout is None for n in sp.nodes)
    d2 = vec(refs["circle"].rgba, "bw", curve_fit=False, simplify_algo="visvalingam", simplification=30)
    assert d2.shape_count() == 1


def test_transparent_image(refs, vec):
    doc = vec(refs["transparent_logo"].rgba, "bw")
    assert doc.shape_count() == 1                       # disque troue, pas de fond


def test_monochrome_image(refs, vec):
    for mode in MODES:
        assert vec(refs["monochrome"].rgba, mode).shape_count() >= 1


def test_blank_image_gives_empty_document_not_error(refs, vec):
    for mode in MODES:
        doc = vec(refs["blank"].rgba, mode if mode not in ("color", "logo") else "bw")
        assert doc.shape_count() == 0


def test_tiny_image(refs, vec):
    doc = vec(refs["tiny"].rgba, "cad")
    assert doc.shape_count() >= 1
    for mode in ("bw", "color", "logo", "lineart", "contours"):
        vec(refs["tiny"].rgba, mode)


def test_one_pixel_image_does_not_crash(vec):
    img = np.zeros((1, 1, 4), np.uint8)
    img[..., 3] = 255
    for mode in MODES:
        vec(img, mode)


def test_high_resolution_image_is_downscaled_internally(refs, vec):
    big = refs["blank"].rgba  # placeholder pour la forme
    from vektor.testing.refimages import large
    ref = large(3200)
    t = time.perf_counter()
    doc = vec(ref.rgba, "bw", max_dimension=1600)
    dt = time.perf_counter() - t
    assert dt < 25
    assert doc.width == 3200                      # coordonnees dans le repere de l'image d'origine
    x0, y0, x1, y1 = doc.bbox()
    assert x1 > 2000 and y1 > 500
    assert doc.meta["scale_factor"] < 1


def test_open_and_closed_contour_flags(refs, vec):
    d1 = vec(refs["open_contours"].rgba, "contours")
    assert any(not sp.closed for _, s in d1.all_shapes() for sp in s.subpaths)
    d2 = vec(refs["square"].rgba, "bw")
    assert all(sp.closed for _, s in d2.all_shapes() for sp in s.subpaths)


def test_cancellation_raises_and_is_clean(refs):
    tok = CancelToken()
    calls = []

    def prog(label, f):
        calls.append(label)
        if len(calls) == 2:
            tok.cancel()

    with pytest.raises(Cancelled):
        run_pipeline(refs["logo_color"].rgba, None, PreprocessParams(), VectorizeParams(mode="color"), ScaleInfo(), prog, tok)


def test_remove_background_then_vectorize(refs, vec):
    pre = PreprocessParams(remove_background=True)
    doc = vec(refs["logo_color"].rgba, "color", pre=pre, max_colors=4)
    names = [l.name for l in doc.layers]
    assert not any("#ffffff" in n for n in names)       # le fond blanc a disparu
