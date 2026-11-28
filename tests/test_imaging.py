import io

import numpy as np
import pytest
from PIL import Image

from vektor.imaging.loader import ImageLoadError, load_image, load_image_bytes
from vektor.imaging.preprocess import PreprocessParams, detect_background_color, preprocess, remove_background
from vektor.imaging.transform import ImageTransform, apply_transform, correct_perspective, order_corners, rotate


def save(img_arr, path, **kw):
    Image.fromarray(img_arr).save(path, **kw)


@pytest.mark.parametrize("ext", ["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"])
def test_load_all_formats(tmp_path, refs, ext):
    p = tmp_path / f"img.{ext}"
    save(refs["logo_color"].rgba[..., :3], p)
    rgba, info = load_image(p)
    assert rgba.shape == (300, 400, 4) and rgba.dtype == np.uint8
    assert info.width == 400 and info.height == 300 and info.file_size == p.stat().st_size
    assert info.n_colors > 3 and not info.has_alpha


def test_unicode_and_spaces_in_path(tmp_path, refs):
    d = tmp_path / "dossier avec espaces é à ü"
    d.mkdir()
    p = d / "logo ré-sumé 日本.png"
    save(refs["logo_color"].rgba[..., :3], p)
    rgba, info = load_image(p)
    assert info.name == "logo ré-sumé 日本.png" and rgba.shape[1] == 400


def test_alpha_and_dpi_detection(tmp_path, refs):
    p = tmp_path / "a.png"
    Image.fromarray(refs["transparent_logo"].rgba).save(p, dpi=(300, 300))
    _, info = load_image(p)
    assert info.has_alpha and abs(info.dpi[0] - 300.0) < 0.01
    p2 = tmp_path / "b.png"
    save(refs["logo_color"].rgba, p2)           # RGBA entierement opaque
    assert not load_image(p2)[1].has_alpha


def test_color_count_estimate(tmp_path):
    arr = np.zeros((50, 50, 3), np.uint8)
    arr[:, :25] = (255, 0, 0)
    arr[:, 25:] = (0, 0, 255)
    p = tmp_path / "two.png"
    save(arr, p)
    assert load_image(p)[1].n_colors == 2


def test_palette_and_grayscale_modes(tmp_path):
    g = Image.fromarray(np.tile(np.arange(64, dtype=np.uint8), (64, 1)), "L")
    g.save(tmp_path / "g.png")
    pal = g.convert("P")
    pal.save(tmp_path / "p.gif")
    for name in ("g.png", "p.gif"):
        rgba, _ = load_image(tmp_path / name)
        assert rgba.shape == (64, 64, 4)
    g16 = Image.fromarray((np.arange(4096, dtype=np.uint16).reshape(64, 64) * 16))
    g16.save(tmp_path / "g16.png")
    assert load_image(tmp_path / "g16.png")[0].shape == (64, 64, 4)


def test_corrupted_and_empty_files(tmp_path):
    bad = tmp_path / "bad.png"
    bad.write_bytes(b"\x89PNG\r\n\x1a\n" + b"not a real png" * 10)
    with pytest.raises(ImageLoadError):
        load_image(bad)
    empty = tmp_path / "empty.png"
    empty.write_bytes(b"")
    with pytest.raises(ImageLoadError):
        load_image(empty)
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "absent.png")
    txt = tmp_path / "x.png"
    txt.write_text("hello")
    with pytest.raises(ImageLoadError):
        load_image(txt)


def test_truncated_jpeg(tmp_path, refs):
    buf = io.BytesIO()
    Image.fromarray(refs["logo_color"].rgba[..., :3]).save(buf, format="JPEG")
    data = buf.getvalue()
    p = tmp_path / "t.jpg"
    p.write_bytes(data[: len(data) // 3])
    try:
        rgba, _ = load_image(p)       # Pillow peut etre tolerant ; sinon erreur propre
        assert rgba.shape[2] == 4
    except ImageLoadError:
        pass


# ---------------------------------------------------------------- pretraitement
def gradient():
    g = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    return np.dstack([g, g, g, np.full_like(g, 255)])


def test_identity_returns_same_array():
    img = gradient()
    assert preprocess(img, PreprocessParams()) is img


def test_input_not_modified():
    img = gradient()
    copy = img.copy()
    preprocess(img, PreprocessParams(brightness=30, invert=True, gaussian_blur=1.0, threshold_mode="otsu"))
    assert (img == copy).all()


def test_brightness_contrast_gamma_direction():
    img = gradient()
    mid = img[32, 32, 0]
    assert preprocess(img, PreprocessParams(brightness=40))[32, 32, 0] > mid
    assert preprocess(img, PreprocessParams(brightness=-40))[32, 32, 0] < mid
    assert preprocess(img, PreprocessParams(gamma=2.0))[32, 32, 0] > mid
    hi = preprocess(img, PreprocessParams(contrast=60))
    assert hi[32, 10, 0] < img[32, 10, 0] and hi[32, 54, 0] > img[32, 54, 0]


def test_invert_grayscale_saturation():
    c = np.zeros((8, 8, 4), np.uint8)
    c[..., 0], c[..., 3] = 200, 255
    out = preprocess(c, PreprocessParams(invert=True))
    assert out[0, 0, 0] == 55 and out[0, 0, 3] == 255
    g = preprocess(c, PreprocessParams(grayscale=True))
    assert g[0, 0, 0] == g[0, 0, 1] == g[0, 0, 2]
    desat = preprocess(c, PreprocessParams(saturation=-100))
    assert abs(int(desat[0, 0, 0]) - int(desat[0, 0, 2])) < 5


def test_threshold_modes_are_binary():
    img = gradient()
    for mode in ("manual", "otsu", "adaptive"):
        out = preprocess(img, PreprocessParams(threshold_mode=mode, threshold=100))
        assert set(np.unique(out[..., 0])).issubset({0, 255})


def test_blur_median_sharpen_denoise_run():
    rng = np.random.default_rng(0)
    noisy = np.dstack([rng.integers(0, 255, (64, 64, 3), dtype=np.uint8), np.full((64, 64), 255, np.uint8)])
    assert preprocess(noisy, PreprocessParams(gaussian_blur=2.0))[..., :3].std() < noisy[..., :3].std()
    assert preprocess(noisy, PreprocessParams(median_blur=5))[..., :3].std() < noisy[..., :3].std()
    flat = np.clip(128 + rng.normal(0, 20, (64, 64, 3)), 0, 255).astype(np.uint8)
    flat = np.dstack([flat, np.full((64, 64), 255, np.uint8)])
    assert preprocess(flat, PreprocessParams(denoise=15))[..., :3].std() < flat[..., :3].std()
    assert preprocess(gradient(), PreprocessParams(sharpen=100)).shape == (64, 64, 4)


def test_morphology_and_despeckle(refs):
    img = refs["square"].rgba.copy()
    img[10, 10] = (0, 0, 0, 255)                     # tache isolee
    out = preprocess(img, PreprocessParams(despeckle=10))
    assert out[10, 10, 0] > 200 and out[120, 150, 0] < 50
    k = preprocess(img, PreprocessParams(morph_close=5))
    assert k.shape == img.shape
    assert preprocess(img, PreprocessParams(morph_open=5)).shape == img.shape


def test_remove_background_white_to_transparent(refs):
    out = remove_background(refs["logo_color"].rgba, 30)
    assert out[2, 2, 3] == 0                         # coin = fond
    assert out[150, 150, 3] == 255                   # centre du disque rouge
    assert detect_background_color(refs["logo_color"].rgba) == (255, 255, 255)


def test_remove_background_keeps_interior_white_when_contiguous():
    img = np.full((60, 60, 4), 255, np.uint8)
    img[10:50, 10:50] = (0, 0, 0, 255)
    img[25:35, 25:35] = (255, 255, 255, 255)         # trou blanc a l'interieur
    out = remove_background(img, 20, contiguous=True)
    assert out[30, 30, 3] == 255 and out[2, 2, 3] == 0
    out2 = remove_background(img, 20, contiguous=False)
    assert out2[30, 30, 3] == 0


def test_params_roundtrip():
    p = PreprocessParams(brightness=12, remove_background=True, bg_color=(1, 2, 3))
    assert PreprocessParams.from_dict(p.to_dict()) == p


# ---------------------------------------------------------------- transformations
def test_rotate_90_and_arbitrary(refs):
    img = refs["square"].rgba
    assert rotate(img, 90).shape[:2] == (400, 300)
    assert rotate(img, 180).shape == img.shape
    r = rotate(img, 30)
    assert r.shape[0] > 300 and r[0, 0, 3] == 0      # coins transparents


def test_crop_via_transform(refs):
    t = ImageTransform(crop=(10, 20, 100, 50))
    assert apply_transform(refs["square"].rgba, t).shape[:2] == (50, 100)
    t2 = ImageTransform(crop=(380, 280, 500, 500))     # deborde : borne
    assert apply_transform(refs["square"].rgba, t2).shape[:2] == (20, 20)


def test_perspective_correction_restores_rectangle():
    img = np.full((300, 400, 4), 255, np.uint8)
    quad = np.array([[60, 40], [330, 70], [350, 250], [40, 230]], np.int32)
    import cv2
    cv2.fillPoly(img, [quad], (0, 0, 0, 255))
    out = correct_perspective(img, quad)
    assert (out[..., 0] < 128).mean() > 0.97          # le quadrilatere remplit le rectangle redresse
    ordered = order_corners([[350, 250], [60, 40], [40, 230], [330, 70]])
    assert tuple(ordered[0]) == (60, 40) and tuple(ordered[2]) == (350, 250)


def test_transform_roundtrip_dict():
    t = ImageTransform([[0, 0], [10, 0], [10, 10], [0, 10]], 12.5, (1, 2, 3, 4))
    assert ImageTransform.from_dict(t.to_dict()) == t
