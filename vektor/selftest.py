"""Auto-test embarque : verifie qu'une installation (y compris l'EXE gele) fonctionne de bout en bout."""
from __future__ import annotations

import math
import tempfile
import time
import traceback
from pathlib import Path

from .export import DxfOptions, PdfOptions, SvgOptions, export_to_file
from .imaging.loader import load_image
from .pipeline import ScaleInfo, run_pipeline
from .testing.refimages import GENERATORS, Reference
from .vectorize import VectorizeParams
from .imaging.preprocess import PreprocessParams


def _check(cond: bool, msg: str, report: list[str], failures: list[str]) -> None:
    report.append(("OK   " if cond else "FAIL ") + msg)
    if not cond:
        failures.append(msg)


def run_selftest(log_dir: Path) -> int:
    import ezdxf
    import pypdf
    from PIL import Image
    report: list[str] = []
    failures: list[str] = []
    t0 = time.perf_counter()
    tmp = Path(tempfile.mkdtemp(prefix="vektor_selftest_"))
    try:
        # 1. formats d'image
        ref = GENERATORS["logo_color"]()
        for ext in ("png", "jpg", "bmp", "tiff", "webp"):
            p = tmp / f"logo ré.{ext}"   # nom Unicode + espace
            Image.fromarray(ref.rgba[..., :3]).save(p)
            rgba, info = load_image(p)
            _check(info.width == 400, f"lecture {ext}", report, failures)
            res = run_pipeline(rgba, None, PreprocessParams(), VectorizeParams(mode="color", max_colors=4), ScaleInfo())
            out, _ = export_to_file(res.document, tmp / f"out_{ext}.svg", "svg", SvgOptions())
            txt = out.read_text(encoding="utf-8")
            _check("<path" in txt and "<image" not in txt, f"{ext} -> SVG vectoriel", report, failures)
        # 2. formes geometriques -> DXF
        circle = GENERATORS["circle"]()
        res = run_pipeline(circle.rgba, None, PreprocessParams(), VectorizeParams(mode="cad"), ScaleInfo("mm", 0.5, True))
        out, st = export_to_file(res.document, tmp / "circle.dxf", "dxf", DxfOptions())
        dxf = ezdxf.readfile(out)
        circles = [e for e in dxf.modelspace() if e.dxftype() == "CIRCLE"]
        _check(len(circles) == 1 and abs(circles[0].dxf.radius - 45.0) < 0.5, "cercle -> DXF CIRCLE rayon 45 mm", report, failures)
        _check(not dxf.audit().errors, "DXF sans erreur d'audit", report, failures)
        # 3. PDF vectoriel
        res2 = run_pipeline(ref.rgba, None, PreprocessParams(), VectorizeParams(mode="logo"), ScaleInfo())
        out, _ = export_to_file(res2.document, tmp / "logo.pdf", "pdf", PdfOptions())
        reader = pypdf.PdfReader(str(out))
        _check(len(reader.pages) == 1 and len(reader.pages[0].images) == 0, "PDF vectoriel (aucune image raster)", report, failures)
        # 4. profils / modes
        for name in ("square", "ring", "holes", "arcs", "open_contours"):
            r: Reference = GENERATORS[name]()
            for mode in ("bw", "lineart", "contours", "cad"):
                res = run_pipeline(r.rgba, None, PreprocessParams(), VectorizeParams(mode=mode), ScaleInfo())
                _check(res.document.shape_count() > 0, f"{name} / {mode} : formes produites", report, failures)
        # 5. fonctions V2 : import SVG, HATCH, pointilles, plugins, lot parallele
        from .export import SvgOptions as _S
        from .imports import import_vector
        from .plugins import list_tools, load_builtin_plugins
        svg = export_to_file(res2.document, tmp / "rt.svg", "svg", _S())[0]
        back = import_vector(svg)
        _check(back.shape_count() == res2.document.shape_count(), "import SVG (aller-retour)", report, failures)
        out, st = export_to_file(res2.document, tmp / "h.dxf", "dxf", DxfOptions(hatch=True))
        _check(st.get("HATCH", 0) >= 1 and not ezdxf.readfile(out).audit().errors, "DXF avec HATCH", report, failures)
        dres = run_pipeline(GENERATORS["dashed"]().rgba, None, PreprocessParams(), VectorizeParams(mode="cad"), ScaleInfo())
        _check(any(sh.style.dash for _, sh in dres.document.all_shapes()), "pointilles reconnus", report, failures)
        load_builtin_plugins()
        _check({"text_to_vector", "ocr", "symbols"} <= {t.name for t in list_tools()}, "plugins integres", report, failures)
        from .batch import BatchOptions, run_batch
        from .presets import builtin_by_name
        src = tmp / "lot"
        src.mkdir()
        from PIL import Image as _I
        for n in ("square", "circle", "ring"):
            _I.fromarray(GENERATORS[n]().rgba[..., :3]).save(src / f"{n}.png")
        rep = run_batch(BatchOptions(src, tmp / "lot_out", "svg", builtin_by_name("SILHOUETTE"), workers=2))
        _check(len(rep.done) == 3 and not rep.failed, "lot parallele (2 processus)", report, failures)
    except Exception:
        failures.append("exception")
        report.append("FAIL exception :\n" + traceback.format_exc())
    dt = time.perf_counter() - t0
    report.append(f"--- {len(failures)} echec(s) en {dt:.1f}s ---")
    text = "\n".join(report)
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "selftest_result.txt").write_text(text, encoding="utf-8")
    except OSError:
        pass
    try:
        print(text)
    except Exception:
        pass
    return 1 if failures else 0
