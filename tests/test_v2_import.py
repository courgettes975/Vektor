import math

import ezdxf
import pytest

from vektor.export import PdfOptions, SvgOptions, export_to_file
from vektor.imports import import_vector
from vektor.imports.svg_import import import_svg, parse_path, parse_transform
from vektor.model.document import CircleShape, EllipseShape, LineShape, PathShape, PolylineShape
from vektor.session import Session

SVG = b"""<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink"
  xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape" width="100mm" height="50mm" viewBox="0 0 200 100">
 <defs><linearGradient id="g1" x1="0" y1="0" x2="1" y2="0"><stop offset="0" stop-color="#ff0000"/><stop offset="1" stop-color="blue"/></linearGradient></defs>
 <g inkscape:groupmode="layer" inkscape:label="Calque 1">
  <rect x="10" y="10" width="50" height="30" fill="red" stroke="black" stroke-width="2"/>
  <circle cx="100" cy="50" r="20" style="fill:#00ff00;stroke:none"/>
  <ellipse cx="150" cy="30" rx="30" ry="10" fill="url(#g1)"/>
 </g>
 <g transform="translate(10,60) scale(2)" fill="navy">
  <path d="M0,0 L10,0 l0,10 h-10 z"/>
  <line x1="0" y1="0" x2="20" y2="20" stroke="black"/>
 </g>
 <path d="M 120 70 a 20 20 0 0 1 40 0" fill="none" stroke="#123456"/>
 <polygon points="10,90 30,90 20,75" fill="#abc"/>
 <text x="5" y="5">ignore</text>
</svg>"""


def test_path_parser_relative_smooth_and_arc():
    subs = parse_path("M10 10 h20 v10 c 5 0 10 5 10 10 s 5 5 10 0 q 5 5 10 0 t 10 0 a 10 10 0 0 1 20 0 z")
    ops = [c[0] for c in subs[0]]
    assert ops[0] == "M" and ops[-1] == "Z" and "C" in ops and "Q" in ops
    assert subs[0][1] == ("L", (30.0, 10.0)) and subs[0][2] == ("L", (30.0, 20.0))
    # compact numbers "1.5.5" and flag packing "a1 1 0 00.5.5"
    assert parse_path("M0 0 L1.5.5")[0][1] == ("L", (1.5, 0.5))
    arc = parse_path("M0 0a5 5 0 1010 0")[0]
    assert arc[-1][0] == "C"


def test_transform_parser():
    assert parse_transform("translate(5 6)") == (1, 0, 0, 1, 5, 6)
    m = parse_transform("rotate(90)")
    assert abs(m[0]) < 1e-9 and abs(m[1] - 1) < 1e-9
    assert parse_transform("scale(2)") == (2, 0, 0, 2, 0, 0)


def test_import_foreign_svg():
    d = import_svg(SVG)
    assert (d.width, d.height) == (200, 100) and d.unit == "mm" and abs(d.units_per_px - 0.5) < 1e-6 and d.calibrated
    names = [l.name for l in d.layers]
    assert "Calque 1" in names and "Import" in names
    shapes = [s for _, s in d.all_shapes()]
    kinds = [s.kind for s in shapes]
    assert kinds.count("circle") == 1 and kinds.count("ellipse") == 1 and "line" in kinds and "polyline" in kinds
    circ = next(s for s in shapes if isinstance(s, CircleShape))
    assert circ.c == (100, 50) and circ.r == 20 and circ.style.fill == "#00ff00" and circ.style.stroke is None
    ell = next(s for s in shapes if isinstance(s, EllipseShape))
    assert ell.style.gradient is not None and ell.style.gradient.stops[-1][1] == "#0000ff"
    assert abs(ell.style.gradient.x0 - 120) < 1e-6 and abs(ell.style.gradient.x1 - 180) < 1e-6     # boite englobante
    rect = next(s for s in shapes if isinstance(s, PathShape) and s.style.fill == "#ff0000")
    assert rect.style.stroke == "#000000" and rect.style.stroke_width == 2
    tri = [s for s in shapes if isinstance(s, PathShape) and s.style.fill == "#000080"][0]   # groupe transforme
    assert tri.bbox()[0] == pytest.approx(10) and tri.bbox()[2] == pytest.approx(30)
    line = next(s for s in shapes if isinstance(s, LineShape))
    assert line.p0 == (10, 60) and line.p1 == (50, 100)
    arc = next(s for s in shapes if isinstance(s, PathShape) and s.style.stroke == "#123456")
    xs = [p[0] for p in arc.subpaths[0].flatten(0.1)]
    assert min(xs) == pytest.approx(120, abs=0.2) and max(xs) == pytest.approx(160, abs=0.2)
    assert "texte" in " ".join(d.meta["import_warnings"]) or "<text> ignore" in d.meta["import_warnings"]


def test_svg_roundtrip_through_our_own_export(tmp_path, refs, vec):
    doc = vec(refs["logo_color"].rgba, "color", max_colors=4)
    svg = export_to_file(doc, tmp_path / "a.svg", "svg", SvgOptions(optimize=True))[0]
    back = import_vector(svg)
    assert back.shape_count() == doc.shape_count() and len(back.layers) == len(doc.layers)
    assert back.width == doc.width
    for (_, a), (_, b) in zip(doc.all_shapes(), back.all_shapes()):
        ba, bb = a.bbox(), b.bbox()
        assert all(abs(x - y) < 0.2 for x, y in zip(ba, bb))
        assert a.style.fill == b.style.fill


def test_pdf_roundtrip_through_our_own_export(tmp_path, refs, vec):
    doc = vec(refs["holes"].rgba, "bw")
    pdf = export_to_file(doc, tmp_path / "a.pdf", "pdf", PdfOptions(page="A4", fit="actual", center=False, margin_mm=0))[0]
    back = import_vector(pdf)
    assert back.shape_count() == doc.shape_count() and back.unit == "mm"
    s = next(iter(back.all_shapes()))[1]
    assert len(s.subpaths) == 3                                  # plaque + 2 trous
    # taille physique conservee : 1 px du document d'origine = 25.4/96 mm
    w_mm = (s.bbox()[2] - s.bbox()[0]) * back.units_per_px
    assert abs(w_mm - 320 * 25.4 / 96) < 0.5


def test_session_open_vector_and_convert_svg_to_dxf(tmp_path):
    p = tmp_path / "in é.svg"
    p.write_bytes(SVG)
    s = Session()
    s.open_vector(p)
    assert s.document.shape_count() >= 7 and s.history.can_undo is False
    out, info = s.export(tmp_path / "o.dxf", "dxf")
    d = ezdxf.readfile(str(out))
    assert not d.audit().errors and info["CIRCLE"] >= 1
    c = next(e for e in d.modelspace() if e.dxftype() == "CIRCLE")
    assert abs(c.dxf.radius - 10.0) < 1e-6                       # 20 px * 0.5 mm/px
    from vektor.edit import ops
    sid = next(iter(s.document.all_shapes()))[1].id
    s.edit("suppr", lambda doc: ops.delete_shapes(doc, [sid]))
    assert s.undo()


def test_invalid_inputs():
    with pytest.raises(Exception):
        import_svg(b"<html/>")
    with pytest.raises(Exception):
        import_svg(b"pas du xml")
    with pytest.raises(ValueError):
        import_vector("x.dwg")


def test_cli_svg_to_pdf(tmp_path):
    import subprocess, sys, os
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    src = tmp_path / "a.svg"
    src.write_bytes(SVG)
    r = subprocess.run([sys.executable, "-c", "import sys; from vektor.cli import run_cli; sys.exit(run_cli(sys.argv[1:]) or 0)",
                        "--convert", str(src), str(tmp_path / "a.pdf")], capture_output=True, text=True, cwd=root,
                       env=dict(os.environ, PYTHONPATH=str(root)), timeout=120)
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "a.pdf").stat().st_size > 500
