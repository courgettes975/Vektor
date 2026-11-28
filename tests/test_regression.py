"""Non-regression : le corpus de reference est revectorise et compare a tests/regression_baseline.json.

Pour accepter volontairement un nouveau comportement : python scripts/update_baseline.py
"""
import json
from pathlib import Path

import ezdxf
import pypdf
import pytest

from vektor.export import export_to_file
from vektor.testing.regression import CORPUS, MODES, compare, stats_for

BASE = json.loads((Path(__file__).parent / "regression_baseline.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("name", CORPUS)
def test_no_regression(name, mode):
    key = f"{name}/{mode}"
    assert key in BASE, "base absente : lancez scripts/update_baseline.py"
    problems = compare(key, stats_for(name, mode), BASE[key])
    assert not problems, "\n".join(problems)


def test_comparison_detects_regressions():
    base = {"paths": 10, "nodes": 100, "bbox": [0, 0, 100, 100], "area": 5000.0, "open_filled": 0}
    ok = dict(base)
    assert compare("k", ok, base) == []
    assert any("explosion" in p for p in compare("k", dict(base, nodes=400), base))
    assert any("perte" in p for p in compare("k", dict(base, paths=2), base))
    assert any("dimensions" in p for p in compare("k", dict(base, bbox=[0, 0, 80, 100]), base))
    assert any("aire" in p for p in compare("k", dict(base, area=3000.0), base))
    assert any("non fermees" in p for p in compare("k", dict(base, open_filled=2), base))


@pytest.mark.parametrize("name", ["logo_color", "holes", "arcs", "transparent_logo"])
def test_all_exports_valid_on_corpus(name, tmp_path, refs, vec):
    for mode in ("logo", "cad"):
        doc = vec(refs[name].rgba, mode)
        svg, _ = export_to_file(doc, tmp_path / f"{mode}.svg", "svg")
        import xml.etree.ElementTree as ET
        ET.parse(svg)
        pdf, _ = export_to_file(doc, tmp_path / f"{mode}.pdf", "pdf")
        assert len(pypdf.PdfReader(str(pdf)).pages) == 1
        dxf, _ = export_to_file(doc, tmp_path / f"{mode}.dxf", "dxf")
        assert not ezdxf.readfile(str(dxf)).audit().errors
