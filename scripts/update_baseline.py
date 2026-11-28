"""Regenere tests/regression_baseline.json (a lancer volontairement apres une amelioration validee)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vektor.testing.regression import build_baseline  # noqa: E402

out = ROOT / "tests" / "regression_baseline.json"
out.write_text(json.dumps(build_baseline(), indent=1, sort_keys=True), encoding="utf-8")
print("ecrit", out)
