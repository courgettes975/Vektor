import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from vektor.imaging.preprocess import PreprocessParams  # noqa: E402
from vektor.pipeline import ScaleInfo, run_pipeline  # noqa: E402
from vektor.testing.refimages import GENERATORS  # noqa: E402
from vektor.vectorize import VectorizeParams  # noqa: E402


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("VEKTOR_HOME", str(tmp_path / "vk_home"))
    monkeypatch.delenv("VEKTOR_PORTABLE", raising=False)


@pytest.fixture(scope="session")
def refs():
    return {name: gen() for name, gen in GENERATORS.items()}


def vectorize(rgba, mode="bw", scale=None, pre=None, **kw):
    params = VectorizeParams(mode=mode, **kw)
    return run_pipeline(rgba, None, pre or PreprocessParams(), params, scale or ScaleInfo()).document


@pytest.fixture
def vec():
    return vectorize
