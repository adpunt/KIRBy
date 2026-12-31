"""Use the same import paths as the real Papers worker."""
import os
from pathlib import Path
import sys

import pytest


root = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(root / "tests"), str(root / "tests/experiments"), str(root / "src")]


@pytest.fixture
def lsst_registration(monkeypatch):
    from experiments.papers import lsst_step2_sweep, model_sweep
    from . import inventory

    if os.environ.get("KIRBY_LSST_REQUIRE_REGISTERED") == "1":
        for task in lsst_step2_sweep.ADAPTERS:
            inventory.require_registration(task)
    else:
        for name, cls in lsst_step2_sweep.ADAPTERS.items():
            monkeypatch.setitem(model_sweep.ADAPTERS, name, cls)
