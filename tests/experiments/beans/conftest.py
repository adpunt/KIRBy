"""Keep real checks opt-in and all temporary files off the boot drive."""
import os
from pathlib import Path
import signal
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


@pytest.fixture(autouse=True)
def bounded(monkeypatch):
    monkeypatch.setenv("USE_TF", "0")
    monkeypatch.setenv("USE_FLAX", "0")
    old = signal.getsignal(signal.SIGALRM)

    def stop(*_):
        raise TimeoutError("BEANS local check exceeded three minutes")

    signal.signal(signal.SIGALRM, stop)
    signal.alarm(175)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


@pytest.fixture(scope="session")
def calls():
    from . import data
    if not os.getenv("KIRBY_BEANS_DIR"):
        pytest.skip("Set KIRBY_BEANS_DIR to the verified BEANS files")
    return data.load()


@pytest.fixture
def register(monkeypatch):
    from experiments.papers import beans_sweep, model_sweep
    for name, adapter in beans_sweep.ADAPTERS.items():
        if name in model_sweep.ADAPTERS:
            assert model_sweep.ADAPTERS[name] is adapter
        else:
            monkeypatch.setitem(model_sweep.ADAPTERS, name, adapter)
