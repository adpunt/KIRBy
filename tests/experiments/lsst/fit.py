"""Run a single LSST fit and publish only a complete, validated measurement."""
import fcntl
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
if __name__ == "__main__":
    sys.path[:0] = [str(ROOT / "tests"), str(HERE.parent), str(ROOT / "src")]


def _write(path, record):
    temporary = path.with_suffix(".part")
    temporary.write_text(json.dumps(record, allow_nan=False))
    temporary.replace(path)


def _environment():
    packages = {}
    for name in ("numpy", "scipy", "scikit-learn", "torch", "tensorflow", "aeon", "numba",
                 "tsfresh", "lightgbm", "xgboost", "mantis-tsfm", "momentfm", "chronos-forecasting",
                 "mrseql", "onnxruntime", "transformers", "safetensors", "pandas", "sktime",
                 "scikit-base", "statsmodels", "einops", "protobuf", "keras", "pycatch22",
                 "huggingface-hub", "tslearn", "torchvision", "open-clip-torch",
                 "PyWavelets", "astropy"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    code = [p for p in HERE.glob("*.py") if not p.name.startswith("test_")]
    code.extend(ROOT / name for name in (
        "tests/experiments/benchmarks/b12_lsst_views.py",
        "tests/experiments/benchmarks/b12_lsst_published.py",
        "tests/experiments/framework/f41_per_series_model_scores.py",
        "tests/experiments/dataset_policy.py", "src/kirby/find_best_hybrid.py",
        "src/kirby/datasets/per_series.py", "src/kirby/timeseries/transform_per_series.py",
        "src/kirby/timeseries/transform_kernels.py", "src/kirby/timeseries/preprocess.py",
        "src/kirby/models/ts_defaults.py", "src/kirby/models/ts_series.py",
        "src/kirby/models/ts_series_networks.py", "src/kirby/models/ts_quant.py",
        "src/kirby/models/ts_common.py", "src/kirby/scaling.py",
        "src/kirby/hybrid.py", "tests/experiments/papers/c21_hybrid.py",
        "src/kirby/timeseries/transform_base.py"))
    return dict(python=sys.version, executable=sys.executable, packages=packages,
                host=platform.node(), system=platform.platform(), machine=platform.machine(),
                logical_cpus=os.cpu_count(), cwd=os.getcwd(),
                code={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in code},
                environment={k: os.getenv(k) for k in (
                    "KIRBY_LSST_DIR", "KIRBY_LSST_FOLDS", "KIRBY_MULTIVERSE_ROOT",
                    "KIRBY_LSST_OBSERVATIONS", "USE_TF", "VECLIB_MAXIMUM_THREADS",
                    "HF_HUB_CACHE", "HF_HUB_OFFLINE", "NUMBA_CACHE_DIR",
                    "KIRBY_LSST_SVP", "KIRBY_LSST_GTA", "KIRBY_LSST_REFERENCE_ROOT", "HF_HOME",
                    "KIRBY_JOB_MEMORY_GB", "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK",
                    "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "OMP_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS",
                    "CUDA_VISIBLE_DEVICES", "NUMBA_CACHE_DIR", "TMPDIR", "HF_HUB_OFFLINE")})


def _measure(task, spec, destination):
    from experiments.lsst import adapter, data, fold

    adapter.validate(task, spec)
    evidence = _environment()
    _write(destination.parent / "environment.json", evidence)
    try:
        if spec["configuration"]["device"] == "cuda":
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA for this LSST fit but no device is available")
            evidence["cuda"] = dict(version=torch.version.cuda, name=torch.cuda.get_device_name())
            torch.cuda.reset_peak_memory_stats()
        inputs = data.load(os.environ["KIRBY_LSST_DIR"])
        if inputs["digest"] != spec["comparison"]["archive_sha256"]:
            raise ValueError("LSST archive changed")
        fold.evaluate(inputs, spec, evidence)
    except Exception as exc:
        evidence["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if "cuda" in evidence:
            evidence["cuda"]["peak_allocated_bytes"] = torch.cuda.max_memory_allocated()
            evidence["cuda"]["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        evidence["imports"] = {name: str(module.__file__) for name, module in sys.modules.copy().items()
                               if getattr(module, "__file__", None) and (
                                   name.startswith(("experiments.lsst.", "kirby.", "multiverse."))
                                   or name in ("aeon", "torch", "sklearn", "numpy", "tensorflow",
                                               "sktime", "mrseql", "shapeletForest", "tsfresh"))}
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        evidence["peak_rss_bytes"] = rss if sys.platform == "darwin" else rss * 1024
        _write(destination, evidence)


def _interrupted(signum, frame):
    raise InterruptedError(f"LSST fit received {signal.Signals(signum).name}")


def run(task, spec, output):
    from experiments.papers import model_sweep
    from experiments.lsst import adapter

    adapter.validate(task, spec)
    output.parent.mkdir(parents=True, exist_ok=True)
    directory = output.parent / "evidence" / output.stem
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        attempt = directory / uuid.uuid4().hex
        attempt.mkdir()
        start = time.monotonic()
        record = dict(task=task, unit=output.stem, spec=spec, status="started")
        _write(attempt / "attempt.json", record)
        try:
            # Limit native calls as well as Python. Only the parent publishes a score.
            # Keep the lock in the measuring process too. A hard kill of this
            # supervisor must not let a second worker train the same fit.
            child = subprocess.Popen(
                [sys.executable, "-u", str(adapter.SCRIPT), "--measure", task,
                 adapter.encoded(spec), str(attempt / "details.json")], start_new_session=True,
                pass_fds=(lock.fileno(),))
            try:
                record["child_pid"] = child.pid
                _write(attempt / "attempt.json", record)
                code = child.wait(timeout=spec["fit_limit_seconds"])
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
                raise
            elapsed = time.monotonic() - start
            if elapsed > spec["fit_limit_seconds"]:
                raise TimeoutError("LSST fit exceeded fit_limit_seconds")
            if code:
                raise RuntimeError(f"LSST fit exited with {code}. See {attempt}")
            payload = (attempt / "details.json").read_bytes()
            details = json.loads(payload)
            score = details["accuracy"]
            if type(score) not in (float, int) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Invalid LSST accuracy")
            result = dict(result_schema=model_sweep.SCHEMA, result_status="ok",
                          task=task, unit=output.stem, spec=spec, heldout_score=score,
                          seconds=elapsed)
            model_sweep._check(result, task, output.stem, spec)
            _write(attempt / "result.json", result)
            record.update(status="ok", seconds=elapsed, details_sha256=hashlib.sha256(payload).hexdigest())
            _write(attempt / "attempt.json", record)
            # This move publishes the score. If the process dies beforehand,
            # result.json stays in the attempt and can never count as published.
            (attempt / "result.json").replace(output)
        except BaseException as exc:
            if (record["status"] == "ok" and output.is_file()
                    and not (attempt / "result.json").exists()):
                # A signal received just after the move must preserve success.
                return
            timeout = isinstance(exc, (subprocess.TimeoutExpired, TimeoutError))
            interrupted = isinstance(exc, (KeyboardInterrupt, InterruptedError))
            record.update(status="timeout" if timeout else "interrupted" if interrupted else "failed",
                          seconds=time.monotonic() - start, error=str(exc))
            _write(attempt / "attempt.json", record)
            raise


if __name__ == "__main__":
    if sys.argv[1] == "--measure":
        _measure(sys.argv[2], json.loads(sys.argv[3]), Path(sys.argv[4]))
    else:
        signal.signal(signal.SIGTERM, _interrupted)
        signal.signal(signal.SIGHUP, _interrupted)
        run(sys.argv[1], json.loads(sys.argv[2]), Path(sys.argv[3]))
