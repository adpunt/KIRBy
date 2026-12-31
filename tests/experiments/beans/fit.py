"""Fixed entry for one BEANS fit. Publish the score only after verifying the evidence."""
import argparse
import fcntl
import importlib.metadata
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import sys
import time
import uuid

if __name__ == "__main__":
    # These jobs use PyTorch. Avoid unrelated TensorFlow imports by
    # Transformers' speech processor, including on mixed Python installations.
    os.environ.update(USE_TF="0", USE_FLAX="0")
    repo = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(repo / "tests"), str(repo / "tests/experiments"), str(repo / "src")]

from experiments.beans import data


def _write(path, obj):
    temporary = path.with_suffix(".part")
    temporary.write_text(data.encode(obj))
    temporary.replace(path)


def score(details, spec, calls=None):
    import numpy as np
    from experiments.beans.models import check_prediction

    if details["spec_sha256"] != data.digest(spec) or details["emitters"] != list(data.LABELS):
        raise ValueError("BEANS evidence does not match its settings")
    if calls is not None:
        tr, va, _ = data.partition(calls, spec["comparison"]["membership"])
        if (details["train_ids"] != calls.ids[tr].tolist() or details["heldout_ids"] != calls.ids[va].tolist()
                or details["target"] != calls.labels[va].tolist()):
            raise ValueError("Wrong BEANS validation calls or labels")
    pred = check_prediction(details["prediction"], details["model"]["class_order"], len(details["heldout_ids"]))
    y = np.asarray(details["target"])
    if y.shape != pred.shape or not len(y) or not np.isin(y, np.arange(10)).all():
        raise ValueError("Invalid BEANS held-out targets")
    return float(np.mean(pred == y))


def evaluate(spec, calls):
    from experiments.beans import augment, models, views

    c = spec["configuration"]
    tr, va, groups = data.partition(calls, spec["comparison"]["membership"])

    def build(view, seed):
        return views.extract(calls, view, tr, va, groups, seed, spec["preprocessing"], c["matrix_gib"])

    start = time.monotonic()
    batch = build(c["view"], c["view_seed"])
    other = None
    if "augmentation" in c:
        rule = c["augmentation"]["admission"]
        donor, = c["augmentation"]["donors"]
        addition = build(donor["view"], donor["request"]["seed"])
        batch = augment.apply(batch, addition, donor["view"]["name"], rule, calls.labels[tr], groups[tr])
    if "second_view" in c["model"]["settings"]:
        from experiments.beans.catalog import describe
        other = build(describe(c["model"]["settings"]["second_view"]), c["view_seed"])
    elapsed = time.monotonic() - start
    details = dict(spec_sha256=data.digest(spec), emitters=list(data.LABELS),
                   train_ids=calls.ids[tr].tolist(), heldout_ids=calls.ids[va].tolist(),
                   membership=data.membership(calls, tr, va), extraction_seconds=elapsed,
                   input=batch.report(len(tr)))
    if other is not None:
        details["second_input"] = other.report(len(tr))
    prediction, meta = models.predict(c["model"], batch, calls.labels[tr], groups[tr],
                                      spec["seed"], c["device"], c["diagnostic"], c["view"], other)
    details.update(prediction=prediction.tolist(), target=calls.labels[va].tolist(), model=meta)
    details["accuracy"] = score(details, spec, calls)
    return details


def allocation():
    """Record only the allocation visible to the process fitting the classifier."""
    names = ("SLURM_JOB_ID", "SLURM_CLUSTER_NAME", "SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU",
             "SLURM_CPUS_ON_NODE", "KIRBY_JOB_MEMORY_GB")
    return dict(host=socket.gethostname().split(".")[0], environment={k: os.environ.get(k) for k in names})


def measure(task, spec, path):
    from experiments.papers.beans_sweep import check_spec
    check_spec(task, spec)
    versions = {}
    for package in ("torch", "torchaudio", "torchvision", "scipy", "numpy", "pandas", "scikit-learn",
                    "aeon", "tsfresh", "xgboost", "lightgbm", "librosa", "pyworld", "kymatio",
                    "transformers", "onnx", "onnxruntime", "soundsig", "PyWavelets"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    assigned = allocation()
    details = evaluate(spec, data.load())
    details["allocation"] = assigned
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    details.update(versions=versions, python=sys.version, peak_rss_bytes=rss if sys.platform == "darwin" else 1024*rss)
    _write(path, details)


def run(task, spec, output):
    from experiments.papers import beans_sweep, model_sweep
    beans_sweep.check_spec(task, spec)
    if spec["configuration"]["diagnostic"]:
        original = "fit__" + data.digest([model_sweep.SCHEMA, task, beans_sweep.VERSION, spec])
        isolated = "fit__" + data.digest([model_sweep.SMOKE, task, original])
        if output.stem != isolated:
            raise ValueError("Use sweep-smoke for a diagnostic BEANS fit")
    folder = output.parent / "evidence" / output.stem
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        attempt = folder / uuid.uuid4().hex
        attempt.mkdir()
        path = attempt / "details.json"
        started = time.monotonic()
        note = dict(status="started", task=task, unit=output.stem, spec_sha256=data.digest(spec))
        _write(attempt / "attempt.json", note)
        try:
            subprocess.run([sys.executable, "-B", str(beans_sweep.SCRIPT), "--measure",
                            "--task", task, "--spec", data.encode(spec), "--output", str(path)],
                           timeout=spec["fit_limit_seconds"], check=True)
            seconds = time.monotonic() - started
            details = json.loads(path.read_text())
            accuracy = score(details, spec)
            if accuracy != details["accuracy"] or seconds > spec["fit_limit_seconds"]:
                raise ValueError("BEANS score or timing differs from completed measurement")
            result = dict(result_schema=model_sweep.SCHEMA, result_status="ok", task=task,
                          unit=output.stem, spec=spec, heldout_score=accuracy, seconds=seconds)
            model_sweep._check(result, task, output.stem, spec)
            _write(attempt / "result.json", result)
            _write(attempt / "attempt.json", dict(note, status="ok", seconds=seconds,
                                                  details_sha256=data.checksum(path)))
            (attempt / "result.json").replace(output)
        except BaseException as exc:
            status = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed"
            _write(attempt / "attempt.json", dict(note, status=status, error=str(exc),
                                                  seconds=time.monotonic()-started))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true")
    parser.add_argument("--task", required=True)
    parser.add_argument("--spec", required=True, type=json.loads)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    (measure if args.measure else run)(args.task, args.spec, args.output)
