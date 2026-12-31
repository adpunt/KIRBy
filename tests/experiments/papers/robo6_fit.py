"""One RoBo6 comparison. Publish a score only after reading its predictions back."""
import fcntl
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import resource
import signal
import subprocess
import sys
import tempfile
import time

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root / "tests"), str(root / "src")]

from experiments.papers import model_sweep, robo6_models as models, robo6_sweep as sweep


def _as_json(x):
    if hasattr(x, "tolist"):
        return x.tolist()
    raise TypeError(f"Unexpected RoBo6 evidence {type(x)}")


def _write(path, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, suffix=".partial",
                                     delete=False) as f:
        json.dump(data, f, default=_as_json, allow_nan=False, separators=(",", ":"))
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def _environment():
    packages = {}
    for package in ("numpy", "pandas", "scipy", "scikit-learn", "aeon", "torch", "lightgbm",
                    "xgboost", "numba", "tsfresh", "kymatio", "PyWavelets", "astropy", "feets",
                    "light-curve", "cesium", "onnxruntime", "astromer", "tensorflow", "EMD-signal"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    keys = ("KIRBY_ROBO6_DIR", "KIRBY_ROBO6_FOLDS", "KIRBY_ROBO6_WEIGHTS", "KIRBY_CACHE_DIR",
            "KIRBY_JOB_MEMORY_GB", "SLURM_JOB_ID", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE",
            "SLURM_MEM_PER_CPU", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMBA_NUM_THREADS", "NUMBA_DISABLE_CUDA", "NUMBA_DISABLE_JIT", "TMPDIR")
    return dict(executable=sys.executable, python=sys.version, platform=platform.platform(),
                machine=platform.machine(), host=platform.node(), cpu_count=os.cpu_count(),
                cwd=os.getcwd(), command=sys.argv, packages=packages,
                environment={k: os.getenv(k) for k in keys})


def _track_evidence(groups, y, pred, logits):
    """Keep the proposed summaries separate. Preserve tied votes without a tie rule."""
    import numpy as np
    from experiments.papers.robo6_data import metrics

    ids, inverse = np.unique(groups, return_inverse=True)
    truth, votes, means, ties = [], [], [], []
    for i, track in enumerate(ids):
        take = inverse == i
        if len(np.unique(y[take])) != 1:
            raise ValueError("RoBo6 track has inconsistent labels")
        truth.append(int(y[take][0]))
        counts = np.bincount(pred[take], minlength=6)
        if (counts == counts.max()).sum() != 1:
            ties.append(int(track))
        votes.append(int(counts.argmax()))
        if logits is not None:
            means.append(int(logits[take].mean(axis=0).argmax()))
    return dict(tracks=len(ids), tied_vote_tracks=ties,
                majority_vote=metrics(truth, votes) if not ties else None,
                mean_logits=metrics(truth, means) if logits is not None else None)


def evaluate(data, spec, notes):
    """Exercise the same fold and metric path for released and KIRBy membership."""
    import numpy as np
    from experiments.papers import robo6_data, robo6_features

    config = spec["configuration"]
    if spec["split"] == "validation":
        data = data.take(data.train)
    train, test = robo6_features.indices(data, spec["comparison"]["membership"])
    notes.update(train_ids=data.ids[train].tolist(), heldout_ids=data.ids[test].tolist(),
                 classes=list(data.classes), release_sha256=data.digest, device=config["device"])
    factory = robo6_features.FoldView(data, spec)
    try:
        a, b = factory(train, test, data.y[train])
    finally:
        notes["features"] = factory.evidence
    used = factory.downstream
    notes["downstream_train_ids"] = data.ids[used].tolist()
    pred, info = models.predict(config["model"], a, data.y[used], b,
                                groups=data.groups[used], seed=spec["seed"],
                                device=config["device"], masks=factory.masks)
    y = data.y[test]
    logits = np.asarray(info["logits"]) if "logits" in info else None
    notes.update(model=info, predictions=pred.tolist(), target=y.tolist(),
                 scores=robo6_data.metrics(y, pred),
                 track_diagnostic=_track_evidence(data.groups[test], y, pred, logits))
    if info.get("processes") == 2:
        notes["alternate_sample_scores"] = [robo6_data.metrics(y[i::2], pred[i::2])
                                            for i in range(2)]
    return notes["scores"]["accuracy"]


def _measure(task, spec, destination):
    from experiments.papers.robo6_data import load_data

    if (destination.parent.parent.name != "evidence"
            or not re.fullmatch(r"attempt-\d+\.json", destination.name)):
        raise ValueError("Expected RoBo6 evidence in the planned result directory")
    key = destination.parent.name
    _check_output(task, spec, destination.parents[2] / (key + ".json"))
    notes = dict(task=task, spec=spec, unit=key, status="started", runtime=_environment())
    cuda = spec["comparison"]["requires_gpu"]
    start = time.monotonic()
    try:
        if cuda:
            import torch
            if not torch.cuda.is_available():
                raise RuntimeError("Requested CUDA is unavailable")
            torch.cuda.reset_peak_memory_stats()
            notes.update(gpu=torch.cuda.get_device_name(), cuda_version=torch.version.cuda)
        path = Path(os.environ["KIRBY_ROBO6_DIR"]) / "arrays"
        data = load_data(path)
        if data.digest != spec["comparison"]["release_sha256"]:
            raise ValueError("Changed RoBo6 release")
        notes["load_seconds"] = time.monotonic() - start
        evaluate(data, spec, notes)
        notes["status"] = "ok"
    except BaseException as exc:
        notes.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if cuda and "gpu" in notes:
            notes["peak_cuda_bytes"] = torch.cuda.max_memory_allocated()
            notes["peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        notes.update(peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
                     seconds=time.monotonic() - start,
                     modules={n: getattr(m, "__file__", None) for n, m in sys.modules.items()
                              if n.startswith(("experiments.papers.robo6_", "kirby.timeseries.",
                                               "kirby.models.")) or n in ("kirby.find_best_hybrid",
                                               "experiments.dataset_policy", "kirby.hybrid")})
        _write(destination, notes)


def score_from_evidence(notes, task, spec, *, metadata=None):
    import numpy as np
    from experiments.papers import robo6_data, robo6_features

    if (notes.get("status") != "ok" or notes.get("task") != task
            or models.encoded(spec) != models.encoded(notes.get("spec"))
            or notes["release_sha256"] != spec["comparison"]["release_sha256"]
            or notes["classes"] != list(robo6_data.CLASSES)):
        raise ValueError("Mismatched RoBo6 evidence")
    tr, te = notes["train_ids"], notes["heldout_ids"]
    data = metadata or robo6_data.load_metadata(Path(os.environ["KIRBY_ROBO6_DIR"]) / "arrays")
    if spec["split"] == "validation":
        data = data.take(data.train)
    train, test = robo6_features.indices(data, spec["comparison"]["membership"])
    view = spec["configuration"]["view"]
    downstream = train
    if view["name"].startswith("astroconformer_disjoint"):
        encoder = np.isin(data.groups[train], view["settings"]["encoder_tracks"])
        if notes["features"]["definition"]["encoder_samples"] != data.ids[train[encoder]].tolist():
            raise ValueError("Mismatched RoBo6 encoder membership")
        downstream = train[~encoder]
    scores = robo6_data.metrics(notes["target"], notes["predictions"])
    if (tr != data.ids[train].tolist() or te != data.ids[test].tolist()
            or data.y[test].tolist() != notes["target"]
            or notes["downstream_train_ids"] != data.ids[downstream].tolist()
            or not len(downstream) or scores != notes["scores"]):
        raise ValueError("Invalid RoBo6 predictions or sample order")
    features = notes["features"]
    names = features["feature_names"]
    units = features["feature_units"]
    shape = [len(names)] if view["steps"] is None else [view["steps"], len(names)]
    expected_id = robo6_features.FoldView(data, spec).rep_factories_id
    original_width = len(names)
    if "augmentation" in spec["configuration"]:
        extra = spec["configuration"]["augmentation"]
        offered = extra["donors"][0]["view"]
        admission = features["augmentation"]
        donor = admission["donor"]
        chosen = admission["selected_indices"]
        width = donor["features"]
        original_width = len(admission["original_names"])
        if (donor["definition"]["sample_order_sha256"] != models.identity(data.ids.tolist())
                or (offered["width"] is not None and width != offered["width"])
                or width != len(donor["feature_names"]) or width != len(donor["feature_units"])
                or len(chosen) != extra["admission"]["augmentation_budget"]
                or len(set(chosen)) != len(chosen)
                or any(type(i) is not int or not 0 <= i < width for i in chosen)
                or admission["intact"] != (len(chosen) == width)
                or (admission["intact"] and chosen != list(range(width)))
                or names != admission["original_names"] + [donor["feature_names"][i] for i in chosen]
                or units != admission["original_units"] + [donor["feature_units"][i] for i in chosen]):
            raise ValueError("Invalid RoBo6 addition or selected order")
    elif "augmentation" in features:
        raise ValueError("Unexpected RoBo6 addition")
    if (not names or len(names) != len(set(names)) or features["features"] != len(names)
            or len(units) != len(names) or not all(isinstance(u, str) and u for u in units)
            or features["view"] != spec["view"]
            or features.get("track_fields") != sweep.track_fields(spec["configuration"])
            or features["definition"]["sample_order_sha256"] != models.identity(data.ids.tolist())
            or features["rep_factories_id"] != expected_id
            or features["train_shape"] != [len(downstream), *shape]
            or features["heldout_shape"] != [len(test), *shape]
            or (view["maximum_width"] is not None and original_width > view["maximum_width"])
            or (view["width"] is not None and view["width"] != original_width)):
        raise ValueError("Invalid RoBo6 feature evidence")
    for k in ("logits", "probabilities"):
        if k in notes["model"]:
            values = np.asarray(notes["model"][k])
            if (values.shape != (len(te), 6) or not np.isfinite(values).all()
                    or not np.array_equal(values.argmax(1), notes["predictions"])):
                raise ValueError(f"Invalid RoBo6 {k}")
            if k == "probabilities" and ((values < 0).any()
                                          or not np.allclose(values.sum(1), 1)):
                raise ValueError("Invalid RoBo6 probabilities")
    for t in (notes["seconds"], notes["load_seconds"], notes["features"]["extraction_seconds"],
              notes["model"]["fit_seconds"], notes["model"]["predict_seconds"]):
        if type(t) not in (int, float) or not math.isfinite(t) or t < 0:
            raise ValueError("Invalid RoBo6 timing")
    return scores["accuracy"]


def _read_attempt(path, task, spec, *, metadata=None):
    notes = json.loads(path.read_text())
    if notes.get("unit") != path.parent.name:
        raise ValueError("RoBo6 predictions belong to a different fit")
    return notes, score_from_evidence(notes, task, spec, metadata=metadata)


def _result(task, key, spec, score, elapsed):
    result = dict(result_schema=model_sweep.SCHEMA, result_status="ok", task=task,
                  unit=key, spec=spec, heldout_score=score, seconds=elapsed)
    model_sweep._check(result, task, key, spec)
    if elapsed > spec["fit_limit_seconds"]:
        raise ValueError("Invalid RoBo6 completion time")
    return result


def _input_views(spec):
    config = spec["configuration"]
    yield config["view"]
    if config.get("model", {}).get("family") == "finetune":
        yield dict(name="astromer1", settings=config["model"]["settings"])
    for candidate in config.get("augmentation", {}).get("donors", []):
        if "settings" in candidate["view"]:
            yield candidate["view"]


def _check_saved_inputs(spec):
    """Recheck the files behind a score before verification or recovery."""
    from experiments.papers.robo6_data import data_digest

    arrays = Path(os.environ["KIRBY_ROBO6_DIR"]) / "arrays"
    if data_digest(arrays) != spec["comparison"]["release_sha256"]:
        raise ValueError("Saved RoBo6 score refers to a changed release")
    for view in _input_views(spec):
        if "weights_sha256" in view["settings"]:
            from experiments.papers.robo6_embeddings import _weights
            _weights(view.get("source_name", view["name"]), view["settings"])


def _completed(folder, task, spec, *, verification=None):
    """Only the measured, ordered predictions can recover a lost score file."""
    completion = folder / "completed.json"
    if any(p.is_symlink() for p in (folder.parent, folder, completion)):
        raise ValueError("Expected local RoBo6 evidence")
    record = json.loads(completion.read_text())
    if (record.get("unit") != folder.name or record.get("task") != task
            or not re.fullmatch(r"attempt-\d+\.json", record.get("attempt", ""))):
        raise ValueError("Invalid RoBo6 completion record")
    attempt = folder / record["attempt"]
    if attempt.is_symlink():
        raise ValueError("Expected local RoBo6 evidence")
    notes, score = _read_attempt(attempt, task, spec,
                                 metadata=verification.metadata if verification else None)
    if record["evidence_sha256"] != models.identity(notes) or notes["seconds"] > record["seconds"]:
        raise ValueError("RoBo6 evidence changed after completion")
    if verification is None:
        _check_saved_inputs(spec)
    else:
        verification.check(spec)
    return _result(task, folder.name, spec, score, record["seconds"]), notes


def _verify_result(root, task, key, spec, *, verification=None):
    output = model_sweep.result_file(root, task, key)
    result = json.loads(output.read_text())
    model_sweep._check(result, task, key, spec)
    folder = output.parent / "evidence" / key
    expected, notes = _completed(folder, task, spec, verification=verification)
    if models.encoded(result) != models.encoded(expected):
        raise ValueError("RoBo6 score differs from its saved evidence")
    return notes


def verify_saved(root, task, key):
    """Read the ledger output, attempt and completion record as one comparison."""
    settings = json.loads((root / "RUN_SETTINGS.json").read_text())
    return _verify_result(root, task, key, model_sweep._expected(task, key, settings))


class _InputVerification:
    """Read the shared files at both ends of one task check, never across checks."""

    def __init__(self):
        from experiments.papers import robo6_data
        self.metadata = robo6_data.load_metadata(Path(os.environ["KIRBY_ROBO6_DIR"]) / "arrays")
        self.checked = {}

    def check(self, spec):
        inputs = (spec["comparison"]["release_sha256"],
                  tuple((v["name"], v["settings"]["weights_sha256"]) for v in _input_views(spec)
                        if "weights_sha256" in v["settings"]))
        if inputs not in self.checked:
            _check_saved_inputs(spec)
            self.checked[inputs] = spec

    def finish(self):
        for spec in self.checked.values():
            _check_saved_inputs(spec)


def verify_task(root, task):
    """Check every completed fit against the original predictions before review."""
    from experiments.papers import ledger

    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    if task not in sweep.ADAPTERS or model_sweep.ADAPTERS.get(task) is not sweep.ADAPTERS[task]:
        raise ValueError("Expected a registered RoBo6 task")
    name = model_sweep.PREFIX + task
    entry = current.row(name)
    step = current.stage_of(entry, model_sweep.STEP)
    fits = model_sweep.units(task, settings)
    if (Path(current.state["root"]).resolve() != root.resolve()
            or entry["dataset"] != task or entry["kind"] != model_sweep.STEP or not step
            or not fits or step["units"].keys() != fits.keys()):
        raise ValueError("Planned RoBo6 keys differ from the checked settings")
    verification = _InputVerification()
    verified, unresolved = {}, {}
    for key, spec in fits.items():
        status = step["units"][key]["status"]
        if status != "ok":
            unresolved[key] = status
            continue
        try:
            notes = _verify_result(root, task, key, spec, verification=verification)
        except (KeyError, TypeError, OSError, ValueError) as error:
            raise ValueError(f"Unverified RoBo6 evidence for {task} {key}: {error}") from error
        verified[key] = notes["scores"]["accuracy"]
    verification.finish()
    current.load()
    latest = current.stage_of(current.row(name), model_sweep.STEP)
    if (settings != current.settings() or not latest or latest["units"] != step["units"]):
        raise ValueError("Ledger changed during RoBo6 verification")
    return dict(task=task, verified=verified, unresolved=unresolved,
                isolated=model_sweep.SMOKE in settings, implementation_sha256=sweep.revision())


def _check_output(task, spec, output):
    normal = "fit__" + models.identity([model_sweep.SCHEMA, task, sweep.VERSION, spec])
    key = output.stem
    root = output.parents[2]
    if (output.suffix != ".json" or output.parent.name != task
            or output.parent.parent.name != model_sweep.STEP
            or any(p.is_symlink() for p in (output, output.parent, output.parent.parent))):
        raise ValueError("Expected an isolated RoBo6 result path")
    settings = json.loads((root / "RUN_SETTINGS.json").read_text())
    if (settings.get("open", {}).get(model_sweep.STEP) is not True
            or settings.get("paper3_smoke") or task not in settings.get(model_sweep.STEP, {})):
        raise ValueError("RoBo6 task is closed")
    sweep.check_requested(task, spec, settings[model_sweep.STEP][task])
    if settings.get("worker_smoke") or model_sweep.SMOKE in settings:
        expected, = model_sweep._smoke_fit(settings, task, {normal: spec})
    else:
        expected = normal
    if key != expected:
        raise ValueError("RoBo6 result key differs from the planned fit")
    if output.exists():
        raise FileExistsError(output)


def run(task, spec, output):
    """A process deadline covers native code. Only the parent publishes a score."""
    _check_output(task, spec, output)
    folder = output.parent / "evidence" / output.stem
    if folder.parent.is_symlink() or folder.is_symlink() or (folder / "lock").is_symlink():
        raise ValueError("Expected isolated RoBo6 evidence")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        _check_output(task, spec, output)
        if (folder / "completed.json").exists():
            result, _ = _completed(folder, task, spec)
            _check_output(task, spec, output)
            _write(output, result)
            return
        start = time.monotonic()
        attempt = folder / f"attempt-{time.time_ns()}.json"
        command = [sys.executable, "-B", "-u", str(sweep.SCRIPT), "--measure", task,
                   models.encoded(spec), str(attempt)]
        _write(attempt, dict(status="started", task=task, unit=output.stem, spec=spec,
                             command=command))
        child = subprocess.Popen(command, pass_fds=(lock.fileno(),))
        previous = signal.getsignal(signal.SIGTERM)
        def interrupt(*_):
            raise InterruptedError("RoBo6 fit interrupted")
        signal.signal(signal.SIGTERM, interrupt)
        try:
            code = child.wait(timeout=spec["fit_limit_seconds"])
            elapsed = time.monotonic() - start
            if code != 0:
                raise RuntimeError(f"RoBo6 fit exited with status {code}. See {attempt}")
            if elapsed > spec["fit_limit_seconds"]:
                raise TimeoutError("RoBo6 fit exceeded fit_limit_seconds")
            notes, score = _read_attempt(attempt, task, spec)
            result = _result(task, output.stem, spec, score, elapsed)
            _check_output(task, spec, output)
            _write(folder / "completed.json", dict(task=task, unit=output.stem,
                                                   attempt=attempt.name, seconds=elapsed,
                                                   evidence_sha256=models.identity(notes)))
            _write(output, result)
        except BaseException as exc:
            if child.poll() is None:
                child.kill()
                child.wait()
            if (folder / "completed.json").exists():
                raise
            notes = json.loads(attempt.read_text())
            timeout = isinstance(exc, (subprocess.TimeoutExpired, TimeoutError))
            notes.update(status="timeout" if timeout else "failed", elapsed=time.monotonic() - start,
                         error=notes.get("error", "fit_limit_seconds exceeded" if timeout else str(exc)))
            _write(attempt, notes)
            if timeout:
                raise TimeoutError(f"RoBo6 fit timed out. See {attempt}") from None
            raise
        finally:
            signal.signal(signal.SIGTERM, previous)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--measure"]:
        _, _, task, request, path = sys.argv
        _measure(task, json.loads(request), Path(path))
    elif sys.argv[1:2] == ["--verify"]:
        _, _, folder, task, key = sys.argv
        notes = verify_saved(Path(folder), task, key)
        print(json.dumps({k: notes[k] for k in ("task", "unit", "scores", "seconds",
                                                "peak_rss_bytes", "track_diagnostic")}))
    elif sys.argv[1:2] == ["--verify-task"]:
        _, _, folder, task = sys.argv
        print(json.dumps(verify_task(Path(folder), task), allow_nan=False))
    else:
        _, task, request, path = sys.argv
        run(task, json.loads(request), Path(path))
