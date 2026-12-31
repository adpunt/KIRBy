"""Isolated sweeps. No persistent registration or production settings."""
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pytest

from experiments.papers import model_sweep as sweep
from . import adapter, data, fold, inventory


@pytest.fixture(autouse=True)
def memory_for_check(monkeypatch, lsst_registration):
    monkeypatch.setenv("KIRBY_JOB_MEMORY_GB", "1")


def options(task):
    models, views = adapter.catalogue()
    if task == "lsst":
        mid, = (k for k, m in models.items() if m["name"] == "dummy" and m.get("archive_labels"))
        name = "raw"
    else:
        mid, = (k for k, m in models.items() if m["name"] == "rf")
        name = "band_stats"
    vid, = (k for k, v in views.items() if v["name"] == name)
    return dict(models=[dict(id=mid, inputs={}, seeds=[0])], views=[dict(id=vid, inputs={}, seed=0)],
                splits=[dict(name="archive")], preprocessing=["raw_float64"],
                device="cpu", fit_limit_seconds=90)


def settings(task):
    return {sweep.STEP: {task: options(task)}}


def test_planning_identity():
    task = "lsst_tabular"
    st = settings(task)
    key, = sweep.units(task, st)
    st[sweep.STEP][task]["models"][0]["seeds"].append(4)
    st[sweep.STEP][task]["preprocessing"].append("train_mean_sd")
    group = sweep.units(task, st)
    assert len(group) == 4 and key in group
    for spec in group.values():
        assert spec["lower_is_better"] is False and spec["metric"] == "accuracy"
        assert spec["comparison"]["tabular_transformation"] is True
        adapter.validate(task, spec)
    original = deepcopy(group[key])
    original["configuration"]["model"]["settings"]["n_estimators"] += 1
    with pytest.raises(ValueError):
        adapter.validate(task, original)
    st[sweep.STEP][task]["views"][0]["seed"] += 1
    assert group.keys().isdisjoint(sweep.units(task, st))
    changed = sweep.units(task, st)
    st[sweep.STEP][task]["fit_limit_seconds"] += 1
    assert changed.keys().isdisjoint(sweep.units(task, st))
    opt = options(task)
    for k in list(opt):
        bad = {j: v for j, v in opt.items() if j != k}
        with pytest.raises(ValueError):
            sweep.units(task, {sweep.STEP: {task: bad}})
    with pytest.raises(ValueError):
        sweep.units("lsst", {sweep.STEP: {"lsst": opt}})


def test_inventory():
    models, views = adapter.catalogue()
    for task in adapter.KINDS:
        actual = inventory.check(task, models, views, dict(name="archive"), "raw_float64")
        assert actual and len(set(actual.values())) == len(actual)
        for mk, vk in actual:
            assert models[mk]["kind"] == views[vk]["kind"] == adapter.KINDS[task]
        assert {k for k, m in models.items() if m["kind"] == adapter.KINDS[task]
                and not m.get("requires")} == {m for m, _ in actual}
    names = {v["name"] for v in views.values()}
    assert {"raw", "raw_vector", "band_stats", "band_ratios", "astronomy", "tsfresh_all",
            "tsfresh_selected_efficient",
            "quant", "tsf_set", "tsfresh_selected", "signatures", "catch22", "catch24",
            "index_periodogram", "band_colours"} <= names


def test_requires_merged_registration(monkeypatch):
    monkeypatch.setenv("KIRBY_LSST_REQUIRE_REGISTERED", "1")
    monkeypatch.delitem(sweep.ADAPTERS, "lsst_tabular")
    with pytest.raises(ValueError, match="registration"):
        inventory.preview(settings("lsst_tabular"), "lsst_tabular")
    monkeypatch.setitem(sweep.ADAPTERS, "lsst_tabular", adapter.Series)
    with pytest.raises(ValueError, match="registration"):
        inventory.preview(settings("lsst_tabular"), "lsst_tabular")


def test_blocked_and_invalid_settings():
    task = "lsst"
    models, views = adapter.catalogue()
    opts = options(task)
    opts["models"][0]["id"], = (k for k, m in models.items()
                                if m["name"] == "freshprince" and m.get("archive_labels"))
    opts["preprocessing"] = ["train_mean_sd"]
    with pytest.raises(ValueError, match="No compatible"):
        list(adapter.Series.units(opts))
    opts["preprocessing"].append("raw_float64")
    spec, = adapter.Series.units(opts)
    assert spec["comparison"]["source_only"]
    opts["models"][0]["seeds"] = [1]
    with pytest.raises(ValueError, match="seed"):
        list(adapter.Series.units(opts))
    opts = options("lsst_tabular")
    opts["views"][0]["id"], = (k for k, v in views.items() if v["name"] == "catch22_plus")
    with pytest.raises(ValueError, match="patch_lengths"):
        list(adapter.Tabular.units(opts))
    opts["views"][0]["inputs"] = dict(patch_lengths=[4]*8)
    with pytest.raises(ValueError):
        list(adapter.Tabular.units(opts))


def test_catch22_partitions_have_distinct_keys():
    models, views = adapter.catalogue()
    task = "lsst_tabular"
    opts = options(task)
    vid, = (k for k, v in views.items() if v["name"] == "catch22_plus")
    mids = {k for k, m in models.items() if m["kind"] == "vector"}
    lengths = ([5, 5, 5, 5, 4, 4, 4, 4], [4, 5, 4, 5, 4, 5, 4, 5])
    opts["views"] = [dict(id=vid, inputs=dict(patch_lengths=p), seed=0) for p in lengths]
    opts["models"] = [dict(id=k, inputs={}, seeds=[0]) for k in sorted(mids)]
    settings = {sweep.STEP: {task: opts}}
    fits = inventory.preview(settings, task)
    assert len(fits) == len(mids) * len(lengths)
    actual = {(s["configuration"]["model_id"],
               tuple(s["configuration"]["view"]["settings"]["patch_lengths"]))
              for s in fits.values()}
    assert actual == {(k, tuple(p)) for k in mids for p in lengths}


@pytest.mark.parametrize("preprocessing", adapter.PREPROCESSING)
def test_vector_scaling_after_extraction(preprocessing):
    from kirby.find_best_hybrid import _scale_and_fill_fold

    x = np.random.default_rng(72).normal(size=(13, 36, 6))
    x[:, 0, 0] = np.arange(len(x)) % 2
    x[:, 0, 1] = 3.
    values = dict(X=x, y=np.arange(13) % 2, groups=np.arange(13), ids=np.arange(13),
                  labels=data.LABELS, digest=data.DIGEST, is_train=np.arange(13) < 10)
    opts = options("lsst_tabular")
    opts["views"][0]["id"], = (k for k, v in adapter.catalogue()[1].items()
                                if v["name"] == "raw_vector")
    opts["preprocessing"] = [preprocessing, preprocessing + adapter.SCALER]
    basic, scaled = sweep.units("lsst_tabular", {sweep.STEP: {"lsst_tabular": opts}}).values()
    tr, te = fold.indices(values, {"name": "archive"})
    y = values["y"][tr]
    plain = fold.FoldView(values, basic)
    transform = fold.FoldView(values, scaled)
    a, b = plain(tr, te, y)
    expected, held, _ = _scale_and_fill_fold(a, b)
    first, second = transform(tr, te, y)
    assert "vector_scaling" not in plain.evidence
    assert transform.evidence["vector_scaling"]["method"] == "FeatureScaler"
    assert transform.rep_factories_id != plain.rep_factories_id
    np.testing.assert_array_equal(first, expected)
    np.testing.assert_array_equal(second, held)
    if preprocessing != "train_mean_sd":
        np.testing.assert_array_equal(first[:, 0], x[tr, 0, 0])
    x[te[-1]] = 1e8
    again, moved = transform(tr, te, y)
    np.testing.assert_array_equal(again, first)
    np.testing.assert_array_equal(moved[:-1], second[:-1])
    direct = options("lsst")
    direct["preprocessing"] = opts["preprocessing"]
    with pytest.raises(ValueError, match="preprocessing"):
        list(adapter.Series.units(direct))


def test_heldout_isolation_and_fold_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("KIRBY_LSST_FOLDS", str(tmp_path))
    x = np.random.default_rng(31).normal(size=(11, 36, 6))
    x[:, :, 2] = 0
    values = dict(X=x, y=np.arange(11) % 2, groups=np.arange(11), ids=np.array(list("abcdefghijk")),
                  labels=data.LABELS, digest=data.DIGEST, is_train=np.arange(11) < 8)
    opt = options("lsst_tabular")
    opt["preprocessing"] = ["train_mean_sd"]
    def split(train, held):
        payload = json.dumps(dict(fold=3, archive_sha256=data.DIGEST, train=list(train),
                                  heldout=list(held))).encode()
        key = hashlib.sha256(payload).hexdigest()
        (tmp_path / (key + ".json")).write_bytes(payload)
        return dict(name="kirby", fold=3, sha256=key)
    record = split("dcbaefgh", "kji")
    opt["splits"] = [record]
    spec, = adapter.Tabular.units(opt)
    monkeypatch.setenv("KIRBY_LSST_DIR", str(tmp_path))
    monkeypatch.setattr(data, "load", lambda path: values)
    report, = inventory.check_inputs({"a": spec, "b": spec})
    assert report["membership"] == record
    assert report["train"]["ordered_ids_sha256"] == adapter.identity(list("dcbaefgh"))
    assert report["heldout"]["ordered_ids_sha256"] == adapter.identity(list("kji"))
    assert report["heldout"]["class_counts"]["6"] == 2
    assert report["heldout"]["class_counts"]["15"] == 1
    wrong = deepcopy(spec)
    wrong["comparison"]["archive_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="different archive"):
        inventory.check_inputs({"a": spec, "b": wrong})
    tr, te = fold.indices(values, record)
    assert tr.tolist() == [3, 2, 1, 0, 4, 5, 6, 7] and te.tolist() == [10, 9, 8]
    factory = fold.FoldView(values, spec)
    a, b = factory(tr, te, values["y"][tr])
    assert a.shape == (8, 54) and b.shape == (3, 54)
    original = deepcopy(factory.evidence)
    different = deepcopy(spec)
    different["comparison"]["membership"] = split("abcdfegh", "kji")
    assert fold.FoldView(values, different).rep_factories_id != factory.rep_factories_id
    np.testing.assert_allclose(original["preprocessing"]["mean"], x[tr].mean((0, 1)), atol=1e-7)
    evidence = {}
    fold.evaluate(values, spec, evidence)
    values["y"][te] = 1 - values["y"][te]
    other = {}
    fold.evaluate(values, spec, other)
    assert other["heldout_ids"] == ["k", "j", "i"]
    assert other["prediction"] == evidence["prediction"]
    assert other["feature_names"] == evidence["feature_names"]
    x[te[-1]] = 1e7
    c, d = factory(tr, te, values["y"][tr])
    np.testing.assert_array_equal(a, c)
    np.testing.assert_array_equal(b[:-1], d[:-1])
    assert factory.evidence["preprocessing"] == original["preprocessing"]
    with pytest.raises(ValueError, match="partition"):
        fold.indices(values, split("dcbaefgh", "kjh"))
    groups = np.arange(11)
    groups[te[0]] = groups[tr[0]]
    with pytest.raises(ValueError, match="group overlap"):
        fold.indices(dict(values, groups=groups), record)
    (tmp_path / (record["sha256"] + ".json")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        fold.indices(values, record)
    with pytest.raises(ValueError, match="changed"):
        inventory.check_inputs({"key": spec})


def _command(root, task, st):
    key, = sweep.units(task, st)
    cmd, env, directory = sweep.command(sys.executable, root, task, key, st, os.environ.copy())
    directory.mkdir(parents=True, exist_ok=True)
    assert cmd[:3] == [sys.executable, "-u", str(adapter.SCRIPT)]
    return key, subprocess.run(cmd, cwd=directory, env=env, timeout=115,
                              capture_output=True, text=True)


@pytest.mark.parametrize("task", ["lsst", "lsst_tabular"])
@pytest.mark.skipif(not os.getenv("KIRBY_LSST_DIR"), reason="requires verified LSST archive")
def test_isolated_fit(tmp_path, task):
    st = settings(task)
    original, = sweep.units(task, st)
    st.update(worker_smoke=True, experiments_search=None, open={sweep.STEP: True})
    st[sweep.SMOKE] = dict(task=task, unit=original)
    key, run = _command(tmp_path, task, st)
    assert run.returncode == 0, run.stderr
    assert key != original
    path = sweep.result_file(tmp_path, task, key)
    result = json.loads(path.read_text())
    sweep.validate(result, task, key, st)
    assert sweep.comparison(tmp_path, task, st)[0]["status"] == "ok"
    details, = (path.parent / "evidence" / key).glob("*/details.json")
    info = json.loads(details.read_text())
    assert info["accuracy"] == result["heldout_score"] == data.accuracy(info["target"], info["prediction"])
    assert info["train_shape"] == ([2459, 36, 6] if task == "lsst" else [2459, 54])
    assert info["heldout_ids"] == [f"LSST_TEST.ts:{i}" for i in range(2466)]
    if task == "lsst":
        saved = Path(os.environ["KIRBY_LSST_DIR"]).parent / "results/b12_lsst_published/dummy.pred.npy"
        if saved.exists():
            np.testing.assert_array_equal(np.asarray(info["classes"])[info["prediction"]], np.load(saved))
    print(task, path, result["seconds"], info["peak_rss_bytes"], info["accuracy"])
    _, repeat = _command(tmp_path, task, st)
    assert repeat.returncode != 0 and json.loads(path.read_text()) == result
    st.pop(sweep.SMOKE)
    assert sweep.comparison(tmp_path, task, st)[0]["status"] == "missing"


def test_timeout_and_partial_output(tmp_path):
    task = "lsst"
    st = settings(task)
    st[sweep.STEP][task]["fit_limit_seconds"] = 0.001
    key, run = _command(tmp_path, task, st)
    assert run.returncode != 0
    path = sweep.result_file(tmp_path, task, key)
    assert not path.exists() and sweep.comparison(tmp_path, task, st)[0]["status"] == "missing"
    attempt, = (path.parent / "evidence" / key).glob("*/attempt.json")
    assert json.loads(attempt.read_text())["status"] == "timeout"
    path.write_text('{"heldout_score":0.7')
    assert sweep.comparison(tmp_path, task, st)[0]["status"] == "invalid"


def test_interruption_and_locked_output(tmp_path):
    task = "lsst"
    st = settings(task)
    key, = sweep.units(task, st)
    path = sweep.result_file(tmp_path, task, key)
    cmd, env, directory = sweep.command(sys.executable, tmp_path, task, key, st, os.environ.copy())
    directory.mkdir(parents=True)
    work = path.parent / "evidence" / key
    proc = subprocess.Popen(cmd, cwd=directory, env=env, stderr=subprocess.PIPE, text=True)
    try:
        for _ in range(300):
            files = list(work.glob("*/attempt.json"))
            if files and "child_pid" in json.loads(files[0].read_text()):
                break
            assert proc.poll() is None
            time.sleep(.05)
        else:
            pytest.fail("No LSST child process")
        with (work / "lock").open("a") as lock, pytest.raises(BlockingIOError):
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    finally:
        proc.terminate()
        _, err = proc.communicate(timeout=10)
    assert "SIGTERM" in err
    record = json.loads(files[0].read_text())
    assert proc.returncode != 0 and record["status"] == "interrupted" and record["seconds"] > 0
    with pytest.raises(ProcessLookupError):
        os.kill(record["child_pid"], 0)
    assert not path.exists()
    if os.getenv("KIRBY_LSST_DIR"):
        retry_key, retry = _command(tmp_path, task, st)
        assert retry_key == key and retry.returncode == 0, retry.stderr
        sweep.validate(json.loads(path.read_text()), task, key, st)
        assert json.loads(files[0].read_text()) == record
        attempts = [json.loads(p.read_text()) for p in work.glob("*/attempt.json")]
        assert sorted(a["status"] for a in attempts) == ["interrupted", "ok"]
        other = tmp_path / "uninterrupted"
        other_key, clean = _command(other, task, st)
        assert other_key == key and clean.returncode == 0, clean.stderr
        recovered, = (p for p in work.glob("*/details.json") if p.parent != files[0].parent)
        original, = sweep.result_file(other, task, key).parent.glob("evidence/*/*/details.json")
        after, before = (json.loads(p.read_text()) for p in (recovered, original))
        for field in ("train_ids", "heldout_ids", "feature_names", "prediction", "accuracy"):
            assert after[field] == before[field]


def test_lock_survives_supervisor_exit(tmp_path, monkeypatch):
    from . import fit

    task = "lsst"
    st = settings(task)
    (key, spec), = sweep.units(task, st).items()
    path = sweep.result_file(tmp_path, task, key)
    launch = subprocess.Popen
    children = []

    def lose_supervisor(cmd, **kwargs):
        children.append(launch([sys.executable, "-B", "-c", "import time; time.sleep(15)"], **kwargs))
        raise ChildProcessError("Supervisor exited before recording the child")

    with monkeypatch.context() as local:
        local.setattr(fit.subprocess, "Popen", lose_supervisor)
        with pytest.raises(ChildProcessError, match="Supervisor exited"):
            fit.run(task, spec, path)
    child, = children
    try:
        assert child.poll() is None
        with pytest.raises(BlockingIOError):
            fit.run(task, spec, path)
    finally:
        child.terminate()
        child.wait(timeout=5)
    with (path.parent / "evidence" / key / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert not path.exists()


@pytest.mark.skipif(not os.environ.get("KIRBY_LSST_DIR"), reason="Requires the LSST archive")
def test_interruption_at_publication(tmp_path):
    from .read_result import published_attempt

    task = "lsst"
    st = settings(task)
    key, = sweep.units(task, st)
    path = sweep.result_file(tmp_path, task, key)
    cmd, env, cwd = sweep.command(sys.executable, tmp_path, task, key, st, os.environ.copy())
    cwd.mkdir(parents=True)
    # Terminate just before publishing, then interrupt the retry just after
    # publishing. Only the first fit should retain a private result.json.
    inject = """
import os, runpy, signal, sys
from pathlib import Path
move = Path.replace
when = sys.argv[1]
sys.argv = sys.argv[2:]
def publish(source, target):
    if source.name != 'result.json':
        return move(source, target)
    if when == 'before':
        os._exit(91)
    move(source, target)
    os.kill(os.getpid(), signal.SIGTERM)
Path.replace = publish
runpy.run_path(sys.argv[0], run_name='__main__')
"""
    def run(when):
        return subprocess.run([*cmd[:2], "-c", inject, when, *cmd[2:]], cwd=cwd, env=env,
                              capture_output=True, text=True, timeout=115)
    stopped = run("before")
    assert stopped.returncode == 91 and not path.exists(), stopped.stderr
    assert sweep.comparison(tmp_path, task, st)[0]["status"] == "missing"
    pending, = (path.parent / "evidence" / key).glob("*/result.json")
    first = json.loads(pending.read_text())
    with pytest.raises(ValueError, match="published"):
        published_attempt(path, first)
    retry = run("after")
    assert retry.returncode == 0, retry.stderr
    result = json.loads(path.read_text())
    sweep.validate(result, task, key, st)
    published, count = published_attempt(path, result)
    assert count == 2 and published != pending.parent and pending.is_file()
    from .read_result import _read_details
    assert _read_details(published)["accuracy"] == result["heldout_score"]
    assert first["heldout_score"] == result["heldout_score"]
    assert sweep.comparison(tmp_path, task, st)[0]["status"] == "ok"


def test_failed_view_does_not_remove_a_healthy_view(monkeypatch):
    from . import views

    data_in = dict(X=np.ones((9, 36, 6)), y=np.arange(9) % 2, groups=np.arange(9),
                   ids=np.asarray(list("abcdefghi")), labels=data.LABELS, digest=data.DIGEST,
                   is_train=np.arange(9) < 6)
    original = views.transform

    def transform(view, *args):
        if view["name"] == "raw_vector":
            raise MemoryError("simulated failed view")
        return original(view, *args)

    monkeypatch.setattr(views, "transform", transform)
    opts = options("lsst_tabular")
    vid, = (k for k, v in adapter.catalogue()[1].items() if v["name"] == "raw_vector")
    opts["views"].insert(0, dict(id=vid, inputs={}, seed=0))
    bad, good = adapter.Tabular.units(opts)
    evidence = {}
    with pytest.raises(MemoryError):
        fold.evaluate(data_in, bad, evidence)
    assert evidence["requested_view"] == "raw_vector" and evidence["raw_train_shape"] == [6, 36, 6]
    assert "accuracy" not in evidence and evidence["extraction_seconds"] > 0
    fold.evaluate(data_in, good, evidence)
    assert evidence["requested_view"] == "band_stats" and len(evidence["feature_names"]) == 54


def test_sparse_conversion_and_memory_evidence(monkeypatch):
    from scipy.sparse import csr_matrix
    from experiments import dataset_policy
    from . import views

    inputs = dict(X=np.ones((11, 36, 6)), y=np.arange(11) % 2, groups=np.arange(11),
                  ids=np.asarray(list("abcdefghijk")), labels=data.LABELS, digest=data.DIGEST,
                  is_train=np.arange(11) < 10)
    # Keep one held-out sample and one feature. Only the extractor is simulated.
    def transform(view, a, y, b, seed, device):
        return csr_matrix(y[:, None], dtype=float), csr_matrix([[0.]]), ["weasel__test"], {}

    monkeypatch.setattr(views, "transform", transform)
    options_vector = options("lsst_tabular")
    ms, vs = adapter.catalogue()
    options_vector["views"][0]["id"], = (k for k, v in vs.items() if v["name"] == "weasel")
    options_vector["models"].append(dict(id=next(k for k, m in ms.items() if m["name"] == "logreg"),
                                         seeds=[0], inputs={}))
    forest, logistic = adapter.Tabular.units(options_vector)
    info = {}
    fold.evaluate(inputs, forest, info)
    assert info["sparse"] and "dense_bytes" not in info and len(info["prediction"]) == 1
    info = {}
    fold.evaluate(inputs, logistic, info)
    assert info["dense_bytes"] == info["estimated_float64_bytes"] == 88
    options_vector["preprocessing"] = ["raw_float64_feature_scaler"]
    scaled_forest, _ = adapter.Tabular.units(options_vector)
    info = {}
    fold.evaluate(inputs, scaled_forest, info)
    assert info["vector_scaling"]["matrix_bytes"] == info["dense_bytes"] == 88
    monkeypatch.setattr(dataset_policy, "transformation_settings",
                        lambda *args, **kw: {"max_feature_matrix_gb": 80 / 2**30})
    info = {}
    with pytest.raises(MemoryError, match="88 bytes"):
        fold.evaluate(inputs, logistic, info)
    assert info["dense_bytes"] == 88 and "accuracy" not in info
    with pytest.raises(MemoryError, match="88 bytes"):
        fold.evaluate(inputs, scaled_forest, {})
    summary, = adapter.Tabular.units(options("lsst_tabular"))
    monkeypatch.setattr(views, "transform", lambda *args: pytest.fail("Extraction started"))
    info = {}
    with pytest.raises(MemoryError, match="4752 bytes"):
        fold.evaluate(inputs, summary, info)
    assert info["prefit_float64_bytes"] == 4752 and info["expected_features"] == 54


def test_stale_result(tmp_path):
    task = "lsst"
    st = settings(task)
    key, = sweep.units(task, st)
    spec = sweep.units(task, st)[key]
    spec["configuration"]["view_seed"] += 1
    path = sweep.result_file(tmp_path, task, key)
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(result_schema=sweep.SCHEMA, result_status="ok", task=task,
                                    unit=key, spec=spec, heldout_score=.5, seconds=1)))
    assert sweep.comparison(tmp_path, task, st)[0]["status"] == "invalid"


@pytest.mark.skipif(not (os.environ.get("KIRBY_LSST_F41") and os.environ.get("KIRBY_LSST_DIR")),
                    reason="Needs the dated LSST record and archive")
def test_tsf_class_order(tmp_path):
    """Recheck a short saved fit. No diagnostic is written into a Papers ledger."""
    from . import verify

    path = Path(os.environ["KIRBY_LSST_F41"]) / "scores_lsst_others_part6of10.jsonl"
    saved, = (x for x in map(json.loads, path.read_text().splitlines())
              if x["model"] == "TSF set + random forest" and x["status"] == "ok"
              and x["time"] == "2026-12-10 20:38:54")
    assert (saved["n_train"], saved["n_test"], saved["n_classes"]) == (2459, 2466, 14)
    assert saved["values"] == dict(transform="tsf_set") and saved["seed"] == 42
    assert saved["split"] == "published" and saved["smoke"] is False
    data_in = data.load(os.environ["KIRBY_LSST_DIR"])
    opts = options("lsst_tabular")
    opts["preprocessing"] = ["raw_float32"]
    opts["models"][0]["seeds"] = [saved["seed"]]
    opts["views"][0]["id"], = (k for k, v in adapter.catalogue()[1].items()
                                if v["name"] == saved["values"]["transform"])
    spec, = adapter.Tabular.units(opts)
    view = fold.FoldView(data_in, spec)
    tr, te = fold.indices(data_in, spec["comparison"]["membership"])
    y, target = data_in["y"][tr], data_in["y"][te]
    a, b = view(tr, te, y)
    differences = []
    for ids, matrix in ((tr, a), (te, b)):
        raw = data_in["X"][ids].transpose(0, 2, 1).astype(np.float32)
        reference = verify.f41.tsf_set(raw)
        assert matrix.shape == (len(ids), saved["n_features"])
        # sklearn's forest converts the matrix to float32 before fitting.
        np.testing.assert_array_equal(matrix.astype(np.float32), reference.astype(np.float32))
        differences.append(float(np.max(np.abs(matrix - reference))))
    summary = dict(path=str(path), record=saved, spec=spec, view=view.evidence,
                   matrix_max_difference=differences, ids=data_in["ids"][te].tolist())
    _compare_order(tmp_path, "tsf", summary, a, y, b, target)


def _compare_order(tmp_path, name, summary, a, y, b, target):
    from . import verify

    saved = summary["record"]
    m = summary["spec"]["configuration"]["model"]
    predictions = {}
    for order, model in (("lexicographic", dict(m, lexicographic=True)), ("numeric", m)):
        predicted, info = fold._predict(model, a, y, b, saved["seed"], "cpu", data.LABELS)
        score = verify.metric_check(target, predicted)
        summary[order] = dict(model=info, score=score, correct=int((predicted == target).sum()),
                              predictions=predicted.tolist())
        predictions[order] = predicted
    summary["changed_predictions"] = int((predictions["lexicographic"] != predictions["numeric"]).sum())
    summary["matched_difference"] = summary["lexicographic"]["score"] - saved["scores"]["accuracy"]
    (tmp_path / f"{name}_class_order.json").write_text(adapter.encoded(summary))
    print(tmp_path, summary["matched_difference"], summary["changed_predictions"],
          summary["lexicographic"]["score"], summary["numeric"]["score"])
    return predictions


@pytest.mark.skipif(not (os.environ.get("KIRBY_LSST_F41") and os.environ.get("KIRBY_LSST_DIR")),
                    reason="Needs the dated LSST record and archive")
def test_quant_class_order(tmp_path, monkeypatch):
    """Compare the KIRBy factory to the direct F41 fit before comparing scores."""
    from . import verify

    path = Path(os.environ["KIRBY_LSST_F41"]) / "scores_lsst_others_part0of10.jsonl"
    saved = json.loads(path.read_text().splitlines()[8])
    assert saved["model"] == "QUANT" and saved["time"] == "2026-12-10 16:49:55"
    assert saved["status"] == "ok" and saved["smoke"] is False and saved["split"] == "published"
    assert (saved["n_train"], saved["n_test"], saved["n_classes"]) == (2459, 2466, 14)
    assert saved["seed"] == 42 and saved["shape"] == [4925, 6, 36]
    assert saved["values"] == {"trees (extra trees)": 50, "features per split": "sqrt",
                               "interval depth": 4, "quantile divisor": 8}
    data_in = data.load(os.environ["KIRBY_LSST_DIR"])
    opts = options("lsst")
    opts["preprocessing"] = ["raw_float32"]
    opts["models"][0]["seeds"] = [saved["seed"]]
    opts["models"][0]["id"], = (k for k, m in adapter.catalogue()[0].items()
                                if m["name"] == saved["model"] and m["settings"] == saved["values"])
    spec, = adapter.Series.units(opts)
    view = fold.FoldView(data_in, spec)
    tr, te = fold.indices(data_in, spec["comparison"]["membership"])
    y, target = data_in["y"][tr], data_in["y"][te]
    a, b = view(tr, te, y)
    ref = verify.f41
    monkeypatch.setattr(ref, "SEED", saved["seed"])
    monkeypatch.setattr(ref, "NCPU", 1)
    order = np.asarray(data.LABELS).argsort()
    original = ref.make_interval("QUANT", saved["values"], trees_override=None)
    x = data_in["X"].transpose(0, 2, 1).astype(np.float32)
    np.testing.assert_array_equal(a.transpose(0, 2, 1), x[tr])
    np.testing.assert_array_equal(b.transpose(0, 2, 1), x[te])
    original.fit(x[tr].astype(np.float64), order.argsort()[y])
    proba = original.predict_proba(x[te].astype(np.float64))
    assert np.isfinite(proba).all() and np.allclose(proba.sum(1), 1)
    reference = order[original.classes_[proba.argmax(1)]]
    summary = dict(path=str(path), record=saved, spec=spec, view=view.evidence,
                   reference=reference.tolist(), ids=data_in["ids"][te].tolist())
    result = _compare_order(tmp_path, "quant", summary, a, y, b, target)
    np.testing.assert_array_equal(result["lexicographic"], reference)
