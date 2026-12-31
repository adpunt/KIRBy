"""Two closed LSST tasks, then one isolated Papers worker per input."""
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.papers import audit, ledger, model_sweep as sweep, plan, worker
from experiments.papers.lsst_step2_sweep import ADAPTERS
from . import data, inventory, read_result
from .test_adapter import options


def _snapshot(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _report(root, task, capsys):
    capsys.readouterr()
    ledger.main(["--run", str(root), "sweep-report", task])
    lines = capsys.readouterr().out
    (root.parent / f"{root.name}-{task}.jsonl").write_text(lines)
    return [json.loads(line) for line in lines.splitlines()]


@pytest.fixture
def closed(tmp_path, monkeypatch, lsst_registration):
    monkeypatch.setattr(ledger, "CURRENT_PAPERS_FILE", tmp_path / "CURRENT_PAPERS")
    monkeypatch.setattr(worker.L_mod, "refresh_live_jobs", lambda **kw: False)
    monkeypatch.setattr(worker.exp_worker, "remaining_wall_s", lambda: None)
    for key in ("KW_RUNNER_CMD", "KIRBY_PAPERS_GPU", "KIRBY_VIEW_REQUEST", "SLURM_JOB_ID"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("KIRBY_JOB_MEMORY_GB", "1")
    source = tmp_path / "source"
    settings = ledger.default_settings(source / "cache", None)
    settings.update(model_sweep={task: options(task) for task in ADAPTERS})
    settings["open"] = {key: False for key in settings["open"]}
    settings["open"][sweep.STEP] = False
    planned = dict(plan.sweep_rows(settings))
    assert planned.keys() == {"sweep:lsst", "sweep:lsst_tabular"}
    current = ledger.PapersLedger(source)
    current.init(planned, settings, pointer=False)
    current.load()
    keys = {}
    for task in ADAPTERS:
        name = sweep.PREFIX + task
        step, = planned[name]["stages"]
        key, = step["units"]
        assert list(sweep.units(task, settings)) == [key]
        assert current.claim("closed", "localhost", name, stage_name=sweep.STEP, only_unit=key) is None
        keys[task] = key
    assert len(set(keys.values())) == 2
    return source, keys, tmp_path / "isolated"


@pytest.fixture
def distance(closed, request):
    from .adapter import catalogue

    source, keys, root = closed
    settings = ledger.read_settings(source)
    mid, = (k for k, m in catalogue()[0].items() if m["name"] == "1nn-euclidean"
            and m["settings"]["normalise_per_channel"] is request.param)
    settings[sweep.STEP]["lsst"]["models"][0]["id"] = mid
    next_root = source.parent / "distance"
    settings["cache_dir"] = str(next_root / "cache")
    ledger.PapersLedger(next_root).init(dict(plan.sweep_rows(settings)), settings, pointer=False)
    keys = {t: next(iter(sweep.units(t, settings))) for t in ADAPTERS}
    return next_root, keys, root


def _isolated(closed, task, capsys):
    source, keys, root = closed
    for name, normal in keys.items():
        report = _report(source, name, capsys)
        assert all(item["status"] == "missing" and item["review_id"] is None for item in report)
        fitted = inventory.preview(ledger.read_settings(source), name, list(map(json.dumps, report)))
        assert normal in fitted
        with pytest.raises(ValueError, match="sweep-report"):
            inventory.preview(ledger.read_settings(source), name, [])
    ledger.main(["--run", str(root), "sweep-smoke", "--source", str(source),
                 "--task", task, "--unit", keys[task]])
    fresh = ledger.PapersLedger(root)
    fresh.load()
    cfg = fresh.settings()
    ds, key = sweep.check_smoke(fresh, cfg)
    assert f"--dataset {ds} --unit {key}" in capsys.readouterr().out
    assert key not in keys.values() and ds == sweep.PREFIX + task
    assert [k for k, v in cfg["open"].items() if v] == [sweep.STEP]
    assert Path(cfg["cache_dir"]).is_relative_to(root)
    assert sweep.units(task, cfg)[key] == sweep.units(task, ledger.read_settings(source))[keys[task]]
    return fresh, ds, key


def test_duplicate_claim(closed, capsys, monkeypatch):
    current, name, key = _isolated(closed, "lsst", capsys)
    monkeypatch.setattr(worker.L_mod, "job_alive", lambda *a, **kw: True)
    assert current.start_unit(name, sweep.STEP, key, "first", "localhost")
    assert not current.start_unit(name, sweep.STEP, key, "other", "localhost")
    info = current.stage_of(current.row(name), sweep.STEP)["units"][key]
    assert info["job"] == "first" and info["attempts"] == 1


def _run_worker(closed, task, capsys):
    source, keys, root = closed
    before = _snapshot(source)
    inputs, = inventory.check_inputs(inventory.preview(ledger.read_settings(source), task))
    training = inputs["train"]["samples"]
    heldout = inputs["heldout"]["samples"]
    if inputs["membership"]["name"] == "validation":
        assert training + heldout == data.N_TRAIN
    else:
        assert (training, heldout) == (data.N_TRAIN, data.N_TEST)
        assert inputs["heldout"]["class_counts"]["90"] == 777
    (root.parent / "inputs.json").write_text(json.dumps(inputs))
    current, name, key = _isolated(closed, task, capsys)
    assert audit.run(root, verify=True) == 0
    (root.parent / "audit-before.txt").write_text(capsys.readouterr().out)
    worker.main(["--run", str(root), "--dataset", name, "--stage", sweep.STEP, "--unit", key,
                 "--max-units", "1", "--no-sync", "--unit-timeout", "120"])
    current.load()
    unit = current.stage_of(current.row(name), sweep.STEP)["units"][key]
    assert unit["status"] == "ok" and unit["attempts"] == 1, unit
    assert audit.run(root, verify=True) == 0
    (root.parent / "worker-and-audit-after.txt").write_text(capsys.readouterr().out)
    report, = _report(root, task, capsys)
    assert report["unit"] == key and report["review_id"] is None
    assert report["status"] == report["ledger_status"] == "ok"
    result_file = sweep.result_file(root, task, key)
    result = json.loads(result_file.read_text())
    evidence, = (result_file.parent / "evidence" / key).glob("*/details.json")
    details = json.loads(evidence.read_text())
    if inputs["membership"]["name"] == "validation":
        assert set(details["train_ids"] + details["heldout_ids"]) == {
            f"LSST_TRAIN.ts:{i}" for i in range(data.N_TRAIN)}
    else:
        assert details["heldout_ids"] == [f"LSST_TEST.ts:{i}" for i in range(data.N_TEST)]
    assert data.accuracy(details["target"], details["prediction"]) == report["heldout_score"]
    checked = read_result.checked_result(root, task, key)
    assert read_result._read_details(evidence.parent) == details
    assert checked["isolated"] and checked["attempts"] == 1 and checked["heldout"] == heldout
    assert checked["accuracy"] == report["heldout_score"] and checked["seconds"] == report["seconds"]
    (root.parent / "checked.json").write_text(json.dumps(checked, allow_nan=False))
    values = data.load(os.environ["KIRBY_LSST_DIR"])
    altered = dict(details, heldout_ids=details["heldout_ids"][::-1])
    with pytest.raises(ValueError, match="ordered source IDs"):
        read_result._checked_details(values, result["spec"], altered, report["heldout_score"])
    altered = dict(details, view=dict(details["view"], coordinates=["wrong"]))
    with pytest.raises(ValueError, match="output coordinates"):
        read_result._checked_details(values, result["spec"], altered, report["heldout_score"])
    if "mapping_sha256" in details["view"].get("sequence", details["view"]):
        from copy import deepcopy
        altered = deepcopy(details)
        meta = altered["view"].get("sequence", altered["view"])
        meta["mapping_sha256"] = "0" * 64
        with pytest.raises(ValueError, match="object mapping"):
            read_result._checked_details(values, result["spec"], altered, report["heldout_score"])
    from .views import estimated_width
    width = estimated_width(result["spec"]["configuration"]["view"])
    if width is not None:
        assert details["train_shape"] == ([training, 36, width] if task == "lsst" else [training, width])
    original = ledger.read_settings(source)
    for rejected in (keys[task], key):
        with pytest.raises(ValueError):
            sweep.validate(result, task, rejected, original)
    assert _snapshot(source) == before and not ledger.CURRENT_PAPERS_FILE.exists()
    print(task, result_file, report["heldout_score"], report["seconds"], details["peak_rss_bytes"])
    return details


@pytest.mark.skipif(not os.environ.get("KIRBY_LSST_VALIDATION_CHECK"), reason="Explicit isolated CPU checks")
@pytest.mark.parametrize("task", ["lsst", "lsst_tabular"])
def test_validation_pair(task, closed, capsys, monkeypatch):
    """One sample per class for debugging. No final assessment or model selection."""
    import numpy as np
    from . import adapter, fold
    from .test_augment import _paired

    original, _, root = closed
    folder = root.parent
    values = data.load(os.environ["KIRBY_LSST_DIR"])
    tr = np.flatnonzero(values["is_train"])
    _, first = np.unique(values["y"][tr], return_index=True)
    heldout = tr[first[::-1]]
    training = np.setdiff1d(tr, heldout)
    monkeypatch.setenv("KIRBY_LSST_FOLDS", str(folder))
    split = fold.validation_membership(values, folder, 0, values["ids"][training], values["ids"][heldout])
    if task == "lsst":
        opt = _paired(task, "level_excess_local", "excursions", "all")
        # An inexpensive research classifier for this worker check only.
        mid, = (i for i, m in adapter.catalogue()[0].items()
                if m["name"] == "1nn-euclidean" and not m["settings"]["normalise_per_channel"])
        opt["models"][0]["id"] = mid
        opt["augmentation_tests"][0]["model_ids"] = [mid]
        width, addition = 38, 18
    else:
        opt = _paired(task, "level_excess_local__tsf_set", "plasticc_context", "all")
        opt["augmentation_tests"][0]["admission"]["augmentation_budget"] = 11
        width, addition = 38 * 21, 11
    opt["splits"] = [split]
    opt["views"].extend(opt["augmentation_tests"][0]["donors"])
    source = folder / "validation"
    settings = ledger.read_settings(original)
    settings.update(model_sweep={task: opt}, cache_dir=str(source / "cache"))
    ledger.PapersLedger(source).init(dict(plan.sweep_rows(settings)), settings, pointer=False)
    fits = sweep.units(task, settings)
    assert len(fits) == 3
    names = {}
    for key, spec in fits.items():
        side = ("after" if "augmentation" in spec["configuration"] else
                "before" if spec["configuration"]["view_id"] == opt["views"][0]["id"] else "alone")
        isolated = folder / side / "isolated"
        isolated.parent.mkdir()
        details = _run_worker((source, {task: key}, isolated), task, capsys)
        assert details["heldout_ids"] == values["ids"][heldout].tolist()
        assert details["train_ids"] == values["ids"][training].tolist()
        measured = details.get("augmentation", details)
        assert measured["train_shape"][-1] == {"before": width, "after": width + addition, "alone": addition}[side]
        assert details["model"]["class_order"] == list(range(len(data.LABELS)))
        names[side] = measured["feature_names"]
    assert names["after"] == names["before"] + names["alone"]
    before, after = [folder / name for name in ("before", "after")]
    ids = [json.loads((base / "checked.json").read_text())["unit"] for base in (before, after)]
    result = read_result.paired(before / "isolated", after / "isolated", task, *ids)
    assert result["after"]["augmentation"]["admitted"] == {names["alone"][0].split("__")[0]: addition}
    assert not result["removed"]
    (folder / "pair.json").write_text(adapter.encoded(result))


@pytest.mark.skipif(not os.getenv("KIRBY_LSST_SAVED_PAIR"), reason="Requires saved smoke results")
def test_recover_published_validation_fit(tmp_path, monkeypatch, capsys):
    """A parent may exit after publication and before the last ledger update.

    Validate the result in a fresh smoke ledger. Never edit the interrupted
    run or reuse an isolated key as a production measurement.
    """
    import shutil

    saved = Path(os.environ["KIRBY_LSST_SAVED_PAIR"])
    monkeypatch.setenv("KIRBY_LSST_FOLDS", str(saved))
    monkeypatch.setattr(ledger, "CURRENT_PAPERS_FILE", tmp_path / "CURRENT_PAPERS")
    source = saved / "validation"
    previous = saved / "alone" / "isolated"
    before = _snapshot(source)
    st = ledger.read_settings(previous)
    task, normal = st[sweep.SMOKE]["task"], st[sweep.SMOKE]["unit"]
    assert st["worker_smoke"] and st[sweep.STEP][task]["splits"][0]["name"] == "validation"
    out = tmp_path / "isolated"
    current = ledger.make_sweep_smoke(source, out, task, normal)
    name, key = sweep.check_smoke(current, current.settings())
    assert key != normal and key in sweep.units(task, st)
    old = sweep.result_file(previous, task, key)
    result = json.loads(old.read_text())
    sweep.validate(result, task, key, st)
    published, attempts = read_result.published_attempt(old, result)
    assert attempts == 1
    details = read_result._read_details(published)
    values = data.load(os.environ["KIRBY_LSST_DIR"])
    read_result._checked_details(values, result["spec"], details, result["heldout_score"])
    new = sweep.result_file(out, task, key)
    shutil.copytree(old.parent, new.parent, dirs_exist_ok=True)
    with current.locked():
        assert current.sync_from_disk() == 1
        assert current.sync_from_disk() == 0
    assert audit.run(out, verify=True) == 0
    record, = _report(out, task, capsys)
    assert record["status"] == record["ledger_status"] == "ok" and record["review_id"] is None
    checked = read_result.checked_result(out, task, key)
    assert checked["isolated"] and checked["attempts"] == 1 and checked["heldout"] == 14
    assert checked["accuracy"] == record["heldout_score"]
    (tmp_path / "checked.json").write_text(json.dumps(checked, allow_nan=False))
    for rejected in (normal, key):
        with pytest.raises(ValueError):
            sweep.validate(result, task, rejected, ledger.read_settings(source))
    sides = [saved / stem for stem in ("before", "after")]
    units = [json.loads((folder / "checked.json").read_text())["unit"] for folder in sides]
    paired = read_result.paired(*(base / "isolated" for base in sides), task, *units)
    assert paired["additions"] == {checked["view"]: details["feature_names"]}
    for side in ("before", "after"):
        extra = read_result._read_details(Path(paired[side]["evidence"]))
        assert all(extra[k] == details[k] for k in ("train_ids", "heldout_ids", "classes", "target"))
    (tmp_path / "pair.json").write_text(json.dumps(paired, allow_nan=False))
    assert _snapshot(source) == before and not ledger.CURRENT_PAPERS_FILE.exists()


@pytest.mark.parametrize("task", ["lsst", "lsst_tabular"])
@pytest.mark.skipif(not os.environ.get("KIRBY_LSST_DIR"), reason="Needs the verified LSST archive")
def test_worker(closed, task, capsys):
    _run_worker(closed, task, capsys)


@pytest.mark.skipif(not os.environ.get("KIRBY_LSST_DIR"), reason="Needs the verified LSST archive")
def test_vector_scaler(closed, capsys):
    source, keys, root = closed
    task = "lsst_tabular"
    settings = ledger.read_settings(source)
    settings[sweep.STEP][task]["preprocessing"] = ["raw_float32_feature_scaler"]
    scaled = source.parent / "scaled"
    settings["cache_dir"] = str(scaled / "cache")
    ledger.PapersLedger(scaled).init(dict(plan.sweep_rows(settings)), settings, pointer=False)
    new_keys = {t: next(iter(sweep.units(t, settings))) for t in ADAPTERS}
    assert new_keys[task] != keys[task] and new_keys["lsst"] == keys["lsst"]
    _run_worker((scaled, new_keys, root), task, capsys)
    check = json.loads((root.parent / "checked.json").read_text())
    assert check["vector_scaling"]["method"] == "FeatureScaler"


@pytest.mark.parametrize("distance", [False, True], indirect=True)
@pytest.mark.skipif(not os.environ.get("KIRBY_LSST_DIR"), reason="Needs the verified LSST archive")
def test_one_nearest_neighbor(distance, capsys):
    _run_worker(distance, "lsst", capsys)


@pytest.mark.parametrize("name", [s for s in os.getenv("KIRBY_LSST_WORKER_VIEWS", "").split(",") if s])
def test_each_view(name, closed, capsys):
    """One requested view per real isolated worker. No default list for expensive checks."""
    from . import adapter, views
    from .test_positions import example_inputs, quant_id

    source, keys, root = closed
    settings = ledger.read_settings(source)
    models, catalogue = adapter.catalogue()
    vid, = (k for k, v in catalogue.items() if v["name"] == name)
    view = catalogue[vid]
    task = "lsst" if view["kind"] == "grid" else "lsst_tabular"
    options = settings[sweep.STEP][task]
    options["views"] = [dict(id=vid, inputs=example_inputs(view), seed=0)]
    model_id = os.getenv("KIRBY_LSST_WORKER_MODEL")
    seed = os.getenv("KIRBY_LSST_WORKER_SEED")
    if model_id is not None or seed is not None:
        if seed is None or model_id not in models or models[model_id]["kind"] != view["kind"]:
            raise ValueError("Supply a compatible LSST model ID and its diagnostic seed together")
        options["models"] = [dict(id=model_id, inputs={}, seeds=[int(seed)])]
    elif task == "lsst":
        options["models"] = [dict(id=quant_id(models), inputs={}, seeds=[42])]
    else:
        options["models"][0]["seeds"] = [42]
    assert options["preprocessing"] == ["raw_float64"]
    check = source.parent / "single_view"
    settings["cache_dir"] = str(check / "cache")
    ledger.PapersLedger(check).init(dict(plan.sweep_rows(settings)), settings, pointer=False)
    revised = {t: next(iter(sweep.units(t, settings))) for t in ADAPTERS}
    details = _run_worker((check, revised, root), task, capsys)
    result = json.loads(Path(json.loads((root.parent / "checked.json").read_text())["result"]).read_text())
    assert result["spec"]["configuration"]["model_id"] == options["models"][0]["id"]
    assert result["spec"]["seed"] == options["models"][0]["seeds"][0]
    assert details["requested_view"] == name
    assert details["view"]["coordinates"] == list(views.coordinates(view))
    if "sequence" in view:
        assert details["view"]["source_view"] == view["sequence"]["name"]
    assert all(label.startswith(name + "__") for label in details["feature_names"])
    print(name, details["train_shape"], details["correct"], details["extraction_seconds"])
