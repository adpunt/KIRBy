"""Disposable, closed Papers ledgers. Use the real worker and fixed fit script."""
import json
from pathlib import Path

import pytest

from experiments.papers import audit, ledger, model_sweep as sweep, plan, sweep_pairs, worker
from experiments.papers.beans_sweep import ADAPTERS
from . import catalog, evidence as reader, fit, inventory, models
from .catalog import request


def options(task):
    kind = catalog.KINDS[task]
    seq = kind == "sequence"
    base = request("mfcc" if seq else "mfcc_stats", "5s", {})
    donor = request("rms", "5s", {}) if seq else request("duration_count", "5s", {"segmentation": "archive"})
    model, = (m for m in models.defaults(kind) if m["name"] == ("quantiles_rf_620" if seq else "rf"))
    settings = dict(model=model, device="cpu", seed=42, view_seed=42, matrix_gib=1,
                    preprocessing="finite", fit_limit_seconds=110)
    addition = dict(view=donor, view_seed=42, budget=1 if seq else 2)
    requests = [dict(settings, view=base, additions=[addition]), dict(settings, view=donor, additions=[])]
    if not seq:
        requests.append(dict(settings, view=request("mfcc", "5s", {}, "tsf_set"), additions=[]))
    return dict(partitions=[dict(name="smoke", train_per_bat=2, valid_per_bat=1)], fits=requests)


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def report(root, task, capsys):
    capsys.readouterr()
    ledger.main(["--run", str(root), "sweep-report", task])
    lines = capsys.readouterr().out
    (root.parent / f"{root.name}-{task}.jsonl").write_text(lines)
    return inventory.check_reports(task, sweep.units(task, ledger.read_settings(root)), lines.splitlines())


@pytest.fixture
def closed(register, tmp_path, monkeypatch):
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
    assert set(planned) == {"sweep:beans_bats", "sweep:beans_bats_tabular"}
    current = ledger.PapersLedger(source)
    current.init(planned, settings, pointer=False)
    current.load()
    all_keys = set()
    for task, count in (("beans_bats", 3), ("beans_bats_tabular", 4)):
        name = sweep.PREFIX + task
        step, = planned[name]["stages"]
        specs = sweep.units(task, settings)
        assert set(step["units"]) == set(specs) and len(specs) == count
        assert len(sweep_pairs.pairs(specs)) == 1
        assert not all_keys.intersection(specs)
        all_keys.update(specs)
        for key in specs:
            assert current.claim("closed", "localhost", name, stage_name=sweep.STEP, only_unit=key) is None
    return source


@pytest.mark.parametrize("task,role", [("beans_bats", "with"), ("beans_bats_tabular", "with"),
                                        ("beans_bats_tabular", "converted")])
def test_worker(calls, closed, task, role, capsys):
    source = closed
    orig = ledger.read_settings(source)
    before = snapshot(source)
    planned = sweep.units(task, orig)
    expected = report(source, task, capsys)
    assert {item["unit"] for item in expected} == planned.keys()
    assert all(item["status"] == "missing" and item["review_id"] is None for item in expected)
    if role == "converted":
        key, = [k for k, s in planned.items() if s["view"] == "mfcc__tsf_set"]
    else:
        key, = sweep_pairs.pairs(planned)
    root = source.parent / "isolated"
    ledger.main(["--run", str(root), "sweep-smoke", "--source", str(source),
                 "--task", task, "--unit", key])
    fresh = ledger.PapersLedger(root)
    fresh.load()
    settings = fresh.settings()
    name, isolated = sweep.check_smoke(fresh, settings)
    command = capsys.readouterr().out
    (root.parent / "generated.txt").write_text(command)
    assert f"--dataset {name} --unit {isolated}" in command
    assert isolated not in planned and name == sweep.PREFIX + task
    assert [k for k, v in settings["open"].items() if v] == [sweep.STEP]
    assert Path(settings["cache_dir"]).is_relative_to(root)
    assert sweep.units(task, settings)[isolated] == planned[key]
    assert audit.run(root, verify=True) == 0
    (root.parent / "audit-before.txt").write_text(capsys.readouterr().out)
    worker.main(["--run", str(root), "--dataset", name, "--stage", sweep.STEP, "--unit", isolated,
                 "--max-units", "1", "--no-sync", "--unit-timeout", "125"])
    fresh.load()
    attempt = fresh.stage_of(fresh.row(name), sweep.STEP)["units"][isolated]
    assert attempt["status"] == "ok" and attempt["attempts"] == 1, attempt
    assert audit.run(root, verify=True) == 0
    (root.parent / "worker-and-audit.txt").write_text(capsys.readouterr().out)
    item, = report(root, task, capsys)
    assert item["status"] == item["ledger_status"] == "ok" and item["unit"] == isolated
    path = sweep.result_file(root, task, isolated)
    result = json.loads(path.read_text())
    sweep.validate(result, task, isolated, settings, root=root)
    for wrong in (key, isolated):
        with pytest.raises(ValueError):
            sweep.validate(result, task, wrong, orig)
    evidence, = (path.parent / "evidence" / isolated).glob("*/details.json")
    details = json.loads(evidence.read_text())
    assert fit.score(details, planned[key], calls) == item["heldout_score"] == result["heldout_score"]
    with pytest.raises(ValueError, match="validation calls"):
        fit.score(dict(details, heldout_ids=details["heldout_ids"][::-1]), planned[key], calls)
    assert details["model"]["class_order"] == list(range(10))
    if role == "with":
        size = [20, 500, 21] if task == "beans_bats" else [20, 82]
        assert details["input"]["train_shape"] == size
        assert details["input"]["augmentation"]["intact"]
    else:
        assert details["input"]["train_shape"] == [20, 420]
    actual = reader.read(path, calls, planned[key])
    assert actual == {"features_used": details["input"]["train_shape"][-1]}
    changed = json.loads(evidence.read_text())
    changed["input"]["heldout_shape"][-1] += 1
    with pytest.raises(ValueError, match="input dimensions"):
        reader.verify_inputs(planned[key], changed)
    if role == "with":
        changed = json.loads(evidence.read_text())
        changed["input"]["augmentation"]["selected"] = []
        with pytest.raises(ValueError, match="addition"):
            reader.verify_inputs(planned[key], changed)
    assert snapshot(source) == before and not ledger.CURRENT_PAPERS_FILE.exists()
    print(task, role, path, result["seconds"], details["peak_rss_bytes"])
