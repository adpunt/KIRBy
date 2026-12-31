"""Isolated Paper 2 plans, failures and full release worker checks for both RoBo6 inputs."""
from collections import Counter
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tests"), str(ROOT / "src")]
from experiments.papers import audit, ledger, model_sweep as sweep, plan, worker
from experiments.papers import robo6_data, robo6_fit as fit, robo6_models as models
from experiments.papers import robo6_sweep as adapter
from experiments import robo6_catalogue as catalogue


def model_id(name, kind, **properties):
    key, = (key for key, model in models.catalogue().items()
            if model["name"] == name and model["kind"] == kind
            and all(model.get(k) == v for k, v in properties.items()))
    return key


def options(task, seconds=90):
    """Local checks only. Use a complete view and the released membership."""
    if task == "robo6":
        key = model_id("1nn_euclidean", "sequence")
        view = adapter.view_request("mean_100", "raw", {}, None)
    else:
        key = model_id("rf", "vector", family="kirby")
        view = adapter.view_request("raw", "raw", {}, "tsf_set")
    return dict(models=[dict(id=key, inputs={}, device="cpu", seeds=[42])],
                views=[view], splits=[dict(name="release")], fit_limit_seconds=seconds)


@pytest.fixture(autouse=True)
def registration(monkeypatch):
    for name, entry in adapter.ADAPTERS.items():
        if name in sweep.ADAPTERS or os.getenv("KIRBY_ROBO6_REQUIRE_REGISTERED") == "1":
            assert sweep.ADAPTERS.get(name) is entry
        else:
            monkeypatch.setitem(sweep.ADAPTERS, name, entry)


def planned(task, opts):
    return sweep.units(task, {sweep.STEP: {task: opts}})


@pytest.mark.parametrize("task", adapter.KINDS)
def test_complete_fit_identity(task):
    base = options(task)
    expected, = planned(task, base)
    modified = deepcopy(base)
    modified["models"][0]["seeds"].append(0)
    modified["splits"].append(dict(name="kirby", fold=2, sha256="b" * 64))
    modified["views"].append(dict(base["views"][0], preprocessing="train_nonzero"))
    by_key = planned(task, modified)
    assert len(by_key) == 8 and expected in by_key
    assert {(item["seed"], item["split"], item["preprocessing"])
            for item in by_key.values()} == {
                (seed, split, prep) for seed in (0, 42) for split in ("release", "kirby")
                for prep in ("raw", "train_nonzero")}
    for key, spec in by_key.items():
        adapter.validate(task, spec)
        assert spec["metric"] == "accuracy" and spec["lower_is_better"] is False
        assert spec["comparison"]["tabular_transformation"] == (task == "robo6_tabular")
        assert spec["comparison"]["requires_gpu"] is False
        assert spec["comparison"]["release_sha256"] == robo6_data.RELEASE_DIGEST
        assert key == "fit__" + models.identity([sweep.SCHEMA, task, adapter.VERSION, spec])
    assert expected not in planned(task, options(task, 91))
    assert expected in planned(task, dict(base, priority=10, mem="small"))
    changed = deepcopy(by_key[expected])
    changed["configuration"]["model"]["settings"]["unexpected"] = True
    with pytest.raises(ValueError):
        adapter.validate(task, changed)
    for bad in (0, None, True, float("inf")):
        with pytest.raises(ValueError):
            planned(task, options(task, bad))
    with pytest.raises(ValueError):
        planned(task, dict(base, views=base["views"] * 2))
    with pytest.raises(ValueError):
        planned(task, dict(base, splits=[dict(name="kirby", fold=2)]))
    with pytest.raises(ValueError):
        planned(task, dict(base, splits=[dict(name="release")], select=["raw"]))
    with pytest.raises(ValueError):
        planned(task, dict(base, models=[dict(base["models"][0], seeds=[False])]))
    with pytest.raises(ValueError):
        planned(task, dict(base, models=[dict(base["models"][0], device="cuda")]))
    with pytest.raises(ValueError):
        planned(task, dict(base, models=[dict(base["models"][0], inputs={"epochs": 2})]))


def test_reject_crossed_inputs_and_unresolved_requests():
    seq, vec = (options(t) for t in adapter.KINDS)
    for task, left, right in (("robo6", seq, vec), ("robo6_tabular", vec, seq)):
        for field in ("models", "views"):
            with pytest.raises(ValueError):
                planned(task, dict(left, **{field: right[field]}))
    unknown = dict(vec["models"][0], id=model_id("svm", "vector", family="quadratic"))
    with pytest.raises(ValueError, match="needs"):
        planned("robo6_tabular", dict(vec, models=[unknown]))
    for bad in (0, -1, True):
        unknown["inputs"] = dict(C=bad, gamma=1.0, coef0=1.0)
        with pytest.raises(ValueError):
            planned("robo6_tabular", dict(vec, models=[unknown]))
    unknown["inputs"] = dict(C=1., gamma=1., coef0=1.)
    assert len(planned("robo6_tabular", dict(vec, models=[unknown]))) == 1
    for view in (adapter.view_request("period", "raw", {}, "catch22"),
                 adapter.view_request("astroconformer_frozen", "source", {}, None),
                 adapter.view_request("raw", "other", {}, None)):
        with pytest.raises(ValueError):
            adapter.view_info(view)


def test_exact_source_view_and_device():
    task = "robo6"
    config = options(task)
    source = dict(config["models"][0], id=model_id("astroconformer", "sequence", source_only=True))
    config["models"] = [source]
    with pytest.raises(ValueError, match="CUDA"):
        planned(task, config)
    source["device"] = "cuda"
    with pytest.raises(ValueError, match="source"):
        planned(task, config)
    config["views"] = [adapter.view_request("magnitude", "source", {}, None)]
    spec, = planned(task, config).values()
    assert spec["comparison"]["source_only"] and spec["comparison"]["requires_gpu"]
    with pytest.raises(ValueError):
        planned(task, dict(config, splits=[dict(name="kirby", fold=0, sha256="c" * 64)]))
    config["views"].append(adapter.view_request("raw", "raw", {}, None))
    with pytest.raises(ValueError, match="no compatible fit"):
        planned(task, config)


def test_gpu_diagnostic_rejects_wrong_fit_and_missing_allocation(monkeypatch):
    from experiments import robo6_cuda
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    monkeypatch.delenv("KIRBY_PAPERS_GPU", raising=False)
    request = options("robo6")
    settings = {sweep.STEP: {"robo6": request}}
    cpu, = sweep.units("robo6", settings)
    with pytest.raises(ValueError, match="CUDA"):
        robo6_cuda.requested(settings, cpu)
    for name in ("gohr", "transformer", "astroconformer"):
        key = next(k for k, m in models.catalogue().items()
                   if m["name"] == name and not m.get("source_only"))
        request["models"][0].update(id=key, device="cuda")
        uid, = sweep.units("robo6", settings)
        spec = robo6_cuda.requested(settings, uid)
        with pytest.raises(RuntimeError, match="HTC"):
            robo6_cuda.diagnostic(spec, {})
        with pytest.raises(ValueError):
            robo6_cuda.requested(dict(settings, worker_smoke=True), uid)


def test_gpu_diagnostic_first_batch_keeps_training_order(monkeypatch):
    import torch
    from experiments import robo6_cuda
    from experiments.papers import robo6_networks as nets

    seed, n, batch = 42, 87, 32
    x = np.arange(n)[:, None, None]
    labels = np.arange(n) % 6
    settings = nets.network_settings("astroconformer")
    spec = dict(model="astroconformer", seed=seed,
                configuration=dict(model=dict(settings=settings)))
    expected = torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:batch].numpy()

    def first(name, train, y, test, *, settings, seed, device):
        order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed)).numpy()
        assert settings["epochs"] == 1 and device == "cuda"
        np.testing.assert_array_equal(x[expected], train[order])
        np.testing.assert_array_equal(labels[expected], y[order])
        np.testing.assert_array_equal(x[expected], test)
        return None, dict(batches=1, optimizer_steps=1)

    monkeypatch.setattr(nets, "fit_predict", first)
    monkeypatch.setattr(robo6_cuda, "peak", lambda *args: None)
    notes = {}
    robo6_cuda._source(spec, x, labels, notes)
    assert notes["training_indices"] == expected.tolist()
    assert notes["updates"] == 1 and notes["precision_bits"] == 16
    assert notes["batch_shape"] == notes["evaluation_shape"] == [batch, 1, 1]


def test_gpu_diagnostic_records_first_forward_failure(monkeypatch):
    import torch
    from experiments import robo6_cuda
    from types import SimpleNamespace

    class OutOfMemory(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("simulated first forward failure")

    def first_forward(ref, *args, **kwargs):
        net, _ = ref.build_network()
        net(torch.zeros(3, 2, 10_000))

    ref = SimpleNamespace(build_network=lambda: (OutOfMemory(), {}))
    monkeypatch.setattr(models, "_series", lambda: ref)
    monkeypatch.setattr(models, "_network", first_forward)
    notes = {"updates": 0}
    spec = dict(seed=42, configuration={"model": {}})
    with pytest.raises(RuntimeError, match="first forward failure"):
        robo6_cuda._shared(spec, np.zeros((3, 10_000, 2)), None, None, notes)
    assert notes == {"batch_shape": [3, 2, 10_000], "batch_dtype": "torch.float32", "updates": 0}


def test_specified_keys_and_changes():
    settings = {sweep.STEP: {task: options(task) for task in adapter.KINDS}}
    result = catalogue.specified(settings, registered=True)
    assert result["summary"] == {"robo6": 1, "robo6_tabular": 1}
    for task, group in result["fits"].items():
        assert group == sweep.units(task, settings)
    with pytest.raises(ValueError):
        catalogue.specified({sweep.STEP: {}})
    with pytest.raises(ValueError):
        catalogue.specified(dict(settings, worker_smoke=True))
    config = settings[sweep.STEP]["robo6"]
    config["models"].append(dict(config["models"][0], seeds=[42, 43]))
    with pytest.raises(ValueError, match="Duplicate"):
        catalogue.specified(settings)


def test_deployment_commands(tmp_path, monkeypatch, capsys):
    src = tmp_path / "closed"
    pointer = tmp_path / "CURRENT_PAPERS"
    monkeypatch.setattr(ledger, "CURRENT_PAPERS_FILE", pointer)
    fixture = ROOT / "tests" / "experiments" / "robo6_smoke_settings.json.example"
    settings = json.loads(fixture.read_text())
    assert settings == {sweep.STEP: {task: options(task) for task in adapter.KINDS}}

    def command(mode, output):
        monkeypatch.setattr(sys, "argv", [
            str(catalogue.__file__), "--settings", str(fixture), "--registered",
            mode, str(src), "--output", str(tmp_path / output)])
        catalogue.main()
        return json.loads((tmp_path / output).read_text())

    initial = command("--isolated-source", "expected.json")
    before = snapshot(src)
    assert not any(json.loads((src / ledger.SETTINGS_NAME).read_text())["open"].values())
    assert initial == command("--check-run", "verified.json")
    for task, fits in initial["fits"].items():
        key, = fits
        assert set(report(src, task, capsys)) == {key}
        smoke(src, tmp_path / f"isolated-{task}", task, key, capsys)
    with pytest.raises(FileExistsError):
        command("--isolated-source", "another.json")
    with pytest.raises(ValueError, match="outside"):
        catalogue.isolated_source(src / "nested", settings, initial)
    with pytest.raises(ValueError, match="differ"):
        catalogue.check_plan(src, dict(fits={"robo6": {}}))
    if os.getenv("KIRBY_ROBO6_REQUIRE_REGISTERED") == "1":
        output = tmp_path / "in-another-process.json"
        subprocess.run([sys.executable, "-B", str(catalogue.__file__), "--registered",
                        "--settings", str(fixture), "--check-run", str(src),
                        "--output", str(output)], cwd=ROOT, check=True)
        assert json.loads(output.read_text()) == initial
        from experiments.papers import sweep_inventory, sweep_pairs, robo6_inventory
        modules = [sweep, ledger, plan, worker, audit, adapter, fit, catalogue,
                   sweep_inventory, sweep_pairs, robo6_inventory]
        checksums = {str(Path(m.__file__).resolve().relative_to(ROOT)):
                     robo6_data.file_hash(Path(m.__file__)).hexdigest() for m in modules}
        print("Registered RoBo6 modules", json.dumps(checksums, sort_keys=True))
    assert before == snapshot(src) and not pointer.exists()


@pytest.mark.parametrize("name", ("MiniRocket", "MultiRocket"))
def test_aeon_integer_seed(name):
    request = options("robo6")
    model = request["models"][0]
    model.update(id=model_id(name, "sequence"), seeds=[2**31 - 1])
    assert len(planned("robo6", request)) == 1
    model["seeds"] = [2**31]
    with pytest.raises(ValueError, match="signed int32"):
        planned("robo6", request)


def test_trummer_requested_exclusions_and_widths():
    from kirby.timeseries.transform_kernels import n_signature_features

    for width in (1, 2, 126, 234):
        assert adapter._maximum_width("signatures", width) == n_signature_features(width)
    for task, kind in adapter.KINDS.items():
        config = options(task)
        trummer = dict(id=model_id("trummer_cnn", kind),
                       inputs=dict(padding="valid", max_width=2, epochs=1,
                                   batch=2, learning_rate=0.001),
                       seeds=[11, 12], device="cpu")
        config["models"].append(trummer)
        if task == "robo6":
            config["views"].append(adapter.view_request("raw", "raw", {}, None))
        else:
            for method in ("catch22", adapter.PCA, "signatures"):
                config["views"].append(adapter.view_request("raw", "raw", {}, method))
        result = catalogue.specified({sweep.STEP: {task: config}}, registered=True)
        excluded = result["excluded"][task]
        assert [item["view"] for item in excluded] == config["views"][:-1]
        assert all(item["model"] == trummer and item["split"] == {"name": "release"}
                   and "length-64" in item["reason"] for item in excluded)
        assert result["summary"][task] == len(config["views"]) + 2
        with pytest.raises(ValueError, match="Missing"):
            catalogue._requested_pairs(config, {})


def test_all_expected_and_generated_pairs(monkeypatch):
    # Preserve the December 24 comparison as a dated regression check. Its
    # fixed totals predate the Step 3 registry and explicit requests.
    from experiments.papers import robo6_views as views
    old = {key: m for key, m in models.catalogue().items()
           if m["family"] not in ("full_series", "transfer", "vote", "finetune")
           and not m["name"].startswith("yao_") and m["name"] != "badura_balanced_rf"}
    monkeypatch.setattr(models, "catalogue", lambda: old)
    monkeypatch.setattr(views, "CATALOG", {name: v for name, v in views.CATALOG.items()
                                          if v.source != views.signals.SOURCE})
    result = catalogue.proposals(registered=True)
    assert result["checked_registry"] and result["status"] == "proposals only"
    # Compare with the reviewed list independently of both implementation registries.
    assert set(result["requires_view_inputs"]) == {
        "astroconformer_disjoint", "astroconformer_frozen", "badura"}
    expected_models = {
        "sequence": {
            "1nn_dtw": 1, "1nn_euclidean": 1, "CIF": 4, "DrCIF": 2, "Hydra": 1,
            "MiniRocket": 1, "MultiRocket": 1, "R-STSF": 8, "RISE": 4, "STSF": 4, "TSF": 4,
            "allworth": 2, "astroconformer": 3, "attention": 4, "dnn": 1, "fcn": 4,
            "furfaro": 3, "furfaro_dense": 1, "gohr": 6, "gru": 216, "inception": 32,
            "inceptiontime": 32, "kerr_cnn": 1, "kerr_lstm": 1, "lite": 1, "litetime": 2,
            "lstm": 216, "mlp": 32, "qashoa_lstm": 1, "quant": 108, "resnet": 16,
            "resnet20": 2, "rf": 2, "svm": 1, "transformer": 144, "trummer_cnn": 1,
            "tsaprailis_attention": 1, "tsaprailis_cnn": 1, "tsaprailis_lstm": 1,
            "xgboost": 1, "yao": 2,
        },
        "vector": {"1nn_euclidean": 1, "dnn": 1, "furfaro_dense": 1, "gradient_boosting": 1,
                   "lightgbm": 1, "rf": 3, "svm": 2, "trummer_cnn": 1, "xgboost": 2},
    }
    expected_pairs = {"robo6": (64848, 46809), "robo6_tabular": (6116, 4499)}
    assert len(result["views"]) == 76 * 8 + 24
    assert {v["name"] for v in result["views"]} == set("""
        magnitude phase raw magnitude_masked raw_masked furfaro first_500_masked allworth
        allworth_benchmark mean_8_masked mean_10 mean_100 mean_10_masked mean_100_masked
        yao yao_benchmark folded_observed folded_phase rotations minmax interpolated phase_residual
        emd harmonics_5 harmonics_6 harmonics_8 morlet_5 morlet_6 morlet_8 scattering_6 scattering_8
        period log_period amplitude mean_elapsed mean_phase magnitude_stats lomb_scargle
        phase_dispersion feets feets_stetson_k_ac light_curve cesium astromer1 astromer2
        scattering_mean_6 scattering_mean_8 fourier_5 fourier_6 fourier_8 fourier_summary
        """.split())
    for task, kind in adapter.KINDS.items():
        summary = result["summary"][task]
        assert Counter(m["name"] for m in result["models"].values()
                       if m["kind"] == kind) == expected_models[kind]
        assert summary["pending_models"] > 0
        assert (summary["release"]["generated"], summary["kirby"]["generated"]) == expected_pairs[task]
        for split, records in result["combinations"][task].items():
            expected = records["expected"]
            assert summary[split]["generated_sha256"] == models.identity(expected)
            for key, indexes in expected.items():
                model = result["models"][key]
                assert model["kind"] == kind
                if model.get("source_only"):
                    assert split == "release" and len(indexes) == 1
            for key, indexes in records["requires_model_inputs"].items():
                assert result["models"][key]["requires"]
                assert indexes
    if os.getenv("KIRBY_ROBO6_CHECKS"):
        root = Path(os.environ["KIRBY_ROBO6_CHECKS"])
        root.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=root, prefix="catalogue-"))
        file = folder / "proposals.json"
        with file.open("x") as handle:
            json.dump(result, handle, allow_nan=False, separators=(",", ":"))
        assert json.loads(file.read_text())["summary"] == result["summary"]
        print(json.dumps(dict(path=str(file), summary=result["summary"],
                              implementation_sha256=result["implementation_sha256"])))


def snapshot(root):
    return {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def report(folder, task, capsys):
    capsys.readouterr()
    ledger.main(["--run", str(folder), "sweep-report", task])
    return {item["unit"]: item for item in map(json.loads, capsys.readouterr().out.splitlines())}


def isolated(base, monkeypatch, capsys, seconds=90):
    source = base / "source"
    monkeypatch.setattr(ledger, "CURRENT_PAPERS_FILE", base / "CURRENT_PAPERS")
    monkeypatch.setattr(worker.L_mod, "refresh_live_jobs", lambda **kw: False)
    monkeypatch.setattr(worker.exp_worker, "remaining_wall_s", lambda: None)
    for key in ("KW_RUNNER_CMD", "KIRBY_PAPERS_GPU", "KIRBY_VIEW_REQUEST", "SLURM_JOB_ID",
                "KIRBY_SEARCH_SPACE", "KIRBY_RUN", "KIRBY_PAPERS_RUN"):
        monkeypatch.delenv(key, raising=False)
    st = ledger.default_settings(source / "cache", None)
    st["open"] = {k: False for k in st["open"]}
    st["open"][sweep.STEP] = False
    st[sweep.STEP] = {task: options(task, seconds) for task in adapter.KINDS}
    entries = dict(plan.sweep_rows(st))
    assert set(entries) == {"sweep:robo6", "sweep:robo6_tabular"}
    ledger.PapersLedger(source).init(entries, st, pointer=False)
    keys = {}
    for task in adapter.KINDS:
        by_key = sweep.units(task, st)
        key, = by_key
        keys[task] = key
        entry = entries[sweep.PREFIX + task]
        step, = entry["stages"]
        assert step["name"] == sweep.STEP and list(step["units"]) == [key]
        reports = report(source, task, capsys)
        assert set(reports) == {key} and reports[key]["spec"] == by_key[key]
        assert reports[key]["status"] == "missing" and reports[key]["review_id"] is None
        with pytest.raises(ValueError):
            worker.command_for(sweep.PREFIX + task, entry, sweep.STEP, key, source)
    assert len(set(keys.values())) == len(keys)
    return source, st, keys


def smoke(source, target, task, original, capsys):
    args = ["--run", str(target), "sweep-smoke", "--source", str(source),
            "--task", task, "--unit", original]
    ledger.main(args)
    current = ledger.PapersLedger(target)
    current.load()
    name, key = sweep.check_smoke(current, current.settings())
    assert key != original and name == sweep.PREFIX + task
    assert f"--dataset {name} --unit {key}" in capsys.readouterr().out
    assert list(current.state["rows"]) == [name]
    assert [k for k, v in current.settings()["open"].items() if v] == [sweep.STEP]
    assert audit.run(target, verify=True) == 0
    with pytest.raises(FileExistsError):
        ledger.main(args)
    return current, name, key


def run_worker(current, name, key):
    argv, env, folder = worker.command_for(name, current.row(name), sweep.STEP, key, current.root)
    assert argv[1:3] == ["-u", str(adapter.SCRIPT)] and "KIRBY_SEARCH_SPACE" not in env
    assert Path(argv[-1]).parent == folder
    return worker.main(["--run", str(current.root), "--dataset", name, "--stage", sweep.STEP,
                        "--unit", key, "--max-units", "1", "--no-sync", "--unit-timeout", "120"])


def test_duplicate_claims_invalid_stale_and_interruption(tmp_path, monkeypatch, capsys):
    task = "robo6"
    source, st, keys = isolated(tmp_path, monkeypatch, capsys)
    before = snapshot(source)
    current, name, key = smoke(source, tmp_path / "check", task, keys[task], capsys)
    spec = sweep.units(task, current.settings())[key]
    output = sweep.result_file(current.root, task, key)
    monkeypatch.setattr(worker.L_mod, "job_alive", lambda *args: True)
    assert current.start_unit(name, sweep.STEP, key, "a", "host")
    assert not current.start_unit(name, sweep.STEP, key, "b", "host")
    state = current.stage_of(current.row(name), sweep.STEP)["units"][key]
    assert state["attempts"] == 1 and state["job"] == "a"
    folder = output.parent / "evidence" / output.stem
    folder.mkdir(parents=True)
    with (folder / "lock").open("a") as active:
        fcntl.flock(active, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            fit.run(task, spec, output)
    assert not output.exists()

    class Interrupt:
        stopped = False
        def __init__(self, *args, **kwargs):
            pass
        def wait(self, timeout=None):
            if not self.stopped:
                raise InterruptedError("interrupted during training")
        def poll(self):
            return None
        def kill(self):
            self.stopped = True

    with monkeypatch.context() as context:
        context.setattr(fit.subprocess, "Popen", Interrupt)
        with pytest.raises(InterruptedError):
            fit.run(task, spec, output)
    attempt, = folder.glob("attempt-*.json")
    assert json.loads(attempt.read_text())["status"] == "failed"
    assert not output.exists()
    assert report(current.root, task, capsys)[key]["status"] == "missing"
    output.write_text('{"heldout_score":0}')
    assert report(current.root, task, capsys)[key]["status"] == "invalid"
    with pytest.raises(FileExistsError):
        fit.run(task, spec, output)
    settings = current.settings()
    settings[sweep.STEP][task]["models"][0]["seeds"] = [41]
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    with pytest.raises(ValueError, match="requested settings"):
        fit.run(task, spec, output)
    with pytest.raises((ValueError, SystemExit)):
        report(current.root, task, capsys)
    assert snapshot(source) == before


def test_deadline_keeps_attempt_without_score(tmp_path, monkeypatch, capsys):
    task = "robo6_tabular"
    source, _, keys = isolated(tmp_path, monkeypatch, capsys, seconds=0.001)
    before = snapshot(source)
    current, name, key = smoke(source, tmp_path / "timeout", task, keys[task], capsys)
    run_worker(current, name, key)
    current.load()
    outcome = report(current.root, task, capsys)[key]
    assert outcome["ledger_status"] == "failed" and outcome["status"] == "missing"
    assert outcome["heldout_score"] is None and outcome["review_id"] is None
    file = sweep.result_file(current.root, task, key)
    assert not file.exists()
    attempt, = (file.parent / "evidence" / key).glob("attempt-*.json")
    evidence = json.loads(attempt.read_text())
    assert evidence["status"] == "timeout" and evidence["elapsed"] >= 0.001
    assert snapshot(source) == before


def test_saved_input_files_and_external_encoder(tmp_path, monkeypatch):
    monkeypatch.setenv("KIRBY_ROBO6_DIR", str(tmp_path))
    monkeypatch.setenv("KIRBY_ROBO6_WEIGHTS", str(tmp_path))
    arrays = tmp_path / "arrays"
    arrays.mkdir()
    for filename in robo6_data.FILES:
        (arrays / filename).write_bytes(filename.encode())
    weights = tmp_path / "astroconformer_frozen.pt"
    weights.write_bytes(b"external encoder fixture")
    view = dict(name="astroconformer_frozen", settings=dict(
        weights_sha256=robo6_data.file_hash(weights).hexdigest(), external_source="fixture"))
    spec = dict(configuration=dict(view=view),
                comparison=dict(release_sha256=robo6_data.data_digest(arrays)))
    fit._check_saved_inputs(spec)
    weights.write_bytes(b"changed")
    with pytest.raises(ValueError, match="weights_sha256"):
        fit._check_saved_inputs(spec)
    weights.write_bytes(b"external encoder fixture")
    for filename in robo6_data.FILES:
        (arrays / filename).write_bytes(b"changed")
        with pytest.raises(ValueError, match="changed release"):
            fit._check_saved_inputs(spec)
        (arrays / filename).write_bytes(filename.encode())


@pytest.mark.parametrize("task", adapter.KINDS)
@pytest.mark.skipif(not os.getenv("KIRBY_ROBO6_DIR"), reason="Needs the released RoBo6 files")
def test_release_worker(task, tmp_path, monkeypatch, capsys):
    base = tmp_path
    if os.getenv("KIRBY_ROBO6_CHECKS"):
        archive = Path(os.environ["KIRBY_ROBO6_CHECKS"])
        archive.mkdir(parents=True, exist_ok=True)
        base = Path(tempfile.mkdtemp(dir=archive, prefix=task + "-"))
    source, st, keys = isolated(base, monkeypatch, capsys)
    before = snapshot(source)
    current, name, key = smoke(source, base / "worker", task, keys[task], capsys)
    rc = run_worker(current, name, key)
    current.load()
    unit = current.stage_of(current.row(name), sweep.STEP)["units"][key]
    log = Path(unit["log"]) if unit.get("log") else None
    assert rc == 0 and unit["status"] == "ok", (
        base, unit, log.read_text()[-2600:] if log and log.is_file() else None)
    assert audit.run(current.root, verify=True) == 0
    checks = report(current.root, task, capsys)
    assert list(checks) == [key] and checks[key]["status"] == "ok"
    assert checks[key]["review_id"] is None and checks[key]["ledger_status"] == "ok"
    output = sweep.result_file(current.root, task, key)
    result = json.loads(output.read_text())
    sweep.validate(result, task, key, current.settings())
    with pytest.raises(ValueError):
        sweep.validate(result, task, keys[task], st)
    with pytest.raises(FileExistsError):
        fit.run(task, result["spec"], output)
    folder = output.parent / "evidence" / key
    record = json.loads((folder / "completed.json").read_text())
    evidence = json.loads((folder / record["attempt"]).read_text())
    assert record["evidence_sha256"] == models.identity(evidence)
    if os.getenv("KIRBY_ROBO6_REQUIRE_REGISTERED") == "1":
        # A separate interpreter must resolve both entries without any pytest registration.
        def checked(mode, *args):
            cmd = [sys.executable, "-B", str(adapter.SCRIPT), mode, str(current.root), task, *args]
            return json.loads(subprocess.check_output(cmd, text=True, cwd=ROOT))

        saved = checked("--verify", key)
        assert saved == {k: evidence[k] for k in ("task", "unit", "scores", "seconds",
                                                  "peak_rss_bytes", "track_diagnostic")}
        review = checked("--verify-task")
        assert review["implementation_sha256"] == adapter.revision()
        print("Verified by the registered RoBo6 CLI", task, key, review["implementation_sha256"])
    else:
        assert fit.verify_saved(current.root, task, key) == evidence
        review = fit.verify_task(current.root, task)
    assert review["verified"] == {key: result["heldout_score"]}
    assert review["isolated"] and not review["unresolved"]
    unstarted = fit.verify_task(source, task)
    assert not unstarted["isolated"] and not unstarted["verified"]
    assert set(unstarted["unresolved"]) == {keys[task]}
    # The generic ledger accepts finite numbers. Compare them to the predictions as well.
    private = tmp_path / "changed-score"
    shutil.copytree(current.root, private)
    copied_state = json.loads((private / "ledger.json").read_text())
    copied_state["root"] = str(private)
    (private / "ledger.json").write_text(json.dumps(copied_state))
    changed_score = dict(result, heldout_score=result["heldout_score"] / 2)
    sweep.result_file(private, task, key).write_text(json.dumps(changed_score))
    with pytest.raises(ValueError, match="score differs"):
        fit.verify_task(private, task)
    assert fit.score_from_evidence(evidence, task, result["spec"]) == result["heldout_score"]
    assert result["seconds"] == record["seconds"] == checks[key]["seconds"]
    data = robo6_data.load_metadata(Path(os.environ["KIRBY_ROBO6_DIR"]) / "arrays")
    assert data.ids[data.test].tolist() == evidence["heldout_ids"]
    assert data.ids[data.train].tolist() == evidence["train_ids"]
    assert data.y[data.test].tolist() == evidence["target"]
    from sklearn.metrics import f1_score
    pred = np.asarray(evidence["predictions"])
    assert np.mean(pred == data.y[data.test]) == checks[key]["heldout_score"]
    assert f1_score(data.y[data.test], pred, average="macro") == pytest.approx(
        evidence["scores"]["macro_f1"])
    assert evidence["track_diagnostic"]["tracks"] == 1079
    for field in ("heldout_ids", "train_ids", "downstream_train_ids", "target", "predictions"):
        damaged = deepcopy(evidence)
        damaged[field].reverse()
        with pytest.raises(ValueError):
            fit.score_from_evidence(damaged, task, result["spec"])
    # Interrupt between the completion record and score publication in a private copy.
    retry = tmp_path / "recovery"
    retry.mkdir()
    shutil.copyfile(current.root / ledger.SETTINGS_NAME, retry / ledger.SETTINGS_NAME)
    recovered = sweep.result_file(retry, task, key)
    copied = recovered.parent / "evidence" / key
    shutil.copytree(folder, copied)
    with monkeypatch.context() as context:
        context.setattr(robo6_data, "data_digest", lambda arrays: "0" * 64)
        with pytest.raises(ValueError, match="changed release"):
            fit.verify_saved(current.root, task, key)
        with pytest.raises(ValueError, match="changed release"):
            fit.run(task, result["spec"], recovered)
        assert not recovered.exists()
    with monkeypatch.context() as context:
        context.setattr(fit.subprocess, "Popen", lambda *a, **kw: pytest.fail("Repeated fit"))
        fit.run(task, result["spec"], recovered)
    assert recovered.read_bytes() == output.read_bytes()
    assert fit.verify_saved(retry, task, key) == evidence
    changed = dict(evidence, peak_rss_bytes=0)
    (copied / record["attempt"]).write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="evidence changed"):
        fit.verify_saved(retry, task, key)
    assert snapshot(source) == before and not ledger.CURRENT_PAPERS_FILE.exists()
    assert report(source, task, capsys)[keys[task]]["status"] == "missing"
    print(json.dumps(dict(path=str(base), task=task, normal=keys[task], smoke=key,
                          scores=evidence["scores"], seconds=result["seconds"],
                          features=evidence["features"]["features"],
                          peak_rss_bytes=evidence["peak_rss_bytes"])))
