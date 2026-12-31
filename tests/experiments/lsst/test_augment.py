"""Registered Papers worker checks of a complete LSST input with and without additions."""
from copy import deepcopy
import json
import os

import numpy as np
import pytest

from experiments.papers import ledger, model_sweep, plan
from . import adapter, augment, data, fold, read_result
from .test_adapter import options
from .test_worker import closed, _run_worker


def _paired(task, view, donor, method, *, series_model="quant_386"):
    """Diagnostic values supplied explicitly. They never update production settings."""
    models, views = adapter.catalogue()
    if series_model == "QUANT":
        from .test_positions import quant_id
        mid = quant_id(models)
    else:
        mid, = (k for k, m in models.items() if m["name"] == (series_model if task == "lsst" else "rf"))
    by_name = {v["name"]: key for key, v in views.items()}
    base = dict(id=by_name[view], inputs={}, seed=0)
    extra = dict(id=by_name[donor], inputs={}, seed=0)
    opt = options(task)
    opt.update(models=[dict(id=mid, inputs={}, seeds=[42])], views=[base])
    rule = dict(method=method, validation_split=0.2)
    if method == "all":
        rule["augmentation_budget"] = 18
    else:
        rule.update(candidate_ranking="rf_importance", max_candidates=11, margin=0., fraction=None)
        if method == "capped":
            rule["budget"] = 54
    opt["augmentation_tests"] = [dict(base=base, model_ids=[mid], donors=[extra], admission=rule)]
    return opt


def test_plan(lsst_registration):
    task = "lsst"
    opt = _paired(task, "raw", "excursions", "all")
    before, after = adapter.Series.units(opt)
    original, = adapter.Series.units({k: v for k, v in opt.items() if k != "augmentation_tests"})
    assert before == original
    assert after["comparison"]["unaugmented_sha256"] == adapter.identity(original)
    adapter.validate(task, after)
    forged = deepcopy(after)
    forged["configuration"]["augmentation"]["donors"][0]["view"]["settings"]["length"] = 42
    with pytest.raises(ValueError, match="Mismatched"):
        adapter.validate(task, forged)
    for method, budget in (("all", 17), ("capped", 18), ("uncapped", 18)):
        bad = _paired(task, "raw", "excursions", method)
        if method == "all":
            bad["augmentation_tests"][0]["admission"]["augmentation_budget"] = budget
        with pytest.raises(ValueError, match="FeatureScaler|vector features"):
            list(adapter.Series.units(bad))
    for donor in ("raw", "plasticc_cadence_boundary", "band_stats"):
        with pytest.raises(ValueError, match="Repeated|same positions|Unknown"):
            list(adapter.Series.units(_paired(task, "raw", donor, "all")))
    dated = _paired(task, "plasticc_measurements_boundary", "plasticc_cadence_boundary", "all")
    dated["augmentation_tests"][0]["admission"]["augmentation_budget"] = 24
    _, item = adapter.Series.units(dated)
    source, = item["configuration"]["augmentation"]["donors"]
    assert len(source["shared"]) == 8  # Two date fields and six per-band visit counts.
    for donor in ("plasticc_cadence_full", "plasticc_cadence_detected_boundary"):
        with pytest.raises(ValueError, match="same positions"):
            list(adapter.Series.units(_paired(task, "plasticc_measurements_boundary", donor, "all")))
    vector = _paired("lsst_tabular", "astronomy", "plasticc_context", "uncapped")
    original, added = adapter.Tabular.units(vector)
    assert original["comparison"]["additional_observations"] is False
    assert added["comparison"]["additional_observations"] is True
    assert added["source"] != original["source"]
    adapter.validate("lsst_tabular", added)
    with pytest.raises(ValueError, match="visit histories"):
        list(adapter.Tabular.units(_paired("lsst_tabular", "astronomy", "plasticc_variability_full", "all")))


@pytest.mark.parametrize("method", ["all", "uncapped", "capped"])
def test_internal_admission(monkeypatch, method):
    monkeypatch.setenv("KIRBY_JOB_MEMORY_GB", "1")
    opt = _paired("lsst_tabular", "band_stats", "index_periodogram", method)
    _, spec = adapter.Tabular.units(opt)
    adapter.validate("lsst_tabular", spec)
    rng = np.random.default_rng(0)
    samples = 80
    values = dict(X=rng.normal(size=(samples, 36, 6)), groups=np.arange(samples), digest=data.DIGEST,
                  y=np.tile([0, 1], samples // 2), ids=np.arange(samples).astype(str),
                  is_train=np.arange(samples) < 60)
    train, test = fold.indices(values, {"name": "archive"})
    factory = fold.FoldView(values, spec)
    a, b = factory(train, test, values["y"][train])
    x, z = augment.apply(values, spec, train, test, a, b, factory.evidence)
    measured = factory.evidence["augmentation"]
    admitted = sum(map(len, measured["selected"].values()))
    assert x.shape[1] == z.shape[1] == 54 + admitted - len(measured["removed"])
    assert set(measured["fit_ids"] + measured["validation_ids"]) == set(values["ids"][train])
    if method == "all":
        assert admitted == 18
    if method == "capped":
        assert x.shape[1] == 54
    if method != "capped":
        assert np.array_equal(x[:, :54], a) and np.array_equal(z[:, :54], b)
    read_result._checked_augmentation(values, spec, factory.evidence, train, test)
    if method == "all":
        values["y"][test] = 1 - values["y"][test]
        values["X"][test] *= 100
        again, _ = augment.apply(values, spec, train, test, a, b, factory.evidence)
        assert np.array_equal(x, again)
    factory.evidence["augmentation"]["fit_ids"][0] = values["ids"][test[0]]
    with pytest.raises(ValueError, match="internal"):
        read_result._checked_augmentation(values, spec, factory.evidence, train, test)


@pytest.mark.parametrize("method", ["uncapped", "capped"])
def test_selected_indices_apply_to_heldout_values(monkeypatch, method):
    """Identical brightness histograms with distinct temporal frequencies."""
    monkeypatch.setenv("KIRBY_JOB_MEMORY_GB", "1")
    opt = _paired("lsst_tabular", "band_stats", "index_periodogram", method)
    opt["augmentation_tests"][0]["admission"]["max_candidates"] = 3
    _, spec = adapter.Tabular.units(opt)
    y = np.tile([0, 1], 40)
    patterns = np.asarray([[1., 0., -1., 0.], [1., -1., 0., 0.]])
    x = np.tile(patterns[y, :, None], (1, 9, 6))
    values = dict(X=x, groups=np.arange(len(y)), digest=data.DIGEST, y=y,
                  ids=np.arange(len(y)).astype(str), is_train=np.arange(len(y)) < 60)
    tr, te = fold.indices(values, {"name": "archive"})

    def apply():
        factory = fold.FoldView(values, spec)
        a, b = factory(tr, te, values["y"][tr])
        assert (a[0] == a).all()
        train, held = augment.apply(values, spec, tr, te, a, b, factory.evidence)
        read_result._checked_augmentation(values, spec, factory.evidence, tr, te)
        measured = factory.evidence["augmentation"]
        chosen = measured["selected"]["index_periodogram"]
        removed = measured["removed"]
        assert 0 < len(chosen) <= 3
        assert len(removed) == (len(chosen) if method == "capped" else 0)
        for base, output, indices in ((a, train, tr), (b, held, te)):
            signal = values["X"][indices].transpose(0, 2, 1)
            spectrum = abs(np.fft.rfft(signal - signal.mean(-1, keepdims=True), axis=-1)) ** 2
            added = spectrum[..., 1:].reshape(len(indices), -1)[:, chosen]
            np.testing.assert_array_equal(output[:, :-len(chosen)], np.delete(base, removed, axis=1))
            np.testing.assert_array_equal(output[:, -len(chosen):], added.astype("f"))
        return train, held, chosen, removed

    before, original, chosen, removed = apply()
    values["y"][te] = 1 - values["y"][te]
    values["X"][te] *= np.arange(2, len(te) + 2)[:, None, None]
    again, changed, same, dropped = apply()
    np.testing.assert_array_equal(before, again)
    assert chosen == same and removed == dropped
    assert not np.array_equal(original[:, -len(chosen):], changed[:, -len(chosen):])


@pytest.mark.skipif(not os.environ.get("KIRBY_LSST_AUGMENTATION_CHECK"), reason="Explicit CPU worker check")
@pytest.mark.parametrize("case", ["lsst", "lsst_tabular", "cadence"])
def test_worker_pair(case, closed, capsys):
    source, _, root = closed
    settings = ledger.read_settings(source)
    task = "lsst" if case == "cadence" else case
    if case == "cadence":
        opt = _paired(task, "plasticc_measurements_boundary", "plasticc_cadence_boundary", "all",
                      series_model="QUANT")
        opt["augmentation_tests"][0]["admission"]["augmentation_budget"] = 24
    elif task == "lsst":
        opt = _paired(task, "raw", "excursions", "all", series_model=os.environ["KIRBY_LSST_PAIR_MODEL"])
    else:
        opt = _paired(task, "plasticc_variability_boundary", "plasticc_context", "uncapped")
    settings[model_sweep.STEP] = {task: opt}
    source = source.parent / "paired"
    settings["cache_dir"] = str(source / "cache")
    ledger.PapersLedger(source).init(dict(plan.sweep_rows(settings)), settings, pointer=False)
    units = model_sweep.units(task, settings)
    assert len(units) == 2
    roots, keys = [], []
    for number, (key, spec) in enumerate(units.items()):
        isolated = root.parent / ("after" if number else "before") / "isolated"
        isolated.parent.mkdir()
        details = _run_worker((source, {task: key}, isolated), task, capsys)
        checked = json.loads((isolated.parent / "checked.json").read_text())
        assert bool(number) == ("augmentation" in details)
        roots.append(isolated)
        keys.append(checked["unit"])
    result = read_result.paired(*roots, task, *keys)
    assert result["second_only"] - result["first_only"] == result["after"]["correct"] - result["before"]["correct"]
    assert sum(c["change"] for c in result["by_class"].values()) == result["second_only"] - result["first_only"]
    if case == "cadence":
        assert result["before"]["train_shape"] == [2459, 36, 38]
        assert result["after"]["train_shape"] == [2459, 36, 62]
    (root.parent / "pair.json").write_text(adapter.encoded(result))
    print(task, result["before"]["correct"], result["after"]["correct"], result["accuracy_change"],
          result["after"]["augmentation"])
    with pytest.raises(ValueError, match="Unmatched"):
        read_result.paired(*roots[::-1], task, *keys[::-1])
    details["augmentation"]["feature_names"].reverse()
    values = data.load(os.environ["KIRBY_LSST_DIR"])
    with pytest.raises(ValueError, match="augmentation features"):
        read_result._checked_details(values, spec, details, result["after"]["accuracy"])
