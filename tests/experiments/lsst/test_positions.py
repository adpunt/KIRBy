"""Check the single-view adapters and combination of named LSST features."""
import json
import os

import numpy as np
import pytest

from . import adapter, data, fitted_grid, fold, observations, selected, views


def example_inputs(view):
    """Explicit unresolved settings for diagnostics only. Never part of the adapter."""
    source = views.source_view(view)
    if not source.get("requires"):
        return {}
    if source.get("fitted_grid"):
        return fitted_grid.diagnostic_inputs(source)
    if source.get("original_observations"):
        return observations.test_inputs(source)
    if source["name"] == "sfa_positions":
        return dict(window_size=12, word_length=8)
    if source["name"] == "catch22_plus":
        return dict(patch_lengths=[5] * 4 + [4] * 4)
    raise ValueError(f"Missing diagnostic inputs for {source['name']}")


def quant_id(models):
    """The constructor used by the F41 class order replay."""
    settings = {"trees (extra trees)": 50, "features per split": "sqrt",
                "interval depth": 4, "quantile divisor": 8}
    key, = (key for key, m in models.items() if m["name"] == "QUANT" and m["settings"] == settings)
    return key


def _specs(names, *, membership=None, model_id=None):
    models, catalogue = adapter.catalogue()
    vid = {v["name"]: k for k, v in catalogue.items()}
    kind, = {catalogue[vid[name]]["kind"] for name in names}
    if kind == "grid":
        cls, mid = adapter.Series, quant_id(models)
    else:
        cls = adapter.Tabular
        mid, = (key for key, m in models.items() if m["name"] == "rf")
    mid = model_id or mid
    options = dict(models=[dict(id=mid, inputs={}, seeds=[models[mid].get("seed", 42)])],
                   views=[dict(id=vid[name], inputs=example_inputs(catalogue[vid[name]]), seed=0)
                          for name in names],
                   splits=[membership or dict(name="archive")], preprocessing=["raw_float64"],
                   device="cpu", fit_limit_seconds=90)
    specs = list(cls.units(options))
    assert [spec["view"] for spec in specs] == names
    return specs


def test_all_pending_inputs_are_explicit():
    _, catalogue = adapter.catalogue()
    for kind in ("grid", "vector"):
        names = [v["name"] for v in catalogue.values() if v["kind"] == kind]
        specs = _specs(names)
        for spec in specs:
            view = spec["configuration"]["view"]
            assert not view.get("requires") and not views.source_view(view).get("requires")
            if "sequence" in view:
                original = views.source_view(view)
                assert original["kind"] == "grid"
                assert spec["comparison"]["input_coordinates"] == list(views.coordinates(original))
                assert spec["comparison"]["additional_observations"] == bool(original.get("original_observations"))
            width = views.estimated_width(view)
            assert width is None or width > 0


def _example():
    return dict(digest=data.DIGEST, ids=np.asarray(list("abcdef")),
                groups=np.arange(6), X=np.arange(6*36*6, dtype=float).reshape(6, 36, 6),
                is_train=np.arange(6) < 4, y=np.asarray([0, 1, 0, 1, 1, 0]))


def test_compatible_groups_only():
    sample = _example()
    raw, original, full, changed = _specs(["raw", "plasticc_measurements_boundary",
                                          "plasticc_measurements_full", "plasticc_gp_detected_boundary"])
    vector, other = _specs(["band_stats", "plasticc_variability_full"])
    with pytest.raises(ValueError, match="Different LSST task or fold"):
        selected.factories(sample, [raw, vector])
    for specs in ([original, full], [original, changed], [original, raw],
                  [vector, other], [raw, raw]):
        with pytest.raises(ValueError, match="Incompatible LSST|histories|Ambiguous"):
            selected.factories(sample, specs)
    with pytest.raises(ValueError, match="outside"):
        selected.materialise(sample, [raw], [1, 4], [5])
    with pytest.raises(ValueError, match="Duplicate"):
        selected.materialise(sample, [raw], [1, 1], [5])
    with pytest.raises(ValueError, match="archive identity"):
        selected.factories(dict(sample, digest="0"*64), [raw])
    builder = fold.FoldView(sample, raw)
    for invalid in ([-1, 2], [2, 2], [3., 4.], [6], []):
        with pytest.raises(ValueError, match="distinct"):
            builder(invalid, [5], [0, 0])
    with pytest.raises(ValueError, match="overlap"):
        builder([1, 2], [2, 5], [1, 0])
    abc = selected.materialise(sample, [raw], [3, 0], [5, 4])
    assert abc.heldout_ids == ("f", "e") and abc.train_ids == ("d", "a")
    for names in ([], ["raw__channel0"]*2, ["raw__channel9"]):
        with pytest.raises(ValueError):
            selected.select(abc, names)
    for donors in (["raw"], ["raw", "raw"], ["shape"]):
        with pytest.raises(ValueError, match="donor"):
            selected.select(abc, ["raw__channel0"], donors=donors)
    _, result = selected.select(abc, ["raw__channel3", "raw__channel0"])
    np.testing.assert_array_equal(result, sample["X"][[5, 4]][..., [3, 0]])


@pytest.mark.parametrize("heldout", [False, True])
def test_donor_cannot_silently_change_a_grid(heldout, monkeypatch):
    from kirby import hybrid

    sample = _example()
    inputs = selected.materialise(sample, _specs(["raw", "trend_grid"]), [3, 0], [5, 4])
    names = ["trend_grid__r.lin_resid", "raw__channel3", "trend_grid__g.lin_resid"]
    selected.select(inputs, names, donors=["raw"])
    values = inputs.heldout if heldout else inputs.train
    values["raw"][0, 3, 3] = -5e10
    original = selected.select(inputs, names)
    assert original[int(heldout)][0, 3, 1] == np.float32(values["raw"][0, 3, 3])
    for donor in ("raw", "trend_grid"):
        for result, expected in zip(selected.select(inputs, names, donors=[donor]), original):
            np.testing.assert_array_equal(result, expected)

    # Check that the diagnostic still catches the earlier vector clipping.
    apply = hybrid.apply_augmentation_selection
    monkeypatch.setattr(hybrid, "apply_augmentation_selection",
                        lambda *a: np.clip(apply(*a), -1e10, 1e10))
    with pytest.raises(ValueError, match="donor role changed"):
        selected.select(inputs, names, donors=["raw"])


def test_archive_pretraining_exposure():
    sample = _example()
    models, catalogue = adapter.catalogue()
    lookup = {v["name"]: v for v in catalogue.values()}
    forest = next(m for m in models.values() if m["name"] == "rf")
    model = models[quant_id(models)]
    for name in ("mantis", "mantis_grid", "moment", "moment_layer10", "moment_grid",
                 "nutime", "mantis_grid__tsf_set", "moment_grid__quant"):
        view = lookup[name]
        estimator = model if view["kind"] == "grid" else forest
        assert views.has_archive_exposure(view)
        assert not adapter.incompatible(estimator, view, "archive", "raw_float64")
        assert "checkpoint" in adapter.incompatible(estimator, view, "kirby", "raw_float64")
        spec, = _specs([name])
        with pytest.raises(ValueError, match="checkpoint pretraining"):
            fold.FoldView(sample, spec)([0, 1], [3], [0, 1])
    for name in ("mantisv2", "mantisplus", "raw", "trend_grid", "minirocket_grid__quant"):
        assert not views.has_archive_exposure(lookup[name])


@pytest.mark.parametrize("mask", ["curve", "position"])
def test_hc1_mask_geometry(mask):
    from aeon.classification.shapelet_based import ShapeletTransformClassifier

    y = np.arange(32) % 2
    value = (np.arange(32)[:, None] % 2 if mask == "curve" else np.arange(36)[None, :] > 0)
    x = np.broadcast_to(value, (32, 36)).astype(float)
    classifier = ShapeletTransformClassifier(
        n_shapelet_samples=20, max_shapelets=8, n_jobs=1, random_state=7)
    with pytest.raises(ValueError, match="All attributes in X contain the same value"):
        classifier.fit_predict(x[:, None, :], y)


def test_large_views_checked_before_loading(monkeypatch):
    from experiments import dataset_policy

    class Started(RuntimeError):
        pass

    def reject(*args, **kwargs):
        raise Started()

    monkeypatch.setattr(views, "transform", reject)
    limits = {}
    monkeypatch.setattr(dataset_policy, "transformation_settings", lambda *args, **kw: limits.copy())
    specs = _specs(["rocket_grid__tsf_set", "minirocket_grid__tsfresh_selected",
                    "shapelet_profiles__signatures", "mantis_grid__quant"])
    for spec in specs + _specs(["minirocket_grid"]):
        builder = fold.FoldView(_example(), spec)
        view = spec["configuration"]["view"]
        width = views.estimated_width(views.source_view(view))
        final = views.estimated_width(view) or 0
        if view.get("transformation") == "tsfresh_selected":
            complete = views.estimated_width(dict(name="tsfresh_all", settings={}))
            final = (complete or 0) // 6 * width
        size = 6 * max(width * 36, final) * 8
        limits["max_feature_matrix_gb"] = (size-1) / 2**30
        with pytest.raises(MemoryError, match="bytes"):
            builder([0, 1, 2, 3], [4, 5], [0, 1, 0, 1])
        assert builder.evidence["largest_prefit_matrix_bytes"] == size
        limits["max_feature_matrix_gb"] = size / 2**30
        with pytest.raises(Started):
            builder([0, 1, 2, 3], [4, 5], [0, 1, 0, 1])


@pytest.mark.skipif("KIRBY_LSST_DIR" not in os.environ, reason="Requires archive inputs")
def test_excursion_mask_on_archive():
    archive = data.load(os.environ["KIRBY_LSST_DIR"])
    tr, te = fold.indices(archive, {"name": "archive"})
    view = next(v for v in views.candidates() if v["name"] == "excursions")
    for method in adapter.PREPROCESSING:
        train, test, _ = fold.prepare(archive["X"][tr], archive["X"][te], method)
        a, b, names, _ = views.transform(view, train, archive["y"][tr], test, 0, "cpu")
        idx = names.index("excursions__u.same_sign_valid")
        for part in (a, b):
            assert (part[:, :2, idx] == 0).all() and (part[:, 2:, idx] == 1).all()
        if method.startswith("raw"):
            x = np.concatenate((train[:, :, 0], test[:, :, 0]))
            dev = np.median(abs(x - np.median(x, axis=1)[:, None]), axis=1)
            assert np.min(dev) > 0
            print(method, "minimum u median absolute deviation", np.min(dev))


def test_adapter_compatibility():
    models, catalogue = adapter.catalogue()
    model = next(m for m in models.values() if m["name"] == "HC1")
    grids = {v["name"]: v for v in catalogue.values() if v["kind"] == "grid"}
    for key, view in grids.items():
        why = adapter.incompatible(model, view, "archive", "raw_float64")
        if key in ("raw", "trend_grid", "shapelet_profiles", "mantis_grid",
                   "ts2vec_grid", "mantisplus_grid", "mantisv2_grid"):
            assert not why
        else:
            assert "constant distances" in why
    for prep in ("raw_float64", "raw_float32"):
        assert adapter.incompatible(model, grids["excursions"], "kirby", prep)
    for model in models.values():
        if model["name"] == "SVP-T":
            assert adapter.incompatible(model, grids["shapelet_profiles"], "archive", "raw_float64")
            assert not adapter.incompatible(model, grids["shape"], "archive", "raw_float64")
    m = models[quant_id(models)]
    assert adapter.incompatible(m, grids["plasticc_gp_boundary"], "archive", "train_mean_sd")
    assert not adapter.incompatible(m, grids["plasticc_gp_boundary"], "kirby", "raw_float64")


@pytest.mark.parametrize("kind", ["tsf_set", "quant", "signatures", "catch22", "tsfresh_all", "tsfresh_selected"])
@pytest.mark.skipif(os.getenv("KIRBY_LSST_CONVERSIONS") != "1", reason="Run as a bounded conversion check")
def test_conversions(kind, monkeypatch):
    monkeypatch.setenv("KIRBY_JOB_MEMORY_GB", "1")
    name = "trend_grid__" + kind
    spec, = _specs([name])
    # Make both classes easy to distinguish for the training-only tsfresh selection.
    tr = np.arange(40 if kind == "tsfresh_selected" else 4)
    te = np.arange(len(tr), len(tr)+2)
    rng = np.random.default_rng(17)
    y = np.arange(len(tr)+len(te)) % 2
    inputs = rng.normal(size=(len(y), 36, 6)) * (1.+50.*y[:, None, None])
    sample = dict(X=inputs, y=y, ids=np.arange(len(y)).astype(str), digest=data.DIGEST,
                  groups=np.arange(len(y)), is_train=np.arange(len(y)) < len(tr))
    f = fold.FoldView(sample, spec)
    a, b = f(tr, te, y[tr])
    channels = f.evidence["view"]["source_features"]
    names = f.evidence["feature_names"]
    assert len(names) == len(set(names)) == a.shape[1] == b.shape[1] > 0
    assert f.evidence["view"]["source_view"] == "trend_grid"
    assert len(channels) == 12 and all(n.startswith(name + "__") for n in names)
    assert any(channels[0] in n for n in names)
    print(kind, a.shape, b.shape, names[0], names[-1])
    if kind in ("tsfresh_all", "tsfresh_selected"):
        assert all(n.startswith(name + "__trend_grid__") for n in names)
        assert not any("__dim_" in n for n in names)
        if kind == "tsfresh_selected":
            assert len(names) < f.evidence["view"]["before_selection"]
    if kind == "quant":
        for k, band in enumerate("ugrizy"):
            x = inputs[:, :, k]
            residual = x - np.median(x, axis=1)[:, None]
            reference = np.quantile(residual, 0.125, axis=1) - residual.mean(axis=1)
            index = names.index(name + "__trend_grid__" + band + ".flat_resid_flux_0_0_36_q1_of_8_minus_mean")
            np.testing.assert_allclose(np.concatenate((a, b))[:, index], reference, rtol=2e-6, atol=2e-5)
