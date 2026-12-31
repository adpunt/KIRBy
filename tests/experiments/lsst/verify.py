"""Verify the LSST archive, saved benchmark predictions and dated F41 results.

Run as tests.experiments.lsst.verify. No model is fitted or registered here.
"""

import argparse
from collections import Counter
import csv
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import resource
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import numpy as np

from . import models
from .data import LABELS, N_TRAIN, N_TEST, accuracy, load

b12, f41 = models._vectors(), models._series()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def check_loaders(root, data, scratch):
    """Compare file order, every observation and each decoded class."""
    from aeon.datasets import load_from_ts_file
    from kirby.datasets.per_series import load_lsst
    from kirby.find_best_hybrid import check_input_kind
    from .fold import indices, prepare

    x, mask = data["X"], data["is_train"]
    labels = np.asarray(data["labels"])[data["y"]]
    source = x.transpose(0, 2, 1)
    with patch.object(b12, "DATA_DIR", root):
        xtr, ytr, xte, yte = b12.load_split("default")
    archive = {}
    for split, use, xb, yb in (("TRAIN", mask, xtr, ytr), ("TEST", ~mask, xte, yte)):
        path = root / "raw" / "LSST" / f"LSST_{split}.ts"
        xa, ya = load_from_ts_file(str(path))
        np.testing.assert_array_equal(xa, xb)
        np.testing.assert_array_equal(xa, source[use])
        np.testing.assert_array_equal(ya, yb)
        np.testing.assert_array_equal(ya, labels[use])
        _require(np.array_equal(np.unique(ya), sorted(LABELS)), f"{split} class set")
        archive[split] = dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                              shape=list(xa.shape), zeros=int((xa == 0).sum()),
                              minimum=float(xa.min()), maximum=float(xa.max()),
                              class_counts=Counter(ya.tolist()),
                              max_archive_difference=float(abs(xa - source[use]).max()))

    with patch.dict(os.environ, KIRBY_BENCHMARKS_DIR=str(root.parent)):
        kirby = load_lsst()
    check_input_kind(kirby["input_kind"], kirby["reps"], kirby["labels"])
    np.testing.assert_array_equal(kirby["labels"], data["y"])
    np.testing.assert_array_equal(kirby["class_names"], data["labels"])
    np.testing.assert_array_equal(kirby["groups"], data["groups"])
    raw = kirby["reps"]["raw"]
    np.testing.assert_array_equal(raw, x.astype(np.float32))
    np.testing.assert_array_equal(raw == 0, x == 0)
    _require(not set(map(np.ndarray.tobytes, raw[mask])).intersection(
        map(np.ndarray.tobytes, raw[~mask])), "Identical train and test curves")

    # Exercise F41's cache writer in a private directory to test the coding
    # used by the fits. load_lsst alone still returns the source strings.
    with TemporaryDirectory(dir=scratch) as cache, patch.object(f41, "CACHE", Path(cache)), \
            patch.object(f41, "DATA_ROOT", root.parents[1]), patch.object(f41, "_DATA", {}):
        f41.prepare_dataset("lsst", None)
        xf, yf, mf = f41._get_data("lsst")
        tr, te = f41._get_split("lsst")
        adapter_train, adapter_test = indices(data, {"name": "archive"})
        np.testing.assert_array_equal(tr, adapter_train)
        np.testing.assert_array_equal(te, adapter_test)
        np.testing.assert_array_equal(mf, mask)
        np.testing.assert_array_equal(xf.transpose(0, 2, 1), raw)
        a, b, _ = prepare(x[adapter_train], x[adapter_test], "raw_float32")
        np.testing.assert_array_equal(a, xf[tr].transpose(0, 2, 1))
        np.testing.assert_array_equal(b, xf[te].transpose(0, 2, 1))
        np.testing.assert_array_equal(np.asarray(sorted(LABELS))[yf], labels)
        del xf
        f41._DATA.clear()
    error = abs(x - raw)
    i, step, channel = np.unravel_index(error.argmax(), x.shape)
    return dict(archive=archive, digest=data["digest"], labels=LABELS, f41_labels=sorted(LABELS),
                different_integer_codes=int((yf != data["y"]).sum()),
                numpy_bytes=x.nbytes, kirby_bytes=raw.nbytes,
                max_cast_difference=float(error.max()), sample=str(data["ids"][i]),
                channel=int(channel), step=int(step))


def metric_check(y, predicted):
    """Give three accuracy implementations the same labelled predictions.

    The one-hot encoding below tests class mapping. F41 saved no probabilities.
    """
    from kirby.find_best_hybrid import _resolve_metric
    from ..dataset_policy import DATASET_REGISTRY_DATA

    score = accuracy(y, predicted)
    for name in ("lsst", "lsst_tabular"):
        info = DATASET_REGISTRY_DATA[name]
        fn, lower = _resolve_metric(info.metric)
        _require(info.metric == "accuracy" and not lower and not info.lower_is_better, name)
        _require(fn(y, predicted) == score, f"{name} accuracy differs")
    y, predicted = np.asarray(y), np.asarray(predicted)
    to_f41 = np.argsort(np.argsort(LABELS))
    proba = np.eye(len(LABELS))[to_f41[predicted]]
    result = f41.classification_scores(to_f41[y], proba, len(LABELS))
    _require(result["accuracy"] == score, "F41 accuracy differs")
    return score


def saved_predictions(folder, data):
    """Re-score all saved source predictions in numeric class order."""
    mask = ~data["is_train"]
    y = data["y"][mask]
    names = np.asarray(LABELS)
    index = {label: i for i, label in enumerate(LABELS)}
    saved = {}
    for path in sorted(folder.glob("[!.]*.json")):
        meta = json.loads(path.read_text())
        expected = dict(classifier=path.stem, split="default", n_train=N_TRAIN, n_test=N_TEST,
                        random_state=0, aeon_version="1.3.0", result_status="ok", debug=False)
        _require(all(meta[k] == v for k, v in expected.items()), f"Benchmark settings in {path}")
        labels = np.load(path.with_suffix(".pred.npy"), allow_pickle=False)
        _require(labels.shape == (N_TEST,), f"Prediction count in {path}")
        p = np.asarray([index[v] for v in labels])
        np.testing.assert_array_equal(names[p], labels)
        score = metric_check(y, p)
        _require(score == meta["accuracy"] and (y == p).sum() == meta["n_correct"],
                 f"Saved accuracy differs in {path}")
        saved[path.stem] = dict(file=str(path), accuracy=score, n_correct=meta["n_correct"],
                                seconds=meta["seconds"], prediction_sha256=hashlib.sha256(
                                    path.with_suffix(".pred.npy").read_bytes()).hexdigest())
    _require(saved and set(saved) == {p.name[:-len(".pred.npy")] for p in folder.glob("[!.]*.pred.npy")},
             "Missing benchmark predictions or scores")
    return saved


def published_accuracies(source):
    """Retain the Multiverse summary and both resample-0 files separately."""
    def lsst(path):
        with path.open() as stream:
            header, *values = csv.reader(stream)
        result, = (v for v in values if v[0] == "LSST")
        return {k.lower(): float(v) for k, v in zip(header[1:], result[1:])}

    directory = source / "results/multiverse"
    summary = lsst(directory / "accuracy_mean.csv")
    individual = {p.parent.name.lower(): lsst(p)["0"]
                  for p in directory.glob("*/[!.]*_accuracy.csv")}
    early = lsst(source / "temp-results/acc/FreshPRINCE_accuracy.csv")["0"]
    _require(early == summary["freshprince"], "Multiverse FreshPRINCE summary changed")
    return dict(summary=summary, individual=individual, earlier_freshprince=early)


def check_svpt(folder, data):
    """Compare the authors' converted LSST curves and class indices in file order."""
    result = {}
    for split, mask in (("train", data["is_train"]), ("test", ~data["is_train"])):
        flux, target = [folder / f"{name}_{split}.npy" for name in ("X", "y")]
        x = np.load(flux, allow_pickle=False)
        y = np.load(target, allow_pickle=False)
        raw = data["X"][mask]
        _require(x.dtype == np.float64 and x.shape == raw.shape, str(flux))
        _require(y.dtype == np.uint8 and y.shape == (len(x), 1), str(target))
        np.testing.assert_array_equal(y[:, 0], data["y"][mask])
        np.testing.assert_array_equal(x.astype(np.float32), raw.astype(np.float32))
        np.testing.assert_array_equal(x == 0, raw == 0)
        result[split] = dict(
            shape=list(x.shape), max_absolute_difference=float(np.abs(x - raw).max()),
            different_values=int((x != raw).sum()), zeros=int((x == 0).sum()),
            class_order=LABELS, grouped_by_class=bool((y[1:] >= y[:-1]).all()),
            sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in (flux, target)})
    return result


def check_svpt_shapes(folder, data):
    """Check every released window against the same curve in the archive.

    Use known windows as centres to test the adapter's position encoding on
    selected examples. The authors' fitted cluster centres are unavailable.
    """
    import torch
    from . import svp

    settings = svp.candidate()["settings"]
    widths = settings["windows"]
    counts = svp.counts(6, settings["centers"])
    lengths = np.tile(np.repeat(widths, counts), 6)
    channels = np.repeat(np.arange(6), sum(counts))
    result = {}
    for split, mask in (("train", data["is_train"]), ("test", ~data["is_train"])):
        path = folder / f"{split}.npz"
        raw = data["X"][mask].astype(np.float32)
        with np.load(path, allow_pickle=False) as source:
            shapes, positions = source["arr_0"], source["arr_1"]
        _require(shapes.dtype == positions.dtype == np.float32 and
                 shapes.shape == (len(raw), len(lengths), max(widths)) and
                 positions.shape == (len(raw), len(lengths), 4), f"SVP-T geometry in {path}")
        steps = np.arange(max(widths))
        for start in range(0, len(raw), 32):
            block = slice(start, start + 32)
            p = positions[block]
            np.testing.assert_array_equal(p, p.astype(int))
            a, b = p[:, :, 1].astype(int), p[:, :, 2].astype(int)
            _require((p[:, :, 0] == 36).all() and (a >= 0).all() and (b < 36).all()
                     and (b - a + 1 == lengths).all() and (p[:, :, 3] == channels).all(),
                     f"SVP-T window bounds in {path}")
            index = a[:, :, None] + steps
            original = raw[block][np.arange(len(p))[:, None, None], index.clip(max=35),
                                  channels[:, None]]
            original[:, steps >= lengths[:, None]] = 0
            np.testing.assert_array_equal(shapes[block], original)
        examples = sorted({0, len(raw) - 1, *np.flatnonzero((raw == 0).all(1).any(1)).tolist()})
        for i in examples:
            centers = []
            offset = 0
            for _ in range(6):
                for size, count in zip(widths, counts):
                    centers.append(torch.from_numpy(shapes[i, offset:offset + count, :size]).double())
                    offset += count
            values, encoded = svp._extract(torch.from_numpy(raw[i:i + 1]), centers, widths)
            expected = positions[i, :, 1:] / np.asarray([36, 36, 5], dtype=np.float32)
            np.testing.assert_array_equal(values[0].numpy(), shapes[i])
            np.testing.assert_array_equal(encoded[0].numpy(), expected)
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        result[split] = dict(path=str(path), sha256=digest, shape=list(shapes.shape),
                             position_shape=list(positions.shape), windows=len(shapes) * len(lengths),
                             replay_ids=data["ids"][mask][examples].tolist())
        del shapes, positions
    return result


def check_plasticc(folder, data, *, compare_rounding=False):
    """Test whether resampling the public training flux recovers the archive.

    The single UEA curve with three all-zero channels suggests a boundary
    after seven observations of object 64576696, at line 1048576 including
    the header. Match objects using flux alone, then check original classes.
    """
    from itertools import permutations

    import pandas as pd
    from scipy.signal import resample_poly
    from scipy.spatial import cKDTree

    def read(name, digest, fields):
        path = folder / f"plasticc_train_{name}.csv.gz"
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == digest,
                 f"Unexpected public training file {path}")
        return pd.read_csv(path, usecols=fields)

    metadata = read("metadata", "58b008e50426e12aae6a0b9df4d0901bf63e7f9a0da579011988c628a63f23d4",
                    ["object_id", "target"]).set_index("object_id")
    observations = read("lightcurves", "1c49a9df7e11a96f774b3d111741ea081321a72a169e311600a7e5ecba0424d3",
                        ["object_id", "passband", "flux", "mjd"])

    def five_digits(x):
        return np.fromiter((float(format(v, ".5g")) for v in x.flat), float,
                           count=x.size).reshape(x.shape)

    def curves(source, preprocess=None):
        ids, inverse = np.unique(source.object_id, return_inverse=True)
        which = inverse * 6 + source.passband.to_numpy()
        order = which.argsort(kind="stable")
        flux = source.flux.to_numpy()[order]
        dates = source.mjd.to_numpy()[order]
        _require(not ((np.diff(dates) < 0) & (np.diff(which[order]) == 0)).any(),
                 "Observation times decrease within a passband")
        sizes = np.bincount(which, minlength=len(ids) * 6)
        offsets = sizes.cumsum() - sizes
        samples = np.zeros((len(sizes), 36))
        direct = np.zeros_like(samples)
        for size in np.unique(sizes[sizes > 0]):
            idx = np.flatnonzero(sizes == size)
            values = flux[offsets[idx, None] + np.arange(size)]
            direct[idx, :min(size, 36)] = values[:, :36]
            if preprocess is not None:
                values = preprocess(values)
            samples[idx] = resample_poly(values, 36, int(size), axis=1)
        return ids, sizes.reshape(-1, 6), samples.reshape(-1, 6, 36), direct.reshape(-1, 6, 36)

    def profile(curves):
        # Sorting each set of six values removes all channel order information.
        stats = (curves.mean(-1), curves.std(-1), curves[:, :, :6].mean(-1))
        return np.arcsinh(np.concatenate([np.sort(a, axis=1) for a in stats], axis=1))

    reference = np.ascontiguousarray(data["X"].transpose(0, 2, 1))
    query = profile(reference)
    targets = np.asarray(data["labels"], dtype=int)[data["y"]]

    def match_flux(ids, x):
        distance, nearest = cKDTree(profile(x)).query(query, k=2)
        index = nearest[:, 0]
        margin = distance[:, 1] - distance[:, 0]
        wrong = metadata.loc[ids[index], "target"].to_numpy() != targets
        return index, dict(
            matched_distinct_objects=int(len(np.unique(index))),
            class_mismatches=int(wrong.sum()), max_distance=float(distance[:, 0].max()),
            min_second_distance=float(distance[:, 1].min()), min_margin=float(margin.min()),
            closest_pair=data["ids"][margin.argmin()].item(),
            ambiguous=int((margin <= 0).sum()))

    all_ids, all_sizes, full, _ = curves(observations)
    full_match, complete = match_flux(all_ids, full)
    complete["first_36_possible"] = int((all_sizes.min(1) >= 36).sum())
    norm = np.maximum(1., np.sqrt(np.mean(reference ** 2, axis=(1, 2))))
    full_error = np.sqrt(np.mean((full[full_match] - reference) ** 2, axis=(1, 2))) / norm
    worst = int(full_error.argmax())
    complete.update(worst_id=str(data["ids"][worst]), worst_error=float(full_error[worst]),
                    second_worst_error=float(np.partition(full_error, -2)[-2]),
                    different_values=int((five_digits(full[full_match]) != reference).sum()))
    prefix = observations.iloc[:1048575]
    ids, sizes, candidate, direct = curves(prefix, five_digits)
    n = len(ids)
    _require(n == len(reference) and ids[-1] == 64576696, "Unexpected PLAsTiCC object order")
    shortened = five_digits(candidate)
    # LSST_TRAIN.arff and LSST_TEST.arff retain at most six decimal places.
    printed = np.round(shortened, decimals=6)
    match, evidence = match_flux(ids, printed)
    printed = printed[match]
    costs = np.array([[np.count_nonzero(printed[:, i] != reference[:, j])
                       for j in range(6)] for i in range(6)])
    alternatives = sorted((int(costs[np.arange(6), p].sum()), p)
                          for p in permutations(range(6)))
    different = printed != reference
    error = np.abs(printed - reference)
    i, channel, step = map(int, np.unravel_index(error.argmax(), error.shape))
    count = sizes[match]
    predicted_ids = ids[match]
    changed = all_ids[full_match] != predicted_ids
    final_lines = np.flatnonzero(observations.object_id.to_numpy() == ids[-1]) + 2
    if compare_rounding:
        # Keep the flux-only assignments and channel order fixed in every comparison.
        evidence["precision"] = _compare_precision(
            lambda convert: curves(prefix, convert)[2][match],
            candidate[match], five_digits, reference, data["ids"])
    return dict(
        **evidence, all_observations=complete,
        different_full_matches=int(changed.sum()), changed_indices=np.flatnonzero(changed).tolist(),
        source_objects=len(metadata), observations=len(observations),
        prefix_observations=len(prefix), prefix_objects=n,
        best_orders=alternatives[:2], order_costs=costs.tolist(),
        five_digit_differences=int((shortened[match] != reference).sum()),
        different_values=int(different.sum()),
        different_curves=int(different.any((1, 2)).sum()),
        max_normalised_rms=float((np.sqrt(np.mean(error ** 2, axis=(1, 2))) / norm).max()),
        max_absolute_difference=float(error.max()),
        max_error_location=dict(sample=str(data["ids"][i]), channel=channel, step=step,
                                archive=float(reference[i, channel, step]),
                                reconstructed=float(printed[i, channel, step])),
        mismatch_per_channel=different.sum((0, 2)).tolist(),
        first_36_possible=int((count.min(1) >= 36).sum()),
        first_36_equal=int((direct[match] == reference).all((1, 2)).sum()),
        missing_channel_mismatch=int(((count == 0) != (reference == 0).all(2)).sum()),
        final_object_total=int(len(final_lines)),
        final_object_csv_lines=[int(final_lines[0]), int(final_lines[-1])],
        final_object_full_counts=all_sizes[np.searchsorted(all_ids, ids[-1])].tolist(),
        final_object_indices=np.flatnonzero(match == n - 1).tolist(),
        sample_ids=data["ids"].tolist(), suggested_object_ids=predicted_ids.tolist(),
        observations_per_channel=count.tolist(), mismatch_per_curve=different.sum((1, 2)).tolist())


def _compare_precision(resample, baseline, five_digits, reference, sample_ids):
    """Separate rounding before the filter, after it and in the printed file."""
    from decimal import Context, Decimal, ROUND_HALF_EVEN, ROUND_HALF_UP

    def digits(x, kind):
        if kind == "binary_even":
            return five_digits(x)
        policy = ROUND_HALF_UP if kind.endswith("away") else ROUND_HALF_EVEN
        context = Context(prec=5, rounding=policy)
        if kind == "binary_away":
            convert = context.create_decimal_from_float
        else:
            convert = lambda v: context.create_decimal(str(v))
        return np.fromiter((float(convert(float(v))) for v in x.flat), float,
                           count=x.size).reshape(x.shape)

    def printed(x, kind):
        if kind == "numpy":
            return np.round(x, decimals=6)
        policy = ROUND_HALF_UP if kind.endswith("away") else ROUND_HALF_EVEN
        precision = Decimal("0.000001")
        convert = Decimal.from_float if kind.startswith("binary") else lambda v: Decimal(str(v))
        # At five significant digits, only smaller numbers can have a seventh
        # digit after the decimal point.
        small = np.abs(x) < 0.01
        result = x.copy()
        result[small] = [float(convert(float(v)).quantize(precision, rounding=policy))
                         for v in x[small]]
        return result

    kinds = ("binary_even", "decimal_even", "decimal_away", "binary_away")
    results, best, residuals = [], reference.size + 1, []
    for before in kinds:
        filtered = baseline if before == "binary_even" else resample(lambda x: digits(x, before))
        for after in kinds:
            reduced = digits(filtered, after)
            for final in ("numpy", *kinds):
                values = printed(reduced, final)
                different = values != reference
                total = int(different.sum())
                results.append(dict(before=before, after=after, final=final, different=total,
                                    curves=int(different.any((1, 2)).sum()),
                                    maximum=float(np.abs(values - reference).max())))
                if total < best:
                    best = total
                    residuals = [dict(sample=str(sample_ids[i]), channel=int(c), step=int(s),
                                      filtered=float(filtered[i, c, s]), reduced=float(reduced[i, c, s]),
                                      printed=float(values[i, c, s]), archive=float(reference[i, c, s]))
                                 for i, c, s in np.argwhere(different)]
    return dict(comparisons=results, best=best, residuals=residuals)


# Zenodo record 7439022. These are fixed test predictions from published
# weights. Neither a fit nor a search can use the held-out accuracy.
_POPNAS = (
    ("preliminary", "Softmax_c13", "0.721", "c5d559b0961531f1f263e7c27f5d9459fef1bf146892cb194ba743ee1c85d3d6"),
    ("extended", "Softmax_c10", "0.723", "87be639d903a449bde2ec2da01d6594996f29d9aea84e02afa2fbe836630af52"),
)


def popnas_predictions(folder, data):
    """Re-score the two POPNASv3 classifiers on the original archive test set."""
    import onnx
    import onnxruntime as runtime
    from .model_predict import _classes

    options = runtime.SessionOptions()
    options.log_severity_level = 3
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    train = data["X"][data["is_train"]]
    test = data["X"][~data["is_train"]].astype(np.float32)
    target = data["y"][~data["is_train"]]
    checks = {}
    for name, output, printed, digest in _POPNAS:
        path = folder / f"{name}.trained.onnx"
        payload = path.read_bytes()
        _require(hashlib.sha256(payload).hexdigest() == digest, f"POPNASv3 changed at {path}")
        graph = onnx.load_model_from_string(payload).graph
        stats = [onnx.numpy_helper.to_array(t) for t in graph.initializer
                 if t.name == graph.node[0].input[1]]
        mean, = stats
        scale, = (onnx.numpy_helper.to_array(t) for t in graph.initializer
                  if t.name == graph.node[1].input[1])
        _require([n.op_type for n in graph.node[:2]] == ["Sub", "Mul"],
                 f"Expected embedded scaling in {name}")
        start = time.monotonic()
        session = runtime.InferenceSession(payload, options, providers=["CPUExecutionProvider"])
        # The authors' scripts/read_onnx.py takes output index 1. Their test
        # generator batches by dataset.batch_size (128 in both run.json files).
        _require(session.get_outputs()[1].name == output, f"Unexpected output for {name}")
        proba = np.concatenate([session.run([output], {"input_1": test[i:i + 128]})[0]
                                for i in range(0, len(test), 128)])
        seconds = time.monotonic() - start
        p = _classes(proba, np.arange(len(LABELS)), len(test))
        score = metric_check(target, p)
        checks[name] = dict(file=str(path), sha256=digest, output=output, seconds=seconds,
                            published=printed, accuracy=score, correct=int((p == target).sum()),
                            predictions=p.tolist(), agrees_at_printed_precision=f"{score:.3f}" == printed,
                            max_mean_difference=float(abs(mean - train.mean((0, 1))).max()),
                            max_sd_difference=float(abs(1. / scale - train.std((0, 1))).max()))
        print(name, output, score, checks[name]["correct"], seconds, flush=True)
    return checks


def _number(x):
    return type(x) in (float, int) and math.isfinite(x) and x >= 0


def _status(record):
    """A score on a timed-out attempt cannot stand in for a complete fit."""
    if any(record.get(k) for k in ("smoke", "timing_run", "crash_check", "diagnostic")):
        return "diagnostic"
    if record.get("status") != "ok":
        return record.get("status") or "incomplete"
    if (record.get("split") != "published" or record.get("dataset") != "lsst"
            or record.get("shape") != [N_TRAIN + N_TEST, 6, 36]
            or record.get("n_train") != N_TRAIN or record.get("n_test") != N_TEST
            or record.get("n_classes") != len(LABELS)):
        return "input_mismatch"
    if record["model"] == "Transformer" and record.get("input_scaling") != (
            "training-set mean and SD per feature (Zerveas 2021)"):
        return "unverified_scaling"
    if not isinstance(record.get("scores"), dict):
        return "incomplete"
    score = record["scores"].get("accuracy")
    if (not _number(score) or score > 1 or not _number(record.get("fit_seconds"))
            or not _number(record.get("predict_seconds")) or not _number(record.get("time_box_s"))
            or record["fit_seconds"] > record["time_box_s"]):
        return "incomplete"
    try:
        settings = f41._jsonable(f41.resolve(record["model"], record["config"]))
    except (AttributeError, KeyError, TypeError):
        return "settings_mismatch"
    if (record.get("seed") != f41.SEED or record.get("values") != settings
            or record.get("config_id") != f41.config_id(record["config"])
            or record.get("family") != f41.MODELS[record["model"]]["family"]):
        return "settings_mismatch"
    if record["family"] == "network":
        members = settings.get("networks in ensemble", 1)
        if (record.get("epochs_set") != settings.get("epochs")
                or record.get("epochs_run") != [settings.get("epochs")] * members):
            return "incomplete"
    if record["family"] == "interval" and record.get("trees_total") != (
            settings.get("trees") or settings.get("trees (extra trees)")):
        return "settings_mismatch"
    return "scored"


def production_records(folder):
    """Return the latest valid record and the latest attempt separately."""
    valid, latest = {}, {}
    counts = Counter()
    for path in sorted(folder.glob("scores_lsst_*.jsonl")):
        if {"verify", "timing", "smoke", "crash", "diagnostic"} & set(path.stem.split("_")):
            continue
        with path.open() as stream:
            for position, line in enumerate(stream, 1):
                try:
                    record = json.loads(line)
                except ValueError:
                    counts["unreadable"] += 1
                    continue
                if not isinstance(record, dict) or not all(
                        isinstance(record.get(k), str) for k in ("model", "config_id", "time")):
                    counts["unreadable"] += 1
                    continue
                if record.get("dataset") != "lsst" or record.get("split") != "published":
                    continue
                status = _status(record)
                counts[status] += 1
                if status == "diagnostic":
                    continue
                key = record["model"], record["config_id"]
                evidence = dict(path=str(path), position=position, time=record["time"], status=status)
                if key not in latest or evidence["time"] >= latest[key]["time"]:
                    latest[key] = evidence
                if status == "scored" and (key not in valid or evidence["time"] >= valid[key]["time"]):
                    valid[key] = dict(evidence, record=record)
    return valid, latest, counts


def verify_snapshot(folder, snapshot):
    """Reconcile each configuration with its original attempt and the dated CSV."""
    valid, latest, counts = production_records(folder)
    expected = {(name, f41.config_id(cfg)) for name, spec in f41.MODELS.items()
                for cfg in f41.expand(spec["rows"], "cross")}
    with snapshot.open() as stream:
        entries = [r for r in csv.DictReader(stream) if r["dataset"] == "lsst"]
    keys = {(r["model"], r["configuration"]) for r in entries}
    _require(len(entries) == len(keys) and keys == expected and latest.keys() <= expected,
             "Configuration list differs from the LSST snapshot")
    evidence = []
    for entry in entries:
        key = entry["model"], entry["configuration"]
        last = latest.get(key, {"status": "missing"})
        status = "scored" if key in valid else last["status"]
        _require(status == entry["status"], f"F41 status differs for {key}")
        item = dict(model=key[0], configuration=json.loads(key[1]), status=status, latest=last)
        if status == "scored":
            selected = valid[key]
            r = selected["record"]
            _require(entry["metric"] == "accuracy" and float(entry["score"]) == r["scores"]["accuracy"]
                     and entry["time"] == selected["time"] and entry["file"] == Path(selected["path"]).name
                     and json.loads(entry["settings"]) == r["values"], f"F41 evidence differs for {key}")
            item.update(selected=selected, metric="scores.accuracy")
        evidence.append(item)
    return dict(attempts=counts, configurations=Counter(i["status"] for i in evidence), entries=evidence)


def match_candidates(entries):
    """Locate the corresponding proposed model and view, without claiming a score match."""
    from kirby.timeseries.transform_per_series import PER_SERIES_TRANSFORMATIONS
    from .adapter import catalogue, incompatible

    models, views = catalogue()
    raw, = (k for k, v in views.items() if v["name"] == "raw")
    rf, = (k for k, m in models.items() if m["name"] == "rf" and m["kind"] == "vector")
    _require(models[rf]["settings"] == {"n_estimators": 100, "max_features": "sqrt"},
             "Random forest settings differ from F41")
    mapped = {}
    for mid, model in models.items():
        config = model.get("f41_config")
        if model["kind"] != "grid" or config is None:
            continue
        key = model["name"], f41.config_id(config)
        values = f41._jsonable(f41.resolve(model["name"], config))
        _require(all(model["settings"].get(k) == v for k, v in values.items())
                 and key not in mapped, f"Ambiguous F41 settings for {key}")
        mapped[key] = mid, raw
    transforms = {name: spec["fixed"]["transform"] for name, spec in f41.MODELS.items()
                  if spec["family"] == "transform"}
    _require(set(transforms.values()) == set(PER_SERIES_TRANSFORMATIONS), "F41 transformation names")
    for name, kind in transforms.items():
        vid, = (k for k, v in views.items() if v["name"] == kind)
        mapped[(name, f41.config_id({}))] = rf, vid
    _require(len(mapped) == len(entries), "Missing model or transformation")
    for item in entries:
        mid, vid = mapped[(item["model"], f41.config_id(item["configuration"]))]
        view, model = views[vid], models[mid]
        _require(incompatible(model, view, "archive", "raw_float32") is None, item["model"])
        item["candidate"] = dict(model_id=mid, view_id=vid, model=model["name"], view=view["name"],
                                 view_settings=view["settings"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "f41", "snapshot", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, help="Optional folder of published POPNASv3 ONNX files")
    parser.add_argument("--svpt", type=Path, help="Optional raw/LSST folder from the SVP-T data.zip")
    parser.add_argument("--svpt-shapes", type=Path, help="Optional preprocess/LSST folder from SVP-T")
    parser.add_argument("--plasticc", type=Path, help="Optional PLAsTiCC public training files")
    parser.add_argument("--compare-rounding", action="store_true",
                        help="Test decimal rounding with PLAsTiCC matches held fixed")
    args = parser.parse_args()
    if args.compare_rounding and not args.plasticc:
        parser.error("--compare-rounding requires --plasticc")
    start = time.monotonic()
    data = load(args.root)
    inputs = check_loaders(args.root, data, args.output.parent)
    saved = saved_predictions(args.root.parent / "results/b12_lsst_published", data)
    source = published_accuracies(args.root / "source/multiverse")
    f41_results = verify_snapshot(args.f41, args.snapshot)
    match_candidates(f41_results["entries"])
    popnas = popnas_predictions(args.checkpoints, data) if args.checkpoints else None
    svpt = check_svpt(args.svpt, data) if args.svpt else None
    svpt_shapes = check_svpt_shapes(args.svpt_shapes, data) if args.svpt_shapes else None
    plasticc = (check_plasticc(args.plasticc, data, compare_rounding=args.compare_rounding)
                if args.plasticc else None)
    packages = ["aeon", "scikit-learn", "numpy"] + (["onnx", "onnxruntime"] if popnas else [])
    if plasticc:
        packages += ["pandas", "scipy"]
    if svpt_shapes:
        packages.append("torch")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    evidence = dict(inputs=inputs, saved=saved, multiverse=source, f41=f41_results,
                    popnas=popnas, svpt=svpt, svpt_shapes=svpt_shapes, plasticc=plasticc,
                    sample_ids=data["ids"][~data["is_train"]].tolist(),
                    target=data["y"][~data["is_train"]].tolist(),
                    command=sys.argv, python=sys.executable, platform=platform.platform(),
                    versions={p: version(p) for p in packages}, seconds=time.monotonic() - start,
                    peak_bytes=peak if sys.platform == "darwin" else peak * 1024)
    with args.output.open("x") as stream:
        json.dump(evidence, stream, allow_nan=False)
    print("Archive differences", [a["max_archive_difference"] for a in inputs["archive"].values()],
          "saved classifications", len(saved), f41_results["attempts"], f41_results["configurations"],
          evidence["seconds"], evidence["peak_bytes"])


if __name__ == "__main__":
    main()
