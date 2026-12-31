"""Verify the nine saved LSST testFold0 files and 30-resample summaries.

The source is https://www.timeseriesclassification.com/HC2.php . Save each
FullMultivariateResults/<method>/Predictions/LSST/testFold0.csv as
<method>-testFold0.csv alongside the two summaries and fold archive.
"""
import argparse
import csv
import hashlib
from io import TextIOWrapper
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from . import data
from .verify import metric_check


_B12 = {"Arsenal": "arsenal", "CIF": "cif-500", "DrCIF": "drcif-500",
        "DTW-D": "1nn-dtw", "ROCKET": "rocket"}


def _summary(path):
    with path.open() as stream:
        record, = (r for r in csv.DictReader(stream) if r["TESTACC"] == "LSST")
    return {key: float(v) for key, v in record.items() if key != "TESTACC"}


def verify(folder, archive, saved):
    dataset = data.load(archive)
    y = dataset["y"][~dataset["is_train"]]
    default = _summary(folder / "MTSC-SOTA-DefaultTrainTest.csv")
    mean = _summary(folder / "MTSC-SOTA-AverageOver30.csv")
    if default.keys() != mean.keys() or len(default) != 9:
        raise ValueError("Unexpected HC2 comparison")
    evidence = {}
    with ZipFile(folder / "MTSC-SummaryResults.zip") as folds:
        for name in sorted(default):
            file = f"MTSCSummaryResults/{name}_TESTFOLDS.csv"
            with TextIOWrapper(folds.open(file)) as stream:
                scores, = ([float(v) for v in r[1:] if v] for r in csv.reader(stream)
                           if r and r[0] == "LSST")
            if (len(scores) != 30 or scores[0] != default[name]
                    or abs(sum(scores)/30 - mean[name]) > 1e-14):
                raise ValueError(f"Conflicting {name} results")
            path = folder / (name + "-testFold0.csv")
            with path.open() as stream:
                lines = csv.reader(stream)
                header, params, stats = next(lines), next(lines), next(lines)
                classes = np.array([[float(r[0]), float(r[1])] for r in lines], dtype=np.float64)
            if (header[0] != "LSST" or header[2:4] != ["test", "0"]
                    or classes.shape != (len(y), 2) or not np.isfinite(classes).all()
                    or (classes != np.trunc(classes)).any()):
                raise ValueError(f"Invalid {path}")
            target, pred = classes.astype(int).T
            np.testing.assert_array_equal(target, y)
            accuracy = metric_check(y, pred)
            if accuracy != default[name] or accuracy != float(stats[0]):
                raise ValueError(f"Accuracy differs in {path}")
            item = dict(file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                        model=header[1], source_settings=params, accuracy=accuracy,
                        correct=int((pred == target).sum()), mean_30=mean[name],
                        fold_accuracies=scores)
            if name in _B12:
                other = np.load(saved / (_B12[name] + ".pred.npy"), allow_pickle=False)
                if other.shape != y.shape or not np.isin(other, data.LABELS).all():
                    raise ValueError(f"Unexpected benchmark predictions for {name}")
                item["differences_by_test_position"] = int((np.asarray(data.LABELS)[pred] != other).sum())
            evidence[name] = item
    return evidence


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("folder", "archive", "saved", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    records = verify(args.folder, args.archive, args.saved)
    with args.output.open("x") as out:
        json.dump(records, out, allow_nan=False, indent=2)
    for name, entry in records.items():
        print(name, entry["accuracy"], entry["correct"], entry["mean_30"],
              entry.get("differences_by_test_position"))
