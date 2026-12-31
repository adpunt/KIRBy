"""Read-only BEANS inputs and explicit development splits."""
import csv
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re

import numpy as np

RATE = 250_000
MAX_SAMPLES = 5_464_911  # Longest released call. Verified against the original clip boundaries.
LABELS = (111, 210, 211, 215, 216, 220, 226, 228, 230, 231)
SOURCE = "earthspecies/beans@b278b1d96b3fb7ad4d14eb7453fc61ab071bc897"
REFERENCE = {
    "datasets.yml": "7015774a70ac70590b7e1f9771d3a3b53bc21cd7dc97e818bfdc31ee8b3a4f79",
    "data/file_hashes": "ce59076ac6f5eaf902c154262384607971c9c0a9926924f1efd9784c6aca7a01",
    "scripts/bats.py": "e87bb78cd021935518437dda818b0e892d643455656fbd4ca38b11485a967381",
    "scripts/evaluate.py": "cc4af6b09a15095db6fa076ee2cc9c8d9d812bd5e4fe45fc31d1968dc11ec695",
    "beans/metrics.py": "a341906f3476afaac08305319f70fea7adbb67074a6e6dddeccbdccdf53394ec",
    "beans/models.py": "7a2b22bdcffa0eabbd54be1466623e3cb626d62c5d416c9b5b02df2a7ee35054",
    "beans/datasets.py": "0d20fac50e15e5b1c32f85ed8f5afa8e6b6a68df2e9b7af3a38e6a1ba1679e06",
    "beans/torchvggish/__init__.py": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "beans/torchvggish/vggish_input.py": "fe6f5bb425302200d10370ab9efb8f5258bb9d327b8510705240a56ea4383a0c",
    "beans/torchvggish/vggish_params.py": "05f99ca736da6ad2550f76d5b66ebdcd7abee014af490c808cfdb3efc1979f88",
    "beans/torchvggish/mel_features.py": "266822df3117dc27a849d8e453d649f86760304878d00c64e4f843a5ec662b06",
}
CHECKSUMS = {
    "calls.csv": "49c902603772b2b5357bf9a0a83dbf86f92b118e39ba5896d76d326196d82faa",
    "annotations.csv": "9283626eff630c4aa9dcafe4c54dde12be1c7d6dcf0d0ac198341166c8a330d1",
    "prat_meta/Annotations.csv": "e53558a459c1ed5484ce57b24fb94c2b78fb3988aace6971aa6ade10dc7f3b24",
    "prat_meta/FileInfo.csv": "753529d166f8cbb6f900fa54d3d5122d1e47bae5d6be59669e37f33e4cc1ed34",
    "views/mfcc_grid.npy": "434766977072a37d3d36f0f118b0a3e61192885ebd37ae356144db80ef742375",
}


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def verify(root, filename):
    if checksum(root / filename) != CHECKSUMS[filename]:
        raise ValueError(f"Changed BEANS input or order in {filename}")


@dataclass
class Calls:
    root: Path
    ids: np.ndarray
    labels: np.ndarray
    groups: np.ndarray
    source: np.ndarray
    split: np.ndarray
    grid: np.ndarray
    times: np.ndarray

    def wave(self, index):
        from kirby.datasets.per_series_beans_bats import read_call
        x = read_call(self.ids[index], str(self.root))
        if x.ndim != 1 or not len(x) or not np.isfinite(x).all():
            raise ValueError(f"Invalid BEANS waveform {self.ids[index]}")
        clip(self, index, len(x))
        return x


def load():
    """Pin the unlabelled grid to the specific ordered calls verified against WAVs."""
    from kirby.datasets import per_series_beans_bats as bb
    from kirby.datasets.per_series import load_beans_bats
    import pandas as pd

    root = bb.beans_bats_dir().resolve()
    for name in ("calls.csv", "annotations.csv", "views/mfcc_grid.npy"):
        verify(root, name)
    calls = bb.load_calls()
    meta = pd.read_csv(root / "annotations.csv")
    data = load_beans_bats(mmap=True)
    ids = calls.file.to_numpy(dtype=str)
    grid, = data["reps"].values()
    if (len(set(ids)) != len(ids) or not np.array_equal(ids, meta["File Name"])
            or not np.array_equal(meta.Emitter, np.asarray(LABELS)[data["labels"]])
            or data["class_names"] != list(map(str, LABELS)) or grid.dtype != np.float32
            or not np.array_equal(calls.group_60s, data["groups"])
            or calls.groupby("source_recording").group_60s.nunique().max() != 1):
        raise ValueError("BEANS filename order, emitter coding, groups or grid changed")
    return Calls(root, ids, data["labels"], data["groups"], calls.source_recording.to_numpy(),
                 calls.split.to_numpy(), grid, calls.recording_time.to_numpy())


@dataclass(frozen=True)
class Clip:
    start: int
    end: int
    channel: int
    intervals: tuple


@lru_cache(maxsize=1)
def _clips(root):
    """BEANS uses zero-based annotation positions, not the original recording IDs."""
    import pandas as pd

    for name in ("prat_meta/Annotations.csv", "prat_meta/FileInfo.csv"):
        verify(root, name)
    ann = pd.read_csv(root / "prat_meta/Annotations.csv")
    calls = pd.read_csv(root / "calls.csv")
    lookup = set(calls.source_recording)
    info = {}
    with (root / "prat_meta/FileInfo.csv").open(newline="") as src:
        table = csv.reader(src)
        next(table)
        for fields in table:
            key = int(fields[0])
            if key in lookup:
                edges = [int(v) for v in fields[6:] if v.strip()]
                if len(edges) % 2 or key in info:
                    raise ValueError(f"Invalid voice intervals for recording {key}")
                info[key] = (int(fields[4]), fields[5], list(zip(edges[::2], edges[1::2])))
    output = {}
    indexed = ann.iloc[[int(Path(f).stem) for f in calls.file]]
    for call, row in zip(calls.itertuples(), indexed.to_dict("records")):
        channel, when, limits = info[call.source_recording]
        if (int(row["FileID"]) != call.source_recording or int(row["Emitter"]) != call.label
                or call.recording_time != when):
            raise ValueError(f"Invalid Prat join for {call.file}")
        start, end = int(row["Start sample"]), int(row["End sample"])
        voiced = tuple((max(left, start) - start, min(right, end) - start)
                       for left, right in limits if min(right, end) > max(left, start))
        output[call.file] = Clip(start, end, channel, voiced)
    return output


def clip(data, i, n=None):
    obj = _clips(data.root)[data.ids[i]]
    if n is not None and obj.end - obj.start != n:
        raise ValueError(f"Check original sample offsets for {data.ids[i]}")
    return obj


def groups_for(data, mode):
    if mode == "group_60s":
        return data.groups
    if mode not in ("microphone_10s", "microphone_60s", "microphone_day"):
        raise ValueError("Unknown BEANS recording grouping")
    seconds = {"microphone_10s": 10, "microphone_60s": 60, "microphone_day": 86400}[mode]
    ticks = data.times.astype("datetime64[s]").astype(np.int64) // seconds
    pairs = [(clip(data, i).channel, tick) for i, tick in enumerate(ticks)]
    return np.unique(pairs, axis=0, return_inverse=True)[1]


def membership(data, train, heldout):
    return digest([data.ids[train].tolist(), data.ids[heldout].tolist()])


def validate_partition(p):
    if p == {"name": "released_validation"}:
        return
    if not isinstance(p, dict):
        raise ValueError("Specify a BEANS validation split")
    if p.get("name") == "smoke":
        if p.keys() == {"name", "train_per_bat", "valid_per_bat"} and all(
                type(p[k]) is int and 0 < p[k] <= 10 for k in ("train_per_bat", "valid_per_bat")):
            return
    if p.get("name") == "grouped_validation" and p.keys() == {"name", "group", "fold", "sha256"}:
        if (type(p["fold"]) is int and p["fold"] >= 0
                and p["group"] in ("group_60s", "microphone_10s", "microphone_60s", "microphone_day")
                and isinstance(p["sha256"], str) and re.fullmatch("[0-9a-f]{64}", p["sha256"])):
            return
    raise ValueError("Supply explicit BEANS validation membership. Test calls are reserved.")


def partition(data, p):
    """A diagnostic fixture, source validation or an approved group-disjoint fold."""
    validate_partition(p)
    groups = groups_for(data, p.get("group", "group_60s"))
    if p["name"] == "grouped_validation":
        import os
        file = Path(os.environ["KIRBY_BEANS_FOLDS"]) / (p["sha256"] + ".json")
        if checksum(file) != p["sha256"]:
            raise ValueError("BEANS fold digest changed")
        obj = json.loads(file.read_text())
        if set(obj) != {"train", "valid", "group", "fold"} or any(obj[k] != p[k] for k in ("group", "fold")):
            raise ValueError("Wrong BEANS validation fold")
        index = {name: i for i, name in enumerate(data.ids)}
        tr, va = (np.array([index[name] for name in obj[k]], dtype=int) for k in ("train", "valid"))
    elif p["name"] == "smoke":
        taken = set()

        def choose(split, limit):
            result = []
            for y in range(len(LABELS)):
                count = 0
                for i in np.flatnonzero((data.split == split) & (data.labels == y)):
                    if groups[i] not in taken:
                        result.append(i)
                        taken.add(groups[i])
                        count += 1
                        if count == limit:
                            break
                if count != limit:
                    raise ValueError("Insufficient BEANS smoke groups")
            return np.asarray(result)
        tr = choose("train", p["train_per_bat"])
        va = choose("valid", p["valid_per_bat"])
    else:
        tr, va = (np.flatnonzero(data.split == name) for name in ("train", "valid"))
    both = np.r_[tr, va]
    if (not len(va) or len(np.unique(both)) != len(both)
            or len(np.unique(data.labels[tr])) != len(LABELS) or np.any(data.split[both] == "test")):
        raise ValueError("BEANS fit repeats calls, lacks training classes or uses a test call")
    if p["name"] != "released_validation" and (
            np.intersect1d(groups[tr], groups[va]).size
            or np.intersect1d(data.source[tr], data.source[va]).size):
        raise ValueError("Recording overlap in grouped BEANS split")
    return tr, va, groups
