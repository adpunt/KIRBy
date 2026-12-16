"""Write down which feature of each representation a blueprint rebuild took,
and read it back.

A per-fold search stores a blueprint: the representation names, the allocation
method, the importance method, the budget, the internal evaluator and the rest
of the settings. It does NOT store which feature of each representation the
winning configuration took. Those indices live only in
`FittedResult.selected_indices`, which `find_best_hybrid` fills only when
`return_fitted=True`, and `tests/experiments/_shared.search_on_fold` never
passes that. So a rebuild has to produce the indices and write them down.

What `kirby.find_best_hybrid.apply_blueprint` returns as `feature_info` is that
set of indices. This module serialises it and restores it in the exact form
`kirby.hybrid.apply_feature_selection` expects, so the same features can later
be taken from a different set of molecules.

Format: a single `.npz`, written and read with `allow_pickle=False`.
  - `rep__<name>`  int64 indices into that representation, one entry per
    representation the blueprint's rebuild took features from, written in the
    order `feature_info` holds them (that order is the feature order of the
    matrix: `hybrid.py:5724-5726`).
  - `aug__<name>`  int64 indices into that donor, for a blueprint that admitted
    augmentation features. `apply_feature_selection` appends those after every
    base block.
  - `meta`         a 0-d unicode entry holding the JSON below.

`.npz` is used rather than JSON for the indices because it keeps the integer
arrays exactly, dtype included; JSON would hand back lists that every reader
would have to cast again.

The JSON under `meta` holds, in one place, everything needed to apply the
choice to other molecules and to audit it later:
  dataset, fold, n_outer_folds, seed, search_namespace, tier, aug_condition,
  condition_suffix, model, score_mean, score_metric, lower_is_better,
  blueprint (Blueprint.to_dict()), width, rep_order, aug_order,
  n_features_per_rep, n_features_per_aug, n_train_molecules, written_utc.

The same feature choice, flattened to one (representation name, feature index)
pair per feature, is what a saved network records so that loading it can refuse
a different set of features of the same width: `feature_pairs` builds that list,
`check_feature_pairs` compares two of them, and `CHECKPOINT_KEY` is the key the
pre-training scripts save it under.
"""
from __future__ import annotations

import datetime as _dt
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

FORMAT = 'kirby-feature-choice-1'

_REP_PREFIX = 'rep__'
_AUG_PREFIX = 'aug__'
_META_KEY = 'meta'

# The key a saved network carries its feature choice under. A pre-trained
# network's weights only mean anything on the features it was trained on, and
# those features are pairs of representation name and feature index, so the
# saved file holds that list of pairs in the feature order of the matrix.
# `kirby.models.pretrain_chembl_dnn.pretrain_one_rep` and
# `experiments.pretrain_rep.pretrain_rep_model_transfer.pretrain_dnn_on_matrix`
# both write this key; `kirby.models.dnn_pretrained.PretrainedDNNRegressor`
# reads it.
CHECKPOINT_KEY = 'feature_choice'


def _as_index_array(values, where: str) -> np.ndarray:
    """A 1-D int64 array of feature indices, or a raise naming `where`."""
    arr = np.asarray(values).ravel()
    if arr.size == 0:
        return np.empty(0, dtype=np.int64)
    if not np.issubdtype(arr.dtype, np.integer):
        rounded = np.rint(arr.astype(np.float64))
        if not np.allclose(arr.astype(np.float64), rounded):
            raise ValueError(
                f"{where}: the selected feature indices are not whole numbers "
                f"({arr.dtype}), so they cannot be written down exactly.")
        arr = rounded
    out = arr.astype(np.int64, copy=True)
    if out.min() < 0:
        raise ValueError(
            f"{where}: a selected feature index is negative ({out.min()}).")
    return out


def selected_index_arrays(feature_info: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """{representation name: int64 feature indices}, in feature_info's order.

    Entries of feature_info that are not a per-representation record — the
    allocation, the allocation baseline scores, the representation-count note,
    the augmentation record — carry no 'selected_indices' and are skipped, the
    same test apply_feature_selection makes (hybrid.py:5726).
    """
    out: Dict[str, np.ndarray] = {}
    for name, entry in feature_info.items():
        if name == 'augmentation_info':
            continue
        if not isinstance(entry, dict) or 'selected_indices' not in entry:
            continue
        out[name] = _as_index_array(entry['selected_indices'],
                                    f"representation {name!r}")
    return out


def augmentation_index_arrays(feature_info: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """{donor name: int64 feature indices} for the augmentation features the
    blueprint admitted, or an empty dict."""
    aug = feature_info.get('augmentation_info') or {}
    out: Dict[str, np.ndarray] = {}
    for name, entry in aug.items():
        if not isinstance(entry, dict) or 'selected_indices' not in entry:
            continue
        out[name] = _as_index_array(entry['selected_indices'],
                                    f"donor {name!r}")
    return out


def feature_choice_width(feature_info: Dict[str, Any]) -> int:
    """The number of features the stored choice takes: the sum of the index
    counts over every representation, plus the donors'."""
    reps = selected_index_arrays(feature_info)
    augs = augmentation_index_arrays(feature_info)
    return int(sum(len(v) for v in reps.values())
               + sum(len(v) for v in augs.values()))


def check_width(feature_info: Dict[str, Any], matrix_width: int,
                where: str = 'the rebuilt hybrid') -> int:
    """Raise unless `matrix_width` equals the sum of the index counts.

    A disagreement means the indices being written down do not describe the
    matrix the rebuild produced, so applying them to other molecules would give
    a different feature set under the same name.
    """
    reps = selected_index_arrays(feature_info)
    augs = augmentation_index_arrays(feature_info)
    total = int(sum(len(v) for v in reps.values())
                + sum(len(v) for v in augs.values()))
    if int(matrix_width) != total:
        per_rep = {k: int(len(v)) for k, v in reps.items()}
        per_aug = {k: int(len(v)) for k, v in augs.items()}
        raise ValueError(
            f"{where} is {int(matrix_width)} features wide but the stored "
            f"feature indices count {total}. Per representation {per_rep}; "
            f"per donor {per_aug or 'none'}. The indices do not describe this "
            f"matrix, so nothing is written.")
    return total


def feature_pairs(feature_info: Dict[str, Any]) -> List[Tuple[str, int]]:
    """[(representation name, feature index), ...] in the feature order of the
    matrix.

    One entry per feature of the hybrid: every representation's indices in the
    order `feature_info` holds them, then every donor's, which is the order
    `kirby.hybrid.apply_feature_selection` concatenates the blocks in
    (`hybrid.py:5861-5887`, donors appended after the base blocks).
    """
    pairs: List[Tuple[str, int]] = []
    for name, idx in selected_index_arrays(feature_info).items():
        pairs.extend((str(name), int(i)) for i in idx)
    for name, idx in augmentation_index_arrays(feature_info).items():
        pairs.extend((str(name), int(i)) for i in idx)
    return pairs


def one_representation_pairs(rep_name: str, width: int) -> List[Tuple[str, int]]:
    """The pairs for a matrix that is one whole representation, every feature
    of it in its own order: [(rep_name, 0), ..., (rep_name, width - 1)]."""
    return [(str(rep_name), int(i)) for i in range(int(width))]


def normalise_feature_pairs(value: Any,
                            where: str = 'the feature choice'
                            ) -> List[Tuple[str, int]]:
    """A list of (representation name, feature index) pairs, from either a
    `feature_info` dict or an already-built sequence of pairs.

    Raises naming `where` if an entry is not a name-and-index pair.
    """
    if value is None:
        raise ValueError(f"{where}: no feature choice was given.")
    if isinstance(value, dict):
        return feature_pairs(value)
    out: List[Tuple[str, int]] = []
    for position, entry in enumerate(value):
        if isinstance(entry, (str, bytes)) or not hasattr(entry, '__len__'):
            raise ValueError(
                f"{where}: entry {position} is {entry!r}, not a pair of "
                f"representation name and feature index.")
        if len(entry) != 2:
            raise ValueError(
                f"{where}: entry {position} holds {len(entry)} values, not a "
                f"pair of representation name and feature index.")
        name, index = entry[0], entry[1]
        out.append((str(name), int(index)))
    return out


def _names_in_order(pairs) -> List[str]:
    """The representation names, each once, in the order the features run."""
    seen: List[str] = []
    for name, _ in pairs:
        if name not in seen:
            seen.append(name)
    return seen


def _indices_of(pairs, name: str) -> List[int]:
    return [int(i) for n, i in pairs if n == name]


def _short(values, keep: int = 8) -> str:
    values = list(values)
    if len(values) <= keep:
        return str(values)
    return f"{values[:keep]} and {len(values) - keep} more"


def describe_feature_pair_difference(saved: Any, data: Any) -> Optional[str]:
    """None when the two feature choices are the same list of pairs in the same
    order, otherwise a sentence naming every way they differ.

    `saved` is what a network recorded, `data` is what the features handed to it
    are. Three kinds of difference are named separately: a representation one
    side has and the other does not, a different list of feature indices for a
    representation both sides carry, and the same features in a different order.
    """
    saved_pairs = normalise_feature_pairs(saved, 'the saved feature choice')
    data_pairs = normalise_feature_pairs(data, 'these features')
    if saved_pairs == data_pairs:
        return None

    saved_names = _names_in_order(saved_pairs)
    data_names = _names_in_order(data_pairs)
    problems: List[str] = []

    missing = [n for n in saved_names if n not in set(data_names)]
    if missing:
        problems.append(
            f"the network was trained on representation(s) {missing} that "
            f"these features do not carry (these features carry "
            f"{data_names})")
    extra = [n for n in data_names if n not in set(saved_names)]
    if extra:
        problems.append(
            f"these features carry representation(s) {extra} that the network "
            f"was not trained on (the network was trained on {saved_names})")

    for name in saved_names:
        if name not in set(data_names):
            continue
        saved_idx = _indices_of(saved_pairs, name)
        data_idx = _indices_of(data_pairs, name)
        if saved_idx == data_idx:
            continue
        if sorted(saved_idx) == sorted(data_idx):
            problems.append(
                f"representation {name!r} contributes the same "
                f"{len(saved_idx)} features in a different order: the network "
                f"was trained on indices {_short(saved_idx)}, these features "
                f"run {_short(data_idx)}")
            continue
        only_saved = sorted(set(saved_idx) - set(data_idx))
        only_data = sorted(set(data_idx) - set(saved_idx))
        problems.append(
            f"representation {name!r} has a different index list: the network "
            f"was trained on {len(saved_idx)} features, these features give "
            f"{len(data_idx)}; indices only the network has "
            f"{_short(only_saved) if only_saved else 'none'}, indices only "
            f"these features have "
            f"{_short(only_data) if only_data else 'none'}")

    if not problems:
        # Every representation and every index list agrees, so what is left is
        # the order the blocks run in.
        first = next(i for i, (s, d) in enumerate(zip(saved_pairs, data_pairs))
                     if s != d)
        problems.append(
            f"the same features in a different order: feature {first} of the "
            f"matrix is {data_pairs[first][0]!r} index "
            f"{data_pairs[first][1]}, and the network was trained with "
            f"{saved_pairs[first][0]!r} index {saved_pairs[first][1]} there")

    return '; '.join(problems)


def check_feature_pairs(saved: Any, data: Any,
                        where: str = 'the pre-trained network') -> None:
    """Raise unless the features given match the ones the network recorded."""
    difference = describe_feature_pair_difference(saved, data)
    if difference is None:
        return
    saved_pairs = normalise_feature_pairs(saved, 'the saved feature choice')
    data_pairs = normalise_feature_pairs(data, 'these features')
    raise ValueError(
        f"{where} was not trained on the features it has been given: "
        f"{difference}. The network recorded {len(saved_pairs)} features; "
        f"the features given count {len(data_pairs)}.")


def write_feature_choice(
    path,
    *,
    feature_info: Dict[str, Any],
    matrix_width: int,
    dataset: str,
    fold: int,
    n_outer_folds: int,
    seed: int,
    search_namespace: str,
    tier: str,
    aug_condition: str,
    model: str,
    score_mean: Optional[float],
    score_metric: Optional[str],
    lower_is_better: Optional[bool],
    blueprint: Any,
    n_train_molecules: Optional[int] = None,
    condition_suffix: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write one fold's feature choice to `path` (an .npz). Returns the path.

    The width check runs BEFORE anything is written, so a file never exists
    holding indices that disagree with the matrix they came from.
    """
    width = check_width(feature_info, matrix_width)

    reps = selected_index_arrays(feature_info)
    augs = augmentation_index_arrays(feature_info)

    if hasattr(blueprint, 'to_dict'):
        bp_dict = blueprint.to_dict()
    elif isinstance(blueprint, dict):
        bp_dict = dict(blueprint)
    else:
        raise ValueError(
            "write_feature_choice: blueprint must be a Blueprint or a dict, "
            f"not {type(blueprint).__name__}.")

    meta = {
        'format': FORMAT,
        'dataset': str(dataset),
        'fold': int(fold),
        'n_outer_folds': int(n_outer_folds),
        'seed': int(seed),
        'search_namespace': str(search_namespace),
        'tier': str(tier),
        'aug_condition': str(aug_condition),
        'condition_suffix': condition_suffix,
        'model': str(model),
        'score_mean': (None if score_mean is None else float(score_mean)),
        'score_metric': (None if score_metric is None else str(score_metric)),
        'lower_is_better': (None if lower_is_better is None
                            else bool(lower_is_better)),
        'blueprint': bp_dict,
        'width': int(width),
        'rep_order': list(reps.keys()),
        'aug_order': list(augs.keys()),
        'n_features_per_rep': {k: int(len(v)) for k, v in reps.items()},
        'n_features_per_aug': {k: int(len(v)) for k, v in augs.items()},
        'n_train_molecules': (None if n_train_molecules is None
                              else int(n_train_molecules)),
        'written_utc': _dt.datetime.now(_dt.timezone.utc).isoformat(
            timespec='seconds'),
    }
    if extra:
        meta['extra'] = extra

    payload = {_META_KEY: np.array(json.dumps(meta, sort_keys=True,
                                              default=str))}
    for name, idx in reps.items():
        payload[f'{_REP_PREFIX}{name}'] = idx
    for name, idx in augs.items():
        payload[f'{_AUG_PREFIX}{name}'] = idx

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'wb') as fh:
        np.savez(fh, **payload)
    return path


def read_feature_choice(path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """(feature_info, meta) read back from a file write_feature_choice wrote.

    `feature_info` comes back in the order the rebuild held it, which is the
    feature order of the matrix, and is accepted as-is by
    `kirby.hybrid.apply_feature_selection`.
    """
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        if _META_KEY not in z.files:
            raise ValueError(
                f"{path}: no {_META_KEY!r} entry, so this is not a feature "
                f"choice written by write_feature_choice.")
        meta = json.loads(str(z[_META_KEY].item()))
        if meta.get('format') != FORMAT:
            raise ValueError(
                f"{path}: format is {meta.get('format')!r}, expected "
                f"{FORMAT!r}.")
        feature_info: Dict[str, Any] = {}
        for name in meta['rep_order']:
            key = f'{_REP_PREFIX}{name}'
            if key not in z.files:
                raise ValueError(
                    f"{path}: rep_order names {name!r} but the file holds no "
                    f"{key!r} entry.")
            idx = np.asarray(z[key], dtype=np.int64)
            feature_info[name] = {'selected_indices': idx,
                                  'n_features': int(len(idx))}
        aug_info: Dict[str, Any] = {}
        for name in meta.get('aug_order') or []:
            key = f'{_AUG_PREFIX}{name}'
            if key not in z.files:
                raise ValueError(
                    f"{path}: aug_order names {name!r} but the file holds no "
                    f"{key!r} entry.")
            idx = np.asarray(z[key], dtype=np.int64)
            aug_info[name] = {'selected_indices': idx,
                              'n_features': int(len(idx))}
    if aug_info:
        feature_info['augmentation_info'] = aug_info
    return feature_info, meta
