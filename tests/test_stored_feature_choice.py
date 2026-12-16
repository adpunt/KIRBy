"""The stored feature choice: write it, read it back, apply it to other molecules.

A per-fold search stores a blueprint and not the feature indices
(`FittedResult.selected_indices` is filled only under `return_fitted=True`, and
`search_on_fold` never passes that), so `apply_blueprint` has to produce the
indices and they have to be written down. These check the writer, the reader,
the width check and the two argument refusals, on synthetic representations —
no dataset and no stored search is needed or opened.

LIGHTGBM IS AVOIDED HERE BECAUSE IT CRASHES THIS MACHINE'S PYTHON, NOT BECAUSE
THE INTERNAL EVALUATOR MATTERS TO WHAT IS BEING CHECKED. A two-line test that
only fits `lgb.LGBMRegressor` on 60 synthetic molecules segfaults the same way
inside lightgbm/basic.py `__init_from_np2d`, with none of this code loaded and
at commit 29bff7b7; the Anaconda library folder holds libgomp, libiomp5 and
libomp side by side. `internal_evaluator='match'`, the Blueprint default,
resolves to lightgbm when no model instance is given, so the blueprint below
names 'rf' instead (it is in DEFAULT_INTERNAL_EVALUATORS) and scores features
with 'information_coefficient', which fits no model at all. The writer and the
reader do not care which settings produced the indices, and nothing here is a
statement about which settings a search should use.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
for p in (REPO / 'src', REPO / 'tests', REPO / 'tests' / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kirby.find_best_hybrid import Blueprint, apply_blueprint      # noqa: E402
from kirby.hybrid import apply_feature_selection                   # noqa: E402
from kirby import stored_feature_choice as SFC                     # noqa: E402
from experiments.orchestrate import write_fold_feature_choice as WFC  # noqa: E402


REP_WIDTHS = {'repA': 12, 'repB': 8, 'repC': 6}


def _molecules(n, seed):
    """Synthetic representation matrices of fixed widths, labels built from a
    few features of each representation, and six scaffold groups."""
    rng = np.random.default_rng(seed)
    reps = {name: rng.normal(size=(n, w)) for name, w in REP_WIDTHS.items()}
    labels = (2.0 * reps['repA'][:, 0]
              - 1.5 * reps['repA'][:, 5]
              + 1.2 * reps['repB'][:, 3]
              - 0.8 * reps['repC'][:, 1]
              + rng.normal(scale=0.05, size=n))
    groups = np.arange(n) % 6
    return reps, labels, groups


def _blueprint():
    return Blueprint(
        reps=sorted(REP_WIDTHS), allocation_method='performance_weighted',
        importance_method='information_coefficient', budget=12,
        internal_evaluator='rf', augmentation_strategy='none',
        metric='rmse', task_type='regression', lower_is_better=True)


@pytest.fixture(scope='module')
def fitted():
    """One apply_blueprint rebuild on 60 synthetic molecules."""
    reps, labels, groups = _molecules(60, seed=0)
    X_h, feature_info = apply_blueprint(
        reps, _blueprint(), labels=labels, groups=groups)
    assert X_h.shape[0] == 60
    assert X_h.shape[1] > 0
    return reps, labels, X_h, feature_info


def _write(tmp_path, feature_info, X_h, name='choice.npz'):
    return SFC.write_feature_choice(
        tmp_path / name,
        feature_info=feature_info,
        matrix_width=int(X_h.shape[1]),
        dataset='synthetic_molecules',
        fold=2,
        n_outer_folds=5,
        seed=42,
        search_namespace='ocv5f2s42',
        tier='general',
        aug_condition='none',
        model='dnn',
        score_mean=0.6754,
        score_metric='rmse',
        lower_is_better=True,
        blueprint=_blueprint(),
        n_train_molecules=60,
    )


def test_round_trip_takes_the_same_features(tmp_path, fitted):
    reps, labels, X_h, feature_info = fitted
    written = SFC.write_feature_choice(
        tmp_path / 'choice.npz',
        feature_info=feature_info, matrix_width=int(X_h.shape[1]),
        dataset='synthetic_molecules', fold=2, n_outer_folds=5, seed=42,
        search_namespace='ocv5f2s42', tier='general', aug_condition='none',
        model='dnn', score_mean=0.6754, score_metric='rmse',
        lower_is_better=True, blueprint=_blueprint(), n_train_molecules=60)
    assert written.exists()

    info_read, meta = SFC.read_feature_choice(written)

    # The file holds everything needed to apply the choice and to audit it.
    assert meta['dataset'] == 'synthetic_molecules'
    assert meta['fold'] == 2
    assert meta['search_namespace'] == 'ocv5f2s42'
    assert meta['model'] == 'dnn'
    assert meta['score_mean'] == pytest.approx(0.6754)
    assert meta['score_metric'] == 'rmse'
    assert meta['width'] == int(X_h.shape[1])
    assert meta['blueprint']['allocation_method'] == 'performance_weighted'
    assert meta['blueprint']['importance_method'] == 'information_coefficient'
    assert meta['blueprint']['budget'] == 12
    assert meta['blueprint']['internal_evaluator'] == 'rf'
    assert sorted(meta['blueprint']['reps']) == sorted(REP_WIDTHS)

    # The indices come back exactly, as integers, in the order the rebuild
    # held them (that order is the feature order of the matrix).
    original = SFC.selected_index_arrays(feature_info)
    assert list(info_read) == list(original)
    for name, idx in original.items():
        back = info_read[name]['selected_indices']
        assert back.dtype == np.int64
        np.testing.assert_array_equal(back, idx)

    # A DIFFERENT set of molecules, same representation widths.
    other_reps, _, _ = _molecules(37, seed=1)
    X_other = apply_feature_selection(other_reps, info_read)
    assert X_other.shape == (37, meta['width'])

    expected = np.hstack([
        np.nan_to_num(np.clip(other_reps[name][:, info_read[name]['selected_indices']],
                              -1e10, 1e10), nan=0.0)
        for name in info_read]).astype(np.float32)
    np.testing.assert_array_equal(X_other, expected)

    # And on the molecules it was fitted on it reproduces the rebuilt matrix.
    np.testing.assert_allclose(apply_feature_selection(reps, info_read), X_h,
                               rtol=1e-6, atol=1e-6)


def test_width_check_raises_when_indices_disagree(tmp_path, fitted):
    reps, labels, X_h, feature_info = fitted
    with pytest.raises(ValueError) as e:
        SFC.write_feature_choice(
            tmp_path / 'bad.npz',
            feature_info=feature_info,
            matrix_width=int(X_h.shape[1]) + 3,
            dataset='synthetic_molecules', fold=2, n_outer_folds=5, seed=42,
            search_namespace='ocv5f2s42', tier='general', aug_condition='none',
            model='dnn', score_mean=0.6754, score_metric='rmse',
            lower_is_better=True, blueprint=_blueprint())
    msg = str(e.value)
    assert 'features wide' in msg
    assert 'nothing is written' in msg
    assert not (tmp_path / 'bad.npz').exists()

    assert SFC.check_width(feature_info, int(X_h.shape[1])) == int(X_h.shape[1])
    assert SFC.feature_choice_width(feature_info) == int(X_h.shape[1])


def test_representation_absent_from_the_new_molecules_raises(tmp_path, fitted):
    reps, labels, X_h, feature_info = fitted
    written = _write(tmp_path, feature_info, X_h, 'absent.npz')
    info_read, meta = SFC.read_feature_choice(written)

    dropped = list(info_read)[0]
    other_reps, _, _ = _molecules(37, seed=2)
    del other_reps[dropped]
    with pytest.raises(ValueError, match=f"'{dropped}'"):
        apply_feature_selection(other_reps, info_read)


def test_stored_index_beyond_the_new_width_raises(tmp_path, fitted):
    reps, labels, X_h, feature_info = fitted
    written = _write(tmp_path, feature_info, X_h, 'narrow.npz')
    info_read, meta = SFC.read_feature_choice(written)

    narrowed = list(info_read)[0]
    other_reps, _, _ = _molecules(37, seed=3)
    keep = int(np.max(info_read[narrowed]['selected_indices']))
    other_reps[narrowed] = other_reps[narrowed][:, :keep]
    with pytest.raises(ValueError, match='out of bounds'):
        apply_feature_selection(other_reps, info_read)


def test_missing_fold_names_the_open_setting():
    with pytest.raises(SystemExit) as e:
        WFC.main(['logd', '--model', 'dnn'])
    msg = str(e.value)
    assert '--fold is required' in msg
    assert 'OPEN SETTING' in msg
    assert WFC.OPEN_SETTING_FOLD in msg


def test_missing_model_names_the_open_setting_and_lists_both():
    with pytest.raises(SystemExit) as e:
        WFC.main(['logd', '--fold', '0'])
    msg = str(e.value)
    assert '--model is required' in msg
    assert 'OPEN SETTING' in msg
    assert WFC.OPEN_SETTING_MODEL in msg
    assert 'dnn' in msg and 'svm' in msg
    assert 'decided_grid.json' in msg


def test_a_model_outside_the_recorded_two_is_refused():
    with pytest.raises(SystemExit) as e:
        WFC.main(['logd', '--fold', '0', '--model', 'catboost'])
    assert 'not one of the recorded models' in str(e.value)


def test_missing_stored_search_names_the_path_and_exits_non_zero(tmp_path,
                                                                 monkeypatch):
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'empty_cache'))
    with pytest.raises(SystemExit) as e:
        WFC.main(['logd', '--fold', '0', '--model', 'dnn',
                  '--out-dir', str(tmp_path / 'out')])
    msg = str(e.value)
    assert 'the per-fold search is not stored' in msg
    assert 'searches/logd__ocv5f0s42__general__none.pkl' in msg.replace('\\', '/')
    assert 'No search is run here' in msg


def test_augmentation_features_round_trip(tmp_path):
    """A blueprint that admitted augmentation features: the donors' indices go
    into the same file and come back in apply_feature_selection's own shape."""
    feature_info = {
        'repA': {'selected_indices': np.array([3, 0, 7], dtype=np.int64)},
        'repB': {'selected_indices': np.array([1, 4], dtype=np.int64)},
        'augmentation_info': {
            'maccs': {'selected_indices': np.array([2, 9], dtype=np.int64)}},
    }
    written = SFC.write_feature_choice(
        tmp_path / 'aug.npz', feature_info=feature_info, matrix_width=7,
        dataset='synthetic_molecules', fold=2, n_outer_folds=5, seed=42,
        search_namespace='ocv5f2s42', tier='general',
        aug_condition='uncapped', model='dnn', score_mean=0.5,
        score_metric='rmse', lower_is_better=True, blueprint=_blueprint())

    info_read, meta = SFC.read_feature_choice(written)
    assert meta['width'] == 7
    assert meta['aug_order'] == ['maccs']
    np.testing.assert_array_equal(
        info_read['augmentation_info']['maccs']['selected_indices'],
        [2, 9])

    reps, _, _ = _molecules(11, seed=4)
    augs = {'maccs': np.arange(11 * 10, dtype=float).reshape(11, 10)}
    X = apply_feature_selection(reps, info_read, augmentations=augs)
    assert X.shape == (11, 7)
    np.testing.assert_array_equal(X[:, 5:], augs['maccs'][:, [2, 9]])


def test_the_file_is_readable_without_pickle(tmp_path, fitted):
    """Integer index arrays, kept exactly, in a file that loads with
    allow_pickle=False."""
    reps, labels, X_h, feature_info = fitted
    written = _write(tmp_path, feature_info, X_h, 'plain.npz')
    with np.load(written, allow_pickle=False) as z:
        meta = json.loads(str(z['meta'].item()))
        assert meta['format'] == SFC.FORMAT
        for name in meta['rep_order']:
            arr = z[f'rep__{name}']
            assert arr.dtype == np.int64
            assert len(arr) == meta['n_features_per_rep'][name]


def test_each_objective_of_one_fold_writes_its_own_result_file(tmp_path):
    """The unit name the script writes under is the one the ledger claims.

    plan.PRETRAINING_UNIT carries the objective and the fold, because there is
    one unit per fold per objective. A result file named by the fold alone would
    be one file four objectives overwrite in turn, and the ledger would never
    match it to the unit that produced it.

    The dataset here is an antibody dataset, so the script stops before it reads
    any molecule: all this checks is the name it writes under.
    """
    import subprocess
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parent.parent
    out = tmp_path / 'pretraining'
    molecules = tmp_path / 'molecules.smi'
    molecules.write_text('CCO\n')
    written = []
    for objective in ('chembl_activity', 'rdkit_descriptors',
                      'rdkit_functional_groups', 'hidden_features'):
        r = subprocess.run(
            [sys.executable, str(repo / 'tests/experiments/papers/pretraining.py'),
             'humanness_therapeutic', '--fold', '0', '--objective', objective,
             '--pretraining-molecules', str(molecules), '--output', str(out)],
            capture_output=True, text=True, cwd=repo)
        assert r.returncode == 0, r.stdout + r.stderr
        written.append(f'humanness_therapeutic__{objective}__f0.json')
    assert sorted(p.name for p in out.glob('*.json')) == sorted(written)
