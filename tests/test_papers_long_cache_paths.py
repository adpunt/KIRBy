"""Papers search filenames for changed training labels in n43 through n47."""
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers.audit import _pruning_path
from kirby.find_best_hybrid import (
    _baseline_cache_path, _cache_root_override, _fold_score_cache_path,
    _folds_cache_path, _hybrid_eval_cache_path, _search_cache_path,
    _search_checkpoint_path, nested_cv_cache_namespace,
)
from kirby.result_cache import db_path_for


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path))
    with _cache_root_override(tmp_path):
        yield tmp_path


def _namespace(task, fold=0, record='a' * 16):
    return f'{task}__reduced_{record}_{nested_cv_cache_namespace(fold, 5, 42)}'


def _paths(namespace, tier, condition):
    search = _search_cache_path(namespace, tier, 'none', condition)
    checkpoint = _search_checkpoint_path(namespace, tier, 'none', condition)
    report = _pruning_path(db_path_for(namespace), tier, condition)
    assert checkpoint == search.with_suffix('.ckpt.pkl')
    assert report == search.with_suffix('.pruning.json')
    return search, checkpoint, report


def _changed_labels(namespace, tier, *, prefix='', digest='f' * 64, label_id='deadbeef'):
    # pass_configurations hashes the training indices and changed labels.
    # The engine also records the training column, objective and condition on the tier.
    condition = f'{prefix}_noise_{digest}'
    objective = '__obj-similarity' if tier == 'similarity' else ''
    base = 'general' if objective else tier
    stored = f'{base}__trainlabels__lb{label_id}{objective}__cond-{condition}'
    return _paths(namespace, stored, condition)


@pytest.mark.parametrize('task,tier,prefix', [
    ('logd', 'similarity', ''),
    ('tz_her2_binary', 'general_distance', ''),
    ('herg_ic50', 'general', 'one_row_per_molecule_mean_label'),
    # The old checkpoint fits here, but the longer pruning filename does not.
    ('adme_hlm', 'general_distance', ''),
])
def test_changed_labels_fit_one_component(cache, task, tier, prefix):
    namespace = _namespace(task)
    paths = _changed_labels(namespace, tier, prefix=prefix)
    assert paths == _changed_labels(namespace, tier, prefix=prefix)
    (cache / 'searches').mkdir()
    for path in paths:
        assert path.parent == cache / 'searches'
        assert len(os.fsencode(path.name)) <= 255
        assert not path.exists()
        path.write_bytes(b'synthetic')
        assert path.read_bytes() == b'synthetic'


def test_long_names_keep_distinct_searches(cache):
    namespace = _namespace('herg_ic50')
    prefix = 'one_row_per_molecule_mean_label'
    paths = [
        _changed_labels(namespace, 'general', prefix=prefix),
        _changed_labels(namespace, 'general', prefix=prefix, digest='f' * 63 + 'e'),
        _changed_labels(namespace, 'general', prefix=prefix, label_id='deadbeee'),
        _changed_labels(namespace, 'general_distance', prefix=prefix),
        _changed_labels(namespace, 'similarity', prefix=prefix),
        _changed_labels(_namespace('herg_ic50', fold=1), 'general', prefix=prefix),
        _changed_labels(_namespace('herg_ic50', record='b' * 16), 'general', prefix=prefix),
    ]
    for names in zip(*paths):
        assert len(set(names)) == len(paths)


def test_short_search_names_stay_readable(cache):
    ns = 'herg_ic50__ocv5f0s42'
    condition = 'one_row_per_molecule_mean_label'
    tier = f'general__cond-{condition}'
    stem = f'{ns}__{tier}__none__{condition}'
    assert _paths(ns, tier, condition) == tuple(
        cache / 'searches' / (stem + ext) for ext in ('.pkl', '.ckpt.pkl', '.pruning.json'))
    assert _search_cache_path('logd__ocv5f0s42', 'general', 'none') == (
        cache / 'searches' / 'logd__ocv5f0s42__general__none.pkl')


def test_other_fold_files_keep_the_namespace_and_training_column(cache):
    ns = _namespace('herg_ic50')
    noise = 'trainlabels__lbdeadbeef'
    key = 'a' * 16
    allocation = _fold_score_cache_path(ns, 'alloc', 0, 'dnn', key, noise)
    assert allocation == cache / 'fold_scores' / ns / f'alloc__f0__dnn__{key}__{noise}.pkl'
    assert allocation != _fold_score_cache_path(ns, 'alloc', 0, 'dnn', key, 'trainlabels__lbdeadbeee')
    for path in (
        allocation,
        _fold_score_cache_path(ns, 'importance', 0, 'lightgbm_gain', key, noise),
        _baseline_cache_path(ns, 'mhg_gnn', 'dnn', 'rmse', 5, 42, noise_id=noise),
        _hybrid_eval_cache_path(ns, key, 'top_3', 'lightgbm_gain', 'dnn', 2000,
                                0, 5, 42, 'dnn', noise_id=noise),
    ):
        assert ns in str(path.relative_to(cache))
        assert noise in path.name
        assert all(len(os.fsencode(part)) <= 255 for part in path.relative_to(cache).parts)
    assert _folds_cache_path(ns, 5, 42, True) == cache / 'folds' / f'{ns}__5f_42_grouped.pkl'
