"""A successful antibody replay can still leave incompatible completed fits."""
from importlib import import_module
import json
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from experiments.noise import noise_helpers
from experiments.papers import (antibody_diagnostic, check_ginkgo as check, clean_read,
                                full_search_audit as full, ledger, search_inputs)
from experiments.reduced_search import clean_tier
from kirby import _view_order as order
from kirby.hybrid import internal_holdout_split
from kirby.result_cache import ResultCache

engine = import_module('kirby.find_best_hybrid')


def test_changed_vote_discards_pruning_decisions_and_keeps_other_votes():
    names = ('z', 'b', 'a', 'c', 'd', 'e')
    finite = dict.fromkeys(names, -.25)
    scores = {(i, ev): finite for i in range(5) for ev in ('gp', 'dnn')}
    scores[0, 'gp', 'spearman'] = dict(finite, z=np.nan)
    changed = order.changes({'all': names}, ['gp', 'dnn'], [2, 3, 5, None], 5, scores, 'spearman')
    assert changed == {('all', 'gp', n): {0: tuple(sorted(names[1:n + 1]))} for n in (2, 3, 5)}
    key = ('all', 'performance_weighted', 10, 'deeplift', 'gp', 'gp', 2)
    vote = dict(score_mean=.25, score_std=0., fold_scores=[.25, .25])
    keep = [((*key[:5], 'dnn', 2), vote), ((*key[:6], None), vote)]
    saved = dict(fold0_done=True, fold0_results=[(key, vote), *keep],
                 dropped_pairs={key[4:]: [(key[1], key[3])]}, pruned_by_axis={'rep_count': [2]},
                 pruned_strategies=['power_2'], full_done_keys={keep[1][0]},
                 full_results=[dict(vote, fold_scores=[.25]*5)])
    assert order.resume(saved, changed) == dict(fold0_done=False, fold0_results=keep)
    assert saved['fold0_done'] and saved['fold0_results'][0] == (key, vote)
    corrected = dict(saved, corrected_view_sets=changed)
    assert order.resume(corrected, changed) is corrected
    assert order.resume(corrected, {}) == dict(fold0_done=False, fold0_results=keep)


def _save_allocations(db, data, train, changed, grid):
    y, groups = data['labels'][train], data['groups'][train]
    splitter, _ = engine._make_cv_splitter(groups, 5, 42, task_type='regression')
    for i, (tr, _) in enumerate(splitter.split(y, y, groups)):
        inputs = {k: x[train][tr] for k, x in data['reps'].items()}
        split = internal_holdout_split(len(tr), y[tr], groups[tr], dataset_name=db.stem)
        digest = engine._fold_input_hash(inputs, y[tr], *split)
        from experiments.papers import saved_search
        evaluators = {ev for m in grid['models']
                      for _, _, _, ev, count in saved_search._order(grid, inputs, m) if count}
        for ev in evaluators:
            path = engine._fold_score_cache_path(db.stem, 'alloc', i, ev, digest)
            meta = clean_read.allocation_meta('spearman', ev, i, digest)
            scores = {m: dict.fromkeys(inputs, .5) for m in meta['metrics']}
            if ev == 'rf' and changed and i == 3:  # Only a fold after pruning used different views.
                scores['spearman'][next(iter(inputs))] = np.nan
            assert engine._save_cache_with_meta(path, meta, dict(
                default_scores=dict.fromkeys(inputs, .5), metric_scores=scores))


@pytest.mark.parametrize('case,blocked', [('original', True), ('wrong_fold', True), ('stale', True),
                                          ('corrected', False), ('unchanged', False), ('vote_only', False)])
def test_check_before_proof_includes_other_saved_internal_evaluators(
        tmp_path, monkeypatch, capsys, case, blocked):
    root, task = tmp_path.resolve(), 'abcov_kd'
    settings = ledger.default_settings(root / 'cache', None)
    units = {f'search_f{i}': {'status': 'failed' if i == 1 else 'pending'} for i in range(5)}
    current = SimpleNamespace(load=lambda: None, settings=lambda: settings,
                              state={'root': str(root), 'kind': 'papers'}, row=lambda _: {},
                              stage_of=lambda *_: {'units': units})
    monkeypatch.setattr(check.audit, 'Snapshot', lambda _: current)
    monkeypatch.setattr(check.representation_cache, 'check_complete', lambda *_: None)
    names = list(noise_helpers.DATASET_REPS[task]['general'])
    labels, groups = np.arange(80.), np.repeat(np.arange(10), 8)
    data = dict(reps={k: np.tile(labels[:, None], (1, 10)) for k in names}, labels=labels, groups=groups)
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda _: (data, names))
    config = 'lightgbm/wglobal_power2/deeplift/b=10/ev=dnn'
    (root / 'logs').mkdir()
    (root / 'logs' / f'{task}__search_pruned__search_f1.log').write_text(
        f'RuntimeError: Incomplete search at {config}: No finite score for {config}')
    tr, te = engine.nested_cv_outer_folds(data['reps'], labels, groups, 5, 42, 'regression')[1]
    with patch.dict(os.environ, ledger.settings_env(settings, 'pruned'), KIRBY_PAPERS_RUN=str(root)):
        for k in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_REDUCED_SEARCH'):
            os.environ.pop(k, None)
        saved = search_inputs.record(task, data, tr, te, fold=1, n=5, seed=42, suffix=None)
        db, path = search_inputs._paths(settings, task, 'pruned', 1)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(saved, sort_keys=True))
        bp = engine.Blueprint(names, 'performance_weighted', 'deeplift', 10, internal_evaluator='rf',
                              augmentation_strategy='none', metric='spearman', n_folds=5, rep_count=2)
        fit = dict(full._constants(task), tier=clean_tier(task), objective='predictive',
                   labels_hash=saved['labels_hash'], groups_hash=saved['groups_hash'],
                   rep_pool=repr(tuple(sorted(saved['widths'].items()))), model='lightgbm',
                   allocation_method=bp.allocation_method, importance_method=bp.importance_method,
                   internal_evaluator='rf', budget=10, rep_count=2, metric='spearman',
                   ranking_metric='spearman', score_mean=.25, score_std=0., fold_scores=[.25]*5,
                   n_features=10, blueprint=bp)
        vote = dict(fit, rep_subset=engine.PRUNED_FOLD0_SUBSET + 'all', blueprint=None,
                    fold_scores=[.25, .25], metrics={engine._PRUNING_FOLDS: [0, 1]}, n_features=None)
        if case in ('corrected', 'wrong_fold', 'stale'):
            bp._corrected_view_sets = {0 if case == 'wrong_fold' else 3: tuple(sorted(names[1:3]))}
        with ResultCache(db.stem, db.parent.parent) as store:
            # A different step size cannot supply a score. It needs no allocation files here.
            other = engine.Blueprint(names, 'performance_weighted', 'deeplift', 10, step_size=10,
                                     internal_evaluator='dnn', augmentation_strategy='none',
                                     metric='spearman', n_folds=5, rep_count=2)
            store.upsert_rows([vote, dict(fit, step_size=10, internal_evaluator='dnn', blueprint=other)])
            if case != 'vote_only':
                store.upsert_rows([fit])
        if case != 'vote_only':
            _save_allocations(db, data, tr, case not in ('unchanged', 'stale'), saved['general'])
        before = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
        with patch.object(check, 'replay', return_value=(0, 1)) as replay, \
                patch.object(ResultCache, '__init__', side_effect=AssertionError('writable search')):
            assert check.check(root, task) == int(blocked)
        assert replay.call_args.args[6][1][-1] == 'dnn'
        report = capsys.readouterr().out
        proof = antibody_diagnostic.evidence(root, task, 1, units['search_f1'], saved)
        assert ('different selection of views' in report) == blocked
        if blocked:
            assert 'ev=rf with 2 views' in report and antibody_diagnostic.RECOVERED not in report
        else:
            assert f'{antibody_diagnostic.RECOVERED}{task} | 1 | {proof}' in report
        assert {p: p.read_bytes() for p in root.rglob('*') if p.is_file()} == before
