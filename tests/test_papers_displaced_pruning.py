"""A corrected pruning vote can displace a completed fit whose own views never changed."""
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments.noise import noise_helpers
from experiments.papers import (antibody_diagnostic, audit, check_ginkgo, clean_read,
                                full_search_audit as full, ledger, pruned_winners,
                                pruning_progress, retry_failed_searches, saved_search,
                                search_inputs, worker)
from experiments.reduced_search import clean_tier, pruned_gaps
from kirby import _view_order, hybrid, result_cache

engine = import_module('kirby.find_best_hybrid')
TASK = 'abcov_kd'
FAILED = ('all', 'wglobal_power2', 10, 'deeplift', 'lightgbm', 'dnn', 2)
DISPLACED = ('all', 'performance_weighted', 10, 'deeplift', 'lightgbm', 'rf', None)


def _synthetic_fit(failure_fold):
    """Supply Spearman correlations to the real pruning schedule, without fitting a model."""
    def evaluate(base_reps, labels, allocation_method, budget, importance_method, model,
                 model_name, internal_evaluator, rep_count, fold_indices, **kwargs):
        ev = internal_evaluator
        key = ('all', allocation_method, budget, importance_method, model_name, ev, rep_count)
        target = key[:-1] == FAILED[:-1]
        # Rank eight pairs above the cut at 100 features. The DNN places
        # different allocation methods second for the two downstream models.
        second = 'performance_weighted'
        if ev == 'dnn':
            second = 'softmax_T1' if model_name == 'lightgbm' else 'rank_exp_d0.3'
        place = {'wglobal_power2': 0, second: 1, 'power_2': 2}.get(allocation_method, 3)
        pair = 3 * place + ('deeplift', 'lightgbm_gain', 'treeshap').index(importance_method)
        # All views win 44 comparisons here and one more at the failed fit.
        # The existing rule needs 45 wins among 448 comparisons.
        prefer_all = (model_name == 'lightgbm' and ev == 'rf' and
                      (budget <= 250 or budget == 500 and pair < 4))
        points = 32 - 8 * pair + int(rep_count == 2)
        if rep_count is None and (prefer_all or target):
            points += 2
        values = []
        folds = range(kwargs['n_folds']) if fold_indices is None else fold_indices
        for i in folds:
            score = points
            if target and rep_count:
                scores = kwargs['alloc_cache'][i, ev, 'spearman']
                chosen = _view_order.ranked(base_reps, scores)[:rep_count]
                if key == FAILED:
                    earlier = next(iter(base_reps)) in chosen
                    if earlier and i == failure_fold:
                        raise ValueError(f'No finite score for {model_name}/{allocation_method}/'
                                         f'{importance_method}/b={budget}/ev={ev}')
                    if not earlier and i == 0:
                        score += 4
            if key == DISPLACED and i >= 2:
                score = 100  # The five-fold mean is 0.5, above every remaining fit.
            values.append(score / 128)
        bp = engine.Blueprint(list(base_reps), allocation_method, importance_method, budget,
                              internal_evaluator=ev, rep_count=rep_count, n_folds=kwargs['n_folds'],
                              augmentation_strategy='none', metric='spearman')
        return dict(model=model_name, allocation_method=allocation_method, budget=budget,
                    importance_method=importance_method, internal_evaluator=ev, step_size=bp.step_size,
                    n_features=budget, blueprint=bp, fold_scores=values,
                    score_mean=float(np.mean(values)), score_std=float(np.std(values)))
    return evaluate


def _saved_scores(namespace, reps, y, groups, splits, grid, changed):
    evaluators = {ev for m in grid['models'] for _, _, _, ev, _ in saved_search._order(grid, reps, m)}
    for i, (tr, _) in enumerate(splits):
        inputs = {k: x[tr] for k, x in reps.items()}
        fit, val = hybrid.internal_holdout_split(len(tr), y[tr], groups[tr], dataset_name=namespace)
        digest = engine._fold_input_hash(inputs, y[tr], fit, val)
        for ev in evaluators:
            path = engine._fold_score_cache_path(namespace, 'alloc', i, ev, digest)
            meta = clean_read.allocation_meta('spearman', ev, i, digest)
            scores = {m: dict.fromkeys(reps, .5) for m in meta['metrics']}
            if ev == 'dnn' and i in changed:
                scores['spearman'][next(iter(reps))] = np.nan
            assert engine._save_cache_with_meta(path, meta, dict(
                default_scores=dict.fromkeys(reps, .5), metric_scores=scores))
        digest = engine._fold_input_hash({k: x[fit] for k, x in inputs.items()}, y[tr][fit])
        for method in grid['importance_methods']:
            path = engine._fold_score_cache_path(namespace, 'importance', i, method, digest)
            meta = dict(kind='fold_importance', method=method, fold_idx=i, input_hash=digest)
            assert engine._save_cache_with_meta(path, meta, {k: np.ones(x.shape[1]) for k, x in reps.items()})


def _key(result):
    bp = result['blueprint']
    return ('all', bp.allocation_method, bp.budget, bp.importance_method, result['model'],
            bp.internal_evaluator, bp.rep_count)


def _completed(db, identity):
    with clean_read._ReadOnly(db) as store:
        return {_key(r): r['fold_scores'] for r in store.fetch_rows(identity) if r['rep_subset'] == 'all'}


def _votes(checkpoint):
    saved = pruning_progress._read(checkpoint)['payload']
    assert saved['fold0_done']
    return {k: r['fold_scores'] for k, r in saved['fold0_results']}


def _search(root, settings, fold, changed, monkeypatch):
    for name in ('KIRBY_SEARCH_BUDGETS', 'KIRBY_SEARCH_REPS_EXCLUDE', 'KIRBY_REDUCED_SEARCH',
                 'KIRBY_SEARCH_REVERSE', 'KIRBY_EXPENSIVE_FIRST', 'KIRBY_PRECOMPUTE_EXPENSIVE_FIRST'):
        monkeypatch.delenv(name, raising=False)
    for name, value in ledger.settings_env(settings, 'pruned').items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    names = full._representations(TASK)
    labels, groups = np.arange(50.), np.repeat(np.arange(10), 5)
    data = dict(reps={k: np.full((len(labels), 1024), j, dtype=float) for j, k in enumerate(names)},
                labels=labels, groups=groups, task_type='regression')
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda _: (data, names))
    monkeypatch.setattr(check_ginkgo.representation_cache, 'check_complete', lambda *_: None)
    tr, te = engine.nested_cv_outer_folds(data['reps'], labels, groups, 5, 42, 'regression')[fold]
    saved = search_inputs.record(TASK, data, tr, te, fold=fold, n=5, seed=42, suffix=None)
    # The fixture supplies the other searches for the final audit. Only
    # _run_search writes general search scores, using the entire saved grid.
    db = write_scores(root, TASK, 'pruned', fold, models=(), input_record=saved,
                      labels_hash=saved['labels_hash'], groups_hash=saved['groups_hash'])
    tier = clean_tier(TASK)
    report = audit._pruning_path(db, tier, saved['condition'])
    report.rename(report.with_suffix('.fixture'))
    checkpoint = engine._search_checkpoint_path(db.stem, tier, 'none', saved['condition'])
    reps = {k: x[tr] for k, x in data['reps'].items()}
    grid, y, g = saved['general'], labels[tr], groups[tr]
    splits = check_ginkgo._inner_splits(y, g, saved)
    _saved_scores(db.stem, reps, y, g, splits, grid, changed)
    fixed = dict(full._constants(TASK), tier=tier, objective='predictive', metric=saved['metric'],
                 labels_hash=saved['labels_hash'], groups_hash=saved['groups_hash'],
                 rep_pool=engine._rep_pool_key([(k, x.shape) for k, x in reps.items()]))
    kwargs = dict(
        base_reps=reps, labels=y, groups=g, models={m: object() for m in grid['models']},
        dataset_name=db.stem, task_type='regression', metric_name='spearman', metric_fn=None,
        n_folds=len(splits), precomputed_folds=splits, augmentation_strategy='none',
        adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE, checkpoint_path=checkpoint,
        require_complete_search=True, verbose=False, result_db_dataset=db.stem,
        result_db_cache_dir=db.parent.parent,
        result_db_identity={k: fixed[k] for k in result_cache.IDENTITY_COLS},
        result_db_config_const={k: fixed[k] for k in result_cache.CONFIG_COLS
                                if k in fixed and k not in ('rep_subset', 'step_size')},
        **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                'internal_evaluators', 'rep_counts')})
    return db, report, saved, kwargs


def _diagnostic(root, settings, fold, saved, capsys, blocked):
    unit = f'search_f{fold}'
    units = {f'search_f{i}': dict(status='pending') for i in range(5)}
    units[unit] = dict(status='failed', attempts=2)
    current = SimpleNamespace(load=lambda: None, settings=lambda: settings, row=lambda _: {},
                              state={'root': str(root), 'kind': 'papers'},
                              stage_of=lambda *_: {'units': units})
    folder = root / 'logs' / 'check_ginkgo_synthetic'
    folder.mkdir()
    with patch.object(audit, 'Snapshot', return_value=current):
        status = check_ginkgo.check_tasks(root, [TASK])
    text = capsys.readouterr().out
    assert status == int(blocked), text
    (folder / 'check.log').write_text(text)
    if blocked:
        assert 'pruning folds' in text and 'completed fits' in text
        assert antibody_diagnostic.RECOVERED not in text
        assert retry_failed_searches._proofs(root, folder.name, settings) == {}
        return
    proof = antibody_diagnostic.evidence(root, TASK, fold, units[unit], saved)
    assert retry_failed_searches._proofs(root, folder.name, settings) == {(TASK, str(fold)): proof}


@pytest.mark.parametrize('failure_fold,changed', [
    pytest.param(0, {0}, id='failed-during-pruning'),
    pytest.param(3, {3}, id='later-failure-same-votes'),
    pytest.param(3, {0, 3}, id='later-failure-one-changed-vote'),
])
def test_displaced_pruning(tmp_path, monkeypatch, capsys, failure_fold, changed):
    root = tmp_path.resolve()
    early = failure_fold == 0
    fold = 2 if early else 0
    settings = ledger.default_settings(root / 'cache', None)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    db, report, saved, kwargs = _search(root, settings, fold, changed, monkeypatch)
    identity = kwargs['result_db_identity']
    monkeypatch.setattr(engine, '_model_cache_name', lambda name, *_: name)
    monkeypatch.setattr(engine, 'get_model', lambda *_: object())
    monkeypatch.setattr(engine, '_evaluate_hybrid_config', _synthetic_fit(failure_fold))
    for name in ('compute_feature_importance', '_evaluate_allocation'):
        monkeypatch.setattr(hybrid, name, lambda *a, **kw: pytest.fail('Missing synthetic scores'))

    # Recreate the earlier ordering. Let the search write the actual partial
    # checkpoint, votes, completed scores and failure message.
    def original(names, scores):
        return sorted(names, key=scores.get, reverse=True)

    with patch.object(_view_order, 'ranked', original):
        with pytest.raises(ValueError if early else RuntimeError, match='No finite score') as exc:
            engine._run_search(**kwargs)
    (root / 'logs').mkdir()
    unit = f'search_f{fold}'
    log = root / 'logs' / f'{TASK}__search_pruned__{unit}.log'
    log.write_text(capsys.readouterr().out + str(exc.value) + '\n')
    assert check_ginkgo.recorded_failure(root, TASK, fold, saved)[1:] == (early, 'score')
    before = _completed(db, identity)
    if early:
        assert not before and not report.exists()
    else:
        assert DISPLACED in before and FAILED not in before
        previous_votes = _votes(kwargs['checkpoint_path'])
        assert previous_votes[DISPLACED] == before[DISPLACED][:2]
        prior = json.loads(report.read_text())
        assert len(before) < prior['configs_after']
    conflict = not early and 0 in changed
    files = (db, kwargs['checkpoint_path'], report)
    earlier = {f: f.read_bytes() if f.exists() else None for f in files}
    _diagnostic(root, settings, fold, saved, capsys, blocked=conflict)
    assert {f: f.read_bytes() if f.exists() else None for f in files} == earlier
    assert _completed(db, identity) == before

    # Bypass the ledger only in this synthetic control to check the exact
    # consequence of replay and the independent protection in the reader.
    results, _, _, pruned = engine._run_search(**kwargs)
    selected = {_key(r) for r in results}
    current = json.loads(report.read_text())
    assert pruned and current['vote_folds'] == [0, 1]
    assert current['configs_after'] == len(selected) == len(results)
    assert current['survivors_sha256'] == engine._pruned_keys_sha256(selected)
    if not early:
        votes = _votes(kwargs['checkpoint_path'])
        assert votes.keys() == previous_votes.keys()
        different = {k for k in votes if votes[k] != previous_votes[k]}
        assert different == ({FAILED} if 0 in changed else set())
    completed = _completed(db, identity)
    assert completed.keys() == selected | before.keys()
    assert all(completed[k] == v for k, v in before.items())
    winner = engine._aggregate_results(results, {}, False, [])['best_by_model']['lightgbm']
    pruned_gaps(db.parent.parent, TASK, 5, fold)
    with log.open('a') as stream:
        stream.write(f'{TASK} fold {fold}: searches stored in 1s; '
                     f'models {sorted(kwargs["models"])}; failed []\n')
    if not conflict:
        summary = pruned_winners.record(settings, TASK, fold, verify=True)['models']['lightgbm']
        if not early:
            assert prior['survivors_sha256'] == current['survivors_sha256']
            assert _key(winner) == DISPLACED
        assert completed.keys() == selected and summary['score'] == winner['score_mean']
        pruned_winners.save(root, settings, TASK, fold, saved)
        worker.verify_search(root, TASK, 'search_pruned', unit, log)
        return

    assert prior['survivors_sha256'] != current['survivors_sha256']
    assert completed.keys() - selected == {k for k in before if k[-1] is None}
    assert DISPLACED not in selected and _key(winner) == FAILED
    assert winner['score_mean'] == .2640625
    assert np.mean(completed[DISPLACED]) == .5
    reason = 'general search configurations disagree with the pruning record'
    with pytest.raises(ValueError, match=reason):
        pruned_winners.record(settings, TASK, fold, verify=True)
    with pytest.raises(ValueError, match=reason):
        pruned_winners.save(root, settings, TASK, fold, saved)
    assert not pruned_winners._file(root, TASK, fold).exists()
    with pytest.raises(ValueError, match=reason):
        worker.verify_search(root, TASK, 'search_pruned', unit, log)
