"""A partial search must give the same votes as an uninterrupted search."""
from importlib import import_module
import json
import pickle
import re
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import decided_grid
from kirby.result_cache import cfg_key

engine = import_module('kirby.find_best_hybrid')


class InterruptedVote(BaseException):
    pass


def _vote(tmp_path, monkeypatch, name, *, saved=(), partial=None, lower=True, interrupt=False,
          seconds_per_fit=0, verbose=False):
    checkpoint = tmp_path / (name + '.ckpt.pkl')
    if partial is not None:
        checkpoint.write_bytes(pickle.dumps({'_cache_meta': {}, 'payload': partial}))
    visited, survivors = [], []
    grid = decided_grid.full_space_lists(use_environment=False)
    original_hash = engine._pruned_keys_sha256

    class StopAfterVote(BaseException):
        pass

    class Store:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_rows(self, *_):
            for key, result in saved:
                subset, method, budget, importance, model, evaluator, count = key
                config = dict(rep_subset=subset, allocation_method=method, budget=budget,
                              importance_method=importance, model=model, internal_evaluator=evaluator,
                              step_size=engine._DEFAULT_STEP_SIZE, rep_count=count)
                yield dict(_cfg_key=cfg_key(config), fold_scores=[result['score_mean']] * 5)

        def close(self):
            pass

    def evaluate(**kw):
        assert kw['fold_indices'] == list(range(engine.DEFAULT_PRUNING_SCHEDULE['vote_folds']))
        if interrupt and len(visited) == 125:
            raise InterruptedVote()
        visited.append((kw['budget'], kw['rep_count']))
        # At the first budget every count ties. The second count wins
        # outright elsewhere. Both counts survive a fresh vote.
        better = kw['budget'] != 10 and kw['rep_count'] == 3
        return dict(score_mean=float(better != lower), time_seconds=.25)

    def keep_keys(keys):
        survivors.extend(keys)
        return original_hash(survivors)

    write = engine._write_pruning_record

    def stop(path, text):
        write(path, text)
        raise StopAfterVote()

    with monkeypatch.context() as patch:
        patch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
        patch.setenv('KIRBY_STANDARD_PRUNED', '1')
        if seconds_per_fit:
            patch.setattr(engine, 'time', SimpleNamespace(
                time=engine.time.time, monotonic=lambda: seconds_per_fit * len(visited)))
        patch.setattr(import_module('kirby.result_cache'), 'ResultCache', Store)
        patch.setattr(engine, '_model_cache_name', lambda name, *args: name)
        patch.setattr(engine, '_evaluate_hybrid_config', evaluate)
        patch.setattr(engine, '_pruned_keys_sha256', keep_keys)
        patch.setattr(engine, '_write_pruning_record', stop)
        with pytest.raises(StopAfterVote):
            engine._run_search(
                base_reps={str(i): np.ones((10, 2)) for i in range(6)},
                labels=np.arange(10.), groups=None, models={'dnn': object(), 'svm': object()},
                metric_fn=None, n_folds=5, precomputed_folds=[], require_complete_search=True,
                lower_is_better=lower, importance_cache_override={'supplied': True}, verbose=verbose,
                adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE,
                checkpoint_path=checkpoint, result_db_dataset='synthetic', result_db_identity={},
                result_db_cache_dir=tmp_path,
                **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                        'internal_evaluators', 'rep_counts')})
        report = json.loads((tmp_path / (name + '.pruning.json')).read_text())
    return pickle.loads(checkpoint.read_bytes())['payload'], survivors, visited, report


def test_slow_pruning_saves_between_normal_checkpoints(tmp_path, monkeypatch):
    with pytest.raises(InterruptedVote):
        _vote(tmp_path, monkeypatch, 'slow', interrupt=True, seconds_per_fit=30)
    partial = pickle.loads((tmp_path / 'slow.ckpt.pkl').read_bytes())['payload']
    assert not partial['fold0_done'] and len(partial['fold0_results']) == 120
    original, survivors, calls, first = _vote(tmp_path, monkeypatch, 'original')
    resumed, kept, repeated, report = _vote(tmp_path, monkeypatch, 'resumed', partial=partial)
    assert first['early_scoring'] == report['early_scoring']
    entries = [v for model in report['early_scoring'].values() for v in model.values()]
    assert sum(e['seconds'] for e in entries) == len(calls) * .25
    assert sum(e['evaluated'] for e in entries) == len(calls)
    assert len(repeated) == len(calls) - 120
    assert kept == survivors and resumed['fold0_results'] == original['fold0_results']


@pytest.mark.parametrize('papers', [True, False])
def test_slow_search_saves_before_kill_without_extra_database_scans(tmp_path, monkeypatch, papers):
    writes, reads = [], []
    fits = 0

    class Store:
        def __init__(self, *args, **kwargs):
            pass

        def fetch_rows(self, *_):
            reads.append(fits)
            return []

        def upsert_rows(self, batch):
            writes.append(tuple(batch))

    def evaluate(**kwargs):
        nonlocal fits
        if fits == 27:
            raise InterruptedVote()
        fits += 1
        return dict(score_mean=float(fits))

    if papers:
        monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    else:
        monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setattr(engine, 'time', SimpleNamespace(
        time=engine.time.time, monotonic=lambda: min(fits, 2) * 165))
    monkeypatch.setattr(import_module('kirby.result_cache'), 'ResultCache', Store)
    monkeypatch.setattr(engine, '_evaluate_hybrid_config', evaluate)
    monkeypatch.setattr(engine, '_result_to_db_row', lambda identity, r, *a: r['score_mean'])
    grid = decided_grid.full_space_lists(use_environment=False)
    with pytest.raises(InterruptedVote):
        engine._run_search(
            base_reps={str(i): np.ones((10, 2)) for i in range(6)},
            labels=np.arange(10.), groups=None, models={'dnn': object(), 'svm': object()},
            metric_fn=None, n_folds=5, precomputed_folds=[], require_complete_search=True,
            importance_cache_override={'supplied': True}, verbose=False,
            result_db_dataset='synthetic', result_db_cache_dir=tmp_path, result_db_identity={},
            **{k: grid[k] for k in ('budgets', 'importance_methods', 'allocation_methods',
                                    'internal_evaluators', 'rep_counts')})
    assert reads == [0, 25]
    assert [len(batch) for batch in writes] == ([2, 23] if papers else [25])
    assert [score for batch in writes for score in batch] == list(range(1, 26))


@pytest.mark.parametrize('lower', [True, False])
@pytest.mark.parametrize('restart', ['database', 'partial checkpoint', 'both'])
def test_resume_preserves_exact_vote_ties_and_uses_saved_scores(tmp_path, monkeypatch, lower, restart):
    original, survivors, calls, report = _vote(tmp_path, monkeypatch, 'original', lower=lower)
    scores = dict(original['fold0_results'])
    assert {key[-1] for key in survivors} == {2, 3}
    saved = [(k, scores[k]) for k in survivors if k[-1] == 3]
    assert saved
    # A partial checkpoint may contain database scores for later budgets.
    partial = None
    if restart != 'database':
        split = len(saved) if restart == 'partial checkpoint' else len(saved) // 2
        partial = dict(fold0_done=False, fold0_results=saved[:split], dropped_pairs={})
        saved = saved[split:]
    resumed, kept, repeated, after = _vote(tmp_path, monkeypatch, 'resumed',
                                            saved=saved, partial=partial, lower=lower)
    assert after['survivors_sha256'] == report['survivors_sha256']
    for budgets in after['early_scoring'].values():
        for entry in budgets.values():
            if entry['timed'] != entry['evaluated']:
                assert entry['seconds'] is None
            else:
                assert entry['seconds'] == entry['evaluated'] * .25
    assert kept == survivors

    def votes(payload):
        return [(k, r['score_mean']) for k, r in payload['fold0_results']]

    assert votes(resumed) == votes(original)
    assert len(repeated) == len(calls) - sum(k[-1] == 3 for k in survivors)


def test_second_interruption_keeps_later_scores_and_replays_checkpoint_drops(tmp_path, monkeypatch):
    original, survivors, calls, _ = _vote(tmp_path, monkeypatch, 'original')
    saved = [(k, r) for k, r in original['fold0_results'] if k[2] >= 1000]
    partial = dict(fold0_done=False, fold0_results=saved, dropped_pairs={})
    with pytest.raises(InterruptedVote):
        _vote(tmp_path, monkeypatch, 'interrupted', partial=partial, interrupt=True)
    recovered = pickle.loads((tmp_path / 'interrupted.ckpt.pkl').read_bytes())['payload']
    assert not recovered['fold0_done']
    assert len(recovered['fold0_results']) == 100 + len(saved)
    assert set(dict(saved)).issubset(dict(recovered['fold0_results']))
    resumed, kept, repeated, _ = _vote(tmp_path, monkeypatch, 'restarted', partial=recovered)
    assert kept == survivors
    assert len(repeated) + len(recovered['fold0_results']) == len(calls)
    assert resumed['fold0_results'] == original['fold0_results']


def test_pruning_reuse_reports_only_scores_that_enter_the_decision(tmp_path, monkeypatch, capsys):
    original, _, calls, _ = _vote(tmp_path, monkeypatch, 'original')
    original['fold0_results'][0][1]['score_mean'] = np.nan
    original['fold0_results'].append(original['fold0_results'][1])
    _, _, refitted, _ = _vote(tmp_path, monkeypatch, 'restart', partial=original, verbose=True)
    assert len(refitted) == 2
    report = capsys.readouterr().out
    assert report.count('Pruning restart |') == 1
    assert f'Pruning restart | {len(calls) - len(refitted)} scores reused' in report


def test_pruning_replay_does_not_look_like_new_fits(tmp_path, monkeypatch, capsys):
    original, _, _, _ = _vote(tmp_path, monkeypatch, 'original', verbose=True)
    assert 'fold 0: 200/' in capsys.readouterr().out
    _, _, refitted, _ = _vote(tmp_path, monkeypatch, 'restart', partial=original, verbose=True)
    assert not refitted
    report = capsys.readouterr().out
    assert 'Pruning restart |' in report
    assert not re.search(r'^\s*fold 0: \d+/\d+$', report, re.MULTILINE)


def test_older_completed_vote_is_replayed_once_and_invalid_scores_do_not_vote(tmp_path, monkeypatch):
    original, kept, _, _ = _vote(tmp_path, monkeypatch, 'original')
    original.pop('papers_ordered_votes')
    original['fold0_results'].reverse()
    original['fold0_results'][0][1]['score_mean'] = np.nan
    original['pruned_by_axis']['rep_count'] = [2, 5, None]
    resumed, survivors, calls, _ = _vote(tmp_path, monkeypatch, 'replayed', partial=original)
    assert len(calls) == 1
    assert kept == survivors
    assert resumed['papers_ordered_votes'] is True
    _, survivors, calls, _ = _vote(tmp_path, monkeypatch, 'restored', partial=resumed)
    assert not calls
    assert kept == survivors
    # An apparently complete checkpoint must still have consistent votes.
    resumed['fold0_results'][0][1]['fold_scores'] = [1., 0.]
    resumed['fold0_results'].append(resumed['fold0_results'][1])
    _, survivors, calls, _ = _vote(tmp_path, monkeypatch, 'repaired', partial=resumed)
    assert len(calls) == 2
    assert kept == survivors


def test_model_settings_match_for_pruning_and_restart(tmp_path, monkeypatch):
    """Keep scores for each set of model settings even if the public name is shared."""
    from sklearn.linear_model import Ridge
    from kirby.result_cache import ResultCache
    grid = decided_grid.full_space_lists(use_environment=False)
    allocations = grid['allocation_methods']
    visited = []
    checkpoint = tmp_path / 'same.ckpt.pkl'

    def evaluate(**kw):
        visited.append(kw['allocation_method'])
        mean = float(allocations.index(kw['allocation_method']))
        return dict(score_mean=mean, fold_scores=[mean - .25, mean + .25])

    def stop(*args, **kwargs):
        raise InterruptedVote()

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1')
    monkeypatch.setattr(engine, '_evaluate_hybrid_config', evaluate)
    monkeypatch.setattr(engine, '_write_pruning_record', stop)

    def search(estimator):
        visited.clear()
        with pytest.raises(InterruptedVote):
            engine._run_search(
                base_reps={str(i): np.ones((10, 2)) for i in range(4)},
                labels=np.arange(10.), groups=None, models={'rf': estimator},
                metric_fn=None, n_folds=5, precomputed_folds=[], require_complete_search=True,
                lower_is_better=True, importance_cache_override={'supplied': True}, verbose=False,
                adaptive_pruning_schedule=engine.DEFAULT_PRUNING_SCHEDULE,
                checkpoint_path=checkpoint, checkpoint_meta={'task': 'synthetic'},
                result_db_dataset='synthetic', result_db_identity={'tier': 'general'},
                result_db_cache_dir=tmp_path, budgets=[10], importance_methods=['treeshap'],
                internal_evaluators=['dnn'], allocation_methods=allocations, rep_counts=[2])
        return len(visited)

    first = Ridge(alpha=1.)
    second = Ridge(alpha=2.)
    standard = engine.DEFAULT_MODELS['rf']['regressor']()
    assert search(first) == len(allocations)
    assert search(first) == 0
    assert search(second) == len(allocations)
    assert search(standard) == len(allocations)
    assert search(standard) == 0
    with ResultCache('synthetic', cache_dir=tmp_path) as db:
        saved = db.fetch_rows({'tier': 'general'})
        assert saved and all(item['rep_subset'].startswith(engine.PRUNED_FOLD0_SUBSET)
                             for item in saved)
        assert all(r['fold_scores'] == [r['score_mean'] - .25, r['score_mean'] + .25]
                   and r['metrics'][engine._PRUNING_FOLDS] == [0, 1] for r in saved)
        assert {r['model'] for r in saved} == {
            'rf', engine._model_cache_name('rf', first, 'regression'),
            engine._model_cache_name('rf', second, 'regression')}
    # With the last checkpoint for a different model, recover this model's
    # eliminated configurations from its own saved scores.
    assert search(first) == len(allocations) - len(saved) // 3
