"""Synthetic saved comparisons. No models or search databases are needed."""
import json

import numpy as np
import pytest

from experiments.papers import meta_learner_own_hybrids as meta
from experiments.papers import meta_learner_summary as summary


def test_standalone_summary_ignores_only_appledouble_files(tmp_path):
    folder = tmp_path / 'meta_learner'
    folder.mkdir()
    (folder / '._logd__meta_f1.json').write_bytes(b'\x00\x05\x16\x07\xff')
    assert summary.table(tmp_path) == []
    (folder / 'logd__meta_f1.json').write_text('{')
    with pytest.raises(json.JSONDecodeError):
        summary.table(tmp_path)


def test_base_prediction_uses_view_contents_and_order(tmp_path):
    x = np.arange(600, dtype=np.float32).reshape(300, 2)

    def saved(values, score):
        path = tmp_path / (meta.base_pair_tag('rf', 'a', values) + '__heldout.npz')
        return meta.cached_predict(path, lambda: np.array([score]))[0].item()

    assert saved(x, 1) == saved(np.asfortranarray(x), 2) == 1
    assert saved(x[::-1], 3) == 3
    changed = x.copy()
    changed[-1, -1] += 1
    assert saved(changed, 4) == 4
    assert saved(x, 5) == 1


@pytest.mark.parametrize('lower, expected', [(True, 'a'), (False, 'z')])
def test_verify_training_selection_including_ties(lower, expected):
    searches = {name: dict(base_score=i, base_rep='view_' + name)
                for name, i in [('b', .2), ('a', .2), ('z', .9)]}
    pair = meta.best_base_pair(searches, lower)
    assert pair['model'] == expected
    summary.verify_base_pair(searches, pair, lower)
    for change in [dict(model='b'), dict(representation='other'), dict(train_folds_score=0)]:
        with pytest.raises(ValueError):
            summary.verify_base_pair(searches, dict(pair, **change), lower)
    for change in [dict(base_rep=''), dict(base_score=float('nan')), dict(base_score=None)]:
        with pytest.raises(ValueError):
            summary.verify_base_pair(dict(searches, b=dict(searches['b'], **change)), pair, lower)


def _saved(root):
    out = root / 'complexity' / 'c11_ensemble_vs_hybrid'
    out.mkdir(parents=True)
    c11 = out / 'logd.json'
    fp = dict(labels_hash=123, groups_hash=456, n_samples=800, n_splits=5)
    fold = dict(fold=1, n_train=640, n_val=160, metric='rmse',
                lower_is_better=True, cache_namespace='ocv5f1s42')
    data = dict(dataset='logd', result_status='ok', n_outer_folds=5,
                metric_name='rmse', lower_is_better=True, input_fingerprint=fp,
                per_fold=[dict(fold, fold=i, cache_namespace=f'ocv5f{i}s42') for i in range(5)],
                results=[dict(method='ensemble_s1_auto', model='rf', fold_scores=[1, 2, 3, 4, 5]),
                         dict(method='ensemble_s2_auto', model='optimal', fold_scores=[6, 7, 8, 9, 10])])
    c11.write_text(json.dumps(data))
    path = root / 'meta_learner' / 'logd__meta_f1.json'
    path.parent.mkdir()
    searches = {m: dict(base_rep=m, base_score=i) for i, m in enumerate('abcdef')}
    pair = dict(meta.best_base_pair(searches, True), heldout_score=1.1)
    path.write_text(json.dumps(dict(
        dataset='logd', result_status='ok', n_outer_folds=5, metric='rmse', lower_is_better=True,
        fold=1, seed=42, n_train=640, n_heldout=160, input_fingerprint=fp, cache_namespace='ocv5f1s42',
        candidate_searches=searches, top_models=list('bcdef'),
        comparison=dict(meta_learner_that_counts=dict(name='ridge_a1', heldout_score=.7),
                        best_model_hybrid=dict(heldout_score=.8),
                        plain_average_of_5=dict(heldout_score=.9), best_model_base_pair=pair))))
    return c11, data


def test_join_c11_only_on_matching_fold(tmp_path):
    c11, data = _saved(tmp_path)
    row, = summary.table(tmp_path)
    assert row['base_model'] == row['base_view'] == 'a'
    assert row['base_training_score'] == 0
    assert row['ensemble_rf'] == 2
    assert row['ensemble_best_model_per_representation'] == 7
    for change in [dict(dataset='other'), dict(metric_name='mae'), dict(lower_is_better=False),
                   dict(n_outer_folds=4), dict(reduced_search_id='other'),
                   dict(results=data['results'] * 2),
                   dict(results=[dict(data['results'][0], fold_scores=[1, None])])]:
        c11.write_text(json.dumps(dict(data, **change)))
        with pytest.raises(ValueError):
            summary.table(tmp_path)
    for entry, key in [(data['per_fold'][1], k) for k in ('fold', 'n_train', 'n_val', 'cache_namespace')] + [
            (data['input_fingerprint'], k) for k in ('labels_hash', 'groups_hash')]:
        original = entry[key]
        entry[key] = -1
        c11.write_text(json.dumps(data))
        with pytest.raises(ValueError):
            summary.table(tmp_path)
        entry[key] = original


def test_join_only_finished_ledger_units(tmp_path, monkeypatch):
    from experiments.papers import paper2
    c11, _ = _saved(tmp_path)
    c11.write_text('unfinished')
    (tmp_path / 'RUN_SETTINGS.json').write_text('{}')
    calls = []
    monkeypatch.setattr(paper2, 'validate', lambda d, ds, key, st: calls.append((ds, key)))
    units = dict(meta_f1=dict(status='running'), c11=dict(status='failed'))
    ledger = dict(rows=dict(logd=dict(stages=[dict(name='paper2', units=units)])))
    path = tmp_path / 'ledger.json'
    path.write_text(json.dumps(ledger))
    assert summary.table(tmp_path) == []
    units['meta_f1']['status'] = 'ok'
    path.write_text(json.dumps(ledger))
    row, = summary.table(tmp_path)
    assert row['c11_status'] == 'failed' and 'ensemble_rf' not in row
    assert calls == [('logd', 'meta_f1')]
