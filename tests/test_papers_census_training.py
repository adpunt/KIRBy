"""Compare the census with C02 on synthetic training and held-out samples."""
from copy import deepcopy
import csv
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _shared, opig_shared_vectors_census as census
from experiments.complexity import c02_complexity_grid as c02
from experiments.papers import additional_search, paper2, selected_features
from test_papers_census_results import TASK, _writer


def _training_search(monkeypatch, tmp_path):
    """Fix the search choices and donor admission. Keep the real allocation and feature selection."""
    w = _writer(monkeypatch, tmp_path)
    engine = import_module('kirby.find_best_hybrid')
    hybrid = import_module('kirby.hybrid')
    monkeypatch.setenv(selected_features.VARIABLE, json.dumps([TASK, ['capped', 'uncapped']]))
    monkeypatch.setattr(additional_search, 'metadata', lambda task: selected_features.identity())
    monkeypatch.setattr(engine, 'get_model', lambda name, *a, **kw: name)
    monkeypatch.setattr(_shared, 'fold_hybrid_scoring_kwargs', c02.fold_hybrid_scoring_kwargs)
    monkeypatch.setattr(hybrid, 'compute_feature_importance',
                        lambda views, *a, **kw: {k: np.ones(1) for k in views})
    w.folds[0] = tuple(i[::-1] for i in w.folds[0])
    w.data['groups'] += 100
    views = w.data['reps']
    index = np.arange(20)
    views['left'] = index[:, None].astype(float)
    views['donor'] = np.column_stack((index // 2, index % 2)).astype(float)
    views['left'][0, 0] = views['donor'][0, 0] = np.nan
    w.inputs = {k: np.nan_to_num(v) for k, v in views.items()}
    w.entries = {}
    w.built = {}

    def admit(*args, **kwargs):
        return dict(augmentation_info={'donor': dict(selected_indices=np.array([1]), n_features=1)},
                    kept_augmentations=['donor'], baseline_score=.1, final_score=.2, n_added=1)

    def replace(train, held, info, *args, **kwargs):
        del info['left']
        return dict(admit(), replacements=[], phase_a_added=0, phase_b_replaced=1)

    monkeypatch.setattr(hybrid, 'augment_uncapped', admit)
    monkeypatch.setattr(hybrid, 'augment_capped', replace)

    def entry(fold, model, slot, view, method):
        scores = dict(left=.1, right=.1)
        scores[view] = (.9 if model else .7) - .01 * fold
        bp = SimpleNamespace(budget=2 if method == 'capped' else 1,
                             rep_count=1 if slot == 'general1' and fold % 2 else None,
                             allocation_method='performance_weighted', importance_method='lightgbm_gain',
                             internal_evaluator='rf' if model == 'rf' else 'lightgbm',
                             augmentation_strategy=method,
                             objective='predictive' if model else 'similarity', task_type='regression',
                             metric='spearman', lower_is_better=False, rep_scores=scores)
        # The similarity winner can name a search model. Its rebuild fits none.
        h = dict(blueprint=bp, model=model or 'rf', score_mean=.6, aug_condition=method)
        if model:
            h['feature_signature'] = ((view, (0,)),)
            if method != 'none':
                h['feature_signature'] = (('augmentation_info/donor', (1,)), (view, (0,)))
            w.entries[fold, model, slot] = h
        return h

    def select(base, labels, groups, **kw):
        fold = kw['fold_i']
        w.called.append(fold)
        assert kw['models'] == ['rf', 'dnn']
        np.testing.assert_array_equal(kw['train_idx'], w.folds[fold][0])
        np.testing.assert_array_equal(kw['augmentations']['donor'], w.inputs['donor'])
        detail = dict(selected=[dict(rep=name, score=.5) for name in base])
        result = {}
        for model, method in [('rf', 'capped'), ('dnn', 'uncapped')]:
            view = 'right' if (fold % 2 == 0) == (model == 'rf') else 'left'
            result[model] = dict(base=list(base), base_detail=detail, hybrids=[
                entry(fold, model, 'general1', view, 'none'),
                entry(fold, model, 'general2', 'right', method)])
        return result

    def searches(*args, **kw):
        if kw.get('objective') == 'similarity':
            fold = kw['fold_i']
            plain = entry(fold, None, 'similarity1', 'right', 'none')
            added = entry(fold, None, 'similarity1', 'right', 'uncapped')
            added['score_mean'] = .8 if fold % 2 else .4
            w.entries[fold, None, 'similarity1'] = added if fold % 2 else plain
            return {h['aug_condition']: SimpleNamespace(winner=h, lower_is_better=False)
                    for h in (plain, added)}
        return {'none': SimpleNamespace()}

    def build(train, held, y, bp, **kw):
        key, = [k for k, h in w.entries.items() if h['blueprint'] is bp]
        fold, model, _ = key
        tr, va = w.folds[fold]
        assert kw['precomputed_alloc_scores'] is bp.rep_scores
        np.testing.assert_array_equal(y, w.data['labels'][tr])
        np.testing.assert_array_equal(kw['groups'], w.data['groups'][tr])
        for split, indices, donors in [(train, tr, kw['augmentations_train']),
                                       (held, va, kw['augmentations_val'])]:
            assert list(split) == ['left', 'right']
            for name, values in split.items():
                np.testing.assert_array_equal(values, w.inputs[name][indices])
            if bp.augmentation_strategy == 'none':
                assert donors is None
            else:
                assert list(donors) == ['donor']
                np.testing.assert_array_equal(donors['donor'], w.inputs['donor'][indices])
        if model:
            assert kw['model'] == model
            assert kw['metric_fn'] is engine.BUILTIN_METRICS['spearman'][0]
            assert kw['lower_is_better'] is False
        else:
            assert not {'model', 'metric_fn', 'lower_is_better'}.intersection(kw)
        result = c02.build_fold_hybrid(train, held, y, bp, **kw)
        w.built[key] = result[:2]
        return result

    monkeypatch.setattr(_shared, 'fold_standard_selection', select)
    monkeypatch.setattr(_shared, 'fold_searches', searches)
    monkeypatch.setattr(_shared, 'top_hybrids_across_models',
                        lambda search, **kw: dict(selected=[search.winner]))
    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    return w


def test_each_census_hybrid_uses_its_training_scores_and_features(monkeypatch, tmp_path):
    w = _training_search(monkeypatch, tmp_path)
    data = w.run()
    rows = data['per_representation']
    assert {r['representation'] for r in rows if r.get('n_rows_with_nan')} == {'left', 'donor'}
    built = {(r['fold'], r['downstream_model'], r['slot']): r for r in rows
             if r.get('is_hybrid') and 'missing_reason' not in r}
    assert len(built) == 25 and built.keys() == w.entries.keys() == w.built.keys()
    metric, lower = import_module('kirby.find_best_hybrid').BUILTIN_METRICS['spearman']
    fits = []
    monkeypatch.setattr(c02, '_fit_score', lambda train, held, *a, **kw: fits.append((train, held)))
    for key, row in built.items():
        fold, model, _ = key
        h = w.entries[key]
        scores = h['blueprint'].rep_scores
        assert row['allocation_scores'] == scores
        assert row['aug_condition'] == h['aug_condition']
        assert row['internal_evaluator'] == h['blueprint'].internal_evaluator
        assert row['rep_count'] == h['blueprint'].rep_count
        tied = h['aug_condition'] == 'none' and scores['right'] > scores['left']
        assert row['n_molecules_sharing'] == (20 if tied else 0)
        assert row['n_held_out_merged'] == (4 if tied else 0)
        if model is None:
            expected = [['right', [0]]]
            if fold % 2:
                expected.insert(0, ['augmentation_info/donor', [1]])
            assert row['objective'] == 'similarity' and row['feature_signature'] == expected
            continue
        tr, va = w.folds[fold]
        train, held = ({k: w.inputs[k][i] for k in ('left', 'right')} for i in (tr, va))
        y = w.data['labels']
        _, width, counts = c02._build_and_score(
            h, train, held, y[tr], y[va], w.data['groups'][tr], {'donor': w.inputs['donor']},
            tr, va, lambda: model, metric, lower)
        assert row['n_features'] == width and row['features_by_rep'] == counts
        assert selected_features.contributing(row['feature_signature']) == h['feature_signature']
        for actual, expected in zip(w.built[key], fits.pop()):
            np.testing.assert_array_equal(actual, expected)
    with w.path.with_suffix('.csv').open(newline='') as stream:
        saved = next(r for r in csv.DictReader(stream) if r['slot'] == 'general2')
    original = built[int(saved['fold']), saved['downstream_model'], saved['slot']]
    for field in ('allocation_scores', 'feature_signature', 'features_by_rep', 'augmentation_widths'):
        assert json.loads(saved[field]) == original[field]
    assert w.run()['per_representation'] == rows and w.called == list(range(5))


@pytest.mark.parametrize('wrong', ['base', 'donor'])
def test_wrong_features_at_the_same_width_never_finish_a_fold(monkeypatch, tmp_path, wrong):
    w = _training_search(monkeypatch, tmp_path)
    select = _shared.fold_standard_selection

    def different(*args, **kw):
        selected = select(*args, **kw)
        if kw['fold_i'] == 2:
            first, second = selected['rf']['hybrids']
            if wrong == 'base':
                first['feature_signature'] = (('left', (0,)),)
            else:
                second['feature_signature'] = (('augmentation_info/donor', (0,)), ('right', (0,)))
        return selected

    monkeypatch.setattr(_shared, 'fold_standard_selection', different)
    with pytest.raises(SystemExit):
        w.run()
    failure, = json.loads(w.path.read_text())['hybrid_search_failures']
    assert failure['fold'] == 2 and 'selected training features' in failure['error']
    assert {key['fold'] for key in w.checkpoint().keys()} == {0, 1, 3, 4}


def test_census_rejects_changed_selections_and_preserves_prior_results(monkeypatch, tmp_path):
    w = _training_search(monkeypatch, tmp_path)
    first = w.run()
    for field, value in [('allocation_scores', {'left': .1, 'right': .2}),
                         ('feature_signature', [['augmentation_info/donor', [0]], ['right', [0]]]),
                         ('augmentation_widths', {'donor': 3}), ('objective', 'similarity')]:
        changed = deepcopy(first)
        row = next(r for r in changed['per_representation'] if r.get('slot') == 'general2')
        row[field] = value
        with pytest.raises(ValueError, match='census'):
            paper2.validate(changed, TASK, paper2.CENSUS, {'n_outer_folds': 5})

    ck = w.checkpoint()
    key, = [k for k in ck.keys() if k['fold'] == 2]
    rows, record = ck.get(**key)
    old = {k: v for k, v in key.items() if k != 'hybrid_method'}
    record.pop('hybrid_method')
    assert ck.put((rows, record), **old)
    assert ck.put((rows, record), **key)
    first.pop('hybrid_method')
    with pytest.raises(ValueError, match='census'):
        paper2.validate(first, TASK, paper2.CENSUS, {'n_outer_folds': 5})
    w.path.write_text(json.dumps(first))
    previous = {p.name: p.read_bytes() for p in (w.path, w.path.with_suffix('.csv'))}
    assert w.run()['hybrid_method'] == census.HYBRID_METHOD
    assert w.called == [0, 1, 2, 3, 4, 2] and w.checkpoint().done(**old)
    folder, = tmp_path.glob('opig_shared_vectors_census.previous-*')
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == previous


def test_recovery_binds_each_fold_to_its_search_and_score_files(monkeypatch, tmp_path):
    from experiments.papers import ledger, pruned_winners

    w = _training_search(monkeypatch, tmp_path)
    monkeypatch.setattr(_shared, '_papers_clean_read', lambda: True)
    monkeypatch.setattr(ledger, 'read_settings', lambda root: {})

    def database(settings, task, fold, method):
        return tmp_path / method / 'result_db' / f'{task}__fold{fold}.db'

    monkeypatch.setattr(pruned_winners, '_database', database)
    for method in selected_features.conditions(TASK):
        for i in range(5):
            path = database({}, TASK, i, method)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
    changed = [database({}, TASK, 1, 'none'),
               tmp_path / 'capped' / 'fold_scores' / f'{TASK}__fold2' / 'alloc__f0__rf.pkl',
               tmp_path / 'uncapped' / 'baselines' / f'{TASK}__fold4__right__rf__similarity.pkl']
    for path in changed:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    w.run()
    w.called.clear()
    for path in changed:
        path.write_bytes(b'changed')
    w.run()
    assert w.called == [1, 2, 4]
    w.called.clear()
    w.data['reps']['donor'][4, 0] += 1
    w.inputs['donor'] = np.nan_to_num(w.data['reps']['donor'])
    w.run()
    assert w.called == list(range(5))
