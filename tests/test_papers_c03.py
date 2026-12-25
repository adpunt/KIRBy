"""C03 consumes existing training scores and never conducts a new search."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _shared
from experiments.papers import (c03, ledger, main_augmentation, pruned_winners,
                                representation_cache, selected_features, training_views)


def request(tmp_path):
    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    settings['open']['paper2'] = True
    settings['paper2']['c03'] = dict(groups=dict(molecules=['logd', 'caco2'], mixed=['logd', 'ginkgo_titer']),
                                     min_datasets=2)
    rows = {name: dict(dataset=name, stages=[
        dict(name=step, units={key: dict(status='ok')})
        for step, key in [('reps', 'reps'), ('paper2', 'c02')]])
        for name in ('logd', 'caco2', 'ginkgo_titer')}
    return settings, rows


def test_c03_requires_explicit_group_and_minimum(tmp_path):
    settings, rows = request(tmp_path)
    assert c03.tasks(settings) == ['caco2', 'ginkgo_titer', 'logd']
    assert not c03.hold(settings, rows)
    rows['logd']['stages'][1]['units']['c02']['status'] = 'running'
    assert 'logd c02' in c03.hold(settings, rows)
    config = settings['paper2']['c03']
    for value in (False, 0, 1, '2'):
        config['min_datasets'] = value
        assert 'minimum' in c03.hold(settings, rows)
    del config['min_datasets']
    assert 'min_datasets' in c03.hold(settings, rows)
    for names in ([], ['logd', 'logd'], ['unregistered']):
        config['groups']['mixed'] = names
        assert 'paper2.c03.groups' in c03.hold(settings, rows)
    del settings['paper2']['c03']
    assert c03.tasks(settings) == []
    assert 'paper2.c03.groups' in c03.hold(settings, rows)


@pytest.mark.parametrize('dtype', [float, np.uint8, bool])
@pytest.mark.parametrize('gap', [0., 1.])
def test_s3_uses_the_other_sample_even_for_identical_features(dtype, gap):
    # Each pair has opposite labels. Every other pair is farther away.
    reps = {'a': np.array([[10. * i + offset] for i in range(6) for offset in (0., gap)])}
    labels = np.tile([0, 1], 6).astype(dtype)
    before = labels.copy()
    details = _shared.compute_dataset_complexity(reps, labels, include_mle=False)
    assert details['S3'] == pytest.approx(1.)
    assert set(c03.DESCRIPTORS) <= details.keys()
    assert 'mle_id' not in details
    assert np.array_equal(labels, before)


def test_earlier_analysis_keeps_its_dimension_estimate():
    reps = {'a': np.arange(12., dtype=float)[:, None]}
    labels = np.tile([0., 1.], 6)
    earlier = _shared.compute_dataset_complexity(reps, labels)
    current = _shared.compute_dataset_complexity(reps, labels, include_mle=False)
    assert np.isfinite(earlier.pop('mle_id'))
    assert earlier == current


def test_per_model_minimum_and_variance():
    def record(rank, **budgets):
        return dict(complexity=dict.fromkeys(c03.DESCRIPTORS, rank),
                    models={m: dict(budget=b, dim=100) for m, b in budgets.items()})

    group = dict(a=record(1, svm=10, dnn=20), b=record(2, svm=20, dnn=30), c=record(3, svm=30))
    result = c03._group(group, 3)
    svm = result['by_model']['svm']['descriptors']
    assert svm['erank'] == dict(rho_vs_budget=1., rho_vs_dim=None)
    assert result['by_model']['dnn']['descriptors'] == {}
    assert result['by_model']['dnn']['n_datasets'] == 2
    variance = result['budget_variance']
    assert variance['n_values'] == 5
    assert variance['ss_dataset'] == pytest.approx(180.)
    assert variance['ss_model_within_dataset'] == pytest.approx(100.)
    assert variance['ss_total'] == pytest.approx(280.)
    assert c03._group(group, None)['by_model']['dnn']['descriptors']['S3']['rho_vs_budget'] == pytest.approx(1.)


def augmented_c02(task, data, settings):
    from experiments.complexity.c02_complexity_grid import _configuration_means
    from test_paper2_vector import c02

    names = list(data['reps'])
    scores = c02(task, widths={name: 4 for name in names})
    scores['input_fingerprint'] = dict(_shared.input_fingerprint(data, dict(n_splits=5)),
                                       **selected_features.expected(settings, task, 'paper2', 'c02'))
    donors = main_augmentation.donors(task)
    for fold in scores['per_fold']:
        methods = ('none', 'capped', 'uncapped')
        winner = methods[fold['fold'] % 3]
        fold['configs'] = [dict(r, aug_condition=method,
                                score_mean=.8 if r['budget'] in (10, 25) and method == winner else .9)
                           for r in fold['configs'] for method in methods]
        for model, cells in fold['heatmap'].items():
            for budget, entry in cells.items():
                win = int(budget) in (10, 25)
                entry.update(score=.8 if win else .9, aug_condition=winner if win else 'none',
                             tied_conditions=[winner] if win else sorted(methods))
            fold['best_by_model'][model]['aug_condition'] = winner
            hybrid = fold['standard_selection'][model]['hybrids'][0]
            hybrid.update(features_by_rep={k: 4 for k in names[:6]}, aug_condition=winner,
                          heldout_score=.2 + .01 * fold['fold'])
            if winner == 'none':
                hybrid['features_by_rep'][names[6]] = 1
            else:
                hybrid['augmentation_widths'] = {k: 3 for k in donors}
                hybrid['features_by_rep']['augmentation_info/' + donors[0]] = 1
    scores['configs'] = _configuration_means(scores['per_fold'])
    return scores


def test_c03_uses_c02_with_both_augmentation_methods(tmp_path, monkeypatch):
    task = 'logd'
    settings, rows = request(tmp_path)
    settings['paper2']['c03']['groups'] = {'first': [task], 'second': [task]}
    settings['paper2']['c03']['min_datasets'] = None
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    (tmp_path / 'ledger.json').write_text(json.dumps(dict(kind='papers', rows=rows)))
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    from experiments.papers.view_results import _views
    rng = np.random.RandomState(42)
    data = dict(labels=rng.rand(50), groups=np.arange(50), task_type='regression',
                reps={name: rng.rand(50, 4) for name in _views(task)})
    inputs = augmented_c02(task, data, settings)
    path = tmp_path / 'complexity' / 'c02_complexity_grid' / f'{task}.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(inputs))
    loads = []
    monkeypatch.setattr(representation_cache, 'check_complete', lambda *args: None)
    monkeypatch.setattr(representation_cache, 'verify_loaded', lambda *args: None)
    monkeypatch.setattr(_shared, 'load_data', lambda name, **kw: loads.append(name) or data)
    identity = c03._input_identity(task, data, data['reps'])
    monkeypatch.setattr(pruned_winners, 'load', lambda *a, **kw: dict(input_record=identity))
    c03.main(['--run', str(tmp_path)])
    assert loads == [task]
    result = json.loads(c03.result_file(tmp_path).read_text())
    c03.validate(result, tmp_path, settings)
    assert result['s3_excludes_self'] is True
    earlier = dict(result)
    del earlier['s3_excludes_self']
    with pytest.raises(ValueError, match='Different C03'):
        c03.validate(earlier, tmp_path, settings)
    record = result['tasks'][task]['models']['dnn']
    assert record['budget'] == 10 and record['dim'] == 25
    assert [f['aug_condition'] for f in record['per_fold']] == [
        'none', 'capped', 'uncapped', 'none', 'capped']
    assert record['per_fold'][1]['tied'] == [
        dict(budget=b, conditions=['capped']) for b in (10, 25)]
    assert all(f['scored_budget'] == 25 for f in record['per_fold'])
    before = identity['views_sha256'][_views(task)[0]]
    identity['views_sha256'][_views(task)[0]] = '0' * 64
    with pytest.raises(ValueError, match='differs from the main search'):
        c03.validate(result, tmp_path, settings)
    identity['views_sha256'][_views(task)[0]] = before
    record['budget'] = 20
    with pytest.raises(ValueError, match='Different C03'):
        c03.validate(result, tmp_path, settings)
    path.write_text('{}')
    with pytest.raises(ValueError, match='Changed C02'):
        c03.validate(result, tmp_path, settings)


def test_c03_descriptor_uses_a_separate_whole_dataset_view(tmp_path, monkeypatch):
    from kirby import find_best_hybrid
    from kirby.representations.reaction import create_onehot_components

    task, view = 'buchwald_hartwig', 'onehot_components'
    settings, _ = request(tmp_path)
    ids = np.arange(50)
    folds = [(np.setdiff1d(ids, val), val) for val in np.array_split(ids, 5)]
    components = [dict(base='R' if i == 0 else 'AB'[i % 2]) for i in ids]
    data = dict(labels=ids.astype(float), groups=ids, task_type='regression', components=components,
                reps={view: create_onehot_components(components)})
    views = training_views.prepare(data, data['reps'])
    identity = c03._input_identity(task, data, views)
    records = [training_views.fold_details(training_views.for_fold(views, train)) for train, _ in folds]
    assert records[0]['training_view_widths'][view] == 2
    scores = dict(pca_representations=[view], input_fingerprint=_shared.input_fingerprint(data), per_fold=records)
    monkeypatch.setattr(representation_cache, 'check_complete', lambda *args: None)
    monkeypatch.setattr(representation_cache, 'verify_loaded', lambda *args: None)
    monkeypatch.setattr(pruned_winners, 'load', lambda *a, **kw: dict(input_record=identity))
    monkeypatch.setattr(_shared, 'load_data', lambda name, **kw: data)
    monkeypatch.setattr(find_best_hybrid, 'nested_cv_outer_folds', lambda *args: folds)
    _, measured = c03._describe(tmp_path, settings, task, scores)
    assert measured['n_features'] == 3
    assert records[0]['training_view_widths'][view] == 2
    records[1]['training_views'][view]['values_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='differ from C02'):
        c03._describe(tmp_path, settings, task, scores)
