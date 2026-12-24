"""Artificial feature counts and saved scores. No fitted estimator or cluster."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared
from experiments.complexity import c02_complexity_grid as grid
from experiments.papers import additional_search, main_augmentation as aug, paper2, selected_features as sf
from test_paper2_vector import c02


def settings():
    return {'experiments_search': 'pruned', 'searches': {'pruned': {aug.FIELD: list(aug.METHODS)}}}


def test_only_main_search_consumers_receive_the_request(monkeypatch):
    env = {'KIRBY_PAPERS_RUN': 'synthetic', sf.VARIABLE: 'inherited'}
    sf.configure(env, settings(), 'logd', 'paper2', paper2.CENSUS)
    from experiments.opig_shared_vectors_census import hybrid_pool
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert hybrid_pool('logd')[1] == list(aug.donors('logd'))
    payload = additional_search.worker_importance()
    assert payload == {sf.FIELD: list(aug.METHODS)}
    assert _shared.fingerprint_mismatch({'a': 1}, payload)
    assert _shared.fingerprint_mismatch(payload, {'a': 1})
    assert not _shared.fingerprint_mismatch(payload, payload)
    for step, key in [('paper2', 'c21'), ('search_pruned', 'search_f0'),
                      ('pretraining', 'x'), ('paper3', 's01')]:
        sf.configure(env, settings(), 'logd', step, key)
        assert sf.VARIABLE not in env
    sf.configure(env, settings(), 'tz_her2_binary', 'paper2', 'c02')
    assert sf.VARIABLE not in env
    with pytest.raises(ValueError, match='main search'):
        sf.conditions('caco2')


def test_donors_and_equal_budgets_are_checked_in_the_saved_result():
    x = {'a': {'selected_indices': np.array([1, 5])},
         'augmentation_info': {'maccs': {'selected_indices': np.array([0])}}}
    counts = sf.feature_counts(x)
    assert counts == {'a': 2, 'augmentation_info/maccs': 1}
    row = {'features_by_rep': counts}
    arrays = {v: np.ones((6, 3)) for v in aug.donors('logd')}
    sf.add_widths(row, 'uncapped', arrays)
    with pytest.raises(ValueError, match='Unexpected'):
        sf.check_counts(row, {'a': 6}, 'uncapped', 2, 3)
    with sf.checking(settings(), 'logd', 'paper2', 'c19', {sf.FIELD: list(aug.METHODS)}):
        assert sf.check_counts(row, {'a': 6}, 'uncapped', 2, 3)['augmentation_info/maccs'] == 3
        sf.check_counts(row, {'a': 6}, 'capped', 3, 3)
        with pytest.raises(ValueError):
            sf.check_counts(row, {'a': 6}, 'capped', 2, 3)
        with pytest.raises(ValueError):
            sf.check_counts(row, {'a': 6}, 'uncapped', 1, 3)
        with pytest.raises(ValueError):
            sf.check_counts(row, {'a': 6}, 'none', 3, 3)
        row['augmentation_widths'].pop('maccs')
        with pytest.raises(ValueError, match='Incomplete'):
            sf.check_counts(row, {'a': 6}, 'capped', 3, 3)
    assert sf.conditions() == ('none',)


def test_c02_uses_all_conditions_and_preserves_each_fold_identity():
    data = c02('logd')
    with pytest.raises(ValueError, match='different main search'):
        paper2.validate(data, 'logd', 'c02', settings())
    data['input_fingerprint'] = {sf.FIELD: list(aug.METHODS)}
    first = data['pca_representations'][0]
    for fold in data['per_fold']:
        fold['configs'] = [dict(c, aug_condition=method, score_mean=score)
                           for method, score in [('none', .8), ('capped', .6), ('uncapped', .6)]
                           for c in fold['configs']]
        for model in data['models']:
            for h in fold['heatmap'][model].values():
                h.update(score=.6, aug_condition='capped', tied_conditions=list(aug.METHODS))
            selected = fold['standard_selection'][model]['hybrids'][0]
            selected.update(aug_condition='uncapped', train_score=.6, n_features_built=26,
                            features_by_rep={first: 25, 'augmentation_info/maccs': 1},
                            augmentation_widths={name: 4 for name in aug.donors('logd')})
    data['configs'] = grid._configuration_means(data['per_fold'])
    assert len(data['configs']) == 3 * len(data['models']) * len(data['budgets'])
    assert all(len(x['fold_scores']) == 5 for x in data['configs'])
    paper2.validate(data, 'logd', 'c02', settings())
    selected['aug_condition'] = 'capped'
    with pytest.raises(ValueError):
        paper2.validate(data, 'logd', 'c02', settings())
    selected['aug_condition'] = 'uncapped'
    h['tied_conditions'] = ['capped']
    with pytest.raises(ValueError, match='winning condition'):
        paper2.validate(data, 'logd', 'c02', settings())
    h['tied_conditions'] = list(aug.METHODS)
    fold['configs'].pop()
    with pytest.raises(ValueError, match='Missing c02 training'):
        paper2.validate(data, 'logd', 'c02', settings())


def test_selected_feature_indices_and_width_matched_comparison_include_donors():
    from experiments.papers import diversity_results, feature_selection_results, permutation_results
    from test_papers_diversity_results import diversity_record
    from test_papers_feature_selection_results import _hybrid
    from test_papers_permutation_results import permutation_record
    from experiments.papers.search_inputs import expected_grid

    evidence = {sf.FIELD: list(aug.METHODS)}
    widths = {'left': 20, 'right': 20}
    added = {v: 9 for v in aug.donors('logd')}
    donor = sf.PREFIX + 'maccs'
    with sf.checking(settings(), 'logd', 'paper2', 'c17', evidence):
        item = _hybrid(0, 10, .4)
        item.update(aug_condition='uncapped', label=item['label'] + '/uncapped',
                    augmentation_widths=added, n_features=11,
                    features_by_rep={'left': 2, donor: 9},
                    feature_signature=[[donor, list(range(9))], ['left', [0, 1]]])
        feature_selection_results._hybrid(item, 10, 'svm', widths, 'logd')
        item['feature_signature'][0][1][-1] = 9
        with pytest.raises(ValueError):
            feature_selection_results._hybrid(item, 10, 'svm', widths, 'logd')
    with sf.checking(settings(), 'logd', 'paper2', 'c18', evidence):
        record = diversity_record(budget=10, widths=widths)
        model = next(iter(record['models']))
        group = record['models'][model]['per_budget'][10]
        group['arms']['natural'].update(
            width_built=11, n_reps_used=2, aug_condition='uncapped',
            augmentation_widths=added, features_by_rep={'left': 2, donor: 9})
        group['arms']['uniform_all'].update(
            width_built=11, width_target=11, reps_used=[donor, 'left'], n_reps_used=2)
        diversity_results._conditions(group, model, 10, list(widths), widths, 'logd')
        group['arms']['uniform_all']['reps_used'] = ['left']
        with pytest.raises(ValueError):
            diversity_results._conditions(group, model, 10, list(widths), widths, 'logd')
    with sf.checking(settings(), 'logd', 'paper2', 'c22', evidence):
        record = permutation_record(9606, widths=widths)
        item = record['models']['svm']['hybrids'][0]
        item.update(aug_condition='uncapped', label=item['label'] + '/uncapped',
                    augmentation_widths=added, augmentation_info={'maccs': {'n_features': 8}},
                    n_features=item['n_features'] + 8)
        general, _ = expected_grid('logd', 'full')
        permutation_results._hybrid(item, 'svm', general, widths, record['n_val'], 'logd')
        item['augmentation_info']['maccs']['n_features'] = 0
        with pytest.raises(ValueError):
            permutation_results._hybrid(item, 'svm', general, widths, record['n_val'], 'logd')
