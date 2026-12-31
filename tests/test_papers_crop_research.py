"""Check model compatibility independently of initial fit release and validation scores."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PAPERS_LEDGER_REVIEW.crop_arc import coverage, research
from experiments.papers import crop_candidates, crop_sweep


@pytest.fixture(scope='module')
def inputs():
    request, full, _ = coverage.proposal()
    catalog = crop_candidates.inventory(coverage.TASK)
    return request, full, catalog


def _models(catalog, *names):
    return dict(catalog, models=[(m, s) for m, s in catalog['models'] if m in names])


def test_all_proposed_settings_remain_separate_from_replays(inputs):
    request, full, catalog = inputs
    selected = _models(catalog, 'quant_386', 'quant_383', 'breizh_lstm', 'breizh_omniscalecnn',
                       'knn1_difftw', 'boss_classifier', 'multirocket_source')
    models = research._review(request, selected)
    expanded = [m for m in models if 'cases' in m]
    assert len(expanded) == 6
    assert all('cases' not in m for m in models if m['model'] == 'multirocket_source')
    assert {m['family'] for m in models} == {
        'Published splits only', 'Other registered settings', 'Full', 'Additional settings'}
    keys = research._check_fits(request, expanded, set(full))
    assert not full.keys() & keys
    assert len(keys) == 5 * (22 + 14 + 18 + 3 * 8)
    by_model = {m['model']: m for m in expanded}
    assert len(by_model['breizh_lstm']['incompatible']) == 8
    assert by_model['breizh_lstm']['starting_views']['v16'] == ['v21']
    assert set(by_model['breizh_omniscalecnn']['incompatible']) == {'v18', 'v19', 'v20', 'v21'}
    for name in ('knn1_difftw', 'boss_classifier'):
        item = by_model[name]
        assert len(item['single_only']) == 8
        assert not item['starting_views']
        assert set(item['compatible']) == item['single_only'].keys()
    assert research._check_fits(request, [by_model['boss_classifier']], set(full)) <= keys


def test_combined_inputs_are_checked_before_counting(inputs, monkeypatch):
    request, _, catalog = inputs
    original = crop_sweep.specification

    def refuse(task, fit):
        if 'augmentation' in fit['configuration']:
            raise ValueError('Cannot accept the combined input')
        return original(task, fit)

    monkeypatch.setattr(crop_sweep, 'specification', refuse)
    with pytest.raises(ValueError, match='combined input'):
        research._review(request, _models(catalog, 'quant_383'))


def test_inconsistent_input_lists_and_splits_stop_the_check(inputs):
    request, _, catalog = inputs
    edited = deepcopy(request)
    edited['cases']['quant_386_fold_0']['seed'] += 1
    with pytest.raises(ValueError, match='settings for fold 0'):
        research._review(edited, catalog)
    del edited['views']['v0']
    with pytest.raises(ValueError, match='catalogue'):
        research._review(edited, catalog)
