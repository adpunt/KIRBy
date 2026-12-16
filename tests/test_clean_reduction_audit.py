from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.framework.clean_reduction_audit import audit, minimum_planned, planned
from experiments.reduced_search import Score, Search


GRID = dict(models=['rf', 'svm'], budgets=[10, 20], internal_evaluators=['match', 'rf'],
            importance_methods=['deeplift', 'treeshap'], allocation_methods=['power_2'],
            rep_counts=[2, 3, None])
LISTS = dict(internal_evaluators=['match'], importance_methods=['deeplift'],
             allocation_methods=['power_2'], rep_counts=[None])


def row(model, budget, method, ev, mean):
    return Score(model, budget, (method, 'power_2', ev, None), mean, (mean,), None)


def search(scores, metric='rmse'):
    return Search(dict(metric=metric, rep_pool="{'a': 10, 'b': 20, 'c': 30}"), scores, 0)


def test_smallest_pair_requires_alternate_tie_and_match():
    src = search([row('rf', 10, 'treeshap', 'rf', .2),
                  row('rf', 20, 'deeplift', 'rf', .2),
                  row('svm', 10, 'deeplift', 'svm', .3)])
    assert minimum_planned(src, GRID) == 4
    assert planned(LISTS, GRID, 3) == {'rf': 2, 'svm': 2}
    explicit = dict(LISTS, internal_evaluators=['match', 'rf'], rep_counts=[3, None])
    assert planned(explicit, GRID, 3) == {'rf': 2, 'svm': 4}
    result = audit(src, LISTS, GRID, {})
    assert result['rf']['ties'] == 2
    assert result['rf']['ties_kept'] == 1
    assert result['rf']['gap'] == 0
    assert result['rf']['advantage_lost'] is None
    assert result['svm']['kept'] == 1


def test_minimum_can_require_explicit_evaluator():
    src = search([row('rf', 10, 'deeplift', 'rf', .2),
                  row('svm', 20, 'deeplift', 'rf', .1)])
    assert minimum_planned(src, GRID) == 4
    assert audit(src, LISTS, GRID, {'svm': .2})['svm']['reduced'] is None


@pytest.mark.parametrize('metric,sign', [('rmse', 1), ('r2', -1)])
def test_raw_gap_and_strict_advantage(metric, sign):
    ref = search([row('rf', 10, 'deeplift', 'rf', sign * .4),
                  row('rf', 20, 'treeshap', 'rf', sign * .1),
                  row('svm', 20, 'deeplift', 'svm', sign * .2)], metric)
    scores = audit(ref, LISTS, GRID, {'rf': sign * .4, 'svm': sign * .2})
    assert scores['rf']['best'] == sign * .1
    assert scores['rf']['reduced'] == sign * .4
    assert scores['rf']['gap'] == pytest.approx(.3)
    assert scores['rf']['advantage_lost'] is True
    assert scores['rf']['kept'] == 1
    assert scores['rf']['total'] == 2
    assert scores['svm']['advantage_lost'] is False


def test_one_space_covers_both_models_on_every_outer_fold():
    from experiments.framework.clean_cutoffs import minimum_space, sizes
    a = search([row('rf',10,'treeshap','rf',.1),row('rf',20,'deeplift','rf',.1),
                row('svm',20,'deeplift','svm',.3)])
    b = search([row('rf',20,'treeshap','rf',.2),row('svm',10,'deeplift','rf',.2)])
    assert minimum_space([a],GRID) == LISTS
    shared = minimum_space([a,b],GRID)
    assert shared == minimum_space([b,a],GRID)
    assert sizes(shared,GRID) == {'rf':4,'svm':8}
    for fold in [a,b]:
        assert all(v['gap']==0 for v in audit(fold,shared,GRID,{}).values())


@pytest.mark.parametrize('metric,sign', [('rmse',1),('spearman',-1)])
def test_gain_floor_missing_base_and_tie(metric,sign):
    from experiments.framework.clean_cutoffs import minimum_space, margin_limits
    from experiments.framework.clean_reduction import result
    src = search([row('rf',10,'treeshap','rf',sign*.2),
                  row('rf',20,'deeplift','rf',sign*.21),
                  row('svm',20,'deeplift','svm',sign*.3)],metric)
    exact = minimum_space([src],GRID)
    assert len(exact['importance_methods'])==2
    assert margin_limits(src,GRID,{},.9)['rf']==sign*.2
    limits = margin_limits(src,GRID,{'rf':sign*.4},.9)
    smaller = minimum_space([src],GRID,allowed=[limits])
    assert smaller==LISTS
    out = result(src,src,'rf',sign*.4,smaller,2)
    assert out['loss']==pytest.approx(.01)
    assert out['gain_pct']==pytest.approx(95)
    assert out['advantage']=='advantage retained'
    assert result(src,src,'rf',sign*.21,smaller,2)['advantage']=='advantage lost'


def test_expansion_must_be_smaller_for_each_model():
    from experiments.framework.clean_cutoffs import conditional_space, minimum_space
    grid = dict(GRID, rep_counts=[None], importance_methods=['treeshap','deeplift','other'])
    scores = [row(m,b,imp,'rf', .1 if imp=='deeplift' else .2)
              for m in grid['models'] for b in grid['budgets'] for imp in ('treeshap','deeplift')]
    src = search(scores)
    assert conditional_space([src],grid,3) == minimum_space([src],grid)
