"""Detect missing work before offering more jobs. Never modify a real ledger."""
from copy import deepcopy

from experiments.papers import ledger, paper_results, plan


def _units(state, name, step):
    return next(s for s in state['rows'][name]['stages'] if s['name'] == step)['units']


def test_known_experiment_cannot_hide_missing_tasks_or_folds(tmp_path):
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    state = dict(rows=plan.build_rows())
    complete = list(paper_results.gaps(state, cfg))
    assert not any('calculations missing' in line or 'outside the current' in line for line in complete)
    tasks = _units(state, 'qm9', 'paper2')
    tasks.pop('c01')
    meta = next(key for key in tasks if plan.META_UNIT_RE.fullmatch(key))
    tasks[meta + '_unrecognised'] = tasks.pop(meta)
    _units(state, 'herg_ki', 'paper3').pop('s01')
    noise = _units(state, 'logd', plan.NOISE_REST_STEP)
    first = next(iter(noise))
    noise.pop(first)
    before = deepcopy(state)
    lines = list(paper_results.gaps(state, cfg))
    assert state == before
    assert set(complete).issubset(lines)
    assert 'Paper 2 | c01 | 1 of 39 calculations missing from this plan | first missing qm9 c01' in lines
    assert f'Paper 2 | meta | 1 of 195 calculations missing from this plan | first missing qm9 {meta}' in lines
    assert 'Paper 3 | s01 | 1 of 30 calculations missing from this plan | first missing herg_ki s01' in lines
    assert any('later noise folds' in line and line.endswith(f'logd {first}') for line in lines)
    assert any('outside the current plan' in line and line.endswith('_unrecognised') for line in lines)


def test_wrong_task_with_same_count_does_not_count_as_coverage(tmp_path):
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    state = dict(rows=plan.build_rows())
    valid = _units(state, 'qm9', 'paper2')
    other = _units(state, 'herg', 'paper2')
    assert 'c04' not in other
    other['c04'] = valid.pop('c04')
    lines = list(paper_results.gaps(state, cfg))
    assert any('1 of 26' in line and line.endswith('qm9 c04') for line in lines)
    assert any('outside the current' in line and line.endswith('herg paper2 c04') for line in lines)


def test_missing_whole_comparison_is_reported_once(tmp_path):
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    state = dict(rows=plan.build_rows())
    for dataset in plan.PAPER3_DATASETS:
        _units(state, dataset, 'paper3').pop('s05')
    lines = list(paper_results.gaps(state, cfg))
    assert sum(paper_results.PAPER3['s05'] in line for line in lines) == 1
    assert not any('first missing' in line and 's05' in line for line in lines)
