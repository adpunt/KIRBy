"""Detect missing work before offering more jobs. Never modify a real ledger."""
from copy import deepcopy
from pathlib import Path
import re

from experiments.papers import ledger, paper_results, plan


def _section(paper, heading):
    path = Path(__file__).resolve().parents[1] / f'PAPER_{paper}_OUTLINE.md'
    text = path.read_text(encoding='utf-8')
    marker = f'\n## {heading}\n'
    assert text.count(marker) == 1, (path, heading)
    section = text.split(marker)[1].split('\n## ', 1)[0]
    return re.sub(r'<!--.*?-->', '', section, flags=re.S)


def _experiment_names(section):
    return set(re.findall(r'\b(?:[csn]\d{2}|opig_\w+|hybrid_metric_\w+|meta_learner_\w+)\b',
                          section.lower()))


def test_paper2_report_matches_experiments_to_run_in_the_outline():
    section = _section(2, 'Experiments to run')
    names = _experiment_names(section)
    tentative = {'opig_generator_scoring_swap', 'opig_trastuzumab_enrichment'}
    for name in tentative:
        assert re.search(rf'\b{name}\s+\(tentative\b', section), name
    names.remove('meta_learner_own_hybrids')
    names.add('meta')
    assert names - tentative == set(paper_results.PAPER2), names ^ tentative ^ set(paper_results.PAPER2)


def test_paper3_report_matches_similarity_noise_and_cliff_comparisons():
    section = _section(3, 'Experiments to run')
    names = _experiment_names(section)
    # The noise list is separate. S04 and S06 occur only in a note about removing dependencies.
    noise = set(re.findall(r'\bn\d{2}\b', _section(3, 'Needs work').lower()))
    assert noise == set(paper_results.NOISE) == set(plan.PAPER3_FULL_GRID_NOISE)
    # The outline describes recovery in words. The six AC comparisons and their
    # reference pairs must remain visible even on a checkout that can run only four.
    assert 'hybrid_metric_scores' in names
    names.add('hybrid_metric_recovery')
    cliffs = {'cliff_sets', 'definition_agreement', 'coefficient_overlap', 'error_by_cliff_status',
              'cliff_aware_cleanup', 'substitution_effects', 'prediction_intervals'}
    listed = set(re.findall(r'\x60([a-z_]+)\x60', section))
    if listed & cliffs:
        assert cliffs <= listed, cliffs - listed
    assert set(plan.CLIFF_EXPERIMENTS) <= cliffs
    wanted = names | noise | cliffs
    assert wanted == set(paper_results.PAPER3), wanted ^ set(paper_results.PAPER3)


def test_each_named_result_has_calculations_or_is_reported_missing(tmp_path):
    cfg = ledger.default_settings(tmp_path / 'cache', None)
    state = dict(rows=plan.build_rows())
    lines = list(paper_results.gaps(state, cfg))
    for paper, titles in ((2, paper_results.PAPER2), (3, paper_results.PAPER3)):
        step = f'paper{paper}'
        planned = {paper_results._group(label, key)[1]
                   for _, label, key in paper_results._entries(state['rows'].items(), {step})}
        assert planned <= set(titles), planned - set(titles)
        prefix = f'Paper {paper} | absent from this plan | '
        absent = {title for line in lines if line.startswith(prefix)
                  for title in line.removeprefix(prefix).split(' | ')}
        assert absent == {titles[key] for key in set(titles) - planned}, (paper, absent)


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
