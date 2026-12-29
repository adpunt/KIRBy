"""Exercise the read-only report with both incomplete plans and incomplete inputs."""
from copy import deepcopy
from pathlib import Path
import csv
import json
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import (audit, ledger, paper_requirements, plan, preview_extend,
                                reaction_comparison)


def _snapshot(root):
    current = audit.Snapshot(root)
    current._settings = ledger.default_settings(root / 'cache', None)
    current._settings['experiments_search'] = 'pruned'
    current.state = dict(root=str(root), kind='papers', rows=plan.build_rows())
    return current


def test_inputs_are_missing_even_when_every_comparison_is_named(tmp_path, capsys):
    sample = _snapshot(tmp_path)
    settings = sample.settings(False)
    run = sample.state['rows']
    run['logd']['claim'] = dict(job='arc:123', unit='search_f0')
    logd = sample.stage_of(run['logd'], 'search_pruned')['units']
    logd['search_f0'].update(status='running', job='arc:123', attempts=2)
    logd['search_f1'].update(status='ok', attempts=1)
    logd['search_f2'].update(status='failed', attempts=2)
    assert paper_requirements.report(sample, 2, '')
    start = capsys.readouterr().out
    assert start.count('| unplanned') == 4
    assert 'c21 | 39/39 planned' in start and 'waiting for paper2.c21_admission (39)' in start
    assert 'waiting for views' in start

    # Examples for testing the planner only. None has the required inputs.
    settings['paper2'].update(c03=dict(groups={'test': ['logd', 'caco2']}),
                              modnet_feature_scores={'matbench_jdft2d': {}},
                              transfer_pairs=[['logd', 'herg_ki']],
                              cgr_representations={ds: [] for ds in reaction_comparison.TASKS})
    before = deepcopy(sample.state), deepcopy(settings)
    future, _ = preview_extend.project(sample)
    assert (sample.state, settings) == before
    old, new = preview_extend._units(sample.state), preview_extend._units(future.state)
    assert len(new) == len(old) + 5
    assert all(new[key] == item for key, item in old.items())
    assert preview_extend.project(future)[0].state == future.state
    sample.state = future.state
    assert not paper_requirements.report(sample, 2, '')
    end = capsys.readouterr().out
    assert 'unplanned' not in end
    for explanation in ('paper2.c03.min_datasets', 'paper2.cgr_screen',
                        'Cannot transfer blueprints', 'registration with its published Matbench folds'):
        assert explanation in end
    assert not list(tmp_path.iterdir())


def test_specific_result_separates_switches_from_missing_inputs_and_leaves_files(tmp_path, capsys):
    current = _snapshot(tmp_path)
    current._settings['early_experiments'] = {'paper2': ['c01', 'c04']}
    current.path.write_text(json.dumps(current.state))
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(current._settings))
    snapshot = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(SystemExit) as result:
        ledger.main(['--run', str(tmp_path), 'paper-results', '2', '--needs', 'c21'])
    assert result.value.code == 0
    report = capsys.readouterr().out
    assert 'Paper 2 access · only c01, c04' in report
    line = next(line for line in report.splitlines() if line.startswith('  qm9 c21 |'))
    assert 'waiting for representations' in line and 'paper2.c21_admission' in line
    assert report.count(' c21 | pending') == 39
    assert 'c17' not in report
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == snapshot


def test_december_cliff_plan_exposes_all_missing_units_and_separates_later_folds(tmp_path, capsys):
    sample = _snapshot(tmp_path)
    newer = {'coefficient_overlap', 'substitution_effects', 'prediction_intervals'}
    for row in sample.state['rows'].values():
        step = sample.stage_of(row, 'paper3')
        if step:
            for key in newer:
                step['units'].pop(key, None)
    before = deepcopy(sample.state), deepcopy(sample._settings)
    assert paper_requirements.report(sample, 3, '')
    report = capsys.readouterr().out
    assert 'coefficient_overlap | 0/14 planned' in report
    assert 'substitution_effects | 0/13 planned' in report
    assert 'prediction_intervals | 0/13 planned' in report
    assert 'binary_asymmetric requires 2' in report
    assert report.count('n43 | 170/170 planned') == 2
    assert report.count('Review before opening N43 | 24 regression tasks | 133 on fold 0 | 133 for folds 1') == 1
    assert 'Noise folds 1 to 4' in report
    assert (sample.state, sample._settings) == before
    with pytest.raises(ValueError, match='Unknown'):
        paper_requirements.report(sample, 3, 'c21')


def test_earlier_worker_shows_the_outline_without_enrolling_anything(tmp_path, capsys, monkeypatch):
    reference = Path(__file__).resolve().parents[1] / 'PAPERS_LEDGER_REVIEW' / 'tasks.tsv'
    with reference.open(encoding='utf-8') as f:
        tasks = list(csv.DictReader(f, delimiter='\t'))
    keys = ('coefficient_overlap', 'substitution_effects', 'prediction_intervals')
    for key in keys:
        assert paper_requirements._cliff_outline(key) == {
            (row['task'], 'paper3', key) for row in tasks if key in row['paper3'].split(',')}
    sample = _snapshot(tmp_path)
    group = sample.stage_of(sample.row('logd'), 'paper3')
    group['units']['prediction_intervals'] = {'status': 'pending', 'attempts': 0}
    for name, row in sample.state['rows'].items():
        part = sample.stage_of(row, 'paper3')
        if part and name != 'logd':
            part['units'].pop('prediction_intervals', None)
    before = deepcopy(sample.state)
    original = paper_requirements.paper_results._entries

    def earlier(items, steps, settings=None):
        for name, step, key in original(items, steps, settings):
            if settings is None or key not in keys:
                yield name, step, key

    monkeypatch.setattr(paper_requirements.paper_results, '_entries', earlier)
    assert paper_requirements.report(sample, 3, 'prediction_intervals')
    output = capsys.readouterr().out
    assert '1/13 planned in the saved run' in output and '13 absent from this worker' in output
    assert 'logd prediction_intervals | recorded' in output
    assert 'herg prediction_intervals' not in output
    assert output.count('prediction_intervals | missing') == 12
    sample._settings['paper3']['cliff_experiments'] = ['cliff_sets']
    assert paper_requirements.report(sample, 3, 'coefficient_overlap')
    assert '14 outside the saved selection' in capsys.readouterr().out
    assert before == sample.state and not list(tmp_path.iterdir())


def test_detailed_report_shows_only_holds_for_outstanding_work(tmp_path, capsys, monkeypatch):
    sample = _snapshot(tmp_path)
    p2 = sample.stage_of(sample.row('logd'), 'paper2')
    p2['units']['c01'].update(status='failed', attempts=2)
    sample.stage_of(sample.row('caco2'), 'paper2')['units']['c01'].update(
        status='running', attempts=1, job='arc:123')
    sample.stage_of(sample.row('herg'), 'paper2')['units']['c01'].update(status='ok')
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *a: pytest.fail('unexpected Slurm lookup'))
    assert not paper_requirements.report(sample, 2, 'c01')
    output = capsys.readouterr().out
    assert 'logd c01 | failed | no automatic retry' in output
    assert 'caco2 c01 | running\n' in output
    assert 'herg c01 | ok\n' in output
    assert '1 complete, 1 running, 37 waiting' in output


def test_show_extra_dnn_conflict_before_opening_paper3(tmp_path, capsys):
    from experiments.papers import early_experiments
    from test_papers_empty_search_methods import _pruned_folds

    task = 'abagym_Ang2'
    row = _pruned_folds(tmp_path, task)
    sample = audit.Snapshot(tmp_path)
    sample.state = {'kind': 'papers', 'rows': {task: row}}
    settings = sample._settings = json.loads((tmp_path / ledger.SETTINGS_NAME).read_text())
    for step in ('reps', 'search_pruned'):
        part = sample.stage_of(row, step)
        part['status'] = 'done'
        for unit in part['units'].values():
            unit['status'] = 'ok'
    for access in ('closed', 's01', 'open'):
        settings['open']['paper3'] = access == 'open'
        settings.pop(early_experiments.FIELD, None)
        if access == 's01':
            settings[early_experiments.FIELD] = {'paper3': ['s01']}
        before = deepcopy((sample.state, settings, sample.n43_checks))
        paper_requirements.report(sample, 3, 'n43')
        text = capsys.readouterr().out
        gaussian = [line for line in text.splitlines() if 'abagym_Ang2 n43__gaussian |' in line]
        assert len(gaussian) == 2
        assert text.count('Review before opening N43 | 1 regression task') == 1
        assert 'even when the worker disables tuning' in text
        assert all('no retained importance_methods' in line for line in gaussian)
        if access == 'closed':
            assert 'step paper3 is not open' in gaussian[0]
        if access == 's01':
            assert 'Paper 3 access · only s01' in text
        assert (sample.state, settings, sample.n43_checks) == before
        assert not list((tmp_path / 'cache_pruned').glob('reduced_search/**/*.json'))
    paper_requirements.report(sample, 3, 'n44')
    other = capsys.readouterr().out
    assert 'extra N43 DNN' not in other
    assert 'Review before opening N43' not in other


def test_before_prediction_reports_only_named_c33_and_the_missing_views(tmp_path, capsys):
    from experiments.papers import budget_schedule

    sample = _snapshot(tmp_path / 'run')
    task = 'abagym_EGFR'
    sample._settings['open']['search_pruned'] = True
    sample._settings[budget_schedule.FIELD] = {
        task: dict(settings_from='training_fold', folds=list(range(5)), c33_augmentation=['none'])}
    assert not paper_requirements.report(sample, 2, 'c33')
    lines = capsys.readouterr().out.splitlines()
    assert any(f'Paper 2 access · only c33 on {task} (folds 0, 1, 2, 3, 4)' in s for s in lines)
    assert not any('Paper 2 access · closed' in s for s in lines)
