"""Exercise Paper 2 eligibility on a temporary December ledger without contacting Slurm."""
import importlib.util
import json
from pathlib import Path
import sys

import pytest

from _papers_search_fixture import write_scores, write_views
from experiments.papers import audit, enable_augmentation, ledger, main_augmentation
from test_papers_paper2_start import december  # noqa: F401


@pytest.fixture
def preview():
    path = Path(__file__).resolve().parents[1] / 'PAPERS_LEDGER_REVIEW' / 'paper2_arc.py'
    spec = importlib.util.spec_from_file_location('paper2_arc', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def run(december):
    cfg = december.settings()
    cfg['experiments_search'] = 'pruned'
    (december.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    (december.root / 'cache' / 'rep_cache').mkdir(parents=True, exist_ok=True)
    methods = list(main_augmentation.METHODS)
    token = enable_augmentation.change(december.root, methods)
    enable_augmentation.change(december.root, methods, token)
    december.load()
    return december


def _ready_views(run, tasks):
    for task in tasks:
        write_views(run.settings(), task)
    with run.locked():
        for task in tasks:
            step = run.stage_of(run.row(task), 'reps')
            step['units']['reps']['status'] = 'ok'
            run.close_stage_if_done(task, step)


def _complete(run, task, folds):
    with run.locked():
        step = run.stage_of(run.row(task), 'search_pruned')
        for fold in folds:
            write_scores(run.root, task, 'pruned', fold, winners=True, labels_hash=fold + 1)
            step['units'][f'search_f{fold}']['status'] = 'ok'
        run.close_stage_if_done(task, step)


def test_task_and_method_requirements(run, preview, monkeypatch, capsys):
    _ready_views(run, ['cdr_flexibility_l3', 'abagym_EGFR', 'herg_ki'])
    _complete(run, 'cdr_flexibility_l3', range(4))
    _complete(run, 'abagym_EGFR', range(5))
    _complete(run, 'herg_ki', range(5))
    first = preview.report(run.root)
    assert '1 | abagym_EGFR' in first[1]
    assert 'C01 3 (1 without DNN) | C04 2 | C02 1' in first[2]
    assert first[4].endswith('none') and first[5].endswith('abagym_EGFR')
    _complete(run, 'cdr_flexibility_l3', [4])
    files = (run.path, run.root / ledger.SETTINGS_NAME, run.events, run.md)
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}
    monkeypatch.setattr(preview, 'RUN', run.root)
    monkeypatch.setattr(sys, 'argv', ['-'])
    capsys.readouterr()
    preview.main()
    output = capsys.readouterr().out.splitlines()
    assert len(output) == 8
    assert 'closed' in output[0] and '0 eligible now' in output[0]
    assert 'C02 2' in output[2]
    assert output[4].endswith('cdr_flexibility_l3')
    assert output[5].endswith('abagym_EGFR')
    assert 'C33 selected before prediction | none' in output[6] and output[6].endswith('preview 2')
    assert 'herg_ki' not in ' '.join(output)
    assert before == {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in files}


def test_individual_opening_and_running_claim_are_separate(run, preview):
    _ready_views(run, ['herg_ki'])
    cfg = run.settings()
    cfg['early_experiments'] = {'paper2': ['c04']}
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    first = preview.report(run.root)
    assert 'partly open' in first[0] and '1 eligible now' in first[0]
    with run.locked():
        step = run.stage_of(run.row('herg_ki'), 'paper2')
        step['units']['c04'].update(status='running', job='private-worker', attempts=1)
    text = '\n'.join(preview.report(run.root))
    assert '1 marked running | 0 eligible now' in text
    assert 'private-worker' not in text


def test_progress_counts_the_enabled_work_only(run, preview, monkeypatch, capsys):
    _ready_views(run, ['herg_ki', 'cdr_flexibility_l3'])
    cfg = run.settings()
    settings = run.root / ledger.SETTINGS_NAME
    assert preview.progress(run.root)[0].startswith('Paper 2 closed | 0 eligible')
    cfg['early_experiments'] = {'paper2': ['c04']}
    settings.write_text(json.dumps(cfg))
    before = settings.read_bytes(), run.path.read_bytes()
    monkeypatch.setattr(preview, 'RUN', run.root)
    monkeypatch.setattr(sys, 'argv', ['-', '--progress'])
    preview.main()
    output = capsys.readouterr().out
    assert 'Paper 2 partly open | 1 eligible' in output
    assert 'C01 closed | 0 eligible' in output and 'C04 open for regression | 1 eligible' in output
    assert 'C02 closed' in output and 'C33 closed' in output
    assert 'Preview by task' not in output
    assert before == (settings.read_bytes(), run.path.read_bytes())
    with run.locked():
        step = run.stage_of(run.row('herg_ki'), 'paper2')
        step['units']['c04'].update(status='running', job='private-worker', attempts=1)
    lines = preview.progress(run.root)
    assert len(lines) == 6
    assert 'C04 open for regression | 0 eligible | 1 marked running' in lines[2]
    assert 'private-worker' not in ''.join(lines)


def test_incomplete_inputs_do_not_release_c02(run, preview):
    _ready_views(run, ['cdr_flexibility_h3'])
    with run.locked():
        step = run.stage_of(run.row('cdr_flexibility_h3'), 'search_pruned')
        for unit in step['units'].values():
            unit['status'] = 'ok'
        run.close_stage_if_done('cdr_flexibility_h3', step)
    lines = preview.report(run.root)
    assert 'cdr_flexibility_h3' in lines[1] and 'C02 0' in lines[2]


def test_changed_snapshot_and_bounded_output(run, preview, monkeypatch):
    load = audit.Snapshot.load

    def changed(reader):
        saved = load(reader)
        if getattr(reader, '_already_read', False):
            saved['modified'] = True
        reader._already_read = True
        return saved

    monkeypatch.setattr(audit.Snapshot, 'load', changed)
    assert 'Work changed' in preview.report(run.root)[-1]
    assert preview._names([f'task_{n:02}' for n in range(39)]).endswith('and 34 more')
    monkeypatch.setattr(sys, 'argv', ['-', '--apply'])
    with pytest.raises(SystemExit, match='accepts no options'):
        preview.main()


def test_missing_methods_stop_preview(december, preview):
    with pytest.raises(ValueError, match='capped and uncapped'):
        preview.report(december.root)
