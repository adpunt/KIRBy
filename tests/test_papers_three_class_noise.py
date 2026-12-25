"""A two-class injection cannot be applied to the three-class HER2 task."""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, paper_start, plan, worker


@pytest.fixture
def production(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    run = ledger.PapersLedger(tmp_path / 'run')
    settings = ledger.default_settings(run.root / 'cache', None)
    settings['open'].update(search_pruned=True)
    run.init(plan.build_rows(), settings, pointer=False)
    return run


def test_noise_rule_requires_two_classes():
    from experiments.noise.noise_helpers import inject_condition
    def apply(task, classes):
        data = dict(labels=np.arange(120) % classes, task_type='classification', dataset_name=task)
        return inject_condition(data, task, 'binary_asymmetric', .1, 0,
                                train_idx=np.arange(90), groups=np.arange(120))
    with pytest.raises(ValueError, match='requires exactly 2 classes'):
        apply('tz_her2_multiclass', 3)
    assert len(apply('tz_her2_binary', 2)[0]) == 90


def test_undefined_flip_stays_planned_but_cannot_use_an_attempt(production):
    run = production
    with run.locked():
        before = deepcopy(run.state)
        task = 'tz_her2_multiclass'
        row = run.row(task)
        held = []
        for name in ('paper3', plan.NOISE_REST_STEP):
            step = run.stage_of(row, name)
            for key in step['units']:
                reason = plan.noise_condition_hold(task, key)
                if not reason:
                    continue
                held.append((name, key))
                assert '3 classes' in reason and 'requires 2' in reason
                assert run.unit_hold_reason(row, step, key) == reason
                with pytest.raises(ValueError, match='requires 2'):
                    worker.command_for(task, row, name, key, run.root)
                assert not plan.noise_condition_hold('tz_her2_binary', key)
            assert 'n43__uniform' in step['units']
        assert sorted(held) == sorted((s, exp + '__binary_asymmetric')
                                      for s in ('paper3', plan.NOISE_REST_STEP)
                                      for exp in ('n43', 'n44', 'n45'))
        assert plan.noise_condition_hold(task, 'n44_cutoff_sweep__binary_asymmetric__abc')
        assert plan.noise_condition_hold(task, 'n44_variant_cleanups__binary_asymmetric__abc')
        assert not plan.noise_condition_hold(task, 'n44_variant_cleanups__uniform__abc')
        assert not plan.noise_condition_hold('herg', 'n43__binary_asymmetric')
        assert run.state == before


def test_preview_reports_incompatible_conditions_without_changing_anything(production, capsys):
    run = production
    files = [run.path, run.events, run.md, run.root / ledger.SETTINGS_NAME]
    saved = [p.read_bytes() for p in files]
    paper_start.start(run.root)
    text = capsys.readouterr().out
    assert 'tz_her2_multiclass has 3 classes' in text
    assert '3 on fold 0' in text and '3 for folds 1' in text
    assert 'Review before opening N43 | 24 regression tasks | 133 on fold 0 | 133 for folds 1' in text
    assert 'even when the worker disables tuning' in text
    assert [p.read_bytes() for p in files] == saved
