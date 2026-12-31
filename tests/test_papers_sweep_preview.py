"""Review every task released by the shared initial-model switch together."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, model_sweep as sweep, plan, sweep_preview
from test_papers_model_sweep import Synthetic, result, settings
from test_papers_sweep_smoke import snapshot


@pytest.fixture
def named(settings, monkeypatch, tmp_path):
    root = tmp_path / 'papers'
    monkeypatch.setitem(sweep.ADAPTERS, 'other', Synthetic)
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setattr(ledger.L_mod, 'job_alive', lambda *a: pytest.fail('unexpected job check'))
    st = ledger.default_settings(root / 'cache', None)
    st.update(settings)
    st['open'][sweep.STEP] = False
    fits = st[sweep.STEP]['example']['fits']
    st[sweep.STEP]['other'] = {'fits': [deepcopy(fits[0])]}
    fits[0]['configuration'] = dict(device='cpu')
    fits[1]['configuration'] = dict(view={'settings': {'encoder_device': 'cuda'}}, device='cpu')
    fits[1]['comparison'] = dict(source_only=True, requires_gpu=True, input_kind='per_series')
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(st)), st, pointer=False)
    paths = {}
    for task in sweep.tasks(st):
        records = [dict(task=task, unit=unit, spec=spec) for unit, spec in sweep.units(task, st).items()]
        paths[task] = tmp_path / (task + '.jsonl')
        paths[task].write_text(''.join(json.dumps(item) + '\n' for item in records))
    return root, st, paths


def test_closed_switch_shows_both_tasks_without_writing(named, capsys):
    root, _, paths = named
    before = snapshot(root)
    ledger.main(['--run', str(root), 'sweep-preview', '--details', '--expected',
                 *[str(path) for path in paths.values()]])
    out = capsys.readouterr().out
    assert 'shared switch closed | 2 prediction tasks' in out
    assert 'example | 2 fits including 1 source comparisons' in out
    assert 'CPU fits if open 2 | CUDA pending 1 | verified 0' in out
    assert '3 planned fit keys and settings match' in out
    for path in paths.values():
        assert all(json.loads(line)['unit'] in out for line in path.read_text().splitlines())
    with pytest.raises(ValueError, match='other outside supplied lists 1'):
        sweep_preview.preview(root, expected=[paths['example']])
    assert snapshot(root) == before


@pytest.mark.parametrize('issue', ['device', 'limit', 'wrong_task', 'extra', 'repeat', 'bad_json', 'empty'])
def test_edited_inventory_never_verifies(named, issue):
    root, _, paths = named
    before = snapshot(root)
    path = paths['example']
    lines = path.read_text().splitlines()
    first = json.loads(lines[0])
    if issue == 'device':
        first['spec']['configuration']['device'] = 'cuda'
    elif issue == 'limit':
        first['spec']['fit_limit_seconds'] += 1
    elif issue == 'wrong_task':
        first['task'] = 'other'
    elif issue == 'extra':
        lines.append(json.dumps(dict(first, unit='another')))
    elif issue == 'repeat':
        lines.append(lines[0])
    lines[0] = json.dumps(first)
    if issue == 'bad_json':
        lines[0] = '{"task":"example",' + lines[0][1:]
    path.write_text('' if issue == 'empty' else '\n'.join(lines))
    with pytest.raises(ValueError):
        sweep_preview.preview(root, expected=list(paths.values()))
    assert snapshot(root) == before


@pytest.mark.parametrize('changed', ['settings', 'removed_task', 'unplanned_task'])
def test_unplanned_changes_rejected(named, changed):
    root, st, paths = named
    if changed == 'removed_task':
        del st[sweep.STEP]['other']
    elif changed == 'unplanned_task':
        st[sweep.STEP]['example']['fits'].pop()
    else:
        st[sweep.STEP]['other']['fits'][0]['model'] = 'different'
    (root / 'RUN_SETTINGS.json').write_text(json.dumps(st))
    with pytest.raises(ValueError, match='differ'):
        sweep_preview.preview(root)


def test_existing_result_is_read_before_counting_work(named, capsys):
    root, st, paths = named
    record = json.loads(paths['other'].read_text())
    key = record['unit']
    file = sweep.result_file(root, 'other', key)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(dict(result(key, record['spec']), task='other')))
    with pytest.raises(ValueError, match='check saved results'):
        sweep_preview.preview(root)
    current = ledger.PapersLedger(root)
    with current.locked():
        unit = current.row('sweep:other')['stages'][0]['units'][key]
        unit.update(status='ok', attempts=1, seconds=5)
    before = snapshot(root)
    sweep_preview.preview(root)
    assert 'CPU fits if open 1 | CUDA pending 1 | verified 1' in capsys.readouterr().out
    assert snapshot(root) == before


def test_changed_work_and_isolated_checks_are_refused(named, monkeypatch):
    root, st, _ = named
    key = next(iter(sweep.units('other', st)))
    isolated = root.parent / 'isolated'
    ledger.make_sweep_smoke(root, isolated, 'other', key)
    with pytest.raises(ValueError, match='production'):
        sweep_preview.preview(isolated)
    compare = sweep.comparison

    def change(*args):
        updated = deepcopy(st)
        updated['open'][sweep.STEP] = True
        (root / 'RUN_SETTINGS.json').write_text(json.dumps(updated))
        return compare(*args)

    monkeypatch.setattr(sweep, 'comparison', change)
    with pytest.raises(ValueError, match='during the check'):
        sweep_preview.preview(root)


def test_fit_timing_keeps_only_the_matching_key(named):
    class IndividualFits(dict):
        def items(self):
            pytest.fail('A distinct fit cannot supply this time')

    root, _, _ = named
    current = ledger.PapersLedger(root)
    current.load()
    task = current.row('sweep:example')
    step = task['stages'][0]
    step['units'] = units = IndividualFits(step['units'])
    first, second = units
    units[first].update(status='ok', seconds=12)
    assert current.required_wall(task, sweep.STEP, first) == pytest.approx(14.4)
    assert current.required_wall(task, sweep.STEP, second) == 0
    current.unit_timeout = 18
    assert current.required_wall(task, sweep.STEP, second) == 18
    assert current.required_wall(task, sweep.STEP, first) == 18


def test_audit_reads_every_saved_fit_and_refreshes_settings(named, monkeypatch, capsys):
    from experiments.papers import audit

    root, st, _ = named
    current = audit.Snapshot(root)
    current.load()
    current.settings()
    task = 'example'
    name = 'sweep:' + task
    step = current.stage_of(current.row(name), sweep.STEP)
    fits = sweep.units(task, st)
    for key, spec in fits.items():
        path = sweep.result_file(root, task, key)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(result(key, spec)))
        step['units'][key].update(status='ok', attempts=1, seconds=3.5)
    original = sweep.units
    calls = []

    def requested(task, settings):
        calls.append(task)
        return original(task, settings)

    def verify():
        calls.clear()
        errors = []
        audit._report(current, True, errors)
        # This private example omits the paper tasks. Check just the two saved fits.
        return [e for e in errors if e.startswith(name + ' ')]

    monkeypatch.setattr(sweep, 'units', requested)
    before = snapshot(root)
    assert verify() == []
    assert 'Verified | model_sweep | 2 of 2 recorded complete' in capsys.readouterr().out
    assert calls.count(task) == 2  # Rebuild plan, then verify the results together.
    assert snapshot(root) == before
    changed = result(key, spec)
    changed['spec'] = dict(spec, fold=8)
    path.write_text(json.dumps(changed))
    assert any(key in e and 'mismatched' in e for e in verify())
    assert 'Verified | model_sweep | 1 of 2 recorded complete' in capsys.readouterr().out
    path.write_text(json.dumps(result(key, spec)))
    assert verify() == []
    st[sweep.STEP][task]['fits'][-1]['fold'] = 8
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(st))
    current.settings()
    assert any(key in e and 'No matching' in e for e in verify())


def with_extra(base, donor='cadence'):
    import hashlib

    digest = hashlib.sha256(sweep._json(base).encode()).hexdigest()
    extra = dict(admission={'method': 'all'}, donors=[{'view': {'name': donor}}])
    return dict(base, configuration=dict(base['configuration'], augmentation=extra),
                comparison=dict(base['comparison'], augmentation='kirby_c21_admission_1',
                                additional_observations=True, unaugmented_sha256=digest))


def test_pair_report_and_preview_keep_the_exact_key_and_unfinished_fit(named, capsys):
    root, settings, paths = named
    fits = settings[sweep.STEP]['example']['fits']
    fits.extend([with_extra(fits[0]), with_extra(fits[0], 'context')])
    current = ledger.PapersLedger(root)
    current.load()
    current.state['rows'].update(plan.sweep_rows(settings))
    step = current.stage_of(current.row('sweep:example'), sweep.STEP)
    items = list(sweep.units('example', settings).items())
    for pos in (0, 2):
        key, spec = items[pos]
        path = sweep.result_file(root, 'example', key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result(key, spec)))
        step['units'][key].update(status='ok', rc=0)
    step['units'][items[3][0]].update(status='failed', attempts=1)
    current.path.write_text(json.dumps(current.state))
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    before = snapshot(root)
    ledger.main(['--run', str(root), 'sweep-report', 'example', '--pairs'])
    out = capsys.readouterr().out
    assert 'augmentation comparisons 2 | starting fits 1' in out
    assert out.count(items[0][0]) == 2 and items[1][0] not in out
    assert 'With augmentation | 0.3 in 3.5 s' in out
    assert 'ledger failed, file missing' in out
    assert 'held-out error, lower is better' in out
    assert 'outside the archive' in out
    sweep_preview.preview(root, details=True)
    out = capsys.readouterr().out
    assert 'features offered by cadence | starting fit ' + items[0][0] in out
    assert 'features offered by context | starting fit ' + items[0][0] in out
    assert 'example | starting fit | synthetic' in out
    assert snapshot(root) == before


@pytest.mark.parametrize('change', ['model', 'fold', 'seed', 'split', 'preprocessing',
                                    'limit', 'digest', 'source_only', 'starting_view', 'missing'])
def test_pair_cannot_use_a_different_starting_fit(settings, change):
    from experiments.papers import sweep_pairs

    base = settings[sweep.STEP]['example']['fits'][0]
    augmented = with_extra(base)
    fits = {'before': base, 'after': augmented}
    assert sweep_pairs.pairs(fits) == {'after': 'before'}
    if change == 'digest':
        augmented['comparison']['unaugmented_sha256'] = 'f' * 64
    elif change == 'source_only':
        augmented['comparison']['source_only'] = True
    elif change == 'starting_view':
        augmented['configuration']['view_seed'] = 19
    elif change == 'missing':
        del fits['before']
    elif change == 'limit':
        augmented['fit_limit_seconds'] += 1
    else:
        augmented[change] = 1 if change in ('fold', 'seed') else 'changed'
    with pytest.raises(ValueError, match='exact starting fit'):
        sweep_pairs.pairs(fits)
