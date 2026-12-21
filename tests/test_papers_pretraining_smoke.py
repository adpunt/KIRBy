"""Use synthetic lists, views and score databases only. No training or Slurm calls."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments import _shared
from experiments.papers import (ledger, plan, pretraining_ready, pretraining_smoke as smoke,
                                representation_cache as views, search_inputs, worker)
from test_papers_pretraining_files import prepared  # noqa: F401


TASK = 'logd'
UNIT = 'chembl_activity__f0'


@pytest.fixture
def source(prepared, tmp_path, monkeypatch):
    pt, repo = prepared
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    ledger.CURRENT_PAPERS_FILE.write_text('other\n')
    source = tmp_path / 'source'
    shared = tmp_path / 'shared'
    shared.mkdir()
    ledger.main(['init', '--run', str(source), '--no-pointer', '--shared-cache', str(shared),
                 '--datasets', TASK])
    current = ledger.PapersLedger(source)
    current.load()
    cfg = current.settings()
    cfg['pretraining'] = pt
    (source / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    row = current.row(TASK)
    for step in ('reps', smoke.STEP):
        group = current.stage_of(row, step)
        group['status'] = 'done'
        for unit in group['units'].values():
            unit.update(status='ok', attempts=2, job='arc:123')
    current.save()
    return current


def _write_searches(current, monkeypatch):
    from experiments.papers import full_search_audit
    from test_papers_saved_search import _stored, engine

    settings = current.settings()
    for k, v in ledger.settings_env(settings, smoke.SEARCH).items():
        monkeypatch.setenv(k, v)
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    folder = Path(settings['cache_dir']) / 'rep_cache' / TASK
    cache = Path(ledger.search_cache(settings, smoke.SEARCH))
    identities = ['C' * (i + 1) for i in range(30)]
    (cache / 'openadmet_train.csv').write_text('SMILES,LogD\n' + ''.join(
        f'{smiles},{i}\n' for i, smiles in enumerate(identities)))
    arrays = {name: np.arange(12000, dtype='float32').reshape(30, 400) + i
              for i, name in enumerate(views.required_views(TASK))}
    for name, values in arrays.items():
        _shared._publish_papers_view(folder / f'{name}.npy', values, identities)
    data = dict(labels=np.arange(30, dtype=float), groups=np.arange(30), task_type='regression',
                reps={k: arrays[k] for k in full_search_audit._representations(TASK)
                      if k not in plan.REPS_EXCLUDED_REPS})
    splits = engine.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'],
                                          5, 42, 'regression')
    for fold, (train, heldout) in enumerate(splits):
        record = search_inputs.record(TASK, data, train, heldout, fold=fold, n=5, seed=42, suffix=None)
        db = _stored(cache, TASK, data, train, fold=fold)
        assert db == write_scores(current.root, TASK, smoke.SEARCH, fold, budgets=[], input_record=record,
                                  labels_hash=record['labels_hash'], groups_hash=record['groups_hash'])
    return data, splits


def test_five_searches_and_no_work_or_changes_in_the_source(source, tmp_path, capsys, monkeypatch):
    from types import SimpleNamespace
    from experiments.orchestrate import ledger as base
    from slurm_scripts import see_every_kind
    from test_papers_saved_search import _lookup, engine

    data, splits = _write_searches(source, monkeypatch)
    # A newer file in shared storage must not replace the input used by all five searches.
    (tmp_path / 'shared' / 'openadmet_train.csv').write_text('SMILES,LogD\nCC,8\n')
    monkeypatch.setenv('KIRBY_DATA_DIR', str(tmp_path / 'other_run'))
    root = tmp_path / 'check'
    before = {p: p.stat().st_mtime_ns for p in source.root.rglob('*')}
    args = ['--source', str(source.root), '--run', str(root), '--dataset', TASK, '--unit', UNIT]
    smoke.main(args)
    assert '5 verified outer folds' in capsys.readouterr().out
    with monkeypatch.context() as patch:
        patch.setattr(smoke.shutil, 'disk_usage', lambda path: SimpleNamespace(free=0))
        with pytest.raises(ValueError, match='free space'):
            smoke.prepare(source.root, root, TASK, UNIT, write=True)
    assert not root.exists()
    smoke.main([*args, '--prepare'])
    assert f'--dataset {TASK} --unit {UNIT} --unit-timeout 600' in capsys.readouterr().out
    assert before == {p: p.stat().st_mtime_ns for p in source.root.rglob('*')}
    assert ledger.CURRENT_PAPERS_FILE.read_text() == 'other\n'
    checked = ledger.PapersLedger(root)
    checked.load()
    settings = checked.settings()
    assert settings['worker_smoke'] is True
    assert [k for k, opened in settings['open'].items() if opened] == ['pretraining']
    row = checked.row(TASK)
    for name in ('reps', smoke.STEP):
        step = checked.stage_of(row, name)
        assert step['status'] == 'done'
        assert all(u['status'] == 'ok' and not u['job'] and not u['attempts']
                   for u in step['units'].values())
    step = checked.stage_of(row, plan.PRETRAINING_STEP)
    assert len(step['units']) == 20
    assert checked.runnable_units(row, step, only_unit=UNIT) == [UNIT]
    monkeypatch.setattr(base, 'this_mem_gb', lambda: 64)
    assert see_every_kind.paper_status(see_every_kind.papers_ledger(root), TASK,
                                       plan.PRETRAINING_STEP, UNIT) == ('READY', '')
    argv, env, output = worker.prepared_command(TASK, row, plan.PRETRAINING_STEP, UNIT, root)
    assert Path(env['KIRBY_CACHE_DIR']) == root / 'cache_reps_excluded'
    assert env['KIRBY_DATA_DIR'] == env['KIRBY_CACHE_DIR']
    assert Path(env['KIRBY_PAPERS_RUN']) == root
    assert str(source.root) not in ' '.join(argv)
    assert Path(output).is_relative_to(root)
    settings_path = root / ledger.SETTINGS_NAME
    original_settings = settings_path.read_bytes()
    incomplete = dict(settings)
    del incomplete['pretraining_check_sha256']
    settings_path.write_text(json.dumps(incomplete))
    assert not checked.runnable_units(row, step, only_unit=UNIT)
    with pytest.raises(ValueError, match='Changed pretraining source'):
        worker.prepared_command(TASK, row, plan.PRETRAINING_STEP, UNIT, root)
    settings_path.write_bytes(original_settings)
    assert checked.runnable_units(row, step, only_unit=UNIT) == [UNIT]
    assert pretraining_ready.report(root) == 0
    assert '5 verified out of 5 completed units' in capsys.readouterr().out
    for key, value in env.items():
        if key.startswith('KIRBY_'):
            monkeypatch.setenv(key, value)
    monkeypatch.setattr(engine, 'get_model', lambda *a, **kw: pytest.fail('A new fit started'))
    monkeypatch.setattr(engine, 'find_best_hybrid', lambda *a, **kw: pytest.fail('A new search started'))
    for fold, (train, _) in enumerate(splits):
        _, selected = _lookup(TASK, data, train, fold)
        assert selected['fold'] == fold and selected['model'] == 'dnn'
        assert selected['score_mean'] == 0.75
    record = json.loads((root / 'pretraining_source.json').read_text())
    assert record['source'] == str(source.root)
    for name, digest in record['sha256'].items():
        original = source.root / 'cache_reps_excluded' / name
        copy = root / 'cache_reps_excluded' / name
        assert not copy.is_symlink() and not copy.samefile(original)
        assert smoke.pretraining_inputs.digest(copy) == digest
    private_csv = root / 'cache_reps_excluded' / 'openadmet_train.csv'
    original_csv = source.root / 'cache_reps_excluded' / private_csv.name
    contents = original_csv.read_bytes()
    assert private_csv.read_bytes() == contents and not private_csv.is_symlink()
    private_csv.write_bytes(contents.replace(b'C,0\n', b'C,8\n'))
    with pytest.raises(ValueError, match='Changed task inputs'):
        worker.prepared_command(TASK, row, plan.PRETRAINING_STEP, UNIT, root)
    assert original_csv.read_bytes() == contents
    private_csv.write_bytes(contents)
    (root / 'pretraining_source.json').write_text('{}')
    with pytest.raises(ValueError, match='Changed pretraining source'):
        worker.prepared_command(TASK, row, plan.PRETRAINING_STEP, UNIT, root)
    with pytest.raises(FileExistsError):
        smoke.prepare(source.root, root, TASK, UNIT, write=True)


def test_compare_records_before_copying_even_when_each_search_passes(source, monkeypatch):
    settings = source.settings()
    markers = []
    for i in range(5):
        db, marker = search_inputs._paths(settings, TASK, smoke.SEARCH, i)
        for path in (db, marker):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b'fixture')
        markers.append(dict(labels_sha256='labels', groups_sha256='groups', views_sha256={'a': 'hash'},
                            view_order=['a'], widths={'a': 10}, train_sha256=f't{i}', heldout_sha256=f'h{i}'))
    monkeypatch.setattr(search_inputs, '_saved', lambda settings, task, search, fold: (markers[fold], None))
    monkeypatch.setattr(pretraining_ready, 'inspect_fold', lambda *a: None)
    monkeypatch.setattr(smoke, '_scores', lambda *a: ())
    assert len(smoke._inventory(settings, TASK)) == 10
    for field in markers[-1]:
        original = markers[-1][field]
        markers[-1][field] = markers[0][field] if field.startswith(('train', 'heldout')) else 'different'
        with pytest.raises(ValueError, match=field):
            smoke._inventory(settings, TASK)
        markers[-1][field] = original


def test_allocation_files_are_specific_to_the_evaluator_and_clean_split(tmp_path):
    from kirby.find_best_hybrid import _cache_root_override, _fold_score_cache_path

    grid = dict(models=['dnn'], internal_evaluators=['rf'], allocation_methods=['power_2'],
                rep_counts=[None], budgets=[10], importance_methods=['deeplift'])
    record = dict(general=grid, inner_folds=1, view_order=['v'], metric='rmse', seed=42, widths={'v': 10})
    with _cache_root_override(tmp_path):
        path = _fold_score_cache_path('example', 'alloc', 0, 'rf', 'a' * 16)
        other = _fold_score_cache_path('example', 'alloc', 0, 'rf', 'a' * 16, noise_id='earlier')
    other.parent.mkdir(parents=True)
    other.write_bytes(b'not a clean score')
    with pytest.raises(ValueError, match='allocation'):
        list(smoke._scores(tmp_path, 'example', record))
    path.write_bytes(b'clean score')
    found = list(smoke._scores(tmp_path, 'example', record))
    assert len(found) == 2 and path in found and other not in found


def test_lists_are_supplied_only_to_the_copy(prepared):
    settings, repo = prepared
    paths = [str(repo / code) for code in smoke.pretraining_inputs.CORPORA]
    original = dict(pretraining=dict(settings, molecule_lists=dict.fromkeys(smoke.pretraining_inputs.CORPORA)))
    copy = json.loads(json.dumps(original))
    smoke._inputs(copy, 'chembl_activity', paths)
    assert list(copy['pretraining']['molecule_lists'].values()) == paths
    assert not any(original['pretraining']['molecule_lists'].values())
    with pytest.raises(ValueError, match='existing'):
        smoke._inputs(copy, 'chembl_activity', paths[::-1])
    with pytest.raises(ValueError, match='both molecule'):
        smoke._inputs(copy, 'chembl_activity', paths[:1])


def test_copy_rejects_changed_or_linked_inputs_and_linked_outputs(tmp_path):
    src = tmp_path / 'source.db'
    src.write_bytes(b'first')
    first = smoke._stamp(src)
    dest = tmp_path / 'out' / src.name
    src.write_bytes(b'second')
    with pytest.raises(ValueError, match='changed'):
        smoke._copy_file(src, dest, first)
    journal = Path(str(src) + '-wal')
    journal.write_bytes(b'unfinished writes')
    with pytest.raises(ValueError, match='journal'):
        smoke._stamp(src)
    journal.rename(tmp_path / 'old')
    link = tmp_path / 'alias'
    link.symlink_to(src)
    with pytest.raises(ValueError, match='private'):
        smoke._stamp(link)
    dest.parent.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match='private'):
        smoke._copy_file(src, dest, smoke._stamp(src))
    assert src.read_bytes() == b'second'


@pytest.mark.parametrize('failure', ['source', 'old', 'active', 'partial', 'held', 'smoke_list',
                                     'inside', 'existing', 'other_run', 'task', 'unit', 'pointer'])
def test_no_destination_on_missing_or_wrong_inputs(source, tmp_path, failure):
    path = source.root
    root = tmp_path / 'new'
    task, unit = TASK, UNIT
    if failure == 'source':
        path = tmp_path / 'link'
        path.symlink_to(source.root, target_is_directory=True)
    elif failure == 'old':
        path = tmp_path / 'run_2026_11_03'
        source.root.rename(path)
    elif failure in ('partial', 'active'):
        row = source.row(TASK)
        if failure == 'active':
            row['claim'] = {'job': 'arc:1'}
        else:
            source.stage_of(row, smoke.STEP)['units']['search_f4']['status'] = 'pending'
        source.save()
    elif failure in ('held', 'smoke_list'):
        st = source.settings()
        st['pretraining']['molecule_lists']['chembl'] = (
            None if failure == 'held' else 'smoke_api_1000.list')
        (source.root / ledger.SETTINGS_NAME).write_text(json.dumps(st))
    elif failure == 'inside':
        root = source.root / 'other'
    elif failure == 'existing':
        root.mkdir()
    elif failure == 'other_run':
        (tmp_path / 'ledger.json').write_text('{}')
    elif failure == 'task':
        task = 'qm9_alpha'
    elif failure == 'unit':
        unit = 'unknown__f0'
    elif failure == 'pointer':
        ledger.CURRENT_PAPERS_FILE.write_text(str(root))
    with pytest.raises((ValueError, FileExistsError)):
        smoke.prepare(path, root, task, unit, write=True)
    assert not root.exists() or (failure == 'existing' and not list(root.iterdir()))
