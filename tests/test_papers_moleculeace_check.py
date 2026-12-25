"""Exercise the independent comparison without fitting models or contacting ARC."""
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import audit, ledger, moleculeace_check as check, plan, worker
from experiments.papers.paper3_results import MOLECULEACE_TARGETS
from slurm_scripts import see_every_kind


@pytest.fixture
def source(tmp_path, monkeypatch):
    root, data = tmp_path / 'production', tmp_path / 'inputs'
    data.mkdir()
    for i, target in enumerate(sorted(MOLECULEACE_TARGETS)):
        (data / f'{target}.csv').write_text(
            'smiles,y [pEC50/pKi],cliff_mol\n' + 'C,1.0,0\n' * (1623 + int(i < 24)))
    current = ledger.PapersLedger(root)
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'][plan.PRETRAINING_COMPARISON] = True
    current.init(plan.build_rows(plan.PAPER3_DATASETS), settings, pointer=False)
    pointer = tmp_path / 'CURRENT_PAPERS'
    pointer.write_text('November')
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', pointer)
    return root, tmp_path / 'check', data


def test_only_the_independent_comparison_can_run(source):
    root, dest, data = source
    saved = {p: p.read_bytes() for p in (root / 'ledger.json', root / ledger.SETTINGS_NAME,
                                        ledger.CURRENT_PAPERS_FILE)}
    check.prepare(*source)
    current = see_every_kind.papers_ledger(dest)
    request = SimpleNamespace(what='comparisons', dataset=None, search=None, unit=None)
    job = (check.NAME, 'paper3', check.UNIT)
    assert see_every_kind.paper_groups(current, request) == [[[job]]]
    assert see_every_kind.paper_status(current, *job) == ('READY', '')
    assert audit.run(dest, verify=True) == 0
    assert set(current.state['rows']) == {check.NAME}
    settings = current.settings()
    assert settings['worker_smoke'] and settings['experiments_search'] == 'pruned'
    assert [k for k, v in settings['open'].items() if v] == ['paper3']
    command, env, folder = worker.command_for(check.NAME, current.row(check.NAME), *job[1:], dest)
    assert env['KIRBY_PAPER3'] == '1' and 'KIRBY_PAPER3_SMOKE' not in env
    assert settings['n_outer_folds'] == 5
    copies = folder / 'moleculeace_benchmark'
    assert copies == dest / 'comparisons' / 'moleculeace_benchmark'
    assert command[command.index('--data-dir') + 1] == str(copies)
    assert '--targets' not in command and '--named-only' not in command
    for f in check.benchmark.sources(data):
        copied = copies / f.name
        assert not copied.samefile(f) and f.read_bytes() == copied.read_bytes()
    with pytest.raises(FileExistsError):
        check.prepare(*source)
    copied.write_bytes(copied.read_bytes().replace(b'1.0', b'2.0', 1))
    assert audit.run(dest, verify=True) != 0
    assert all(p.read_bytes() == content for p, content in saved.items())


@pytest.mark.parametrize('problem', ['missing', 'bad label', 'truncated', 'source', 'input folder'])
def test_no_claimable_check_on_bad_inputs_or_overlapping_paths(source, problem):
    root, dest, data = source
    sample = check.benchmark.sources(data)[0]
    if problem == 'missing':
        sample.rename(data / 'wrong_name.csv')
    elif problem == 'bad label':
        sample.write_text(sample.read_text().replace('1.0,0', '1.0,invalid', 1))
    elif problem == 'truncated':
        sample.write_text(sample.read_text()[:-8])
    elif problem == 'source':
        dest = root / 'check'
    else:
        dest = data / 'check'
    with pytest.raises(ValueError):
        check.prepare(root, dest, data)
    assert not dest.exists()


def test_resume_only_on_same_targets(source):
    import json
    from slurm_scripts import papers_early_checks

    root, _, shared = source
    path = root / ledger.SETTINGS_NAME
    settings = json.loads(path.read_text())
    settings['experiments_search'] = 'pruned'
    path.write_text(json.dumps(settings))
    first = papers_early_checks.prepare(root, shared)
    assert papers_early_checks.prepare(root, shared) == first
    file = check.benchmark.sources(shared)[0]
    original = file.read_bytes()
    file.write_bytes(original.replace(b'1.0', b'2.0', 1))
    second = papers_early_checks.prepare(root, shared)
    assert first != second
    assert (first / 'comparisons' / 'moleculeace_benchmark' / file.name).read_bytes() == original
    assert (second / 'comparisons' / 'moleculeace_benchmark' / file.name).read_bytes() == file.read_bytes()


def test_checked_inputs_only_no_results_or_network(source):
    import json
    from experiments.noise import cliff_rules as cr

    root, isolated, shared = source
    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    settings['open']['search_pruned'] = True
    settings['experiments_search'] = 'pruned'
    path = root / ledger.SETTINGS_NAME
    path.write_text(json.dumps(settings))
    first = check.prepare(*source)
    original = path.read_bytes(), current.path.read_bytes()
    production = root / 'comparisons' / 'moleculeace_benchmark'
    args = ['--run', str(root), 'paper3-start', '--only', check.UNIT, '--moleculeace-check', str(isolated)]
    with pytest.raises(SystemExit, match='Finish the five-fold'):
        ledger.main(args + ['--apply'])
    assert not production.exists() and (path.read_bytes(), current.path.read_bytes()) == original

    inputs = first.settings()['moleculeace_check']
    targets = []
    for filename, digest in inputs.items():
        target = Path(filename).stem
        n = len((shared / filename).read_text().splitlines()) - 1
        folds = []
        for i in range(5):
            count = n - len(range(i, n, 5))
            scores = [dict(fold=i, scope='per_fold', similarity=s, gap=g, similarity_used_labels=False,
                           both=0, ours_only=1, theirs_only=0, neither=count-1, n_molecules=count,
                           n_theirs=0, n_ours=1, n_cliff_molecules_ours=1, matthews_correlation=None,
                           recall_of_their_cliffs=None, share_of_ours_in_theirs=0.)
                      for s, need in cr.SIMILARITY_NEEDS.items() if need == 'smiles' for g in cr.GAP_CRITERIA]
            folds.append(dict(fold=i, scope='per_fold', target=target, n_molecules=count,
                              n_cliff_molecules_moleculeace=0, errors={}, rows=scores))
        targets.append(dict(target=target, scope='per_fold', n_molecules=n, _moleculeace_input=digest,
                            per_fold=folds, rows=[r for f in folds for r in f['rows']]))
    result = plan.result_file(isolated, 'paper3', check.NAME, check.UNIT)
    from experiments.opig_moleculeace_cliff_check import pool
    from experiments.papers import timeout_progress

    partial = Path(str(result) + '.partial.jsonl')
    identity = dict(named_only=False, gap=cr.GAP_COMPARISON, per_fold=True, smoke=False)
    records = [dict(t, _identity=identity) for t in targets[:6]]
    records[2]['_moleculeace_input'] = '0' * 64
    records[3]['_identity'] = dict(identity, smoke=True)
    records[4]['per_fold'] = records[4]['per_fold'][:-1]
    records[5]['rows'] = []
    records.append(records[0])
    contents = ''.join(json.dumps(r) + '\n' for r in records).encode() + b'{"target":"\\xe2'
    partial.write_bytes(contents)
    progress = timeout_progress.saved_work(isolated, first.settings(), check.NAME, 'paper3', check.UNIT)
    assert '2 of 30 targets saved on all five training folds | 28 targets left' in progress
    assert partial.read_bytes() == contents and not result.exists()
    assert (path.read_bytes(), current.path.read_bytes()) == original
    partial.write_text(''.join(json.dumps(dict(t, _identity=identity)) + '\n' for t in targets))
    assert '30 of 30 targets saved' in check.saved_progress(isolated, first.settings())
    assert 'final comparison still needs verification' in check.saved_progress(isolated, first.settings())
    with pytest.raises(SystemExit, match='Finish the five-fold'):
        ledger.main(args + ['--apply'])
    result.write_text(json.dumps(dict(n_targets=30, scope='per_fold', gap_comparison='>=',
                                      named_only=False, per_target=targets,
                                      pooled=pool(targets))))
    with first.locked():
        first.finish_unit(check.NAME, 'paper3', check.UNIT, 'ok', rc=0)
    from slurm_scripts import papers_early_checks as early
    assert early._recorded(isolated, (early.BENCHMARK,))
    ledger.main(args)
    assert not production.exists() and (path.read_bytes(), current.path.read_bytes()) == original
    ledger.main(args + ['--apply'])
    ledger.main(args + ['--apply'])
    assert current.path.read_bytes() == original[1]
    assert not plan.result_file(root, 'paper3', check.NAME, check.UNIT).exists()
    current.load()
    row = current.row(check.NAME)
    step = current.stage_of(row, 'paper3')
    assert current.runnable_units(row, step) == [check.UNIT]
    argv, _, _ = worker.command_for(check.NAME, row, 'paper3', check.UNIT, root)
    assert '--no-fetch' in argv and str(production) in argv
    copied = check.verify_private(production, inputs)
    assert all(not p.samefile(shared / p.name) for p in copied)
    # A production directory copied before the input record was introduced must be
    # matched to the successful isolated check. Previewing it never adopts files.
    from experiments.papers import paper3_results
    marker = production / '_checked_sources.json'
    identities = {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in copied}
    marker.unlink()
    assert not current.runnable_units(row, step)
    with pytest.raises(ValueError, match='checked MoleculeACE input record'):
        worker.command_for(check.NAME, row, 'paper3', check.UNIT, root)
    with pytest.raises(ValueError, match='checked MoleculeACE input record'):
        paper3_results._moleculeace(check.UNIT, json.loads(result.read_text()), list(range(5)),
                                    directory=production.parent, settings=current.settings())
    ledger.main(args)
    assert not marker.exists()
    ledger.main(args + ['--apply'])
    assert json.loads(marker.read_text()) == inputs
    assert identities == {p: (p.stat().st_ino, p.stat().st_mtime_ns) for p in copied}
    assert current.runnable_units(row, step) == [check.UNIT]
    paper3_results._moleculeace(check.UNIT, json.loads(result.read_text()), list(range(5)),
                                directory=production.parent, settings=current.settings())
    saved = copied[0].read_bytes()
    copied[0].write_bytes(saved.replace(b'1.0', b'2.0', 1))
    with pytest.raises((ValueError, SystemExit), match='differ'):
        ledger.main(args + ['--apply'])
    with pytest.raises(ValueError, match='differ'):
        worker.command_for(check.NAME, row, 'paper3', check.UNIT, root)
    assert copied[0].read_bytes() != saved
    copied[0].rename(production / 'missing')
    assert not current.runnable_units(row, step)
    copied[0].symlink_to(shared / copied[0].name)
    assert not current.runnable_units(row, step)


@pytest.mark.parametrize('problem', ['missing', 'incomplete', 'wrong_digest', 'linked', 'alias', 'different'])
def test_keep_unverified_private_tables_out_of_the_queue(source, problem, monkeypatch):
    import json
    import shutil

    root, _, data = source
    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    settings['experiments_search'] = 'pruned'
    settings['early_experiments'] = {'paper3': [check.UNIT]}
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    directory = root / 'comparisons' / 'moleculeace_benchmark'
    shutil.copytree(data, directory)
    marker = directory / '_checked_sources.json'
    hashes = check.source_hashes(data)
    filename = next(iter(hashes))
    row = current.row(check.NAME)
    step = current.stage_of(row, 'paper3')
    if problem == 'different':
        file = directory / filename
        file.write_text('unexpected data')
        with pytest.raises(ValueError, match='differ'):
            check.copy_inputs(current, data, hashes)
        assert file.read_text() == 'unexpected data' and not marker.exists()
    elif problem != 'missing':
        if problem == 'incomplete':
            del hashes[filename]
        elif problem == 'wrong_digest':
            hashes[filename] = 'not a digest'
        marker.write_text(json.dumps(hashes))
        if problem == 'linked':
            original = marker.rename(data / marker.name)
            marker.symlink_to(original)
        if problem == 'alias':
            # Some file systems support symbolic links but cannot create hard links.
            from unittest.mock import Mock
            stat = Path.stat

            def multiple_links(path, *args, **kwargs):
                info = stat(path, *args, **kwargs)
                if path == marker:
                    return Mock(st_nlink=2, st_mode=info.st_mode, st_size=info.st_size)
                return info

            monkeypatch.setattr(Path, 'stat', multiple_links)
    assert not current.runnable_units(row, step)
    with pytest.raises(ValueError, match='MoleculeACE input record'):
        worker.command_for(check.NAME, row, 'paper3', check.UNIT, root)


def test_login_report_rereads_completed_moleculeace_before_offering_inputs(source, capsys):
    import json
    from slurm_scripts import papers_early_checks as early

    root, _, shared = source
    cfg = ledger.read_settings(root)
    cfg['experiments_search'] = 'pruned'
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    folder = early.prepare(root, shared)
    current = see_every_kind.papers_ledger(folder)
    work = current.stage_of(current.row(check.NAME), 'paper3')['units'][check.UNIT]
    work.update(status='ok', attempts=1, rc=0)
    current.save()
    result = plan.result_file(folder, 'paper3', check.NAME, check.UNIT)
    result.parent.mkdir(exist_ok=True, parents=True)
    result.write_text('{"n_targets": 0}')
    record = current.path.read_bytes()
    early.progress(root, cfg)
    text = capsys.readouterr().out
    assert 'check saved result' in text and 'Expected 30 completed MoleculeACE' in text
    assert 'MOLECULEACE_CHECK=' not in text and 'moleculeace ok' not in text
    with pytest.raises(ValueError, match='Expected 30 completed MoleculeACE'):
        check.checked_inputs(ledger.PapersLedger(root), folder)
    assert current.path.read_bytes() == record and result.read_text() == '{"n_targets": 0}'


def test_find_separate_check_after_disconnect_and_reject_changed_inputs(source, capsys, monkeypatch):
    import json
    from experiments.orchestrate import runner
    from experiments.papers import smoke_retry
    from slurm_scripts import papers_early_checks as early

    root, _, shared = source
    cfg = ledger.read_settings(root)
    cfg['experiments_search'] = 'pruned'
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    folder = early.prepare(root, shared)
    current = see_every_kind.papers_ledger(folder)
    work = current.stage_of(current.row(check.NAME), 'paper3')['units'][check.UNIT]
    log = runner.log_path(folder, *early.BENCHMARK)
    log.parent.mkdir(exist_ok=True)
    reason = 'Timed check ended after 600 seconds'
    log.write_text(reason + '\n')
    work.update(status='failed', attempts=1, job='arc:7', started='start', ended='end',
                error=reason, log=str(log), seconds=600, rc=124)
    current.save()
    record = current.path.read_bytes()
    # Scheduled augmentation must not hide an independent timeout.
    cfg['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    cfg['searches']['fast']['augmentation'] = ['uncapped']
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    assert early.prepare(root, shared, existing=True) == folder
    early.progress(root, cfg)
    text = capsys.readouterr().out
    assert folder.name in text and '--only moleculeace --retry-timeout' in text
    assert '0 of 30 targets saved on all five training folds | 30 targets left' in text
    monkeypatch.setenv('SLURM_JOB_ID', '8')
    monkeypatch.setattr(early, 'remaining_wall_s', lambda: 3434)
    monkeypatch.setattr(see_every_kind, 'worker_call', lambda *a, **kw: pytest.fail('Unexpected retry'))
    assert not early.run_one(folder, early.BENCHMARK, 600)
    text = capsys.readouterr().out
    assert 'PREVIOUS TIMEOUT |' in text and 'No worker started' in text and reason in text
    assert '--only moleculeace --retry-timeout --use-remaining' in text
    saved = json.loads((folder / 'early_checks.jsonl').read_text())
    assert saved['word'] == saved['previous'] == 'TIMEOUT' and not saved['worker_called']
    assert current.path.read_bytes() == record
    token = smoke_retry.attempt_id(folder, current.settings(), *early.BENCHMARK, work)
    assert len(token) == 64
    f = check.benchmark.sources(shared)[0]
    f.write_bytes(f.read_bytes().replace(b'1.0', b'2.0', 1))
    with pytest.raises(ValueError, match='No earlier'):
        early.prepare(root, shared, existing=True)
    private = folder / 'comparisons' / 'moleculeace_benchmark' / f.name
    private.write_bytes(f.read_bytes())
    early.progress(root, cfg)
    text = capsys.readouterr().out
    assert 'differ' in text and '--only moleculeace --retry-timeout' not in text
    with pytest.raises(ValueError, match='differ'):
        smoke_retry.attempt_id(folder, current.settings(), *early.BENCHMARK, work)
    work.update(status='ok', rc=0)
    current.save()
    early.progress(root, cfg)
    text = capsys.readouterr().out
    assert 'check saved result' in text and 'MOLECULEACE_CHECK=' not in text
