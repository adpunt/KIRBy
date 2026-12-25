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
    result.write_text(json.dumps(dict(n_targets=30, scope='per_fold', gap_comparison='>=',
                                      named_only=False, per_target=targets,
                                      pooled=pool(targets))))
    with first.locked():
        first.finish_unit(check.NAME, 'paper3', check.UNIT, 'ok', rc=0)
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


def test_find_separate_check_after_disconnect_and_reject_changed_inputs(source, capsys):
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
    early.progress(root, cfg)
    text = capsys.readouterr().out
    assert folder.name in text and '--only moleculeace --retry-timeout' in text
    assert current.path.read_bytes() == record
    token = smoke_retry.attempt_id(folder, current.settings(), *early.BENCHMARK, work)
    assert len(token) == 64
    f = check.benchmark.sources(shared)[0]
    f.write_bytes(f.read_bytes().replace(b'1.0', b'2.0', 1))
    with pytest.raises(ValueError, match='No earlier'):
        early.prepare(root, shared, existing=True)
    private = folder / 'comparisons' / 'moleculeace_benchmark' / f.name
    private.write_bytes(f.read_bytes())
    with pytest.raises(ValueError, match='differ'):
        smoke_retry.attempt_id(folder, current.settings(), *early.BENCHMARK, work)
    work.update(status='ok', rc=0)
    current.save()
    early.progress(root, cfg)
    text = capsys.readouterr().out
    assert 'check saved result' in text and 'MOLECULEACE_CHECK=' not in text
