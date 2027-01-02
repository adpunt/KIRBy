"""Exercise December commands with private ledgers and fixed Slurm replies."""
import hashlib
import json
import shlex
import subprocess

import pytest

from experiments.papers import enable_augmentation, plan, retry_failed_searches as retry
from slurm_scripts import papers_december as arc, papers_first_experiments as first
from test_papers_checked_experiments import checked  # noqa: F401
from test_papers_paper2_start import december  # noqa: F401
from test_papers_retry_failed_searches import CHECK, KEY, TASK, example, matching_worker  # noqa: F401


_RUN = arc.run


def _write_split(cfg, task, fold, **changes):
    from experiments.papers import search_inputs
    _, path = search_inputs._paths(cfg, task, 'pruned', fold)
    case = dict(task=task, fold=fold, n_outer_folds=5, seed=42, inner_folds=5,
                metric='mcc', **{k: cfg['searches']['pruned'][k] for k in ('space', 'pruning')})
    case.update({k + '_sha256': v for k, v in arc.CHROMOSOMES[task, fold].items()})
    case.update(changes)
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(json.dumps(case))
    return path


def test_status_reads_two_chromosome_checks_without_opening_another_worker(shell, capsys):
    from experiments.papers import ledger

    cfg = ledger.default_settings(arc.RUN / 'cache', None)
    cfg['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    settings = arc.RUN / 'RUN_SETTINGS.json'
    settings.write_text(json.dumps(cfg))
    a = _write_split(cfg, 'nt_H3K27me3', 1)
    b = _write_split(cfg, 'nt_promoter_tata', 2)
    before = [f.read_bytes() for f in (a, b, settings)]
    arc.main(['status'])
    out = capsys.readouterr().out
    assert out.count('both sets of folds match the Mac') == 2
    assert 'nt_H3K27me3 | original fold 1' in out and 'nt_promoter_tata | original fold 2' in out
    assert [f.read_bytes() for f in (a, b, settings)] == before
    assert len(shell) == 1 and '--status' in shell[0]


@pytest.mark.parametrize('task,fold,count', [('nt_H3K27me3', 1, 10), ('nt_promoter_tata', 2, 9)])
def test_all_ordered_vector_digests_and_widths(tmp_path, capsys, task, fold, count):
    from experiments.papers import ledger

    cfg = ledger.default_settings(tmp_path / 'cache', None)
    ref = arc.CHROMOSOME_INPUTS[task]
    order = list(ref)
    widths = {v: item[0] for v, item in ref.items()}
    hashes = {v: item[1] for v, item in ref.items()}
    key = order[-1]
    path = _write_split(cfg, task, fold, view_order=order, widths=widths, views_sha256=hashes)
    start = path.read_bytes()
    arc.chromosome_inputs(cfg)
    assert f'{count} ordered feature arrays match the saved Mac digests' in capsys.readouterr().out
    assert path.read_bytes() == start
    for differences, expected in (
            (dict(view_order=order[:-1] + order[:1]), 'different set'),
            (dict(view_order=order[::-1]), 'order differs'),
            (dict(view_order=[{}]), 'different set'),
            (dict(widths=dict(widths, **{key: widths[key] + 1})), 'different width or feature values for ' + key),
            (dict(widths=dict(widths, **{key: float(widths[key])})), 'different width or feature values for ' + key),
            (dict(views_sha256=dict(hashes, **{key: '0' * 64})), 'different width or feature values for ' + key),
            (dict(views_sha256=dict(hashes, extra='0' * 64)), 'different set'),
            (dict(views_sha256=None), 'incomplete feature record'),
            (dict(groups_sha256='1' * 64), 'missing or different groups')):
        path.write_text(json.dumps({**json.loads(start), **differences}))
        arc.chromosome_inputs(cfg)
        out = capsys.readouterr().out
        assert expected in out and 'arrays match' not in out


@pytest.mark.parametrize('field', ['train', 'heldout', 'labels', 'groups', 'inner_splits'])
def test_split_check_names_each_difference_and_reports_missing_records(tmp_path, capsys, field):
    from experiments.papers import ledger

    cfg = ledger.default_settings(tmp_path / 'cache', None)
    _write_split(cfg, 'nt_H3K27me3', 1, **{field + '_sha256': '0' * 64})
    arc.chromosome_inputs(cfg)
    out = capsys.readouterr().out
    assert f'missing or different {field}' in out
    assert 'nt_promoter_tata | original fold 2 | no saved input record' in out
    assert 'match the Mac' not in out


@pytest.mark.parametrize('change', [{'seed': 0}, {'inner_folds': 4}, {'n_outer_folds': 3},
                                    {'augmentation': None}, {'fold': True}, {'metric': 'auc'}])
def test_chromosomes_compare_only_the_original_search(tmp_path, capsys, change):
    from experiments.papers import ledger

    cfg = ledger.default_settings(tmp_path / 'cache', None)
    path = _write_split(cfg, 'nt_H3K27me3', 1)
    path.write_text(json.dumps({**json.loads(path.read_text()), **change}))
    arc.chromosome_inputs(cfg)
    assert 'different search settings' in capsys.readouterr().out


def test_unreadable_chromosome_record_cannot_hide_the_other_result(tmp_path, capsys):
    from experiments.papers import ledger

    cfg = ledger.default_settings(tmp_path / 'cache', None)
    path = _write_split(cfg, 'nt_H3K27me3', 1)
    other = _write_split(cfg, 'nt_promoter_tata', 2)
    path.write_text(path.read_text().replace('{', '{"fold":4,', 1))
    arc.chromosome_inputs(cfg)
    out = capsys.readouterr().out
    assert 'cannot verify saved input record' in out and out.count('match the Mac') == 1
    path.rename(tmp_path / 'duplicate')
    path.symlink_to(other)
    arc.chromosome_inputs(cfg)
    assert 'linked input record' in capsys.readouterr().out


def extend(root):
    methods = ['capped', 'uncapped']
    token = enable_augmentation.change(root, methods)
    enable_augmentation.change(root, methods, token)


def test_original_hybrid_and_c04_use_the_same_example_after_adding_searches(checked):
    live = checked.live
    root = live.root
    private = first.checks.prepare(root, existing=True)
    (root / 'cache' / 'rep_cache').mkdir(exist_ok=True, parents=True)
    extend(root)
    settings = live.settings()
    live.load()
    assert settings['searches']['pruned']['augmentation'] == ['capped', 'uncapped']
    assert private == first.checks.prepare(root, existing=True)
    searches = live.stage_of(live.row(checked.task), 'search_pruned')['units']
    assert len(searches) == 15 and searches['search_f3']['status'] == 'ok'
    first.open_checked(root, ['c04'])
    assert checked.live.settings() == settings
    first.open_checked(root, ['c04'], apply=True)
    assert live.settings() == {**settings, 'early_experiments': {'paper2': ['c04']}}
    assert not live.settings()['open']['paper3']
    assert first.checks.prepare(root, existing=True) == private
    first.open_checked(root, ['c04'], apply=True)
    assert live.settings() == {**settings, 'early_experiments': {'paper2': ['c04']}}


def test_retry_after_both_searches_keeps_earlier_failures(example, matching_worker):
    current = example
    # AbCoV KD has no donor views. A second task needs both added searches.
    with current.locked():
        current.state['rows']['herg_ki'] = plan.build_rows(['herg_ki'])['herg_ki']
    step = current.stage_of(current.row(TASK), retry.STEP)
    records = {k: dict(v) for k, v in step['units'].items()}
    token = retry.review(current.root, CHECK)
    extend(current.root)
    assert token == retry.review(current.root, CHECK)
    retry.review(current.root, CHECK, token)
    current.load()
    step = current.stage_of(current.row(TASK), retry.STEP)
    assert KEY in current.runnable_units(current.row(TASK), step)
    for key, original in records.items():
        unit = step['units'][key]
        assert all(unit[k] == v for k, v in original.items())
        assert retry.approved(unit) == (key == KEY)


@pytest.fixture
def shell(tmp_path, monkeypatch):
    saved = tmp_path / 'run'
    saved.mkdir()
    (saved / 'RUN_SETTINGS.json').write_text(json.dumps({'searches': {'pruned': {}}}))
    (saved / 'ledger.json').write_text('{}')
    queue = tmp_path / 'reader.pyz'
    queue.write_bytes(b'reader')
    monkeypatch.setattr(arc, 'RUN', saved)
    monkeypatch.setattr(arc, 'QUEUE', queue)
    monkeypatch.setattr(arc, 'QUEUE_DIGEST', hashlib.sha256(queue.read_bytes()).hexdigest())
    monkeypatch.setattr(arc, 'REPO', tmp_path / 'KIRBy')
    monkeypatch.setattr(arc, 'HERE', tmp_path / 'reviewed file.py')
    for name in ('SLURM_JOB_ID', 'SLURM_JOB_PARTITION', 'SLURM_CLUSTER_NAME'):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(arc, 'git', lambda *args: 'similarity-metrics-study' if args[0] == 'branch' else arc.OLD)
    calls = []

    def refuse(*args, **kwargs):
        pytest.fail(f'Unexpected subprocess {args}')

    monkeypatch.setattr(subprocess, 'run', refuse)

    def fake(args, **kwargs):
        calls.append(args)
        if 'status' in args or '--status' in args:
            return 'Remaining | 13 confirmed active | 103 ready | 3,618 cannot start now\n'
        if '--ahead' in args:
            return 'Preview only | 17 additional ARC jobs | --preview-id 1234567890abcdef\n'
        if '--methods' in args:
            return ('Main pruned search | 31 tasks with augmentation features | original plus capped and uncapped\n'
                    'Additional searches | 310 | original scores and attempts retained\n'
                    'Preview only | 11112222333344445555 | no changes or submissions\n')
        if '--check' in args:
            return 'Preview only | 16 reviewed retries | --apply aaaaaaaaaaaaaaaaaaaa\n'
        assert '--only' in args

    monkeypatch.setattr(arc, 'run', fake)
    return calls


def session(monkeypatch):
    for name, value in [('CLUSTER_NAME', 'arc'), ('JOB_PARTITION', 'interactive'), ('JOB_ID', '123')]:
        monkeypatch.setenv('SLURM_' + name, value)


def test_open_paper2_refuses_login_and_other_actions(shell, monkeypatch):
    with pytest.raises(ValueError, match='interactive allocation'):
        arc.main(['open-paper2'])
    with pytest.raises(SystemExit):
        arc.main(['queue', '--wait'])
    with pytest.raises(SystemExit):
        arc.main(['open-paper2', '--preview-id', 'a' * 16])
    assert shell == []
    session(monkeypatch)
    monkeypatch.setattr(arc.socket, 'gethostname', lambda: 'arc-login01')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: '123|interactive|RUNNING|2:10:00|4|16G|arc-c297')
    with pytest.raises(ValueError, match='this ARC node'):
        arc.main(['open-paper2'])
    assert shell == []


@pytest.mark.parametrize('active,reason', [(6, ''), (0, '1 other claims to check'),
                                            (0, '1 other or unconfirmed'), (0, 'Work changed during this report.')])
def test_open_paper2_keeps_the_active_worker(shell, monkeypatch, active, reason, capsys):
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps({'open': {'paper2': False}}))
    monkeypatch.setattr(arc, '_paper2_session', lambda: 1200)
    monkeypatch.setattr(arc, 'run', lambda *a, **kw:
                        f'Remaining | {active} confirmed active | 320 ready | 0 cannot start now\n{reason}\n')
    arc.main(['open-paper2', '--wait'])
    assert 'Worker unchanged' in capsys.readouterr().out
    assert not list(arc.RUN.parent.glob('paper2_open_*'))


@pytest.mark.parametrize('failure', ['', 'c01', 'c04', 'missing'])
def test_open_paper2_uses_both_installed_checks_independently(shell, monkeypatch, failure, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc.socket, 'gethostname', lambda: 'arc-c297')
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: '123|interactive|RUNNING|3:57:01|4|16384M|arc-c297')
    calls = []
    version = [arc.OLD]
    monkeypatch.setattr(arc, 'revision', lambda: version[0])
    pauses = []
    monkeypatch.setattr(arc.time, 'sleep', pauses.append)
    config = arc.RUN / 'RUN_SETTINGS.json'
    saved = {'open': {'paper2': False, 'paper3': False}, 'searches': {'pruned': {'augmentation': ['capped', 'uncapped']}}}
    config.write_text(json.dumps(saved))

    def install(head, *, target):
        assert head == arc.OLD and target == arc.CROP_CHECK and pauses == [300]
        assert json.loads(config.read_text()) == saved
        calls.append('install')
        version[0] = target

    def run(args, **kw):
        assert '--ahead' not in args and '--preview-id' not in args
        if '--status' in args or 'status' in args:
            n = 0 if pauses else 6
            return (f'Remaining | {n} confirmed active | 320 ready | 0 cannot start now\n'
                    'Now | 64G | 320 calculations | 377 waiting ARC jobs | 320 matched | 0 uncovered | '
                    '299 without measured times\n' + 'arc:123456\n' * 500)
        assert version[0] == arc.CROP_CHECK
        key = args[args.index('--only') + 1]
        assert args == [*arc.PY, str(arc.SCRIPTS / 'papers_first_experiments.py'), '--run', str(arc.RUN),
                        '--only', key, *(['--without-dnn'] if key == 'c01' else []), '--apply']
        calls.append(key)
        log = kw['log']
        print('arc:123456\n' * 500, file=log)
        if key == failure:
            print('Check the independent experiments. Example missing.', file=log)
            raise subprocess.CalledProcessError(1, args)
        print(f'{key.upper()} | ready now 0 | after opening 12', file=log)
        if failure == 'missing' and key == 'c01':
            return
        data = json.loads(config.read_text())
        early = data.setdefault('early_experiments', {})
        if key == 'c01':
            early['c01_tasks'] = {'cdr_flexibility_l3': ['xgboost', 'lightgbm']}
        else:
            early['paper2'] = ['c04']
        config.write_text(json.dumps(data))

    monkeypatch.setattr(arc, 'install', install)
    monkeypatch.setattr(arc, 'run', run)
    if failure:
        with pytest.raises(ValueError, match='verified opening'):
            arc.main(['open-paper2', '--wait'])
    else:
        arc.main(['open-paper2', '--wait'])
        prior = config.read_bytes()
        arc.main(['open-paper2'])
        assert config.read_bytes() == prior
    assert calls == ['install', 'c01', 'c04'] + ([] if failure else ['c01', 'c04'])
    result = json.loads(config.read_text())
    changes = result.pop('early_experiments')
    assert result == saved
    assert ('c01_tasks' in changes) == (failure not in ('c01', 'missing'))
    assert ('c04' in changes.get('paper2', [])) == (failure != 'c04')
    output = capsys.readouterr().out
    assert 'arc:123456' not in output and len(output.splitlines()) < 21
    assert ('C01 | open in' in output) == ('c01_tasks' in changes)
    assert ('C04 | open in' in output) == ('paper2' in changes)
    assert '12 ready in the preview' in output


def test_compact_counts_require_all_methods_on_the_same_fold(december, monkeypatch, capsys):
    from _papers_search_fixture import plan_all_methods

    monkeypatch.setattr(arc, 'RUN', december.root)
    cfg = plan_all_methods(december)
    snapshot = json.loads(december.path.read_text())
    records = snapshot['rows']
    # A completed original alone suffices for EGFR. DDG also needs both additions.
    def search(name):
        return december.stage_of(records[name], 'search_pruned')['units']
    for item in search('abagym_EGFR').values():
        item['status'] = 'ok'
    ddg = search('ddg_combined')
    for k in ('search_f0', 'search_f1', 'search_f0__capped', 'search_f1__uncapped'):
        ddg[k]['status'] = 'ok'
    ddg['search_f0__uncapped']['status'] = 'running'
    ddg['search_f1__capped']['status'] = 'failed'
    ddg['search_f2']['status'] = 'skipped'
    for step in ('reps', 'pretraining_searches', 'paper2', 'paper3', 'paper3_noise_rest'):
        entries = december.stage_of(records['herg_ki'], step)['units']
        next(iter(entries.values()))['status'] = 'ok'
    lines = arc._recorded(cfg, snapshot)
    assert 'builds 1 of 39 | pretraining searches 1 of 55 | Paper 2 1 of 877' in lines[0]
    assert 'Paper 3 including later noise 2 of 1,840' in lines[0]
    assert 'original 7 of 195 | capped 1 of 155 | uncapped 1 of 155' in lines[1]
    assert '5 of 195 folds | 1 of 39 tasks | scores unchecked' in lines[2]

    ddg['search_f0__uncapped']['status'] = 'ok'
    december.path.write_text(json.dumps(snapshot))
    before = {p: p.read_bytes() for p in (december.path, december.root / 'RUN_SETTINGS.json')}
    capsys.readouterr()
    arc.recorded_progress(cfg)
    output = capsys.readouterr().out
    assert '6 of 195 folds | 1 of 39 tasks' in output and 'uncapped 2 of 155' in output
    assert all(p.read_bytes() == data for p, data in before.items())

    # A damaged or swapped request list must not make a missing method look complete.
    saved = ddg.pop('search_f1__capped')
    with pytest.raises(ValueError):
        arc._recorded(cfg, snapshot)
    ddg['search_f1__capped'] = saved
    egfr = search('abagym_EGFR')
    for k in list(ddg):
        if '__' in k:
            egfr[k] = ddg.pop(k)
    with pytest.raises(ValueError):
        arc._recorded(cfg, snapshot)


def test_earlier_plan_and_changed_settings_in_compact_counts(december, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'RUN', december.root)
    cfg = december.settings()
    capsys.readouterr()
    arc.recorded_progress(cfg)
    output = capsys.readouterr().out
    assert 'original 0 of 195' in output and 'capped' not in output
    cfg['seed'] = 43
    arc.recorded_progress(cfg)
    output = capsys.readouterr().out
    assert 'counts unavailable' in output and 'recorded complete' not in output


def test_active_status_and_apply_are_separate(shell, capsys):
    arc.main([])
    output = capsys.readouterr().out
    assert 'searches 11112222333344445555' in output
    assert 'install' not in output and 'unchanged' in output
    assert len(shell) == 2
    assert not any('--apply' in args for args in shell)
    arc.main(['searches', '11112222333344445555'])
    assert shell[-1][-5:] == ['--methods', 'capped', 'uncapped', '--apply', '11112222333344445555']
    assert not any('--ahead' in args for args in shell)


@pytest.mark.parametrize('active', [True, False])
def test_install_requires_an_idle_run_in_an_interactive_allocation(shell, monkeypatch, active):
    if active:
        session(monkeypatch)
    with pytest.raises(ValueError, match='unchanged|interactive'):
        arc.main(['install'])


@pytest.mark.parametrize('text', ['Missing claims', 'Remaining | 1 confirmed active |',
                                  'Remaining | 0 confirmed active |\nRemaining | 0 confirmed active |'])
def test_unclear_status_is_not_permission_to_install(text):
    assert not arc.idle(text)


@pytest.mark.parametrize('version', [arc.OLD, arc.PREVIOUS, arc.WORKER])
def test_queue_prints_one_command_for_the_current_request_only(shell, monkeypatch, version, capsys):
    monkeypatch.setattr(arc, 'revision', lambda: version)
    arc.main(['queue'])
    out = capsys.readouterr().out
    assert out.count('--preview-id') == 1
    line, = (s for s in out.splitlines() if '--preview-id' in s)
    assert shlex.split(line) == ['python3', '-B', str(arc.HERE), 'queue', '--preview-id',
                                 '1234567890abcdef']
    assert len(shell) == 1 and '--preview-id' not in shell[0]
    assert ('--dry-run' in shell[0]) == (version != arc.OLD)


@pytest.mark.parametrize('version', [arc.OLD, arc.WORKER])
def test_advance_preview_keeps_requested_count_without_printing_job_ids(shell, monkeypatch, capsys, version):
    monkeypatch.setattr(arc, 'revision', lambda: version)
    ids = ', '.join(str(j) for j in range(14400000, 14400500))
    token = 'abcd1234abcd1234'
    pending = 'Held by user on this run, excluded from waiting | ' + ids + '\n'
    advance = ('Advance jobs of at least 2-00:00:00 | 39 requested | '
               '37 already waiting beyond ready work | 2 to add\n')
    warning = 'Advance jobs can start before the next work opens and leave without a calculation.\n'
    totals = ('375 waiting ARC jobs | 338 ready calculations | 0 uncovered | '
              'longer jobs needed 0 | 306 without matching times\n')
    line = '2 jobs on arc medium, 2-00:00:00, 8 CPUs, 64G, estimated start unknown\n'

    def preview(args, **options):
        shell.append(args)
        assert args[-6:] == ['--ahead', '39', '--time', '2-00:00:00', '--longer', '3-00:00:00']
        assert '--preview-id' not in args and ('--dry-run' in args) == (version != arc.OLD)
        assert options == dict(capture=True, silent=True, read_error=True)
        return (pending + totals + advance + warning + line) * 20 + (
            f'Preview only | 2 additional ARC jobs | --preview-id {token}\n')

    monkeypatch.setattr(arc, 'run', preview)
    arc.main(['queue', '--ahead', '39'])
    output = capsys.readouterr().out
    assert len(shell) == 1
    assert len(output.splitlines()) == 8 and '14400000' not in output
    assert output.startswith(totals + advance + warning + line)
    assert arc.command('queue', '--ahead', '39', '--preview-id', token) in output
    assert output.endswith(arc.command('queue', '--ahead', '39') + '\n')


@pytest.mark.parametrize('bad', [['status', '--ahead', '1'], ['queue', '--ahead', '-1'],
                                 ['queue', '--ahead', 'two'], ['queue', '--ahead', '1,2'],
                                 ['counts', '--ahead', '0'], ['allocation', '--ahead', '39']])
def test_reject_invalid_advance_requests_before_checking_slurm(shell, bad):
    with pytest.raises(SystemExit):
        arc.main(bad)
    assert not shell


@pytest.mark.parametrize('version', [arc.OLD, arc.WORKER])
@pytest.mark.parametrize('rejected', [True, False])
@pytest.mark.parametrize('ahead', [0, 39])
def test_receipts_preserve_all_ids_offscreen(shell, monkeypatch, capsys, version, rejected, ahead):
    monkeypatch.setattr(arc, 'revision', lambda: version)
    monkeypatch.setattr(arc.socket, 'gethostname', lambda: 'arc-login02')
    receipts = ''.join(f'submitted {i};arc\n' for i in range(10000, 10400))
    token = '1234567890abcdef'
    args = ['queue', '--ahead', str(ahead)] if ahead else ['queue']
    confirmed = [x for x in arc.queue_args(version, status=False, ahead=ahead) if x != '--dry-run']
    assert confirmed[confirmed.index('--ahead') + 1] == str(ahead)
    confirmed.extend(['--preview-id', token])

    def send(args, *, cwd, stdout, stderr, check):
        shell.append(args)
        assert args[-len(confirmed):] == confirmed and len(args) == 4 + len(confirmed)
        assert args[0:2] == ['bash', '-c'] and args[3] == 'papers'
        assert cwd == arc.REPO and check and stderr == subprocess.STDOUT
        stdout.write(receipts)
        if rejected:
            stdout.write('FAILED: unavailable\n')
            raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(arc, 'run', _RUN)
    monkeypatch.setattr(subprocess, 'run', send)
    if rejected:
        with pytest.raises(ValueError, match='coverage'):
            arc.main([*args, '--preview-id', token])
    else:
        arc.main([*args, '--preview-id', token])
    assert len(shell) == 1
    text = capsys.readouterr().out
    assert len(text.splitlines()) <= 4 and '10000' not in text
    assert f'400 | failures reported | {int(rejected)}' in text
    log, = arc.RUN.parent.glob('queue_*.log')
    assert log.read_text().startswith(receipts)


def test_no_implicit_submission_from_status_or_interactive_job(shell, monkeypatch):
    token = ['--preview-id', 'a' * 16]
    for args in [token, ['status', *token], ['counts', *token], ['queue', '--preview-id', 'bad']]:
        with pytest.raises(SystemExit):
            arc.main(args)
    session(monkeypatch)
    with pytest.raises(ValueError, match='ARC login'):
        arc.main(['queue', *token])
    assert not shell


def test_changed_queue_reader_refused_before_launch(shell):
    arc.QUEUE.write_bytes(b'changed')
    with pytest.raises(ValueError, match='queue reader'):
        arc.main(['queue'])
    assert not shell


@pytest.mark.parametrize('args', [['review'], ['retries', 'f' * 20], ['c04']])
def test_older_checkout_cannot_activate_new_work(shell, monkeypatch, args):
    session(monkeypatch)
    with pytest.raises(ValueError, match='reviewed worker'):
        arc.main(args)
    assert not shell


def test_two_independent_checks_before_release(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    session(monkeypatch)
    arc.main(['review'])
    assert len(shell) == 2 and not any('--apply' in args for args in shell)
    assert shell[0].count('--check') == 3 and shell[1][-2:] == ['--only', 'c04']
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith('python3 ')]
    assert len(lines) == 3 and lines[-1] == arc.command('c01-check')
    for label in lines[:2]:
        argv = shlex.split(label)
        assert argv[:3] == ['python3', '-B', str(arc.HERE)]
        arc.main(argv[3:])
    assert shell[2][-2:] == ['--apply', 'a' * 20]
    assert shell[3][-3:] == ['--only', 'c04', '--apply']
    assert not any('paper3' in args or '--preview-id' in args for args in shell)


def test_optional_c04_run_needs_the_larger_allocation(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'selected', lambda: {'c04'})
    arc.c04(apply=True)
    out = capsys.readouterr().out
    assert '8 CPUs and 64G' in out and '--interactive-distances start' in out


def test_one_unavailable_review_does_not_suppress_the_other(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    session(monkeypatch)
    def fail():
        raise ValueError('different attempts')
    monkeypatch.setattr(arc, 'retries', fail)
    with pytest.raises(ValueError, match='No changes'):
        arc.main(['review'])
    assert shell[-1][-2:] == ['--only', 'c04']
    assert ' c04' in capsys.readouterr().out


def test_install_uses_only_the_pinned_revision_after_an_idle_check(shell, monkeypatch, capsys):
    session(monkeypatch)
    version = arc.OLD

    def fake_git(*args):
        if args[0] == 'branch':
            return 'similarity-metrics-study'
        if args[0] == 'rev-parse':
            return version
        if args[0] == 'merge-base':
            assert args == ('merge-base', '--is-ancestor', arc.WORKER, 'FETCH_HEAD')
            return ''
        assert args == ('show', arc.WORKER + ':tests/slurm_scripts/papers_install.sh')
        return '# reviewed installer'

    def install(args, *, cwd, input, text, check, stdout, stderr):
        nonlocal version
        assert args == ['bash', '-s', '--', '--install', arc.WORKER, str(arc.RUN)]
        assert input == '# reviewed installer\n' and cwd == arc.REPO and text and check
        assert stderr == subprocess.STDOUT
        stdout.write('JobId=14441923\n' * 500)
        version = arc.WORKER

    monkeypatch.setattr(arc, 'git', fake_git)
    monkeypatch.setattr(arc, 'run', lambda *args, **kw: 'Remaining | 0 confirmed active | 100 ready | 0 closed\n')
    monkeypatch.setattr(subprocess, 'run', install)
    arc.main(['install'])
    assert version == arc.WORKER
    text = capsys.readouterr().out
    assert arc.command('review') in text and 'JobId=' not in text
    report, = arc.RUN.parent.glob('install_*.log')
    assert str(report) in text and report.read_text().count('JobId=') == 500


def test_wrong_revision_and_malformed_preview_do_not_write(shell, monkeypatch):
    monkeypatch.setattr(arc, 'git', lambda *args: 'similarity-metrics-study' if args[0] == 'branch' else 'f' * 40)
    with pytest.raises(ValueError, match='revision'):
        arc.main(['searches', '1' * 20])
    for args in (['searches', '0' * 16], ['retries'], ['c04', '0' * 20], ['queue', '0' * 20]):
        with pytest.raises(SystemExit):
            arc.main(args)
    assert not shell


def test_no_demand_does_not_print_a_submission_command(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'run', lambda *args, **kw: 'Enough waiting jobs for all ready work.\n')
    arc.main(['queue'])
    out = capsys.readouterr().out
    assert '--preview-id' not in out and 'Enough waiting jobs' in out


def test_underlying_reader_gets_the_project_environment(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'REPO', tmp_path)
    (tmp_path / 'setup.sh').write_text('test "$KIRBY_SKIP_INSTALLS" = 1 && export TEST_PAPERS_SETUP=ready\n')
    out = arc.run(['bash', '-c', 'echo "$TEST_PAPERS_SETUP/$1"', 'worker', 'argument with spaces'], capture=True)
    assert out == capsys.readouterr().out == 'ready/argument with spaces\n'



@pytest.mark.parametrize('args', [[], ['counts'], ['details'], ['--details']])
def test_queue_displays_totals_only_even_for_hundreds_of_jobs(shell, monkeypatch, capsys, args):
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps(
        {'searches': {'pruned': {'augmentation': ['capped', 'uncapped']}}}))
    ids = ', '.join(f'arc:{i}' for i in range(10000, 10400))

    def read(command, **kw):
        shell.append(command)
        assert kw['capture'] and kw['silent'] and kw['read_error']
        return ('Remaining | 400 confirmed active | 338 ready | 3,688 cannot start now\n'
                'Now | 64G | 338 calculations | 377 waiting ARC jobs | 338 matched | '
                '0 uncovered | 306 without measured times\n'
                'Progress | 400 active | 400 needing attention\n'
                f'WALL RISK | 400 affected | {ids}\n'
                'Use --details to see every job\n' +
                'SLOW | qm9 search_pruned search_f0 | arc job 1234 interactive | wall left 5 min\n' * 400)

    monkeypatch.setattr(arc, 'run', read)
    arc.main(args)
    out = capsys.readouterr().out
    assert '377 waiting ARC jobs' in out and '338 ready' in out and 'WALL RISK | 400 affected' in out
    assert all(token not in out for token in ('arc:', 'arc job ', 'wall left', '--details'))
    assert len(shell) == (1 if args else 2) and all('--details' not in request for request in shell)
    assert ('--track' in shell[0]) == (not args) and '--track' not in shell[-1]
    if args:
        assert len(out.splitlines()) == 4 and max(map(len, out.splitlines())) < 160


@pytest.mark.parametrize('args', [['--details'], ['details']])
def test_old_details_command_uses_only_totals_without_tracking(shell, args):
    arc.main(args)
    assert len(shell) == 1 and shell[0] == [*arc.PY, str(arc.QUEUE), '--status']


def test_first_check_can_run_in_a_private_copy_while_workers_are_active(shell, monkeypatch, capsys):
    session(monkeypatch)
    paths = []
    folder = arc.RUN.parent / ('preview_' + arc.C01_CHECK + '_' + 'b' * 20)
    folder.mkdir()

    def copy(args, *, cwd, input, text):
        assert args[-3:] == ['--prepare-check', arc.C01_CHECK, str(arc.RUN)]
        assert cwd == arc.REPO and input == arc.OLD + '\n' and text
        return str(folder) + '\n'

    def run(args, **kwargs):
        assert kwargs['folder'] == folder and kwargs['read_error']
        assert args[-4:] == ['--only', 'c01', '--without-dnn', '--check-c01']
        paths.append(args)

    monkeypatch.setattr(subprocess, 'check_output', copy)
    monkeypatch.setattr(arc, 'run', run)
    arc.main(['c01-check'])
    out = capsys.readouterr().out
    assert 'production worker is unchanged' in out and arc.command('c01') + '\n' not in out
    assert len(paths) == 1 and '--apply' not in paths[0]
    other = arc.RUN.parent / ('preview_' + arc.WORKER)
    other.mkdir()
    for wrong in (arc.REPO, other):
        monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: str(wrong))
        with pytest.raises(ValueError, match='location'):
            arc.main(['c01-check'])
    assert len(paths) == 1


def test_previous_revision_cannot_enable_c01_while_jobs_are_active(shell, monkeypatch):
    session(monkeypatch)
    for version in (arc.OLD, arc.PREVIOUS):
        monkeypatch.setattr(arc, 'revision', lambda: version)
        with pytest.raises(ValueError, match='reviewed worker'):
            arc.main(['c01'])
        with pytest.raises(ValueError, match='unchanged'):
            arc.main(['install'])
    assert all('--apply' not in args for args in shell)


def test_c01_shows_the_score_range_across_views_without_selecting_one():
    header = 'Private C01 | lightgbm, xgboost | 2 views | 5 folds'
    a = '  a | mean held-out auc | lightgbm 0.745, xgboost 0.655'
    b = '  b | mean held-out auc | xgboost 0.659, lightgbm 0.747'
    for lines in ([header, a, b], [header, b, a]):
        assert arc._c01_ranges(lines, 'C01.log') == (
            'C01 | range of mean held-out AUROC across 2 individual views'
            ' | lightgbm 0.745 to 0.747 | xgboost 0.655 to 0.659')
    for lines in ([header, a], [header, a, a], [header, a, b, b], [header, a, b, header],
                  [header, a, b.replace('auc', 'rmse')], [header, a, b.replace('xgboost', 'lightgbm')],
                  [header, a, b.replace('0.659', 'nan')], [header, a, b.replace('0.747', '1.001')],
                  [header, a, b.replace('0.747', 'broken')]):
        assert arc._c01_ranges(lines, 'C01.log') == 'C01 | Check the individual scores in C01.log'


def test_three_private_checks_need_one_interactive_session_and_no_approval_id(shell, monkeypatch):
    with pytest.raises(ValueError, match='cpus-per-task=4 --mem=16G'):
        arc.main(['checks'])
    session(monkeypatch)
    with pytest.raises(SystemExit):
        arc.main(['checks', 'a' * 20])
    assert not shell and not list(arc.RUN.parent.glob('papers_checks.*'))


@pytest.mark.parametrize('problem', [None, 'crop-check', 'c01-check', 'scores', 'missing', 'stop', 'updated'])
def test_combined_checks_keep_reports_and_never_apply(shell, monkeypatch, capsys, problem):
    session(monkeypatch)
    calls = []
    previews = []
    token = 'd' * 64
    saved = {
        'crop-check': 'December ledger | initial sweeps closed\nucr_crop | 0 planned\nCrop | job 321 | 16 GiB',
        'c01-check': ('Private C01 | /private/example\nPrivate C01 | lightgbm, xgboost | 2 views | 5 folds\n'
                      '  a | mean held-out auc | lightgbm 0.745, xgboost 0.655\n'
                      '  b | mean held-out auc | lightgbm 0.747, xgboost 0.659'),
        'scores': 'Pruned | 75 verified\noriginal | 20 won\nScores and matched times | /private/scores',
    }
    def reader(args, *, stdout, stderr):
        action = args[-1]
        assert args == [arc.sys.executable, '-Bu', str(arc.HERE), action]
        assert stderr == subprocess.STDOUT and action in saved
        calls.append(action)
        if problem == action:
            print('ValueError: incomplete check', file=stdout)
            if action == 'c01-check':
                print(arc.command('c01-check', token), file=stdout)
            return subprocess.CompletedProcess(args, 1)
        print(saved[action].splitlines()[0] if problem == 'missing' and action == 'c01-check'
              else saved[action], file=stdout)
        print('Full diagnostic only', file=stdout)
        if action == 'scores' and problem == 'updated':
            monkeypatch.setattr(arc, 'revision', lambda: arc.CROP_CHECK)
        return subprocess.CompletedProcess(args, -2 if problem == 'stop' else 0)

    monkeypatch.setattr(arc.subprocess, 'run', reader)
    monkeypatch.setattr(arc, 'crop_request', lambda head: previews.append(head))
    if problem:
        with pytest.raises(ValueError, match='Check |interrupted|changed'):
            arc.main(['checks'])
    else:
        arc.main(['checks'])
    assert not shell and previews == ([] if problem else [arc.OLD])
    assert calls == (['crop-check'] if problem == 'stop' else list(saved))
    folder, = arc.RUN.parent.glob('papers_checks.*')
    assert {p.name for p in folder.iterdir()} == {a + '.log' for a in calls}
    out = capsys.readouterr().out
    assert 'Full diagnostic only' not in out and 'Private C01 | /private/example' not in out
    if problem != 'stop':
        assert 'Checking Pruned' in out
    if problem == 'c01-check':
        assert arc.command('c01-check', token) in out
    if problem == 'missing':
        assert 'C01 on CDR L3 needs checking' in out
    assert (arc.command('crop') in out.splitlines()) == (problem in ('missing', 'c01-check', 'scores'))
    assert ('lightgbm 0.745 to 0.747' in out) == (problem not in ('stop', 'missing', 'c01-check'))
    if not problem:
        assert 'Crop | job 321' in out and '2 views | 5 folds' in out and '75 verified' in out
        assert 'initial sweeps closed' in out and '0 planned' in out


def test_saved_scores_require_an_interactive_session_and_a_private_copy(shell, monkeypatch):
    copies = []
    folder = arc.RUN.parent / ('preview_' + arc.SCORES)
    monkeypatch.setattr(arc, 'private_copy', lambda version: copies.append(version) or folder)
    with pytest.raises(ValueError, match='interactive'):
        arc.main(['scores'])
    assert not copies and not shell
    session(monkeypatch)
    calls = []
    monkeypatch.setattr(arc, 'run', lambda args, **opts: calls.append((args, opts)))
    arc.main(['scores'])
    assert copies == [arc.SCORES] and arc.SCORES not in arc.CHECKED_WORKERS
    assert calls == [([*arc.PY, '-m', 'slurm_scripts.papers_saved_scores', '--run', str(arc.RUN)],
                      dict(folder=folder, read_error=True))]
    with pytest.raises(SystemExit):
        arc.main(['scores', '0' * 20])
    assert len(calls) == 1


def test_crop_check_requires_a_separate_interactive_session(shell, monkeypatch):
    monkeypatch.setattr(arc, 'private_copy', lambda *_: pytest.fail('Login accessed a private checkout'))
    with pytest.raises(ValueError, match='cpus-per-task=4 --mem=16G'):
        arc.main(['crop-check'])
    session(monkeypatch)
    with pytest.raises(SystemExit):
        arc.main(['crop-check', '0' * 20])
    assert not shell


@pytest.mark.parametrize('changed', [None, 'check.py', 'first.py', 'ordinary.py', 'requests.json'])
def test_crop_uses_only_the_checked_private_code(shell, monkeypatch, changed):
    session(monkeypatch)
    folder = arc.RUN.parent / ('preview_' + arc.CROP_CHECK)
    files = folder / arc.CROP_FILES
    files.mkdir(parents=True)
    for name in ('check.py', 'first.py', 'ordinary.py', 'requests.json'):
        (files / name).write_text('changed' if name == changed else 'checked')
    original = arc.git
    copies = []
    calls = []

    def git(*args):
        if args[0] == 'hash-object':
            assert args[1] == '--no-filters'
            return arc.Path(args[-1]).read_text()
        if args[0] == 'rev-parse' and args[1] != 'HEAD':
            assert args[1].startswith(arc.CROP_CHECK + ':' + str(arc.CROP_FILES) + '/')
            return 'checked'
        return original(*args)

    monkeypatch.setattr(arc, 'git', git)
    monkeypatch.setattr(arc, 'private_copy', lambda version: copies.append(version) or folder)
    monkeypatch.setattr(arc, 'run', lambda args, **options: calls.append((args, options)))
    if changed:
        with pytest.raises(ValueError, match='private Crop file'):
            arc.main(['crop-check'])
        assert not calls
    else:
        arc.main(['crop-check'])
        assert calls == [([*arc.PY, str(arc.CROP_FILES / 'ordinary.py'), arc.CROP_CHECK],
                          dict(folder=folder, read_error=True))]
    assert copies == [arc.CROP_CHECK] and arc.CROP_CHECK != arc.WORKER
    assert (arc.RUN / 'ledger.json').read_text() == '{}' and not shell


@pytest.mark.parametrize('changed', [None, 'availability.py', 'coverage.py', 'requests.json'])
def test_crop_status_cannot_change_production_or_start_a_fit(shell, monkeypatch, capsys, changed):
    with pytest.raises(ValueError, match='cpus-per-task=4 --mem=16G'):
        arc.main(['crop-status'])
    session(monkeypatch)
    with pytest.raises(SystemExit):
        arc.main(['crop-status', '0' * 20])
    with pytest.raises(ValueError, match='worker revision'):
        arc.install(arc.OLD, target=arc.CROP_STATUS)
    folder = arc.RUN.parent / ('preview_' + arc.CROP_STATUS)
    files = folder / arc.CROP_FILES
    files.mkdir(parents=True)
    names = ('check.py', 'first.py', 'ordinary.py', 'requests.json', 'availability.py', 'coverage.py')
    for name in names:
        (files / name).write_text('changed' if name == changed else 'checked')
    original = arc.git
    verified = []
    calls = []

    def git(*args):
        if args[0] == 'hash-object':
            assert args[1] == '--no-filters'
            return arc.Path(args[-1]).read_text()
        if args[0] == 'rev-parse' and args[1] != 'HEAD':
            assert args[1].startswith(arc.CROP_STATUS + ':' + str(arc.CROP_FILES) + '/')
            verified.append(arc.Path(args[1]).name)
            return 'checked'
        return original(*args)

    monkeypatch.setattr(arc, 'git', git)
    monkeypatch.setattr(arc, 'private_copy', lambda version: folder if version == arc.CROP_STATUS else pytest.fail())

    def read_only(args, **options):
        log = options.pop('log')
        calls.append((args, options))
        log.write('private import details with hundreds of unrelated messages\n' * 500)
        log.write('Crop sequences | shared switch closed | standalone fits proposed 330 | unplanned 330\n')
        log.write('Whole additions to review 330 | unplanned 330\n')
        log.write('Imports passed | QUANT\n')

    monkeypatch.setattr(arc, 'run', read_only)
    if changed:
        with pytest.raises(ValueError, match='private Crop file'):
            arc.main(['crop-status'])
        assert not calls
    else:
        arc.main(['crop-status'])
        assert set(verified) == set(names)
        assert calls == [([*arc.PY, '-m', 'PAPERS_LEDGER_REVIEW.crop_arc.availability', arc.CROP_STATUS],
                          dict(folder=folder))]
        out = capsys.readouterr().out
        assert 'Read-only Crop check' in out and 'Crop check complete' in out
        assert 'Imports passed | QUANT' in out and 'private import details' not in out
        assert len(out.splitlines()) <= 9
        report, = arc.RUN.parent.glob('crop_status_*.log')
        assert report.read_text().count('private import details') == 500
        assert str(report) in out
    assert (arc.RUN / 'ledger.json').read_text() == '{}' and not shell


@pytest.mark.parametrize('stop', ['interrupt', 'terminated', 'imports', 'incomplete'])
def test_crop_status_stops_without_starting_work(shell, monkeypatch, capsys, stop):
    session(monkeypatch)
    folder = arc.RUN.parent / ('preview_' + arc.CROP_STATUS)
    monkeypatch.setattr(arc, 'private_copy', lambda revision: folder)
    monkeypatch.setattr(arc, '_crop_files', lambda *args: None)

    def read_only(args, **options):
        assert 'Read-only Crop check' in capsys.readouterr().out
        assert args[2:] == ['-m', 'PAPERS_LEDGER_REVIEW.crop_arc.availability', arc.CROP_STATUS]
        options['log'].write('Private diagnostic only\n' * 500)
        if stop == 'interrupt':
            raise KeyboardInterrupt()
        if stop != 'incomplete':
            raise subprocess.CalledProcessError(-2 if stop == 'terminated' else 1, args)

    monkeypatch.setattr(arc, 'run', read_only)
    with pytest.raises(ValueError, match='No jobs or ledger settings changed') as error:
        arc.main(['crop-status'])
    assert ('interrupted' in str(error.value)) == (stop in ('interrupt', 'terminated'))
    out, err = capsys.readouterr()
    assert 'Crop check complete' not in out and 'Private diagnostic' not in out + err
    assert (arc.RUN / 'ledger.json').read_text() == '{}' and not shell
    report, = arc.RUN.parent.glob('crop_status_*.log')
    assert report.read_text().count('Private diagnostic') == 500


@pytest.mark.parametrize('changed', [False, True])
def test_beans_checks_the_private_code_only(shell, monkeypatch, changed):
    with pytest.raises(ValueError, match='cpus-per-task=4 --mem=16G'):
        arc.main(['beans-check'])
    session(monkeypatch)
    with pytest.raises(SystemExit):
        arc.main(['beans-check', '0' * 20])
    with pytest.raises(ValueError, match='worker revision'):
        arc.install(arc.OLD, target=arc.BEANS_CHECK)
    folder = arc.RUN.parent / ('preview_' + arc.BEANS_CHECK)
    path = folder / 'PAPERS_LEDGER_REVIEW/beans_arc.py'
    path.parent.mkdir(parents=True)
    path.write_text('changed' if changed else 'checked')
    calls = []
    original = arc.git

    def git(*args):
        if args[0] == 'hash-object':
            assert args[1:] == ('--no-filters', str(path))
            return path.read_text()
        if args[0] == 'rev-parse' and args[1] != 'HEAD':
            assert args[1] == arc.BEANS_CHECK + ':PAPERS_LEDGER_REVIEW/beans_arc.py'
            return 'checked'
        return original(*args)

    monkeypatch.setattr(arc, 'git', git)
    monkeypatch.setattr(arc, 'private_copy', lambda version: folder if version == arc.BEANS_CHECK else pytest.fail())
    monkeypatch.setattr(arc, 'run', lambda args, **options: calls.append((args, options)))
    if changed:
        with pytest.raises(ValueError, match='private BEANS file'):
            arc.main(['beans-check'])
        assert not calls
    else:
        arc.main(['beans-check'])
        (args, options), = calls
        assert options == dict(folder=folder, read_error=True)
        assert args[0] == 'env' and args[1].startswith('PYTHONPATH=' + str(folder / 'tests'))
        assert args[1].endswith('/data/stat-cadd/scat9264/grid_pkgs')
        assert args[2:] == [*arc.PY, 'PAPERS_LEDGER_REVIEW/beans_arc.py', arc.BEANS_CHECK]
    assert (arc.RUN / 'ledger.json').read_text() == '{}' and not shell


@pytest.fixture
def crop_counts(shell):
    step = 'model_sweep'
    option = {'searches': {'pruned': {'augmentation': ['capped', 'uncapped']}},
              'open': {step: False}, step: {}}
    record = {'root': str(arc.RUN), 'kind': 'papers', 'rows': {}}
    proof = arc.RUN.parent / ('checked_crop_' + arc.CROP_CHECK) / 'passed.json'

    def write(*, state=None, missing=False, timed=False):
        if state:
            option['open'][step] = True
            option[step]['ucr_crop'] = {'fits': []}
            item = {'status': state, 'fit_limit_reached': timed}
            if not missing:
                record['rows']['sweep:ucr_crop'] = {
                    'dataset': 'ucr_crop', 'kind': step,
                    'stages': [{'name': step, 'units': {arc.CROP_FIT: item}}]}
        (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps(option))
        (arc.RUN / 'ledger.json').write_text(json.dumps(record))
        return option

    return write, proof, shell


def test_default_status_distinguishes_a_private_fit_from_production(crop_counts, capsys):
    write, proof, calls = crop_counts
    write()
    arc.main([])
    out = capsys.readouterr().out
    assert '0 fits in the December ledger' in out
    assert arc.command('checks') in out.splitlines()
    assert arc.CROP_SESSION in out.splitlines()
    assert not any(arc.command(action) in out for action in ('scores', 'crop-check', 'c01-check'))
    proof.parent.mkdir()
    proof.write_text('{}')
    arc.main([])
    out = capsys.readouterr().out
    assert '0 fits in the December ledger' in out
    assert arc.command('crop') in out.splitlines()
    assert 'crop-install' not in out and 'crop-check' not in out
    assert len(calls) == 2 and all('--status' in c for c in calls)


def test_old_worker_keeps_the_pauses_and_offers_one_session(crop_counts, capsys, monkeypatch):
    write, _, calls = crop_counts
    settings = write()
    settings['paused_search_tasks'] = list(arc.GINKGO)
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps(settings))
    monkeypatch.setattr(arc, 'recorded_progress', lambda cfg: True)
    arc.main([])
    out = capsys.readouterr().out
    assert 'Keep all four Ginkgo' in out and out.count(arc.command('checks')) == 1
    assert not any(arc.command(a) in out for a in ('scores', 'groups', 'crop-check', 'c01-check', 'install'))
    assert len(calls) == 1 and '--status' in calls[0]


def test_crop_status_does_not_offer_an_earlier_installation_over_the_checked_fit(crop_counts, monkeypatch, capsys):
    write, proof, _ = crop_counts
    write()
    proof.parent.mkdir()
    proof.write_text('{}')
    monkeypatch.setattr(arc, 'run', lambda *a, **k: 'Remaining | 0 confirmed active | 2 ready')
    arc.main([])
    lines = capsys.readouterr().out.splitlines()
    assert arc.command('crop') in lines
    assert all(arc.command(action) not in lines for action in ('install', 'crop-install'))


@pytest.mark.parametrize('state,timed', [('pending', False), ('running', False), ('ok', False),
                                         ('failed', False), ('failed', True), ('skipped', False)])
def test_first_live_crop_fit_is_never_counted_as_a_private_fit(crop_counts, capsys, state, timed):
    write, proof, calls = crop_counts
    proof.parent.mkdir()
    proof.write_text('{}')
    cfg = write(state=state, timed=timed)
    before = (arc.RUN / 'ledger.json').read_bytes()
    assert arc.crop_advice(arc.CROP_CHECK, cfg) is False
    out = capsys.readouterr().out
    assert '1 fit in the December ledger | recorded ' + ('timed out' if timed else state) in out
    assert (arc.command('crop') in out.splitlines()) == (state not in ('pending', 'running'))
    assert 'crop-check' not in out and not calls
    assert (arc.RUN / 'ledger.json').read_bytes() == before


@pytest.mark.parametrize('mismatch', ['missing', 'changed', 'other', 'unknown'])
def test_crop_advice_is_read_only_if_settings_and_plan_differ(crop_counts, capsys, mismatch):
    write, proof, calls = crop_counts
    proof.parent.mkdir()
    proof.write_text('{}')
    cfg = write(state='unknown' if mismatch == 'unknown' else 'pending', missing=mismatch == 'missing')
    if mismatch == 'changed':
        cfg['open']['model_sweep'] = False
    if mismatch == 'other':
        path = arc.RUN / 'ledger.json'
        path.write_text(path.read_text().replace(arc.CROP_FIT, 'fit__' + '1' * 64))
    assert arc.crop_advice(arc.CROP_CHECK, cfg) is False
    out = capsys.readouterr().out.splitlines()
    assert arc.command('crop-status') in out
    assert not calls and arc.command('crop') not in out and arc.command('crop-check') not in out


def test_independent_c01_opens_only_after_its_own_review(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    copies = []
    monkeypatch.setattr(arc, 'private_copy', lambda version: copies.append(version) or arc.RUN.parent / 'copy')
    arc.main(['c01-check'])
    assert copies == [arc.C01_CHECK]
    assert shell[0][-4:] == ['--only', 'c01', '--without-dnn', '--check-c01']
    assert shell[1][-3:] == ['--only', 'c01', '--without-dnn']
    assert arc.command('c01') + '\n' in capsys.readouterr().out
    assert not any('--apply' in a for a in shell)
    arc.main(['c01'])
    assert shell[-1][-4:] == ['--only', 'c01', '--without-dnn', '--apply']
    assert all('paper3' not in a and 'c04' not in a for a in shell)


def test_checked_timeout_prints_only_the_matching_c01_resume(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'private_copy', lambda version: arc.RUN.parent / 'copy')
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    token = 'a' * 64

    def timeout(args, **kwargs):
        raise subprocess.CalledProcessError(1, args, stderr=f'Private timeout. C01_RESUME={token}\n')

    original = arc.run
    monkeypatch.setattr(arc, 'run', timeout)
    with pytest.raises(subprocess.CalledProcessError):
        arc.main(['c01-check'])
    line = capsys.readouterr().out.splitlines()[-1]
    assert line == arc.command('c01-check', token)
    monkeypatch.setattr(arc, 'run', original)
    for args in (['c01-check', token[:20]], ['c01', token], ['--details', 'c01']):
        with pytest.raises(SystemExit):
            arc.main(args)
    assert not shell
    arc.main(shlex.split(line)[3:])
    assert shell[0][-2:] == ['--resume', token]


def test_reader_distinguishes_task_names_from_experiment_names(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    source = arc.RUN / 'RUN_SETTINGS.json'
    data = json.loads(source.read_text())
    data['early_experiments'] = {'c01_tasks': {'cdr_flexibility_l3': ['xgboost', 'lightgbm']},
                                 'paper2': ['c04']}
    source.write_text(json.dumps(data))
    assert arc.selected() == {'c01', 'c04'}
    arc.main([])
    assert 'c01-check' not in capsys.readouterr().out


def test_latest_full_status_clears_an_outdated_warning(shell, monkeypatch, capsys):
    orig = arc.run

    def read(args, **kw):
        if '--status' in args and '--track' not in args:
            return ('Progress | 1 active | 0 needing attention\n'
                    'qm9 search_pruned search_f0 | arc job 10 interactive | elapsed 5 min\n')
        return orig(args, **kw) + 'Progress | 1 active | 1 needing attention\n'

    monkeypatch.setattr(arc, 'run', read)
    arc.main([])
    out = capsys.readouterr().out
    assert 'Warnings cleared on the second reading.' in out and 'arc job 10' not in out


def test_actual_private_check_reads_error_and_uses_the_isolated_code(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'REPO', tmp_path / 'unused')
    path = tmp_path / 'private'
    path.mkdir()
    (path / 'setup.sh').write_text('export TEST_PAPERS_SETUP=ready\n')
    with pytest.raises(subprocess.CalledProcessError) as exc:
        arc.run(['bash', '-c', 'echo "$TEST_PAPERS_SETUP $PWD" >&2 && exit 1'],
                folder=path, read_error=True)
    assert 'ready ' + str(path) in exc.value.stderr == capsys.readouterr().err


def test_review_detects_the_c01_example_but_leaves_the_ledger_closed(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    marker = arc.RUN.parent / 'check_early_cdr_flexibility_l3_1234567890abcdef'
    marker.mkdir()
    (marker / 'ledger.json').write_text('{}')
    arc.main(['review'])
    assert shell[-1][-3:] == ['--only', 'c01', '--without-dnn']
    assert arc.command('c01') + '\n' in capsys.readouterr().out
    assert all('--apply' not in args and '--check-c01' not in args for args in shell)


def test_latest_status_does_not_suggest_adding_the_same_searches_twice(shell, capsys):
    data = {'searches': {'pruned': {'augmentation': ['capped', 'uncapped']}}}
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps(data))
    arc.main([])
    out = capsys.readouterr().out
    assert ' searches ' not in out and arc.command('queue') in out and '--status' in shell[0]
    assert len(shell) == 1 and '--preview-id' not in out


def test_failed_queue_check_cannot_dump_job_output(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(arc, 'REPO', tmp_path)
    monkeypatch.setattr(arc, 'queue_args', lambda head, status: ['reader', '--status', '--track'])
    many = 'JobId=1234\n' * 5000

    def failed(command, **kw):
        assert kw['stderr'] == kw['stdout'] == subprocess.PIPE
        return subprocess.CompletedProcess(command, 1, stdout=many, stderr=many)
    monkeypatch.setattr(subprocess, 'run', failed)
    with pytest.raises(subprocess.CalledProcessError):
        arc.queue_counts(arc.OLD)
    out, err = capsys.readouterr()
    assert out == '' and len(err.splitlines()) == 1 and 'JobId' not in err


@pytest.mark.parametrize('value', [None, '', ' ', '0', '000', 'all', '-1', '1,2', '1_2', '１２'])
def test_allocation_never_queries_without_one_job(monkeypatch, value, capsys):
    session(monkeypatch)
    if value is None:
        monkeypatch.delenv('SLURM_JOB_ID')
    else:
        monkeypatch.setenv('SLURM_JOB_ID', value)
    monkeypatch.setattr(subprocess, 'check_output', lambda *a, **kw: pytest.fail('Unexpected request'))
    arc.main(['allocation'])
    assert capsys.readouterr().out == 'No ARC interactive allocation confirmed in this shell.\n'


def test_allocation_reads_only_the_current_job(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc.socket, 'gethostname', lambda: 'arc-c297')
    reply = '123|interactive|RUNNING|1:20:00|4|16G|arc-c297\n'

    def read(command, **kw):
        assert command[:4] == ['squeue', '-h', '-j', '123']
        assert kw['stderr'] == subprocess.PIPE and kw['timeout'] == 30
        return reply
    monkeypatch.setattr(subprocess, 'check_output', read)
    arc.main(['allocation'])
    assert capsys.readouterr().out == 'Current ARC session | 1:20:00 left | 4 CPUs | 16G memory\n'
    for wrong in [reply * 500, reply.replace('123|', '124|'), reply.replace('arc-c297', 'arc-c296')]:
        reply = wrong
        with pytest.raises(ValueError, match='one running allocation'):
            arc.main(['allocation'])
        assert not capsys.readouterr().out


@pytest.mark.parametrize('ready,waiting,n,gap', [
    (383, 135, 135, 248), (1, 2, 0, 1), (1003, 1000, 1000, 3)])
def test_uncovered_work_gets_a_fresh_preview_on_login_only(shell, monkeypatch, capsys,
                                                           ready, waiting, n, gap):
    monkeypatch.setattr(arc.socket, 'gethostname', lambda: 'arc-login02.example')
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)
    report = (f"Now | 64G | {ready:,} calculation{'s' if ready != 1 else ''} | "
              f"{waiting:,} waiting ARC jobs | {n:,} matched | {gap:,} uncovered | 0 without measured times")
    arc.queue_advice(report, arc.OLD)
    out = capsys.readouterr().out
    assert f'{gap:,} of {ready:,}' in out
    assert out.count('--preview-id') == 1 and ' queue --preview-id ' in out
    assert len(shell) == 1 and '--preview-id' not in shell[0]
    session(monkeypatch)
    arc.queue_advice(report, arc.OLD)
    out = capsys.readouterr().out
    assert len(shell) == 1 and '--preview-id' not in out and arc.command('queue') in out


def test_count_only_matching_and_inconsistent_reports(shell, monkeypatch, capsys):
    monkeypatch.setattr(arc.socket, 'gethostname', lambda: 'arc-login01')
    report = ('Now | 64G | 383 calculations | 383 waiting ARC jobs | '
              '383 matched | 0 uncovered | 366 without measured times')
    arc.queue_advice(report, arc.OLD)
    out = capsys.readouterr().out
    assert 'No more 64G jobs' in out and '--preview-id' not in out and arc.command('queue') not in out
    for changed in [report + '\n' + report, report.replace('383 matched', '381 matched'),
                    report.replace('383 waiting', '34 waiting'), report.replace('0 uncovered', '1 uncovered'),
                    report.replace('383 calculations', '3,83 calculations'),
                    report + '\nWork changed during this report.', '']:
        arc.queue_advice(changed, arc.OLD)
        assert arc.command('queue') in capsys.readouterr().out
    assert not shell


def test_status_never_submits_even_as_the_preview_changes(shell, monkeypatch, capsys):
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps(
        {'searches': {'pruned': {'augmentation': ['capped', 'uncapped']}}}))
    monkeypatch.setattr(arc.socket, 'gethostname', lambda: 'arc-login01')
    monkeypatch.delenv('SLURM_JOB_ID', raising=False)

    def moving_queue(args, **kwargs):
        shell.append(args)
        if '--status' in args:
            return ('Remaining | 13 confirmed active | 383 ready | 3,648 cannot start now\n'
                    'Now | 64G | 383 calculations | 135 waiting ARC jobs | 135 matched | '
                    '248 uncovered | 366 without measured times\n')
        assert '--ahead' in args and '--preview-id' not in args
        raise arc.subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(arc, 'run', moving_queue)
    arc.main([])
    out = capsys.readouterr().out
    assert '248 of 383' in out and 'No jobs submitted' in out and arc.command('queue') in out
    assert '--preview-id' not in out and 'install' not in out and len(shell) == 2


GROUP_CHECK = ('ARC interactive job 14435442 | 3600 seconds left | CPU only\n'
               'ginkgo_acsins | search_f0__capped | inner fold 0 | aac | groups 48 and 44 | '
               '92 out-of-fold predictions verified\n'
               'Group split failures matched | 1 | automatic retries 0 | need a reviewed retry 1\n')
GROUP_TOKEN = '0123456789abcdef1234'
PREVIEW = GROUP_CHECK + 'Preview only | 1 group retries | --apply ' + GROUP_TOKEN + '\n'


@pytest.mark.parametrize('head, active', [(arc.OLD, 7), (arc.PREVIOUS, 0), (arc.BEFORE_GROUPS, 1),
                                         (arc.BEFORE_SERIAL_CHECK, 1), (arc.BEFORE_MEMORY_CHECK, 2)])
def test_rehearse_groups_without_touching_active_worker(shell, monkeypatch, capsys, head, active):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'revision', lambda: head)
    private = arc.RUN.parent / 'private'
    monkeypatch.setattr(arc, 'private_copy', lambda: private)
    settings = {'open_search_tasks': ['ginkgo_hic', 'herg_ki'], 'paused_search_tasks': ['ginkgo_acsins']}
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps(settings))

    def read(args, **kw):
        shell.append(args)
        assert '--track' not in args and '--apply' not in args
        if '--status' in args or 'status' in args:
            assert 'folder' not in kw
            return f'Remaining | {active} confirmed active | 381 ready | 3021 cannot start now\n'
        assert 'tests/experiments/papers/augmentation_groups.py' in args
        assert kw.get('group_reader') and kw.get('folder') == private
        return PREVIEW

    monkeypatch.setattr(arc, 'run', read)
    arc.main(['groups'])
    out = capsys.readouterr().out
    assert len(shell) == 2 and '92 out-of-fold predictions verified' in out
    assert GROUP_TOKEN not in out and '--resume-task' not in out
    assert arc.command('groups') in out
    if active:
        assert arc.command('install') not in out and '--pause-task ginkgo_hic --apply' in out
        assert 'herg_ki' not in out
    else:
        assert arc.command('install') + ' && ' + arc.command('groups') in out
        assert '--pause-task' not in out
    with pytest.raises(ValueError, match='installed worker'):
        arc.main(['groups', GROUP_TOKEN])
    assert len(shell) == 2


def test_many_failures_show_counts_without_listing_sessions(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.delenv('SLURM_CPUS_PER_TASK', raising=False)
    monkeypatch.setattr(arc, 'private_copy', lambda: arc.RUN.parent / 'private')
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps({'paused_search_tasks': list(arc.GINKGO)}))
    summary = ('Failed | ginkgo_hic | original 5 | capped 2 | uncapped 0 | split verified 2 | '
               'already reviewed 0 | other augmentation failures 0')

    def read(args, **kw):
        assert kw['read_error'] and kw['silent'] and kw['capture']
        assert '--apply' not in args and '--track' not in args
        shell.append(args)
        if '--status' in args:
            return ('Remaining | 13 confirmed active | 370 ready | 30 cannot start now\n'
                    'Now | 64G | 370 calculations | 380 waiting ARC jobs | 370 matched | '
                    '0 uncovered | 300 without measured times\n'
                    'Progress | 13 active | 5 needing attention\n'
                    'SLOW | 3 affected | arc:1234, arc:1235, arc:1241\n'
                    'WALL RISK | 4 affected | arc:1234, arc:1235, arc:1236, arc:1237\n')
        return summary + '\n' + '92 out-of-fold predictions verified\n' * 2 + (
            'Group split failures matched | 2 | automatic retries 2 | need a reviewed retry 0\n')

    monkeypatch.setattr(arc, 'run', read)
    arc.main(['groups'])
    out = capsys.readouterr().out
    assert len(shell) == 2 and out.count(summary) == 1 and '92 out-of-fold' not in out
    assert '380 waiting ARC jobs' in out and '13 active' in out
    assert 'SLOW | 3 affected' in out and 'WALL RISK | 4 affected' in out and 'arc:1234' not in out
    assert all(word not in out for word in ('--apply', '--pause-task', '--resume-task', 'install'))


def test_show_queue_totals_even_when_the_private_check_stops(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'private_copy', lambda: arc.RUN.parent / 'private')

    def read(args, **kw):
        assert not set(args).intersection({'--apply', '--track'})
        shell.append(args)
        if '--status' in args:
            return 'Now | 64G | 370 calculations | 380 waiting ARC jobs\n'
        raise subprocess.CalledProcessError(2, args)

    monkeypatch.setattr(arc, 'run', read)
    with pytest.raises(subprocess.CalledProcessError):
        arc.main(['groups'])
    assert len(shell) == 2
    out = capsys.readouterr().out
    assert '380 waiting ARC jobs' in out
    assert '--resume-task' not in out and 'install' not in out


@pytest.mark.parametrize('other_ok', [True, False])
def test_never_suggest_resuming_unexplained_failures(shell, monkeypatch, capsys, other_ok):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    names = ['ginkgo_hic', 'ginkgo_acsins'] if other_ok else ['ginkgo_hic']
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps({'paused_search_tasks': names}))

    def read(args, **kw):
        shell.append(args)
        if '--verify' in args:
            return 'Checked worker\n'
        return ('Failed | ginkgo_hic | original 5 | capped 2 | uncapped 0 | split verified 1 | '
                'already reviewed 0 | other augmentation failures 1\n'
                'Failed | ginkgo_acsins | original 5 | capped 1 | uncapped 0 | split verified 1 | '
                'already reviewed 0 | other augmentation failures 0\n'
                'Group split failures matched | 2 | automatic retries 2 | need a reviewed retry 0\n'
                'No extra attempts needed for the matched failures. No changes.\n')

    monkeypatch.setattr(arc, 'run', read)
    arc.main(['groups'])
    out = capsys.readouterr().out
    assert 'Check other augmentation failures before resuming | ginkgo_hic' in out
    commands = [line for line in out.splitlines() if '--resume-task' in line]
    assert commands == ([arc.ginkgo_command(['ginkgo_acsins'], resume=True)] if other_ok else [])
    assert not any('--apply' in args for args in shell)


@pytest.mark.parametrize('apply', [False, True])
def test_group_reader_uses_the_reviewed_auroc_name_with_installed_imports(
        shell, monkeypatch, capsys, apply):
    def source(*args):
        assert args == ('show', 'df15d140a823f0ef0cddc42355750e716cafce20:'
                        'tests/experiments/papers/augmentation_groups.py')
        return "assert __package__ == 'experiments.papers'"

    def process(call, **kw):
        assert call[:2] == ['bash', '-c'] and 'PYTHONPATH="$PWD/src:$PWD/tests"' in call[2]
        assert call[3:] == ['papers', *arc.PY, '-', '--run', str(arc.RUN), *extra]
        assert kw['cwd'] == directory and kw['text'] and kw['capture_output']
        assert kw['input'].endswith("assert __package__ == 'experiments.papers'\n")
        assert kw['input'].startswith("__package__ = 'experiments.papers'\n")
        return subprocess.CompletedProcess(call, 0, GROUP_CHECK, 'arc:123456\n' * 1000)

    directory = arc.REPO if apply else arc.RUN.parent / 'private'
    extra = ['--apply', GROUP_TOKEN] if apply else []
    monkeypatch.setattr(arc, 'git', source)
    monkeypatch.setattr(subprocess, 'run', process)
    args = [*arc.PY, 'tests/experiments/papers/augmentation_groups.py', '--run', str(arc.RUN), *extra]
    assert _RUN(args, capture=True, silent=True, folder=directory, read_error=True,
                group_reader=True) == GROUP_CHECK
    assert capsys.readouterr() == ('', '')


def test_group_reader_bounds_errors_and_rejects_other_commands(shell, monkeypatch, capsys):
    args = [*arc.PY, 'tests/experiments/papers/augmentation_groups.py', '--run', str(arc.RUN)]
    for other in (args[:-1], [*args, '--apply'], [*args, '--apply', 'bad'],
                  [*args, '--apply', GROUP_TOKEN, '--more'], [*arc.PY, 'worker.py', *args[3:]]):
        with pytest.raises(ValueError, match='group review command'):
            arc._group_input(other)
    with pytest.raises(ValueError, match='private report'):
        _RUN(args, group_reader=True)
    def failure(call, **kw):
        return subprocess.CompletedProcess(call, 2, 'arc:12345\n' * 1200, 'check failed')
    monkeypatch.setattr(subprocess, 'run', failure)
    with pytest.raises(subprocess.CalledProcessError):
        _RUN(args, capture=True, silent=True, folder=arc.REPO, read_error=True, group_reader=True)
    out, err = capsys.readouterr()
    assert not out and len(err.splitlines()) == 1 and 'arc:12345' not in err
    report, = arc.RUN.parent.glob('groups_*.log')
    assert str(report) in err
    text = report.read_text()
    assert text.count('arc:12345') == 1200 and text.endswith('check failed')


def test_group_check_refuses_login_or_wrong_id(shell, monkeypatch):
    with pytest.raises(ValueError, match='interactive'):
        arc.main(['groups'])
    session(monkeypatch)
    with pytest.raises(SystemExit):
        arc.main(['groups', 'f' * 16])
    assert not shell


def test_installed_group_review_has_its_own_id_and_resume_names(shell, monkeypatch, capsys):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    settings = {'paused_search_tasks': ['ginkgo_hic', 'flab_binding_adams', 'herg_ki']}
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps(settings))

    def read(args, **kw):
        shell.append(args)
        if '--verify' in args:
            assert args[-2:] == [arc.WORKER, str(arc.RUN)]
            return 'Checked worker\n'
        assert kw.get('group_reader') and kw.get('folder') == arc.REPO and '--check' not in args
        if '--apply' in args:
            assert args[-1] == GROUP_TOKEN
            return GROUP_CHECK + 'Approved one retry for each of 1 failed augmentation searches.\n'
        return PREVIEW

    monkeypatch.setattr(arc, 'run', read)
    arc.main(['groups'])
    out = capsys.readouterr().out
    assert arc.command('groups', GROUP_TOKEN) in out and '--resume-task' not in out
    assert len(shell) == 1 and '--apply' not in shell[0]
    arc.main(['groups', GROUP_TOKEN])
    out = capsys.readouterr().out
    assert len(shell) == 3 and '--verify' in shell[-1]
    assert '--resume-task ginkgo_hic --apply' in out and 'herg_ki' not in out and 'adams' not in out
    assert not any('--resume-task' in args for args in shell)


@pytest.mark.parametrize('complete', [False, True])
def test_automatic_group_retry_and_incomplete_report(shell, monkeypatch, capsys, complete):
    session(monkeypatch)
    monkeypatch.setattr(arc, 'revision', lambda: arc.WORKER)
    result = ('Group split failures matched | 2 | automatic retries 2 | need a reviewed retry 0\n'
              'No extra attempts needed for the matched failures. No changes.\n')
    monkeypatch.setattr(arc, 'run', lambda *a, **kw: result if complete else '')
    if complete:
        arc.main(['groups'])
        out = capsys.readouterr().out
        assert 'automatic retries 2' in out and '--apply' not in out
    else:
        with pytest.raises(ValueError, match='did not finish'):
            arc.main(['groups'])
        assert '--resume-task' not in capsys.readouterr().out


@pytest.fixture
def crop_release(shell, monkeypatch):
    from types import SimpleNamespace

    session(monkeypatch)
    preview = arc.RUN.parent / ('preview_' + arc.CROP_CHECK)
    receipt = arc.RUN.parent / ('checked_crop_' + arc.CROP_CHECK) / 'passed.json'
    receipt.parent.mkdir()
    receipt.write_text('private')
    state = SimpleNamespace(head=arc.OLD, token='b' * 20, receipt=receipt, preview=preview, calls=[],
                            active=0, private=True, output=None)
    orig = arc.git
    for folder in [preview, arc.REPO]:
        files = folder / arc.CROP_FILES
        files.mkdir(parents=True)
        for name in ('check.py', 'first.py', 'ordinary.py', 'requests.json'):
            (files / name).write_text('checked')

    def git(*args):
        if args == ('rev-parse', 'HEAD'):
            return state.head
        if args[0] == 'rev-parse':
            assert args[1].startswith(arc.CROP_CHECK + ':' + str(arc.CROP_FILES) + '/')
            return 'checked'
        if args[0] == 'hash-object':
            return arc.Path(args[-1]).read_text()
        if args[0] == 'show':
            if args[1] == arc.CROP_CHECK + ':tests/slurm_scripts/papers_install.sh':
                return 'installer'
            assert args[1] == arc.CROP_RELEASE + ':' + str(arc.CROP_FILES / 'enrol.py')
            return 'checked source'
        if args[0] == 'merge-base':
            assert args[2] in (arc.CROP_RELEASE, arc.CROP_CHECK) and args[3] == 'FETCH_HEAD'
            return ''
        return orig(*args)

    def perform(args, **kw):
        if '--status' in args or 'status' in args:
            state.calls.append('status')
            return f'Remaining | {state.active} confirmed active | 10 ready | 5 cannot start now\n'
        assert args[:4] == [*arc.PY, '-c', 'checked source']
        assert kw['read_error']
        if kw['folder'] == preview:
            assert kw['capture'] and args[4:] == ['--verify-only']
            state.calls.append('check')
            if not state.private:
                return 'incomplete'
            return 'Checked Crop job 123 and one proposed CPU fit. No changes or submissions.\n'
        assert kw['folder'] == arc.REPO and state.head == arc.CROP_CHECK
        if len(args) == 4:
            assert kw['capture']
            state.calls.append('preview')
            if state.output is not None:
                return state.output
            return f'Preview only | {state.token} | no changes or submissions\n'
        assert not kw['capture'] and args[4:] == [state.token]
        state.calls.append('add')

    def install(args, **kw):
        assert args == ['bash', '-s', '--', '--install', arc.CROP_CHECK, str(arc.RUN)]
        assert kw['input'] == 'installer\n'
        state.calls.append('install')
        state.head = arc.CROP_CHECK

    monkeypatch.setattr(arc, 'git', git)
    monkeypatch.setattr(arc, 'run', perform)
    monkeypatch.setattr(arc, 'private_copy', lambda revision: preview if revision == arc.CROP_CHECK else pytest.fail())
    monkeypatch.setattr(subprocess, 'run', install)
    return state


def test_no_ordinary_fit_means_no_installation_or_opening(crop_release, capsys):
    state = crop_release
    state.receipt.unlink()
    arc.main(['crop'])
    assert arc.command('crop-check') in capsys.readouterr().out
    for cmd in (['crop-install'], ['crop', state.token]):
        with pytest.raises(ValueError):
            arc.main(cmd)
    assert not state.calls


@pytest.mark.parametrize('action', ['crop', 'crop-install'])
def test_crop_keeps_active_worker_and_stops_on_incomplete_proof(crop_release, capsys, action):
    state = crop_release
    state.active = 10
    arc.main([action])
    out = capsys.readouterr().out
    assert state.calls == ['check', 'status'] and arc.command('crop') in out
    assert arc.command('crop-install') not in out
    state.active = 0
    state.private = False
    with pytest.raises(ValueError, match='private report'):
        arc.main([action])
    assert state.calls == ['check', 'status', 'check']
    with pytest.raises(ValueError, match='installed worker'):
        arc.main(['crop', state.token])


def test_crop_checks_again_before_installation_and_requires_id_to_add(crop_release, capsys):
    state = crop_release
    arc.main(['crop'])
    assert state.calls == ['check', 'status']
    assert arc.command('crop-install') in capsys.readouterr().out
    arc.main(['crop-install'])
    assert state.calls[2:] == ['check', 'status', 'status', 'install', 'preview']
    preview = capsys.readouterr().out
    assert arc.command('crop', state.token) in preview
    assert 'let the ledger allocate it to a general worker' in preview
    assert 'run it here' not in preview
    state.calls.clear()
    arc.main(['crop-install'])
    capsys.readouterr()
    arc.main(['crop', state.token])
    assert arc.command() in capsys.readouterr().out.splitlines()
    arc.main(['install'])
    assert state.calls == ['preview', 'add']
    assert state.head == arc.CROP_CHECK


def test_installation_race_stops_before_crop_preview_and_saves_claims(crop_release, monkeypatch, capsys):
    def refuse(args, *, stdout, stderr, **kw):
        assert '--install' in args and stderr == subprocess.STDOUT
        stdout.write('Job status unconfirmed | arc:14441923\n' * 500)
        raise subprocess.CalledProcessError(1, args)

    monkeypatch.setattr(subprocess, 'run', refuse)
    with pytest.raises(ValueError, match='Worker update stopped'):
        arc.main(['crop-install'])
    assert crop_release.calls == ['check', 'status', 'status']
    out, err = capsys.readouterr()
    assert '14441923' not in out + err and 'Worker verified' not in out
    report, = arc.RUN.parent.glob('install_*.log')
    assert str(report) in out and report.read_text().count('14441923') == 500


def test_no_crop_id_after_a_changed_file_or_unclear_preview(crop_release, capsys):
    state = crop_release
    state.head = arc.CROP_CHECK
    state.output = f'Preview only | {state.token} | no changes or submissions\n' * 2
    arc.main(['crop'])
    assert state.token not in capsys.readouterr().out
    (arc.REPO / arc.CROP_FILES / 'first.py').write_text('changed')
    with pytest.raises(ValueError, match='private Crop file'):
        arc.main(['crop', state.token])
    assert state.calls == ['preview']
    for args in (['crop-install', state.token], ['crop', 'bad']):
        with pytest.raises(SystemExit):
            arc.main(args)


def test_failed_crop_check_does_not_echo_python_source(shell, monkeypatch):
    def fail(args, **kw):
        raise subprocess.CalledProcessError(2, args)

    monkeypatch.setattr(arc, 'run', fail)
    with pytest.raises(ValueError) as caught:
        arc._run_crop('source code', arc.REPO)
    assert 'exit code 2' in str(caught.value) and 'source code' not in str(caught.value)


def test_failed_slurm_allocations_may_reach_the_installers_own_check(shell, monkeypatch):
    (arc.RUN / 'RUN_SETTINGS.json').write_text(json.dumps({'open': {'paper2': False}}))
    status = ('Remaining | 0 confirmed active | 319 ready | 3,707 cannot start now\n'
              'Cannot start now | 3,587 closed | 6 other claims to check\n'
              'Claims | 76 recorded running | 0 confirmed active | other final 6 | timeout 70 | '
              'eligible retries already counted above\n')
    assert arc.idle(status)
    assert arc.idle(status.replace('other final 6 | timeout 70', 'timeout 76'))
    assert not arc.idle(status.replace('other final 6', 'unconfirmed 6'))
    assert not arc.idle(status.replace('other final 6', 'other final 5 | unconfirmed 1'))
    assert not arc.idle(status.replace('other final 6', 'other final 5'))
    assert not arc.idle(status.replace('timeout 70', 'other final 70'))
    assert not arc.idle(status.replace('6 other claims', '77 other claims'))
    assert not arc.idle(status.split('Claims |')[0])
    assert not arc.idle(status + 'Work changed during this report.\n')
    assert not arc.idle(status.replace('0 confirmed active', '1 confirmed active'))
    # No work is released when the later check finds a worker.
    monkeypatch.setattr(arc, '_paper2_session', lambda: 13000)
    monkeypatch.setattr(arc, 'queue_counts', lambda *args, **kwargs: status)
    monkeypatch.setattr(arc.time, 'sleep', lambda *args: pytest.fail('waited on ended workers'))

    def check(head, *, target):
        assert head == arc.OLD and target == arc.CROP_CHECK
        raise ValueError('A worker started while checking scores')

    monkeypatch.setattr(arc, 'install', check)
    with pytest.raises(ValueError, match='worker started'):
        arc.main(['open-paper2', '--wait'])
    assert not shell and not list(arc.RUN.parent.glob('paper2_open_*'))


def test_zero_unconfirmed_jobs_does_not_block_installation():
    base = 'Remaining | 0 confirmed active | 6 ready | 1 cannot start now\n'
    assert arc.idle(base + 'Claims | 7 eligible retries | 0 other or unconfirmed\n')
    assert not arc.idle(base + 'Claims | 7 eligible retries | 1 other or unconfirmed\n')
    assert not arc.idle(base + 'Work changed during this report.\n')
