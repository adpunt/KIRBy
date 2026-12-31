"""Verify the two registered BEANS adapters on the archived ARC diagnostic only."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import re
import socket
import sys
from types import SimpleNamespace

from experiments.beans import data, inventory as evidence
from experiments.papers import audit, beans_sweep, ledger, model_sweep as sweep, plan, worker
from experiments.papers import sweep_beans, sweep_inventory as inventory, sweep_resources
from slurm_scripts import papers_interactive as interactive

RUN = Path('/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7')
CALLS = RUN.parent.parent / 'p2check.YzD3rUD4/inputs/beans_bats'
SEQUENCE = 'beans_bats'
VECTOR = 'beans_bats_tabular'
# 29 December requests with the checked code revision and the three-hour fit limit.
KEYS = {SEQUENCE: '70a2967d6042d0fe442bc7a836bdb675d60869951446e346e43da37f2977506c',
        VECTOR: 'd6eec0ec66655574fff60532e5a80755f21242b7147a063b6c99b4e68c989878'}
WIDTHS = {SEQUENCE: {'mfcc': 20, 'rms': 1},
          VECTOR: {'mfcc_stats': 80, 'duration_count': 2, 'mfcc__tsf_set': 420}}
SPLIT = dict(name='smoke', train_per_bat=2, valid_per_bat=1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sample():
    calls = data.load()
    require(calls.root == CALLS and CALLS.resolve() == CALLS, 'Check the archived BEANS directory')
    for name in data.CHECKSUMS.keys() - {'calls.csv', 'annotations.csv', 'views/mfcc_grid.npy'}:
        data.verify(CALLS, name)
    train, valid, _ = data.partition(calls, SPLIT)
    names = [str(calls.ids[i]) for i in (*train, *valid)]
    require(len(train) == 20 and len(valid) == 10 and data.digest(names) ==
            '5ea19e0db8c1122c61934d14363b8637f2cce1fc491032d321e2e10116aeaafb',
            'Check the 20 training and 10 validation calls in order')
    require(data.digest({n: data.checksum(CALLS / 'audio' / n) for n in names}) ==
            'f3bb9d11b93eb6b66519417d24e53dd09fac413e5fb8043f4282c9551267f17b',
            'Check the 30 archived audio files')
    return calls


def inventory_record(task, fits):
    base, donor, *_ = WIDTHS[task]
    names = {spec['view']: inventory.view_id(spec) for spec in fits.values()}
    require(names.keys() == WIDTHS[task].keys() and inventory.fit_digest(fits) == KEYS[task],
            f'Check the registered BEANS requests for {task}')
    case, = {inventory.case_id(spec) for spec in fits.values()}
    record = dict(views={names[n]: dict(name=n, width=w, narrow=w <= 2) for n, w in WIDTHS[task].items()},
                  cases={case: dict(incompatible={}, additions={names[donor]: [names[base]]})},
                  requested=dict(full_defaults=[case], research_models=[], research_views=[], additional_views={}),
                  fit_keys_sha256=KEYS[task])
    require(inventory.verify_task(task, record, fits) == (len(names), 1),
            f'Check the standalone fits and the matched BEANS addition for {task}')
    return record


def prepare(source):
    from experiments.beans.test_worker import options

    settings = ledger.default_settings(source / 'cache', None)
    for task in KEYS:
        require(sweep.ADAPTERS.get(task) is beans_sweep.ADAPTERS[task], f'Check registration for {task}')
        requests = options(task)
        for request in requests['fits']:
            request['fit_limit_seconds'] = 10800
        settings[sweep.STEP][task] = requests
    settings['open'] = dict.fromkeys(settings['open'], False)
    planned = {task: sweep.units(task, settings) for task in KEYS}
    records = {task: inventory_record(task, fits) for task, fits in planned.items()}
    tasks = dict(plan.sweep_rows(settings))
    current = ledger.PapersLedger(source)
    if not source.exists():
        current.init(tasks, settings, pointer=False)
    current.load()
    require(current.settings() == settings and current.state['rows'].keys() == tasks.keys(),
            'The closed BEANS ledger changed')
    for task, fits in planned.items():
        step = current.stage_of(current.row(sweep.PREFIX + task), sweep.STEP)
        require(step['units'].keys() == fits.keys()
                and all(item['status'] == 'pending' and not item['attempts'] for item in step['units'].values()),
                'Keep every fit in the original diagnostic ledger closed')
    return planned, records


def verify_worker(log, allocation):
    headers = [s for s in log.read_text().splitlines() if s.startswith('papers worker ') and '  mem ' in s]
    match = re.match(r'papers worker arc:([0-9]+):([^: ]+):[0-9]+ on ([^ ]+)  run ', headers[0]) if len(headers) == 1 else None
    require(match and match[1] == allocation['job'] and match[2] == match[3]
            and match[2].split('.')[0] == allocation['host'] and f"  mem {allocation['memory']} GB  " in headers[0],
            f'Check the ARC job, host and memory in {log}')


def run_one(source, review, original, spec, job):
    work = source.parent / original
    fresh = not work.exists()
    require(work.resolve() == work, 'Keep the private fit under the same directory')
    work.mkdir(exist_ok=True)
    root = work / 'check'
    start = work / 'started.json'
    log = work / 'worker.log'
    require(root.resolve() == root and not start.is_symlink() and not log.is_symlink(), f'Check {work}')
    if fresh:
        start.write_text(data.encode(dict(task=review.task, fit=original, allocation=job)))
        current = ledger.make_sweep_smoke(source, root, review.task, original)
    else:
        current = ledger.PapersLedger(root)
    first = json.loads(start.read_text())
    require(first['task'] == review.task and first['fit'] == original, f'Check the saved fit in {work}')
    current.load()
    settings = current.settings()
    name, key = sweep.check_smoke(current, settings)
    require(settings[sweep.SMOKE]['unit'] == original and key != original
            and sweep.units(review.task, settings)[key] == spec
            and sweep_resources.for_fit(settings, review.task, key, allocated='cpu') == 'cpu',
            f'Check the isolated BEANS fit in {root}')
    if fresh:
        with log.open('x') as out, redirect_stdout(out):
            require(audit.run(root, verify=True) == 0, f'Check the planned fit in {root}')
            result = worker.main(['--run', str(root), '--dataset', name, '--unit', key, '--stage', sweep.STEP,
                                  '--max-units', '1', '--no-sync', '--mem-gb', str(job['memory']),
                                  '--unit-timeout', '125'])
            require(result in (None, 0), f'Check {log}')
    verify_worker(log, first['allocation'])
    current.load()
    attempt = current.stage_of(current.row(name), sweep.STEP)['units'][key]
    require(attempt['status'] == 'ok' and attempt['attempts'] == 1, f'Check the existing attempt in {log}')
    with redirect_stdout(io.StringIO()) as out:
        require(audit.run(root, verify=True) == 0, f'Check the saved BEANS fit in {root}')
    with redirect_stdout(io.StringIO()) as report:
        ledger.main(['--run', str(root), 'sweep-report', review.task])
    record, = evidence.check_reports(review.task, {key: spec}, report.getvalue().splitlines())
    require(record['status'] == record['ledger_status'] == 'ok', f'Check the saved report for {root}')
    result = json.loads(sweep.result_file(root, review.task, key).read_text())
    sweep.validate(result, review.task, key, settings)
    review.root, review.fits = root, {key: spec}
    checked = sweep_beans.read(review, result, allocation=first['allocation'])
    require(result['heldout_score'] == record['heldout_score'], 'Check the reported BEANS score')
    if fresh:
        (work / 'audit.log').write_text(out.getvalue())
        (work / 'report.jsonl').write_text(report.getvalue())
    action = 'checked' if fresh else 'reused'
    extra = ' with addition' if 'augmentation' in spec['configuration'] else ''
    print(f"{review.task} | {spec['view']}{extra} | {checked['features_used']} inputs | "
          f"{spec['metric']} {result['heldout_score']:.6g} | {result['seconds']:.2f} s | "
          f"{action} on {first['allocation']['job']} | {original}", flush=True)


def check(store, job):
    calls = sample()
    source = store / 'closed'
    require(source.resolve() == source, 'Check the private BEANS ledger')
    planned, records = prepare(source)
    original = {p: p.read_bytes() for p in (source / 'ledger.json', source / 'RUN_SETTINGS.json')}
    for task, fits in planned.items():
        review = SimpleNamespace(task=task, values=calls, views=records[task], identities={}, conflicts={})
        for key, spec in sorted(fits.items(), key=lambda item: 'augmentation' in item[1]['configuration']):
            run_one(source, review, key, spec, job)
        require(not review.conflicts and len(review.identities) == len(WIDTHS[task]),
                f'Check the standalone and combined inputs for {task}')
    require(all(p.read_bytes() == content for p, content in original.items()), 'Closed BEANS ledger changed')
    print('BEANS | 7 diagnostic fits verified | both additions matched | no live changes or submissions')


def main(version):
    from slurm_scripts import papers_install
    repo = Path(__file__).resolve().parents[1]
    require(re.fullmatch('[a-f0-9]{40}', version) and repo.parent == RUN.parent and Path.cwd().resolve() == repo
            and repo.name.split('_')[:2] == ['preview', version] and papers_install.head(repo) == version
            and all(repo in Path(m.__file__).resolve().parents for m in (sweep, worker, ledger, data, beans_sweep)),
            'Check the private BEANS checkout')
    memory = interactive.allocation(RUN, beans_check=True)
    store = RUN.parent / ('checked_beans_' + version)
    store.mkdir(exist_ok=True, mode=0o700)
    require(store.resolve() == store, 'Check the private BEANS directory')
    print('BEANS diagnostic files', store, flush=True)
    with interactive.reservation(RUN, 'beans_archive') as locked:
        require(locked, 'Another session is checking the BEANS requests')
        for name in ('KIRBY_VIEW_REQUEST', 'KIRBY_PAPERS_GPU', 'KIRBY_PAPERS_RUN', 'KIRBY_RUN', 'KW_RUNNER_CMD'):
            os.environ.pop(name, None)
        for name in ('TMPDIR', 'XDG_CACHE_HOME', 'KIRBY_CACHE_DIR', 'NUMBA_CACHE_DIR', 'MPLCONFIGDIR',
                     'HF_HOME', 'TORCH_HOME'):
            path = store / name.lower()
            path.mkdir(exist_ok=True)
            os.environ[name] = str(path)
        os.environ.update(KIRBY_BEANS_DIR=str(CALLS), KIRBY_JOB_MEMORY_GB=str(memory), NUMBA_DISABLE_CUDA='1',
                          HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1',
                          CUDA_VISIBLE_DEVICES='', USE_TF='0', USE_FLAX='0')
        check(store, dict(job=os.environ['SLURM_JOB_ID'], memory=memory, host=socket.gethostname().split('.')[0]))


if __name__ == '__main__':
    main(*sys.argv[1:])
