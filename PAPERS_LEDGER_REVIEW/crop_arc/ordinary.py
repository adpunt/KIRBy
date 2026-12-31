"""Run the first ordinary Crop fit in a private copy of the Papers plan."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile

if __package__:
    from . import check, first
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check
    import first

from experiments.papers import ledger, model_sweep as sweep, plan, sweep_inventory, worker
from slurm_scripts import papers_interactive as interactive

PRODUCTION = Path('/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7')
DIAGNOSTIC = PRODUCTION.parent / 'crop_024a03b6_e000c114/fit.8Mmwka5V'
NAME = sweep.PREFIX + check.TASK


def prepare(work, spec):
    """Start with the original tasks. Add one request and leave all other work closed."""
    source = first.preview_one(work, spec)
    settings = ledger.read_settings(source)
    root = work / 'ordinary'
    settings['cache_dir'] = str(root / 'cache')
    settings['open'][sweep.STEP] = True
    check.require([k for k, v in settings['open'].items() if v] == [sweep.STEP]
                  and sweep.SMOKE not in settings and not settings.get('worker_smoke')
                  and sweep.units(check.TASK, settings) == {check.UNIT: spec},
                  'Expected just the first ordinary Crop fit')
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows(), settings, pointer=False)
    shutil.copyfile(source / sweep_inventory.FILE, root / sweep_inventory.FILE)
    old = first.read_json(root / 'ledger.json')['rows']
    check.require(len(plan.PAPER2_DATASETS) == 39 and set(plan.PAPER2_DATASETS) <= old.keys()
                  and NAME not in old, 'Check the 39 existing tasks before adding Crop')
    for dry in (True, False):
        with (work / ('preview_extend.log' if dry else 'extend.log')).open('x') as log, redirect_stdout(log):
            args = ['--run', str(root), 'extend', '--all']
            result = ledger.main(args + (['--dry-run'] if dry else []))
        rows = first.read_json(root / 'ledger.json')['rows']
        check.require(result in (None, 0) and all(rows.get(n) == r for n, r in old.items()),
                      'An existing task changed when adding one Crop fit')
        check.require(rows.keys() - old.keys() == (set() if dry else {NAME}),
                      'Check which requests were added to the private ledger')
    cfg = ledger.read_settings(root)
    check.require(cfg['open'] == settings['open'] and sweep.units(check.TASK, cfg) == {check.UNIT: spec}
                  and sweep_inventory.selection_hold(root, cfg, check.TASK, {check.UNIT: spec}),
                  'Expected one request with selection still closed')
    return root


def run_fit(work, root, job, memory):
    check.require(root == work / 'ordinary' and root.resolve() == root and root.is_dir()
                  and not (work / 'worker.log').exists(), 'Use a new private ledger for the Crop check')
    # An explicit --mem-gb is read by the worker. The fit records its own environment.
    os.environ['KIRBY_JOB_MEMORY_GB'] = str(memory)
    with (work / 'worker.log').open('x') as log, redirect_stdout(log):
        status = worker.main(['--run', str(root), '--dataset', NAME, '--unit', check.UNIT,
                              '--stage', sweep.STEP, '--max-units', '1', '--no-sync',
                              '--mem-gb', str(memory), '--unit-timeout', '240'])
    headers = [s for s in (work / 'worker.log').read_text().splitlines()
               if s.startswith('papers worker ') and '  mem ' in s]
    check.require(status in (None, 0) and len(headers) == 1 and f':{job}:' in headers[0]
                  and f'  mem {memory} GB  ' in headers[0], f'Check {work / "worker.log"}')


def verify(work, spec, job, memory, source):
    from experiments.papers import crop_evidence, crop_data

    root = work / 'ordinary'
    current = ledger.PapersLedger(root)
    current.load()
    row = current.row(NAME)
    step = current.stage_of(row, sweep.STEP)
    item = step['units'][check.UNIT]
    check.require(item['status'] == 'ok' and item['attempts'] == 1 and not current.runnable_units(row, step, memory),
                  f'Check the attempt and worker output in {work}')
    with redirect_stdout(io.StringIO()) as audit:
        saved = check.read_saved(work, spec, job, memory, ordinary=True)
    if not (work / 'audit.log').exists():
        (work / 'audit.log').write_text(audit.getvalue())
    before = sweep.result_file(source / 'single', check.TASK, check.PRIVATE)
    after = sweep.result_file(root, check.TASK, check.UNIT)
    data = crop_data.load_training()
    _, a, _ = crop_evidence._read_result(before, data)
    _, b, _ = crop_evidence._read_result(after, data)
    check.require(a['view']['input_sha256'] == b['view']['input_sha256']
                  and a['evidence_sha256'] == b['evidence_sha256'],
                  'Compare the two ARC fits. Check saved inputs, predictions and probabilities before release.')
    return saved


def check_once(source, store, memory):
    """Protect the earlier diagnostic and reuse a verified ordinary fit on a second paste."""
    job = os.environ['SLURM_JOB_ID']
    started = store / 'started.json'
    receipt = store / 'passed.json'
    previous = first.read_json(receipt) if receipt.exists() else None
    saved_request = first.read_json(started) if started.exists() else None
    check.require(previous is None or saved_request is not None, 'Check the previous Crop fit record')
    if saved_request is not None:
        work = store / saved_request['folder']
        check.require(work.resolve() == work and work.parent == store and work.name.startswith('fit.'),
                      'Check the earlier Crop report directory')
        job, memory = saved_request['job'], saved_request['memory']
        check.require(isinstance(job, str) and job and type(memory) in (int, float) and memory >= 16,
                      'Check the previous job and memory')
    else:
        work = Path(tempfile.mkdtemp(prefix='fit.', dir=store))
    print(f'Private Crop ledger | {work}', flush=True)
    ledger.CURRENT_PAPERS_FILE = work / 'unused'
    before = check.snapshot(source / 'single')
    if saved_request is None:
        shutil.copyfile(Path(__file__).with_name('requests.json'), work / 'requests.json')
        with (work / 'inventory.log').open('x') as log, redirect_stdout(log):
            spec = check.prepare(work)
        print('Crop | 660 CPU requests checked | 5 training splits | 10,800 seconds per fit')
    else:
        check.compare(work / 'requests.json')
        check.compare(work / 'closed/expected_fits.jsonl')
        spec = sweep.units(check.TASK, ledger.read_settings(work / 'closed'))[check.UNIT]
    _, changed = first.evidence(source, spec, first.ARC_JOB, first.ARC_MEMORY)
    print('Earlier ARC result compared with the Mac | differing arrays | ' + (', '.join(changed) or 'none'))
    if saved_request is None:
        root = prepare(work, spec)
        with started.open('x') as out:
            json.dump(dict(folder=work.name, job=job, memory=memory), out, allow_nan=False)
        run_fit(work, root, job, memory)
    saved = verify(work, spec, job, memory, source)
    check.require(check.snapshot(source / 'single') == before and not ledger.CURRENT_PAPERS_FILE.exists(),
                  'Check the earlier diagnostic and the ledger pointer')
    report = dict(folder=work.name, job=job, memory=memory, saved=saved)
    if previous is None:
        with receipt.open('x') as out:
            json.dump(report, out, allow_nan=False)
    else:
        check.require(previous == report, 'The saved Crop proof changed. Check the report.')
    if saved_request is not None:
        print('Saved fit checked again. No new attempt.')
    print(f"Crop | job {job} | {memory:g} GiB | 200 trees | {saved['correct']}/1439 correct | "
          f"{saved['seconds']:.2f} s | matched the earlier ARC inputs, predictions and probabilities")
    print('39 original tasks preserved | 1 fit verified | 659 other requests | selection closed')
    print('Private check only. No production settings, claims, results or jobs changed.')


def main(version):
    repo = Path(__file__).resolve().parents[2]
    from slurm_scripts import papers_install

    check.require(len(version) == 40 and all(c in '0123456789abcdef' for c in version)
                  and repo.parent == PRODUCTION.parent and repo.name.split('_')[:2] == ['preview', version]
                  and papers_install.head(repo) == version and Path.cwd().resolve() == repo,
                  'Check the isolated Crop checkout')
    check.require(all(repo in Path(mod.__file__).resolve().parents for mod in (ledger, worker, plan, sweep)),
                  'A worker import came from another checkout')
    memory = interactive.allocation(PRODUCTION, crop_task=check.TASK)
    first.live_counts(PRODUCTION)
    store = PRODUCTION.parent / ('checked_crop_' + version)
    store.mkdir(exist_ok=True, mode=0o700)
    check.require(store.resolve() == store and DIAGNOSTIC.resolve() == DIAGNOSTIC and DIAGNOSTIC.is_dir(),
                  'Check the saved ARC job 14441923 and the private report directory')
    with interactive.reservation(PRODUCTION, 'crop_' + check.UNIT) as locked:
        check.require(locked, 'Another session is checking this Crop fit.')
        left = interactive.early.remaining_wall_s()
        if not (store / 'started.json').exists() and (left is None or left <= 11100):
            raise ValueError('Start this check in a fresh four-hour session. No fit started.')
        for key in ('KIRBY_VIEW_REQUEST', 'KIRBY_PAPERS_GPU', 'KIRBY_PAPERS_RUN', 'KIRBY_RUN', 'KW_RUNNER_CMD'):
            os.environ.pop(key, None)
        os.environ.update(KIRBY_CROP_TEST_TRAIN_ONLY='1', KIRBY_CROP_REQUIRE_REGISTERED='1',
                          HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NUMBA_DISABLE_CUDA='1',
                          PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        check_once(DIAGNOSTIC, store, memory)


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Expected the private checkout revision')
    main(sys.argv[1])
