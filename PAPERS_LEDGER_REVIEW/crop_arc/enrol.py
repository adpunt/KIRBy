"""Preview one checked Crop request. Only the matching preview ID can open that request."""
from contextlib import redirect_stdout
from copy import deepcopy
import errno
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
from tempfile import NamedTemporaryFile

if __name__ == '__main__':
    sys.path.insert(0, str(Path.cwd()))

from PAPERS_LEDGER_REVIEW.crop_arc import check, first, ordinary
from experiments.papers import crop_inventory, ledger, model_sweep as sweep, plan
from experiments.papers import sweep_intake, sweep_inventory as inventory, sweep_preview, sweep_resources
from slurm_scripts import papers_install, papers_interactive

REVISION = '86bad4130e2e4ee9937630d6a002ff457b9d6699'
RUN = ordinary.PRODUCTION
TASK, KEY, NAME = check.TASK, check.UNIT, ordinary.NAME


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def read_check(store, source):
    """Only read finished checks. A diagnostic result is never a production result."""
    if store.resolve() != store or not store.is_dir() or source.resolve() != source:
        raise ValueError('Check the two private Crop runs on ARC')
    passed = first.read_json(store / 'passed.json')
    started = first.read_json(store / 'started.json')
    job, memory = started['job'], started['memory']
    check.require(started == {key: passed[key] for key in ('folder', 'job', 'memory')}
                  and type(job) is str and job.isdigit() and type(memory) in (int, float)
                  and math.isfinite(memory) and memory >= 16,
                  'Check the ARC job and memory of the ordinary fit')
    work = store / started['folder']
    check.require(work.resolve() == work and work.parent == store and work.name.startswith('fit.')
                  and (work / 'audit.log').is_file(), 'Check the ordinary fit folder and audit')
    for name in ('requests.json', 'closed/partitions.json', 'closed/expected_fits.jsonl',
                 'worker.log', 'audit.log', 'checked', 'ordinary'):
        check.require((work / name).resolve() == work / name, f'Check the private Crop path for {name}')
    for name in ('requests.json', 'closed/partitions.json', 'closed/expected_fits.jsonl'):
        check.compare(work / name)
    for name in ('crop_keys.json', 'crop_inventory.json', 'crop_settings.json'):
        check.compare(work / 'checked' / name)
    _, _, all_fits, devices = sweep_intake.checked(work / 'checked')
    expected = sweep_preview._expected([work / 'closed/expected_fits.jsonl'])
    check.require(len(all_fits) == 660 and set(devices.values()) == {'cpu'}
                  and expected == {(TASK, k): sweep._json(v) for k, v in all_fits.items()}
                  and first.read_json(work / 'closed/partitions.json') == sweep_intake._membership(all_fits),
                  'The full set of Crop fits or the training splits changed')
    options, record = crop_inventory.build(TASK, **first.single_request(work / 'requests.json'))
    fits = sweep.units(TASK, {sweep.STEP: {TASK: options}})
    spec = all_fits[KEY]
    check.require(fits == {KEY: spec} and spec['fit_limit_seconds'] == 10800,
                  'Expected just the first 10,800-second request')
    content = sweep._json(dict(schema=inventory.REQUESTS, tasks={TASK: record})).encode()
    private = work / 'ordinary'
    settings = first.read_json(private / ledger.SETTINGS_NAME)
    check.require(settings[sweep.STEP] == {TASK: options} and settings[inventory.PIN] == _digest(content)
                  and sweep_intake._contents(private / inventory.FILE) == content
                  and settings['open'][sweep.STEP] is True and sweep.SMOKE not in settings
                  and not settings.get('worker_smoke'), 'Check the ordinary Crop inventory and settings')
    headers = [s for s in (work / 'worker.log').read_text().splitlines()
               if s.startswith('papers worker ') and '  mem ' in s]
    check.require(len(headers) == 1 and f'arc:{job}:' in headers[0] and f'  mem {memory} GB  ' in headers[0],
                  'Check the ordinary ARC worker at startup')
    first.evidence(source, spec, first.ARC_JOB, first.ARC_MEMORY)
    with redirect_stdout(io.StringIO()):
        result = ordinary.verify(work, spec, job, memory, source)
    check.require(sweep._json(result) == sweep._json(passed['saved'])
                  and first.read_json(store / 'passed.json') == passed
                  and first.read_json(store / 'started.json') == started, 'The private result changed after review')
    return options, content, _digest(sweep._json(passed).encode()), job


def _check_paths(current):
    root = current.root
    if (root != root.resolve() or root.name == 'run_2026_11_03'
            or any(p.is_symlink() for p in (current.path, current.lock_path, current.md, current.events,
                                            root / ledger.SETTINGS_NAME, root / inventory.FILE))
            or not current.path.is_file() or not (root / ledger.SETTINGS_NAME).is_file()):
        raise ValueError('Check the December ledger and settings paths')


def _proposal(current, proof):
    options, content, digest, job = proof
    rows = current.state['rows']
    cfg = first.read_json(current.root / ledger.SETTINGS_NAME)
    check.require(current.state['kind'] == 'papers' and current.state['root'] == str(current.root)
                  and not cfg.get('worker_smoke') and not cfg.get('paper3_smoke') and sweep.SMOKE not in cfg
                  and {k for k, r in rows.items() if r['kind'] == 'dataset'} == set(plan.PAPER2_DATASETS)
                  and len(plan.PAPER2_DATASETS) == 39 and TASK not in rows,
                  'Expected the 39 existing prediction tasks and no Crop hybrid searches')
    names = {k for k, r in rows.items() if k.startswith(sweep.PREFIX) or r['kind'] == sweep.STEP}
    check.require(names <= {NAME} and type(cfg['open'][sweep.STEP]) is bool,
                  'Review the other initial fits before changing the shared switch')
    path = current.root / inventory.FILE
    if path.exists():
        check.require(sweep_intake._contents(path) == content, 'Keep the existing inventory and review it first')
    proposed = deepcopy(cfg)
    proposed[sweep.STEP] = {TASK: options}
    proposed[inventory.PIN] = _digest(content)
    proposed['open'][sweep.STEP] = True
    fits = sweep.units(TASK, proposed)
    check.require(list(fits) == [KEY] and fits[KEY]['fit_limit_seconds'] == 10800,
                  'The request no longer matches the verified 10,800-second fit')
    planned = dict(plan.sweep_rows(proposed))
    check.require(list(planned) == [NAME], 'One verified fit only')
    if cfg == proposed:
        inventory.check(current, cfg)
        step = current.stage_of(current.row(NAME), sweep.STEP)
        return None, None, step['units'][KEY]['status']
    check.require(cfg[sweep.STEP] == {} and cfg['open'][sweep.STEP] is False and inventory.PIN not in cfg,
                  'Keep existing settings and any deliberate pause. Check sweep-preview.')
    if names:
        check.require(path.exists() and rows[NAME] == planned[NAME], 'Check earlier Crop attempts before opening')
    result = sweep.result_file(current.root, TASK, KEY)
    if result.parent.resolve() != result.parent or result.parent.exists() and any(result.parent.iterdir()):
        raise ValueError('Preserve the existing Crop results. Check them before adding a fit.')
    # Use the same plan builder as extend --all. Keep the older comparison plan and all its claims intact.
    devices = sweep_resources.worker_requirements(fits, task=TASK, isolated=False, allocated='cpu')
    check.require(devices == {KEY: 'cpu'}, f'Check the CPU worker requirements. {devices.get(KEY)}')
    inventory.verify_task(TASK, json.loads(content)['tasks'][TASK], fits)
    identity = [REVISION, str(current.root), current.state['created'], digest, job, proposed, planned]
    return proposed, planned[NAME], _digest(sweep._json(identity).encode())[:20]


def _publish(path, content, *, create):
    """Publish complete files in the run directory, preserving any competing inventory."""
    with NamedTemporaryFile(dir=path.parent, prefix='.crop-', delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    try:
        if create:
            try:
                os.link(tmp, path)
            except OSError as exc:
                if exc.errno not in (errno.ENOTSUP, errno.EOPNOTSUPP):
                    raise
                # Some external drives have no hard links. This inventory is invisible to
                # workers until the settings point to its complete, verified contents.
                with path.open('xb') as output:
                    output.write(content)
                    output.flush()
                    os.fsync(output.fileno())
        else:
            os.chmod(tmp, path.stat().st_mode & 0o777)
            os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _add(current, proof, token):
    _check_paths(current)
    settings = current.root / ledger.SETTINGS_NAME
    initial = sweep_intake._contents(settings)
    proposed, entry, expected = _proposal(current, proof)
    if proposed is None:
        return False, expected
    check.require(token == expected, 'A different run, proof or setting needs a fresh preview')
    # Publish the inventory and plan while the switch is closed. Interruption before the last
    # write leaves the fit closed. Repeating the same command can finish that exact addition.
    path = current.root / inventory.FILE
    if not path.exists():
        _publish(path, proof[1], create=True)
    if NAME not in current.state['rows']:
        current.state['rows'][NAME] = entry
        current.save()
    inventory.check(current, proposed)
    check.require(sweep_intake._contents(settings) == initial
                  and first.read_json(current.path) == current.state,
                  'The ledger or settings changed. The fit stays closed until reviewed.')
    _publish(settings, (json.dumps(proposed, indent=1) + '\n').encode(), create=False)
    current.event(what='extend', added={NAME: KEY}, checked_job=proof[3], preview_id=token)
    return True, 'pending'


def change(root, proof, apply=None, *, start=None):
    current = ledger.PapersLedger(root)
    _check_paths(current)
    if apply is not None:
        with current.locked(write=False):
            added, state = _add(current, proof, apply)
        if added:
            print('Added one pending Crop fit. The 39 original tasks and all other switches are unchanged.', flush=True)
            if start is not None:
                start()
        else:
            print(f'Crop already in the ledger | {state} | no changes')
        return None
    current.load()
    proposed, _, token = _proposal(current, proof)
    if proposed is None:
        print(f'Crop already in the ledger | {token} | no changes')
        return None
    print(f'Crop | verified ARC job {proof[3]} | original sequence | QUANT 200 trees | validation accuracy')
    print('Crop_TRAIN.txt only | identical sequences together | fold 0 of 5 | training mean and SD | all seeds 42')
    print('QUANT | interval depth 6 | quantile divisor 8 | max_features 0.2 | float32')
    print('One CPU fit | 10,800 seconds | no other fit, search or selection opens')
    print(f'Preview only | {token} | no changes or submissions')
    return token


def _start(root, memory):
    """The usual claim and timeout checks decide if this session can take this one request."""
    from experiments.papers import worker

    left = papers_interactive.early.remaining_wall_s()
    if left is None or left <= 11100:
        print('Less than 3 h 5 min confirmed. The checked fit is available to waiting CPU workers.')
        return
    os.environ['KIRBY_JOB_MEMORY_GB'] = str(memory)
    logs = root / 'logs'
    check.require(logs.resolve() == logs and logs.is_dir(), 'Check the December logs folder')
    with NamedTemporaryFile('w', dir=logs, prefix='crop_worker_', suffix='.log', delete=False) as log:
        print(f'Checking one Crop fit | worker log {log.name}', flush=True)
        with redirect_stdout(log):
            status = worker.main(['--run', str(root), '--dataset', NAME, '--stage', sweep.STEP, '--unit', KEY,
                                  '--max-units', '1', '--no-sync', '--mem-gb', str(memory)])
    if status not in (None, 0):
        raise ValueError(f'Read the saved Crop attempt before any retry. See {log.name}')


def _report(root):
    """A pending request and a verified validation result must be reported separately."""
    current = ledger.PapersLedger(root)
    current.load()
    step = current.stage_of(current.row(NAME), sweep.STEP)
    item = step['units'][KEY]
    if item['status'] != 'ok':
        print(f"Crop | recorded {item['status']} | attempts {item['attempts']} | selection closed")
        return
    from experiments.papers import crop_data, crop_evidence

    settings = current.settings()
    inventory.check(current, settings)
    output = sweep.result_file(root, TASK, KEY)
    data = first.read_json(output)
    sweep.validate(data, TASK, KEY, settings, root=root)
    spec, meta, score = crop_evidence._read_result(output, crop_data.load_training())
    check.require(spec == data['spec'] and data['heldout_score'] == score
                  and meta['repeats_in_training'] == 0 and meta['test_shape'] == [1439, 46, 1]
                  and 0 < data['seconds'] <= 10800 and sweep.selection_hold(current, TASK, settings),
                  'Check the Crop score, saved sample membership and selection status')
    print(f"Crop | QUANT 200 trees | {meta['correct']}/1439 correct | {data['seconds']:.2f} s | "
          'saved validation result verified | selection closed')


def main(argv):
    private = argv == ['--verify-only']
    if not private and (len(argv) > 1 or argv and not re.fullmatch('[0-9a-f]{20}', argv[0])):
        raise ValueError('Use the current Crop preview ID or no arguments')
    repo = Path.cwd().resolve()
    if private:
        check.require(repo.parent == RUN.parent and re.fullmatch(f'preview_{REVISION}(?:_[a-f0-9]{{20}})?', repo.name),
                      'Use the private copy for checks before installation')
    else:
        check.require(repo == RUN.parent.parent / 'KIRBy', 'Check the December checkout')
    check.require(papers_install.head(repo) == REVISION,
                  'Use the checked worker in the December checkout')
    lock = None if private else papers_install.protect_worker(repo)
    try:
        if not private:
            papers_install.verify(repo, RUN, REVISION)
        check.require(all(repo in Path(m.__file__).resolve().parents for m in (ledger, sweep, ordinary, first, check)),
                      'Check the imported Crop files')
        memory = papers_interactive.allocation(RUN, crop_task=TASK)
        for key in ('KIRBY_VIEW_REQUEST', 'KIRBY_PAPERS_GPU', 'KIRBY_PAPERS_RUN', 'KIRBY_RUN', 'KW_RUNNER_CMD'):
            os.environ.pop(key, None)
        os.environ.update(KIRBY_CROP_TEST_TRAIN_ONLY='1', KIRBY_CROP_REQUIRE_REGISTERED='1',
                          HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', NUMBA_DISABLE_CUDA='1',
                          PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='')
        proof = read_check(RUN.parent / ('checked_crop_' + REVISION), ordinary.DIAGNOSTIC)
        if private:
            current = ledger.PapersLedger(RUN)
            _check_paths(current)
            current.load()
            proposed, _, _ = _proposal(current, proof)
            check.require(proposed is not None, 'Check the existing Crop request before updating the worker')
            print(f'Checked Crop job {proof[3]} and one proposed CPU fit. No changes or submissions.')
            return
        if change(RUN, proof, argv[0] if argv else None, start=lambda: _start(RUN, memory)) is None:
            _report(RUN)
    finally:
        if lock is not None:
            lock.close()


if __name__ == '__main__':
    try:
        main(sys.argv[1:])
    except (OSError, ValueError, KeyError, TypeError, IndexError, RuntimeError) as exc:
        sys.exit(f'Check the Crop request. {exc}')
