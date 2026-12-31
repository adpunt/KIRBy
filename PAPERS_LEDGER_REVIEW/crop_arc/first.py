"""Check the first Crop request against saved ARC evidence in a separate, closed ledger."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
from pathlib import Path
import sys

if __package__:
    from . import check
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import check

# The Mac check used the same 200-tree fit on the first training fold.
MAC_RAW = {
    'train_ids': check.MAC['train_ids'], 'test_ids': check.MAC['test_ids'],
    'y_true': check.MAC['y_true'], 'feature_names': 'b96600ce1f664b32bb8f8d7b4523f4b87da9287f40efe22f6212c042815f5955',
    'probabilities': '41a28489253be1a41e0911c55ca45964f1670626f1f64f7f974967090efd8891',
    'y_pred': '165426e4f15902054402f333253b9b358519ed5e56e2a1478e8aa3cfed3831cc',
}
ARC_JOB = '14441923'
ARC_MEMORY = 16.0


def read_json(path):
    from experiments.papers import sweep_intake
    return sweep_intake._read(path)


def evidence(source, spec, job, memory):
    """Refuse an earlier two-tree check, changed settings or a changed validation fold."""
    from experiments.papers import crop_data, crop_evidence, crop_fit, model_sweep as sweep

    log = (source / 'worker.log').read_text().splitlines()
    headers = [s for s in log if s.startswith('papers worker ') and '  mem ' in s]
    check.require(len(headers) == 1 and f':{job}:' in headers[0] and f'  mem {memory} GB  ' in headers[0],
                  'Check the job and memory at worker startup')
    with redirect_stdout(io.StringIO()):
        saved = check.read_saved(source, spec, job, memory)
    review = read_json(source / 'review.json')
    check.require(sweep._json(saved) == sweep._json(review),
                  'The saved first fit differs from its audit and report')
    path = sweep.result_file(source / 'single', check.TASK, check.PRIVATE)
    _, meta, _ = crop_evidence._read_result(path, crop_data.load_training())
    check.require(meta['runtime']['files']['experiments.papers.crop_fit']['sha256'] == check.sha(Path(crop_fit.__file__)),
                  'The checked Crop script has changed')
    check.require(meta['view']['input_sha256'] == dict(training=check.MAC['training raw'],
                                                       heldout=check.MAC['validation raw']),
                  'The raw training or validation trajectories differ')
    actual = meta['evidence_sha256']
    check.require(actual.keys() == MAC_RAW.keys(), 'Check the complete saved Crop evidence')
    changed = sorted(k for k in actual if actual[k] != MAC_RAW[k])
    check.require(set(changed) <= {'y_pred', 'probabilities'}, 'Check the saved sample order, features and labels')
    return saved, changed


def single_request(source):
    """Leave every deferred addition in the full request. Keep the raw addition pending here."""
    check.compare(source)
    whole = read_json(source)[check.TASK]
    name = 'quant_386_fold_0'
    case = deepcopy(whole['cases'][name])
    check.require(whole['views']['v0']['name'] == 'raw' and name in whole['full_defaults']
                  and case['additions']['v0'] is None and not case['incompatible'],
                  'Check the raw QUANT request before preparing the first fit')
    case['additions'] = {'v0': None}
    return dict(views={'v0': whole['views']['v0']}, cases={name: case}, full_defaults=[name],
                research_views=[], additional_views={}, other_additions=[], source_fits=[])


def preview_one(work, spec):
    from experiments.papers import crop_inventory, ledger, model_sweep as sweep, plan
    from experiments.papers import sweep_inventory as inventory, sweep_preview, sweep_resources

    task, key = check.TASK, check.UNIT
    options, record = crop_inventory.build(task, **single_request(work / 'requests.json'))
    root = work / 'first'
    settings = ledger.default_settings(root.resolve() / 'cache', None)
    settings[sweep.STEP] = {task: options}
    fits = sweep.units(task, settings)
    check.require(sweep._json(fits) == sweep._json({key: spec}) and spec['fit_limit_seconds'] == 10800
                  and sweep_resources.for_fit(settings, task, key) == 'cpu',
                  'The ordinary 10,800-second fit differs from the checked fit')
    inventory.verify_task(task, record, fits)
    content = sweep._json(dict(schema=inventory.REQUESTS, tasks={task: record})).encode()
    settings[inventory.PIN] = hashlib.sha256(content).hexdigest()
    check.require(not any(settings['open'].values()) and not settings.get('worker_smoke')
                  and sweep.SMOKE not in settings, 'Use a new closed ledger')
    root.mkdir(exist_ok=False)
    current = ledger.PapersLedger(root)
    current.init(dict(plan.sweep_rows(settings)), settings, pointer=False)
    (root / inventory.FILE).write_bytes(content)
    expected = root / 'expected_fits.jsonl'
    verified = sweep_preview._expected([work / 'closed' / 'expected_fits.jsonl'])
    check.require(len(verified) == 660 and verified[task, key] == sweep._json(spec),
                  'Check the first ordinary key in the full comparison list')
    with expected.open('x') as output:
        print(sweep._json(dict(task=task, unit=key, spec=json.loads(verified[task, key]))), file=output)
    preview = io.StringIO()
    with redirect_stdout(preview):
        sweep_preview.preview(root, expected=[expected])
    (work / 'preview.log').write_text(preview.getvalue())
    # Check the worker's own limits and device in memory. The saved switch stays closed.
    opened = sweep_preview._OpenSweep(root)
    opened.state = current.state
    opened._settings = deepcopy(settings)
    opened._settings['open'][sweep.STEP] = True
    row = opened.row(sweep.PREFIX + task)
    step = opened.stage_of(row, sweep.STEP)
    for device, seconds, allowed in [('cpu', 10800, []), ('gpu', 14400, []), ('cpu', 14400, [key])]:
        opened.worker_device = device
        opened.set_remaining_wall(seconds)
        check.require(list(opened.runnable_units(row, step, ARC_MEMORY)) == allowed,
                      f'Check which Crop fits can start on {device} with {seconds} seconds')
    check.require(not any(ledger.read_settings(root)['open'].values()) and not current.runnable_units(row, step),
                  'The private ledger must remain closed')
    check.require(inventory.selection_hold(root, settings, task, fits),
                  'The partial comparison must hold selection')
    return root


def live_counts(root):
    """Read the recorded initial fits only. Active jobs still require a Slurm check."""
    from experiments.papers import model_sweep as sweep

    def read():
        cfg = read_json(root / 'RUN_SETTINGS.json')
        state = read_json(root / 'ledger.json')
        switch = cfg['open'][sweep.STEP]
        tasks = cfg[sweep.STEP]
        check.require(state['kind'] == 'papers' and type(switch) is bool and isinstance(tasks, dict)
                      and not cfg.get('worker_smoke') and sweep.SMOKE not in cfg, 'Check the December ledger')
        rows = {name: item for name, item in state['rows'].items()
                if name.startswith(sweep.PREFIX) or item['kind'] == sweep.STEP}
        check.require(rows.keys() == {sweep.PREFIX + task for task in tasks},
                      'The initial sweep settings and planned tasks differ')
        return switch, tasks, rows

    switch, tasks, rows = read()
    check.require((switch, tasks, rows) == read(), 'The initial fit records changed. Repeat the preview.')
    lines = []
    for task in sorted(set(tasks) | {check.TASK}):
        item = rows.get(sweep.PREFIX + task)
        counts = Counter()
        if item is not None:
            check.require(item['dataset'] == task and item['kind'] == sweep.STEP and len(item['stages']) == 1
                          and item['stages'][0]['name'] == sweep.STEP, f'Check the planned fits on {task}')
            for fit in item['stages'][0]['units'].values():
                state = fit['status']
                check.require(state in ('ok', 'pending', 'running', 'skipped', 'failed'),
                              f'Check {task} fit status {state}')
                # Exit 124 also occurs when a program stops early. Only the fit timer records this limit.
                timed = state == 'failed' and bool(fit.get('fit_limit_reached'))
                counts['timed' if timed else state] += 1
        lines.append(f"{task} | {sum(counts.values())} planned | {counts['pending']} pending | "
                     f"{counts['running']} recorded running | {counts['ok']} recorded complete | "
                     f"{counts['failed']} failed | {counts['timed']} timed out | {counts['skipped']} skipped")
    print(f"December ledger | initial sweeps {'open' if switch else 'closed'}")
    for line in lines:
        print(line)


def main(source, production):
    from experiments.papers import crop_data, crop_fit, ledger, model_sweep, sweep_intake, worker

    work = Path.cwd().resolve()
    for module in (crop_data, crop_fit, ledger, model_sweep, sweep_intake, worker):
        check.require((work / 'code') in Path(module.__file__).resolve().parents,
                      f'Check the isolated import for {module.__name__}')
    ledger.CURRENT_PAPERS_FILE = work / 'unused'
    check.require(source.resolve() == source and source.is_dir() and source != work,
                  'Check the saved private Crop directory')
    before = check.snapshot(source / 'single')
    with redirect_stdout(io.StringIO()):
        spec = check.prepare(work)
    saved, changed = evidence(source, spec, ARC_JOB, ARC_MEMORY)
    live_counts(production)
    print(f"Saved job {saved['job']} | raw QUANT | {saved['correct']} correct of 1,439 | {saved['seconds']:.2f} seconds")
    print('200 trees | ordered inputs matched | differences from the Mac | ' + (', '.join(changed) or 'none'))
    root = preview_one(work, spec)
    check.require(not ledger.CURRENT_PAPERS_FILE.exists() and check.snapshot(source / 'single') == before,
                  'Check the source and ledger pointer')
    print('If open | 1 CPU fit on 16 GiB with four hours left | 10,800 seconds per fit plus setup and checks')
    print('First ordinary fit | 1 of 660 | 659 other requests preserved in the full list | '
          '330 additions still need starting fits')
    print('Closed preview only. No new fits, releases or submissions.')
    print(f'First fit preview {root}')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        sys.exit('Expected the checked Crop directory')
    main(Path(sys.argv[1]), Path('/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7'))
