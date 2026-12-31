"""Report the proposed Crop sequence fits against an existing ledger, without opening work."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path

from experiments.papers import crop_additions, crop_inventory, crop_sweep, model_sweep as sweep
from experiments.papers import sweep_intake, sweep_inventory as inventory, sweep_preview, sweep_resources
from . import check

TASK = check.TASK
NAME = sweep.PREFIX + TASK


def proposal():
    """Rebuild the complete independent request, even if the run has only one fit."""
    source = Path(__file__).with_name('requests.json')
    check.compare(source)
    request = sweep_intake._read(source)[TASK]
    sweep_intake._defaults(request)
    options, record = crop_inventory.build(TASK, **request)
    expected = sweep.units(TASK, {sweep.STEP: {TASK: options}})
    inventory.verify_task(TASK, record, expected)
    digest = hashlib.sha256()
    for key, spec in expected.items():
        digest.update((sweep._json(dict(task=TASK, unit=key, spec=spec)) + '\n').encode())
    check.require(digest.hexdigest() == check.FILES['expected_fits.jsonl'],
                  'The requested Crop keys or specifications have changed')
    devices = sweep_resources.requirements(expected, task=TASK)
    check.require(set(devices.values()) == {'cpu'}, 'Check the proposed Crop devices')
    keys = {(c, v): crop_inventory._key(TASK, crop_inventory._fit(case, view))
            for c, case in request['cases'].items() for v, view in request['views'].items()}
    check.require(set(keys.values()) == expected.keys() and len(keys) == len(expected),
                  'Check every model, view and split against the independent list')
    return request, expected, keys


def candidates(views, donor):
    """Use the starting views in the Crop inventory for this exact addition."""
    name = views[donor]['name']
    width, names = crop_inventory.NARROW[name]
    check.require(views[donor]['width'] == width, f'Check the complete width of {name}')
    return [alias for alias, view in views.items() if view['name'] in names]


def combined(case, views, start, donor):
    """Prepare a comparison without changing the original model or either view."""
    base = crop_inventory._fit(case, views[start])
    extra = views[donor]
    check.require(base['view_seed'] == extra['seed'], 'The Crop view seeds differ')
    return crop_additions.request(base, extra['name'], extra['settings'],
                                  budget=extra['width'], donor_device=extra.get('device'))


def _snapshot(root):
    current = sweep_preview._load(root)
    settings = current.settings(False)
    entry = current.state['rows'].get(NAME)
    configured = TASK in settings.get(sweep.STEP, {})
    check.require(configured == (entry is not None), 'The planned and configured Crop tasks differ')
    if entry is None:
        return settings, {}
    step = current.stage_of(entry, sweep.STEP)
    check.require(entry.get('dataset') == TASK and entry.get('kind') == sweep.STEP
                  and len(entry['stages']) == 1 and step, 'Check the planned Crop fits')
    # A heartbeat alone does not change a fit, attempt or measurement.
    return settings, {k: {field: value for field, value in item.items() if field != 'heartbeat'}
                      for k, item in step['units'].items()}


def _read(root, settings, attempts):
    if TASK not in settings.get(sweep.STEP, {}):
        return {}
    fits = sweep.units(TASK, settings)
    check.require(fits and fits.keys() == attempts.keys(), 'Crop settings and planned fit keys differ')
    inventory.reviewed_task(root, settings, TASK, fits)
    records = sweep.comparison(root, TASK, settings)
    check.require(len(records) == len(fits) and {r['unit'] for r in records} == fits.keys(),
                  'The Crop report has missing or repeated fit keys')
    return {r['unit']: r for r in records}


def _fit(record, attempt, expected):
    if record is None:
        return dict(status='unplanned')
    check.require(sweep._json(record['spec']) == sweep._json(expected),
                  f"Check the specification for {record['unit']}")
    state, saved = attempt['status'], record['status']
    details = dict(attempts=attempt['attempts'], job=attempt.get('job'))
    if state == 'ok' and saved == 'ok':
        if 0 < record['seconds'] <= expected['fit_limit_seconds'] and 0 <= record['heldout_score'] <= 1:
            return dict(details, status='verified', accuracy=record['heldout_score'], seconds=record['seconds'])
        return dict(details, status='check result', reason='Check accuracy or fit time')
    if state == 'running':
        return dict(details, status='claimed', saved=saved)
    if saved != 'missing' or state == 'ok':
        return dict(details, status='check result', saved=saved, reason=record.get('error'))
    if state == 'failed' and attempt.get('fit_limit_reached'):
        return dict(details, status='fit limit reached', reason=attempt.get('error'))
    check.require(state in ('pending', 'failed', 'skipped'), f'Check Crop fit state {state}')
    return dict(details, status=state, reason=attempt.get('error'))


def _addition(case, views, donor, group, records, attempts):
    """Report a possible starting fit from this validation split. Never choose among ties."""
    starts = candidates(views, donor)
    check.require(starts, f'No compatible starting view declared for {donor}')
    required = [group[v] for v in [donor, *starts]]
    info = dict(standalone=group[donor]['key'], candidates=[group[v]['key'] for v in starts])
    missing = [fit['key'] for fit in required if fit['status'] != 'verified']
    if missing:
        return dict(info, status='awaiting standalone fits', missing=missing)
    best = max(group[v]['accuracy'] for v in starts)
    winning = [v for v in starts if group[v]['accuracy'] == best]
    if len(winning) != 1:
        return dict(info, status='tied starts', tied=[group[v]['key'] for v in winning], accuracy=best)
    start, = winning
    comparison = combined(case, views, start, donor)
    key = crop_inventory._key(TASK, comparison)
    spec = crop_sweep.specification(TASK, comparison)
    extra = _fit(records.get(key), attempts.get(key), spec)
    info.update(start=group[start]['key'], starting_accuracy=best, combined_key=key)
    if extra['status'] == 'unplanned':
        return dict(info, status='available for review')
    if extra['status'] == 'verified':
        info['gain'] = extra['accuracy'] - best
    return dict(info, **extra)


def _arc_files(expected):
    """Separate checks of code and package availability from any live fit count."""
    if (os.environ.get('SLURM_CLUSTER_NAME') != 'arc'
            or os.environ.get('SLURM_JOB_PARTITION') != 'interactive'
            or not os.environ.get('SLURM_JOB_ID', '').isdigit()):
        return None
    checked = sweep_resources.worker_requirements(expected, task=TASK, isolated=False, allocated='cpu')
    return {key: reason for key, reason in checked.items() if reason != 'cpu'}


def review(root):
    request, expected, keys = proposal()
    missing = _arc_files(expected)
    settings, attempts = _snapshot(root)
    records = _read(root, settings, attempts)
    standalone, additions = [], []
    for label, case in request['cases'].items():
        group = {}
        for vid, view in request['views'].items():
            key = keys[label, vid]
            state = _fit(records.get(key), attempts.get(key), expected[key])
            group[vid] = dict(case=label, model=case['model'], fold=case['partition']['fold'],
                              alias=vid, view=view['name'], key=key, **state)
            standalone.append(group[vid])
        for vid in case['additions']:
            info = _addition(case, request['views'], vid, group, records, attempts)
            additions.append(dict(case=label, alias=vid, view=group[vid]['view'], **info))
    check.require(_snapshot(root) == (settings, attempts),
                  'The Crop fits or settings changed during the report. Repeat the check.')
    assessed = expected.keys() | {a['combined_key'] for a in additions if 'combined_key' in a}
    return dict(enabled=settings['open'].get(sweep.STEP) is True, standalone=standalone, additions=additions,
                proposed_files_missing=missing, other_planned_keys=sorted(records.keys() - assessed))


def _counts(items):
    return ' | '.join(f'{name} {count}' for name, count in sorted(Counter(i['status'] for i in items).items()))


def show(result):
    fits = result['standalone']
    switch = 'open' if result['enabled'] else 'closed'
    print(f'Crop sequences | shared switch {switch} | standalone fits proposed {len(fits)} | {_counts(fits)}')
    if any(f['status'] == 'claimed' for f in fits + result['additions']):
        print('Claims require a separate job check. No scheduler query here.')
    for model in sorted({i['model'] for i in fits}):
        group = [i for i in fits if i['model'] == model]
        if any(f['status'] != 'unplanned' for f in group):
            seconds = sum(f.get('seconds', 0) for f in group)
            print(f'  {model} | {_counts(group)} | verified fit time {seconds:.2f} s')
    print(f"Whole additions to review {len(result['additions'])} | {_counts(result['additions'])}")
    if result['other_planned_keys']:
        print(f"Other Crop fits in this run for separate review {len(result['other_planned_keys'])}")
    held = result['proposed_files_missing']
    if held is not None:
        print(f'Proposed CPU requests | file and package checks passed {len(fits) - len(held)}/{len(fits)}. '
              'Import and fit checks are separate.')
        for reason, count in sorted(Counter(held.values()).items()):
            print(f'  {count} proposed fits waiting | {reason}')
    print('Validation only. No settings, results or jobs changed.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--details', action='store_true', help='print the full JSON report')
    args = parser.parse_args()
    result = review(args.run)
    if args.details:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        show(result)
