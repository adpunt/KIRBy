"""List proposed Crop fits and compare them with the coordinating ledger.

No production settings, enrolment, submission or registration changes here.
Run as experiments.papers.crop_candidates with tests and src on PYTHONPATH.
"""
from __future__ import annotations

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import product
import json
import math
from pathlib import Path

from . import (crop_bakeoff, crop_classifiers, crop_data, crop_embeddings, crop_models, crop_sweep,
               crop_transfer, crop_views, model_sweep)


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _unique(variants):
    entries = list(variants)
    if len({_json(v) for v in entries}) != len(entries):
        raise ValueError('Duplicate Crop candidate with the same settings')
    return entries


@lru_cache(maxsize=2)
def inventory(task):
    kind = crop_sweep.INPUTS[task]
    models = _unique([*crop_models.candidates(kind), *crop_transfer.candidates(kind),
                      *crop_classifiers.candidates(kind)])
    views = _unique([*crop_views.candidates(kind), *crop_embeddings.candidates(kind)])
    pending = {n: dict.fromkeys(fields) for n, fields in crop_views.open_settings(kind).items()}
    pending.update(crop_embeddings.open_settings(kind))
    if kind == 'vector':
        pending['phenology'] = dict(smoother=None, smoothing=None, periodic=None, level=None)
    extra_models = ({n: dict.fromkeys(keys) for n, keys in crop_classifiers.OPEN.items()}
                    if kind == 'sequence' else {})
    return dict(input=kind, models=models, views=views, open_views=pending,
                full=crop_models.full(kind), open_models=extra_models,
                source_only=sorted({n for n, _ in models if crop_models.is_source_only(n)
                                    or crop_transfer.is_source_only(n)}))


def _validate(task, request):
    fields = {'split', 'partition', 'seed', 'view_seed', 'fit_limit_seconds',
              'preprocessing', 'extra_views'}
    if not isinstance(request, dict) or request.keys() != fields:
        raise ValueError(f'Supply exactly {sorted(fields)} for each Crop comparison')
    split, partition = request['split'], request['partition']
    crop_data.validate_split(split, partition)
    if split in ('bakeoff', 'multirocket') and task != 'ucr_crop':
        raise ValueError('The published numbered splits compare raw sequence classifiers')
    if split == 'bakeoff' and request['seed'] != partition['resample']:
        raise ValueError('Use the Bake off resample number as seed')
    expected = 'training_mean_sd' if split in crop_data.VALIDATION_SPLITS else 'identity'
    if request['preprocessing'] != expected:
        raise ValueError(f'Expected {expected} for {split}')
    for name in ('seed', 'view_seed'):
        if type(request[name]) is not int or not 0 <= request[name] < 2**32:
            raise ValueError(f'Expected unsigned 32-bit {name}')
    duration = request['fit_limit_seconds']
    if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
        raise ValueError('Supply positive finite fit_limit_seconds')
    if not isinstance(request['extra_views'], list):
        raise ValueError('Supply extra_views as a list of view names and settings')
    if split in ('bakeoff', 'multirocket') and request['extra_views']:
        raise ValueError('Numbered replays take raw values only')
    for extra in request['extra_views']:
        if not isinstance(extra, list) or len(extra) != 2 or not isinstance(extra[0], str):
            raise ValueError('Each additional Crop view needs its name and settings')
        n, s = extra
        owner = crop_embeddings if n in crop_embeddings.VIEWS else crop_views
        owner.validate(crop_sweep.INPUTS[task], n, s)


def _reason(task, model, view, vs, request):
    """Apply the input requirements independently of the adapter's unit generation."""
    split = request['split']
    if model in crop_bakeoff.CLASSIFIERS:
        if view != 'raw' or split not in ('archive', 'bakeoff'):
            return 'The historical classifier requires raw Crop sequences on its original splits'
        if split == 'archive' and request['seed'] != 0:
            return 'The historical archive comparison uses random state 0'
    elif model == 'multirocket_source':
        if view != 'raw' or split not in ('archive', 'multirocket'):
            return 'The authors’ MultiRocket transform requires the original univariate input and splits'
    elif split in ('bakeoff', 'multirocket'):
        return 'Numbered source comparisons require that publication’s classifiers'
    if task == 'ucr_crop':
        width = (crop_embeddings if view in crop_embeddings.VIEWS else crop_views).channels(view)
        if width == 1 and model in ('breizh_lstm', 'breizh_starrnn'):
            return 'LayerNorm over one feature loses all variation'
        if width > 35 and model == 'breizh_omniscalecnn':
            return 'The first convolution would have zero filters at this width'
        if width != 1 and model == 'knn1_difftw':
            return 'The released DiffTW loss takes one channel'
        if width != 1 and model in crop_classifiers._SINGLE:
            return f'The {model} estimator takes one Crop trajectory'
    elif model == 'tabpfn':
        return crop_transfer.tabpfn_limit(view, vs, split, request['partition'])
    elif model == 'svm':
        count = crop_transfer._training_count(split, json.dumps(request['partition'], sort_keys=True))
        return crop_models.svm_limit(count)
    return None


def enumerate_fits(task, request):
    """Give each candidate a stable position within the accompanying inventory."""
    _validate(task, request)
    info = inventory(task)
    views = _unique(info['views'] + request['extra_views'])
    base = {k: v for k, v in request.items() if k not in ('extra_views', 'partition')}
    for (i, (model, ms)), (j, (view, vs)) in product(enumerate(info['models']), enumerate(views)):
        why = _reason(task, model, view, vs, request)
        fit = dict(base, model=model, view=view,
                   configuration=dict(model=ms, view=vs, partition=request['partition']))
        yield i, j, fit, why


def write_fits(requests, out):
    """Write an explicit, unapproved proposal to a fresh directory outside any ledger."""
    if not isinstance(requests, dict) or not requests or requests.keys() - crop_sweep.INPUTS.keys():
        raise ValueError('Supply Crop requests by exact task name')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    (out / 'request.json').write_text(_json(requests) + '\n')
    (out / 'inventory.json').write_text(_json({t: inventory(t) for t in requests}) + '\n')
    report, block = [], {}
    with (out / 'expected.jsonl').open('x') as expected, (out / 'excluded.jsonl').open('x') as excluded:
        for task, items in requests.items():
            if not isinstance(items, list) or not items:
                raise ValueError('Supply at least one Crop partition per task')
            fits, seen, numbered = [], set(), {}
            for item, request in enumerate(items):
                _validate(task, request)
                split = request['split']
                # Numbered source comparisons all have the same exclusions.
                exclusions = numbered.setdefault(split, item) if split in ('bakeoff', 'multirocket') else item
                reasons, total = Counter(), 0
                for i, j, fit, why in enumerate_fits(task, request):
                    pos = dict(task=task, request=item, model=i, view=j)
                    if why:
                        reasons[why] += 1
                        if exclusions == item:
                            excluded.write(_json(dict(pos, reason=why)) + '\n')
                        continue
                    signature = hashlib.sha256(_json(fit).encode()).hexdigest()
                    if signature in seen:
                        raise ValueError('Duplicate fit in Crop requests')
                    seen.add(signature)
                    expected.write(_json(dict(pos, fit=fit)) + '\n')
                    fits.append(fit)
                    total += 1
                if not total:
                    raise ValueError(f'No compatible Crop fits for {task} request {item}')
                report.append(dict(task=task, request=item, split=split, fits=total,
                                   exclusions_from_request=exclusions,
                                   excluded_by_reason=dict(reasons)))
            block[task] = dict(fits=fits)
    settings = {model_sweep.STEP: block}
    (out / 'proposal.json').write_text(_json(settings) + '\n')
    (out / 'counts.json').write_text(_json(report) + '\n')
    return settings, report


def _listed(settings, task):
    options = settings[task]
    if (not isinstance(options, dict) or not isinstance(options.get('fits'), list)
            or not options['fits']):
        raise ValueError(f'Expected explicit fits for {task}')
    fits = {_json(f) for f in options['fits']}
    if len(fits) != len(options['fits']):
        raise ValueError(f'Duplicate fit for {task}')
    return fits


def _requests(directory, supplied=None):
    """Check the complete enumeration before comparing any explicitly supplied subset."""
    full = json.loads((directory / 'proposal.json').read_text())[model_sweep.STEP]
    if not full or set(full) - crop_sweep.INPUTS.keys():
        raise ValueError('Expected Crop proposals')
    manifests = {task: set() for task in full}
    with (directory / 'expected.jsonl').open() as fp:
        for line in fp:
            entry = json.loads(line)
            key = _json(entry['fit'])
            saved = manifests[entry['task']]
            if key in saved:
                raise ValueError('Duplicate fit in expected.jsonl')
            saved.add(key)
    for task in full:
        if manifests[task] != _listed(full, task):
            raise ValueError(f'{task} proposal disagrees with expected.jsonl')
    if supplied is None:
        return manifests, {}
    if not isinstance(supplied, dict) or supplied.keys() != {model_sweep.STEP}:
        raise ValueError('Supply a separate model_sweep block for the Crop tasks')
    block = supplied[model_sweep.STEP]
    if not isinstance(block, dict) or not block or block.keys() - full.keys():
        raise ValueError('Supply only Crop tasks in the proposal')
    selected = {task: _listed(block, task) for task in block}
    for task, fits in selected.items():
        if fits - manifests[task]:
            raise ValueError(f'{task} has {len(fits-manifests[task])} fits outside the proposal')
    return selected, {t: m - selected.get(t, set()) for t, m in manifests.items()}


def verify(directory, run, *, supplied=None, reports=None):
    """Compare every requested fit, ledger key, planned entry and sweep-report record."""
    from contextlib import redirect_stdout
    from . import ledger, plan

    directory = Path(directory)
    expected, omitted = _requests(directory, supplied)
    if reports is not None:
        directory = Path(reports)
        directory.mkdir(parents=True, exist_ok=False)
    if omitted:
        with (directory / 'outside_request.jsonl').open('x') as fp:
            for task, fits in omitted.items():
                for fit in sorted(fits):
                    fp.write(_json(dict(task=task, fit=json.loads(fit))) + '\n')
    current = ledger.PapersLedger(Path(run))
    current.load()
    settings = current.settings()
    if model_sweep.SMOKE in settings:
        raise ValueError('Verify the planned fits on the source ledger')
    planned = dict(plan.sweep_rows(settings))
    counts, archives = {}, {}
    for task, requested in expected.items():
        if task not in crop_sweep.ADAPTERS or model_sweep.ADAPTERS.get(task) is not crop_sweep.ADAPTERS[task]:
            raise ValueError(f'Register {task} before comparing the ledger')
        units = model_sweep.units(task, settings)
        generated = {_json({k: spec[k] for k in crop_sweep.REQUEST}) for spec in units.values()}
        if len(units) != len(requested) or generated != requested:
            raise ValueError(f'{task} has {len(requested-generated)} missing fits and '
                             f'{len(generated-requested)} unexpected fits')
        label = model_sweep.PREFIX + task
        step, = planned[label]['stages']
        actual = current.stage_of(current.row(label), model_sweep.STEP)
        if (step['name'] != model_sweep.STEP or step['units'].keys() != units.keys()
                or actual['units'].keys() != units.keys()):
            raise ValueError(f'{task} planned keys differ from the ledger')
        dest = directory / (task + '.report.jsonl')
        with dest.open('x') as stream, redirect_stdout(stream):
            ledger.main(['--run', str(run), 'sweep-report', task])
        states = Counter()
        verified = directory / (task + '.evidence.jsonl')
        with dest.open() as stream, verified.open('x') as proofs:
            for line in stream:
                result = json.loads(line)
                spec = units.pop(result['unit'], None)
                if (result['task'] != task or spec is None or _json(spec) != _json(result['spec'])
                        or result['ledger_status'] != actual['units'][result['unit']]['status']):
                    raise ValueError(f'{task} unexpected sweep-report entry')
                states[result['status']] += 1
                if result['status'] == 'ok':
                    from . import crop_evidence

                    path = model_sweep.result_file(run, task, result['unit'])
                    if not path.with_suffix('.npz').is_file():
                        raise ValueError(f'Missing prediction evidence for {task} {result["unit"]}')
                    training_only = spec['split'] == crop_data.TRAIN_SPLIT
                    if training_only not in archives:
                        archives[training_only] = (crop_data.load_training() if training_only
                                                   else crop_data.load())
                    proof = crop_evidence.saved_fit(path, archives[training_only], require_checksums=True)
                    if (proof['accuracy'] != result['heldout_score']
                            or proof['seconds'] != result['seconds']):
                        raise ValueError(f'{task} changed during evidence readback')
                    proofs.write(_json(proof) + '\n')
        if units:
            raise ValueError(f'{task} missing {len(units)} reported keys')
        counts[task] = dict(states)
    return counts


def release_preview(run):
    """Ask the ledger what the shared switch would release. Never write the switch."""
    from . import ledger

    class Preview(ledger.PapersLedger):
        def settings(self, reload=True):
            # runnable_units reloads settings when it inspects a task. Use the
            # same in-memory copy for every task throughout this inspection.
            return self._settings

    root = Path(run)
    step = model_sweep.STEP
    current = Preview(root)
    current.load()
    saved = ledger.read_settings(root)
    if (saved.get('open', {}).get(step) is not False or model_sweep.SMOKE in saved
            or saved.get('worker_smoke') or saved.get('paper3_smoke')):
        raise ValueError('Expected a closed shared sweep on a source ledger')
    current._settings = dict(saved, open={**saved['open'], step: True})
    names = model_sweep.tasks(saved)
    planned = {model_sweep.PREFIX + task for task in names}
    existing = {k for k, v in current.state['rows'].items() if v['kind'] == step}
    if not planned or planned != existing:
        raise ValueError('Reconcile the configured and planned sweep tasks first')
    output = {}
    for task in names:
        entry = current.row(model_sweep.PREFIX + task)
        fits = current.stage_of(entry, step)
        if not fits or fits['units'].keys() != model_sweep.units(task, saved).keys():
            raise ValueError(f'Reconcile the fit keys for {task} first')
        if entry.get('claim') or any(u['status'] == 'running' for u in fits['units'].values()):
            raise ValueError(f'Reconcile current sweep jobs and claims for {task} first')
        why = current.hold_reason(entry, fits)
        ready = current.runnable_units(entry, fits)
        output[task] = dict(hold=why, runnable=ready, count=len(ready), memory=entry['mem'],
                            states=dict(Counter(u['status'] for u in fits['units'].values())))
    again = ledger.PapersLedger(root)
    again.load()
    if ledger.read_settings(root) != saved or any(again.row(k) != current.row(k) for k in planned):
        raise ValueError('Sweep state changed during the inspection. Repeat the checks')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--catalog', action='store_true')
    mode.add_argument('--request', type=Path)
    mode.add_argument('--compare-run', type=Path)
    mode.add_argument('--preview-run', type=Path, help='List all fits the shared setting would release')
    parser.add_argument('--out', type=Path, help='New proposal directory, or existing one for comparison')
    parser.add_argument('--fits', type=Path, help='Compare only this explicit Crop model_sweep block')
    parser.add_argument('--reports', type=Path, help='Write the comparison to a new directory')
    args = parser.parse_args()
    if (args.fits or args.reports) and not args.compare_run:
        parser.error('Use --fits and --reports with --compare-run')
    if args.preview_run:
        value = release_preview(args.preview_run)
    elif args.catalog:
        value = {t: inventory(t) for t in crop_sweep.INPUTS}
    elif not args.out:
        parser.error('Supply --out')
    elif args.request:
        _, value = write_fits(json.loads(args.request.read_text()), args.out)
    else:
        supplied = None if args.fits is None else json.loads(args.fits.read_text())
        if args.fits and not isinstance(supplied, dict):
            parser.error('Expected a model_sweep block')
        value = verify(args.out, args.compare_run, supplied=supplied, reports=args.reports)
    print(json.dumps(value, sort_keys=True, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
