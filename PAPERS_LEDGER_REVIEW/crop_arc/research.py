"""List compatible Crop sequence comparisons on the five proposed training splits.

Run from the repository with tests and src on PYTHONPATH. No training, settings
files, ledger writes or submissions. Keep historical replays separate.
"""
import argparse
from collections import Counter
import json

from experiments.papers import crop_candidates, crop_classifiers, crop_inventory, crop_models
from experiments.papers import crop_sweep, model_sweep as sweep, sweep_inventory, sweep_resources
from . import check, coverage


TASK = coverage.TASK


def _family(info, model, settings):
    if model in info['source_only']:
        return 'Published splits only'
    if info['full'].get(model) == settings:
        return 'Full'
    if model in crop_models.registered_series():
        return 'Other registered settings'
    if model in crop_models._NAMES.values():
        return 'KIRBy alternatives from F41'
    return 'Additional settings'


def _combination(model, definition, base, views):
    """Compare the model's restrictions with the independent list of requested inputs."""
    case = dict(base, model=model, settings=definition, incompatible={}, additions={})
    for alias, view in views.items():
        reason = crop_candidates._reason(TASK, model, view['name'], view['settings'], case)
        if reason:
            try:
                crop_sweep.specification(TASK, crop_inventory._fit(case, view))
            except ValueError:
                case['incompatible'][alias] = reason
            else:
                raise ValueError(f'{model} accepts {alias}. Check the exclusion.')
    single = model == 'knn1_difftw' or model in crop_classifiers._SINGLE
    starts = {}
    for donor, view in views.items():
        if view['width'] > 2 or donor in case['incompatible']:
            continue
        if single:
            case['additions'][donor] = {'incompatible': f'{model} accepts exactly one trajectory'}
        else:
            case['additions'][donor] = None
            starts[donor] = [alias for alias in coverage.candidates(views, donor)
                             if alias not in case['incompatible']]
            check.require(starts[donor], f'No compatible starting view for {model} with {donor}')
            for start in starts[donor]:
                # The combined width can exceed the limit even when each input fits alone.
                combined = coverage.combined(case, views, start, donor)
                crop_sweep.specification(TASK, combined)
    return case, starts


def _templates(request):
    """Check seeds and preprocessing before reusing the proposed validation splits."""
    splits = {}
    for case in request['cases'].values():
        fold = case['partition']['fold']
        settings = {k: v for k, v in case.items()
                    if k not in ('model', 'settings', 'incompatible', 'additions')}
        check.require(splits.setdefault(fold, settings) == settings,
                      f'Check the settings for fold {fold}')
    return splits


def _review(request, info):
    views = request['views']
    check.require(Counter(sweep._json([v['name'], v['settings']]) for v in views.values())
                  == Counter(sweep._json(v) for v in info['views']),
                  'Check the catalogue against the 22 proposed Crop views')
    records = []
    templates = _templates(request)
    for number, (model, settings) in enumerate(info['models']):
        family = _family(info, model, settings)
        item = dict(number=number, model=model, settings=settings, family=family)
        if model not in info['source_only']:
            cases = {}
            for fold, template in templates.items():
                case, starts = _combination(model, settings, template, views)
                label = f'm{number}_fold_{fold}'
                cases[label] = case
                if len(cases) == 1:
                    item.update(compatible=[k for k in views if k not in case['incompatible']],
                                incompatible=case['incompatible'], starting_views=starts,
                                single_only={k: v['incompatible'] for k, v in case['additions'].items()
                                             if isinstance(v, dict)})
                else:
                    check.require(item['incompatible'] == case['incompatible'] and
                                  item['starting_views'] == starts, f'Check {model} on fold {fold}')
            if family != 'Full':
                item['cases'] = cases
        records.append(item)
    return records


def _check_fits(request, models, full_keys):
    """Use the registered adapter and the independent inventory. No selection or fitting."""
    cases = dict(request['cases'])
    for item in models:
        cases.update(item['cases'])
    available = set().union(*(m['compatible'] for m in models))
    expanded = dict(request, cases=cases,
                    research_views=[v for v in request['views'] if v in available])
    options, record = crop_inventory.build(TASK, **expanded)
    fits = sweep.units(TASK, {sweep.STEP: {TASK: options}})
    pending, single = {}, {}
    sweep_inventory.verify_task(TASK, record, fits, coverage=pending, incompatible=single)
    additions, outside, waiting = pending[TASK]
    check.require(not waiting and not outside and full_keys <= fits.keys(),
                  'Check all Full and additional Crop inputs')
    check.require(set(sweep_resources.requirements(fits, task=TASK).values()) == {'cpu'},
                  'Check any Crop device changes')
    keys = fits.keys() - full_keys
    declared = sum(len(item['cases']) * len(item['compatible']) for item in models)
    check.require(len(keys) == declared, 'Check repeated or missing Crop comparisons')
    expected = sum(len(c['additions']) for c in request['cases'].values())
    expected += sum(len(m['cases']) * len(m['starting_views']) for m in models)
    blocked = sum(len(m['cases']) * len(m['single_only']) for m in models)
    check.require(len(additions) == expected and len(single.get(TASK, [])) == blocked,
                  'Check every compatible narrow Crop input')
    return keys


def review():
    request, full, _ = coverage.proposal()
    info = crop_candidates.inventory(TASK)
    records = _review(request, info)
    # Check the proposals in small batches. The six Full defaults in each batch
    # must match the original 660 requests and count only once.
    extra = [m for m in records if 'cases' in m]
    seen = set(full)
    for begin in range(0, len(extra), 48):
        batch = extra[begin:begin + 48]
        keys = _check_fits(request, batch, set(full))
        check.require(not seen.intersection(keys), 'Repeated Crop fit across model settings')
        seen.update(keys)
    for item in extra:
        item.pop('cases')
    declared = sum(len(m.get('compatible', ())) for m in records) * len(_templates(request))
    check.require(len(seen) == declared, 'Check the total for Crop sequence requests')
    return dict(views=request['views'], splits=_templates(request), models=records,
                open_models=info['open_models'], open_views=info['open_views'],
                standalone=len(seen), digest=sweep_inventory.fit_digest(seen))


def show(report):
    folds = len(report['splits'])
    counts = {}
    for entry in report['models']:
        total = counts.setdefault(entry['family'], Counter())
        total['settings'] += 1
        for field in ('compatible', 'incompatible', 'starting_views', 'single_only'):
            total[field] += len(entry.get(field, ())) * folds
    for name, c in counts.items():
        print(f"{name} | {c['settings']} model settings | {c['compatible']} standalone fits | "
              f"{c['incompatible']} incompatible | {c['starting_views']} additions need starting fits | "
              f"{c['single_only']} single trajectories only")
    print(f"Possible standalone fits | {report['standalone']} keys | {report['digest']}")
    print(f"Inputs with settings supplied | {len(report['views'])} | "
          f"input definitions with open settings | {len(report['open_views'])}")
    print('Models missing settings |', ', '.join(report['open_models']))
    print('Counts check compatibility only. No fits run, settings changed or jobs requested.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--details', action='store_true', help='print every model setting and compatible input')
    args = parser.parse_args()
    result = review()
    if args.details:
        print(json.dumps(result, allow_nan=False, indent=2))
    else:
        show(result)
