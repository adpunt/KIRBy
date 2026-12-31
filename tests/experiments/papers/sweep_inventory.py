"""Compare the non-hybrid sweep to the separately reviewed inputs and fits.

The task record supplies the views (including widths), compatible model and
split combinations and starting views for each addition. A list of fits
read from this ledger cannot supply any of those requirements.
"""
import hashlib
import json
import re
from pathlib import Path

from . import model_sweep as sweep, sweep_pairs

SCHEMA = 'papers_sweep_inventory_v1'
REQUESTS = 'papers_sweep_inventory_v2'
FILE = 'sweep_inventory.json'
PIN = 'sweep_inventory_sha256'
# The original LSST archive uses different inputs and fit keys.
TASKS = frozenset({*sweep.lsst_step2_sweep.ADAPTERS, *sweep.crop_sweep.ADAPTERS,
                   *sweep.robo6_sweep.ADAPTERS, *sweep.BEANS})


def _digest(value):
    return hashlib.sha256(sweep._json(value).encode()).hexdigest()


def fit_digest(keys):
    """Hash the complete independent list, including source-only comparisons."""
    keys = sorted(keys)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('Expected distinct fit keys for the initial comparison')
    return _digest(keys)


def _model(spec):
    config = spec['configuration']
    return [spec['model'], {k: config[k] for k in ('model', 'model_id', 'model_inputs', 'inputs',
                                                    'partition', 'device') if k in config}]


def case_id(spec):
    """One model with its settings, sample membership, seed and preprocessing."""
    return _digest([*_model(spec), spec['split'], spec.get('fold'),
                    spec['comparison'].get('membership'), spec['seed'], spec['preprocessing'],
                    spec['metric'], spec['lower_is_better']])


def view_id(spec):
    """Distinguish two settings of the same view, including a fitted view's seed."""
    config = spec['configuration']
    return _digest([spec['view'], config['view'], config.get('view_id'),
                    config.get('view_inputs'), config.get('view_seed', spec.get('view_seed'))])


def _width(task, spec):
    """Check declared widths against exact counts when the adapter knows them."""
    if task in sweep.lsst_step2_sweep.ADAPTERS:
        from experiments.lsst.views import estimated_width
        view = spec['configuration']['view']
        width = estimated_width(view)
        if width is None and task == 'lsst_tabular':
            from experiments.lsst.initial import variable_width
            if variable_width(view):
                return 'fitted'
        return width
    if task == 'ucr_crop':
        from .crop_views import channels
        return channels(spec['view'])
    if task == 'ucr_crop_tabular':
        from .crop_views import vector_width
        return vector_width(spec['view'], spec['configuration']['view'])
    if task in sweep.BEANS:
        from experiments.beans.evidence import width
        return width(spec)
    if task in sweep.robo6_sweep.ADAPTERS:
        return spec['configuration']['view']['width']
    return None


def _object(value, fields, label):
    if not isinstance(value, dict) or value.keys() != set(fields):
        raise ValueError(f'Check {label}. Expected {", ".join(fields)}')


def _ids(values, allowed, label, *, empty=False):
    if (not isinstance(values, list) or not (values or empty)
            or any(not isinstance(key, str) or key not in allowed for key in values)
            or len(values) != len(set(values))):
        raise ValueError(f'Check the separate list of {label}')
    return set(values)


def _requests(task, record):
    """The optional request is cumulative. No model or starting view is ranked here."""
    cases, views = record['cases'], record['views']
    if 'requested' not in record:
        # The original inventory requires every compatible pair at once.
        return set(cases), set(), set(), {}
    request = record['requested']
    fields = ('full_defaults', 'research_models', 'research_views', 'additional_views')
    if isinstance(request, dict) and 'other_additions' in request:
        fields += ('other_additions',)
    _object(request, fields, f'{task} requested fits')
    defaults = _ids(request['full_defaults'], cases, f'{task} Full defaults')
    research = _ids(request['research_models'], cases, f'{task} research models', empty=True)
    if defaults & research or defaults | research != cases.keys():
        raise ValueError(f'{task} list each model and split once as a Full default or a research model')
    subset = request['research_views']
    if subset is not None or not research:
        subset = _ids(subset, views, f'{task} research views', empty=not research)
        if not research and subset:
            raise ValueError(f'{task} no research model was requested for these views')
    extra = request['additional_views']
    if not isinstance(extra, dict) or not extra.keys() <= research or (extra and subset is None):
        raise ValueError(f'{task} check the additional views after the common research comparison')
    extra = {case: _ids(keys, views.keys() - subset, f'{task} additional views for {case}')
             for case, keys in extra.items()}
    return defaults, research, subset, extra


def _lsst_inputs(item):
    """Check the names and widths recorded independently for each fitted LSST input."""
    inputs = item['fitted_inputs']
    if not isinstance(inputs, dict) or not inputs or item['narrow'] is not False:
        raise ValueError('Check the fitted inputs for LSST vectors')
    for key, evidence in inputs.items():
        _object(evidence, ('width', 'names_sha256'), 'LSST fitted inputs')
        if (type(evidence['width']) is not int or evidence['width'] < 1
                or item['width'] not in ('fitted', evidence['width'])
                or not all(isinstance(v, str) and re.fullmatch('[a-f0-9]{64}', v)
                           for v in (key, evidence['names_sha256']))):
            raise ValueError(f"Check the fitted inputs for {item['name']}")


def _lsst_id(spec):
    from experiments.lsst.fold import factory_id

    cfg, comparison = spec['configuration'], spec['comparison']
    return factory_id(comparison['archive_sha256'], comparison['membership'], cfg['view'],
                      spec['task'], spec['preprocessing'], cfg['view_seed'], cfg['device'])


def _requirements(task, record):
    """Build all requirements before looking at any of the planned fits."""
    fields = ('views', 'cases', 'fit_keys_sha256')
    _object(record, (*fields, 'requested') if isinstance(record, dict) and 'requested' in record
            else fields, f'{task} inventory')
    views, cases = record['views'], record['cases']
    if not isinstance(views, dict) or not views or not isinstance(cases, dict) or not cases:
        raise ValueError(f'{task} needs independent views, models and splits')
    for view, item in views.items():
        fields = ('name', 'width', 'narrow')
        if task == 'lsst_tabular' and isinstance(item, dict) and 'fitted_inputs' in item:
            fields += ('fitted_inputs',)
        _object(item, fields, f'{task} view {view}')
        width = item['width']
        if 'fitted_inputs' in item:
            _lsst_inputs(item)
        if ((task in ('ucr_crop_tabular', 'beans_bats_tabular') or 'fitted_inputs' in item)
                and width == 'fitted' and item['narrow'] is False):
            # The fitted vector can have a different width on each training fold.
            # Check its measured width before any model selection.
            continue
        if type(width) is not int or width < 1 or type(item['narrow']) is not bool:
            raise ValueError(f"{task} {item['name']} needs a checked width and a decision on both roles")
        if width in (1, 2) and not item['narrow']:
            raise ValueError(f"{task} {item['name']} has width {width}. Both roles are required.")
    defaults, research, subset, extra = _requests(task, record)
    alone, additions, deferred, available = set(), set(), set(), set()
    for case, item in cases.items():
        _object(item, ('incompatible', 'additions'), f'{task} model and split {case}')
        excluded = item['incompatible']
        if (not isinstance(excluded, dict) or not excluded.keys() < views.keys()
                or any(not isinstance(reason, str) or not reason.strip() for reason in excluded.values())):
            raise ValueError(f'{task} check incompatible views and their reasons for {case}')
        compatible = views.keys() - excluded.keys()
        requested = compatible
        if case in research:
            if not extra.get(case, set()) <= compatible:
                raise ValueError(f'{task} an additional view is incompatible with {case}')
            requested = (compatible & (subset or set())) | extra.get(case, set())
            available.update((case, view) for view in compatible - requested)
        alone.update((case, view) for view in requested)
        donors = {view for view in requested if views[view]['narrow']}
        bases = item['additions']
        if not isinstance(bases, dict) or bases.keys() != donors:
            raise ValueError(f'{task} specify the intended additions for every requested narrow view for {case}')
        for donor, starting in bases.items():
            if isinstance(starting, dict):
                _object(starting, ('incompatible',), f'{task} incompatible addition for {case}')
                reason = starting['incompatible']
                if (not (task in ('ucr_crop', 'beans_bats') and views[donor]['width'] == 1
                         or task in sweep.robo6_sweep.ADAPTERS and views[donor]['width'] in (1, 2))
                        or not isinstance(reason, str) or not reason.strip()):
                    raise ValueError(f'{task} check the incompatible addition and its reason for {case}')
                # The standalone fit remains required. It identifies the classifier
                # whose width restrictions must confirm this declaration below.
                continue
            if starting is None and 'requested' in record:
                # Still owed. A missing entry is an error even on the first comparison.
                deferred.add((case, donor))
                continue
            if (not isinstance(starting, list) or not starting
                    or any(not isinstance(view, str) or view not in requested for view in starting)
                    or len(set(starting)) != len(starting) or donor in starting):
                raise ValueError(f"{task} check the starting views for {views[donor]['name']} for {case}")
            additions.update((case, base, donor) for base in starting)
    if {view for case, view in alone if case in defaults} != views.keys():
        raise ValueError(f'{task} a view has no compatible standalone fit with a Full default. '
                         'Check the task record.')
    if subset and not subset <= {view for case, view in alone if case in research}:
        raise ValueError(f'{task} a requested view has no compatible research model')
    return alone, additions, deferred, available, subset is None


def _donor_id(spec):
    """The identity of one whole view, including its settings and seed."""
    extra = spec['configuration']['augmentation']
    rule = extra['admission']
    if len(extra['donors']) != 1 or rule['method'] != 'all':
        return None
    donor, = extra['donors']
    if donor.get('shared'):
        return None
    request = donor['request']
    view = donor['view']
    settings = view
    if spec.get('task') == 'ucr_crop':
        # A standalone Crop fit stores the name on the fit and only its settings in view.
        if (donor.keys() != {'view', 'request', 'shared'} or donor['shared'] != []
                or view.keys() != {'name', 'settings'} or not isinstance(view['settings'], dict)
                or request.keys() != {'id', 'inputs', 'seed'} or request['id'] is not None
                or request['inputs'] is not None or type(request['seed']) is not int):
            return None
        settings = view['settings']
    return _digest([view['name'], settings, request['id'], request['inputs'], request['seed']])


def _addition(spec, views):
    """Only an intact, separately named input can satisfy a required addition."""
    key = _donor_id(spec)
    rule = spec['configuration']['augmentation']['admission']
    budget = rule.get('augmentation_budget')
    if (key not in views or type(budget) is not int or type(views[key]['width']) is not int
            or budget < views[key]['width']):
        return None
    return key


def robo6_donors(fits, links):
    """Match the offered view with the same classifier, seed and membership."""
    alone = {(case_id(spec), view_id(spec)): key for key, spec in fits.items()
             if key not in links and not spec['comparison'].get('source_only')}
    donors = {}
    for key in links:
        spec = fits[key]
        offer, = spec['configuration']['augmentation']['donors']
        if 'features' not in offer['view']:
            donors[key] = alone.get((case_id(spec), _donor_id(spec)))
    return donors


def crop_donors(fits, links):
    """Match whole additions to Crop validation fits. Conditional sets have no standalone fit."""
    if not links:
        return {}
    from . import crop_additions

    alone = {(case_id(spec), view_id(spec), spec['configuration'].get('view_device')): key
             for key, spec in fits.items() if key not in links and not spec['comparison'].get('source_only')}
    donors = {}
    for key in links:
        spec = fits[key]
        extra = spec['configuration']['augmentation']
        donor, = extra['donors']
        if donor['view']['name'] in crop_additions.CONDITIONS:
            continue
        identity = _donor_id(spec)
        device = extra['admission'].get('donor_device')
        donors[key] = alone.get((case_id(spec), identity, device))
    return donors


def _check_incompatible(task, spec, views):
    """Require an input restriction verified by the adapter, even for one added trajectory."""
    if task in sweep.BEANS:
        from experiments.beans.inventory import check_fixed_waveform
        return check_fixed_waveform(task, spec)
    if task in sweep.robo6_sweep.ADAPTERS:
        if spec.get('task') == task:
            sweep.robo6_sweep.validate(task, spec)
            model = spec['configuration']['model']
            if model.get('fixed_view') or model.get('fixed_inputs'):
                return
        raise ValueError(f'{task} check the incompatible addition. The classifier needs a fixed input.')
    if (task != 'ucr_crop' or spec.get('task') != task
            or spec['comparison'].get('input') != 'sequence' or _width(task, spec) != 1):
        raise ValueError(f'{task} check the single-trajectory input for {spec["view"]}')
    model = spec['model']
    models, _ = sweep.crop_sweep.implementation('sequence', model, spec['view'])
    validate = getattr(models, 'validate_width', None)
    if validate is not None:
        validate(model, 1)
        # Check the smallest possible pair and every proposed starting width.
        widths = {1} | {v['width'] for v in views.values()}
        for width in sorted(widths):
            try:
                validate(model, width + 1)
            except ValueError:
                continue
            break
        else:
            return
    raise ValueError(f'{task} {model} can accept more than one trajectory. '
                     f'Check the starting views for {spec["view"]}.')


def _lsst_addition(spec, alone):
    """The starting view and the added view each need their own validation fit."""
    from experiments.lsst import augment

    case = case_id(spec)
    for donor in spec['configuration']['augmentation']['donors']:
        if (case, view_id(augment.donor_spec(spec, donor))) not in alone:
            raise ValueError(f"Check the standalone LSST fit for {donor['view']['name']} "
                             f"with the same model and split {case}")


def verify_task(task, record, fits, *, selection=False, coverage=None, incompatible=None):
    """Check coverage and exact fit identities. No score is used for admission."""
    if (task in sweep.robo6_sweep.ADAPTERS or task in sweep.BEANS) and isinstance(record, dict) and 'folds' in record:
        return _review_folds(task, record, fits, selection, coverage, incompatible)
    alone, additions, deferred, available, waiting = _requirements(task, record)
    views = record['views']
    links = sweep_pairs.pairs(fits)
    if task in sweep.BEANS:
        from . import sweep_beans
        sweep_beans.check_plan(task, fits, links, views, selection=selection)
    crop = crop_donors(fits, links) if task == 'ucr_crop' else {}
    robo6 = robo6_donors(fits, links) if task in sweep.robo6_sweep.ADAPTERS else {}
    other = _ids(record.get('requested', {}).get('other_additions', []), links,
                 f'{task} other additions', empty=True)
    seen = set()
    paired = set()
    checked = set()
    fitted = {v: set() for v, item in views.items() if 'fitted_inputs' in item}
    excluded = []
    for key, spec in fits.items():
        if spec['comparison'].get('source_only'):
            continue
        case, view = case_id(spec), view_id(spec)
        if key in links:
            if task in sweep.lsst_step2_sweep.ADAPTERS and spec['split'] == 'validation':
                _lsst_addition(spec, alone)
            if key in robo6 and robo6[key] is None:
                raise ValueError(f'{task} check the standalone donor for the same model and split at {key}')
            donor = _addition(spec, views)
            if key in crop:
                if crop[key] is None:
                    raise ValueError(f'Check the standalone Crop fit with the same model, split and device for {key}')
                if donor is None or not views[donor]['narrow']:
                    raise ValueError(f'Check the separate whole Crop addition at {key}')
            if donor is None or not views[donor]['narrow']:
                if 'requested' in record and key not in other:
                    raise ValueError(f'{task} unexpected additional fit at {key}. '
                                     'Check the independent list of other additions.')
                continue  # A separate, reviewed comparison cannot stand in for a whole view.
            if key in other:
                raise ValueError(f'{task} list the whole addition of {views[donor]["name"]} '
                                 'with its own starting view')
            pair = (case, view, donor)
            if pair not in additions or pair in paired:
                raise ValueError(f"{task} unexpected or repeated addition of {views[donor]['name']} at {key}")
            paired.add(pair)
            continue
        if (case, view) not in alone or (case, view) in seen:
            raise ValueError(f"{task} unexpected or repeated standalone fit for {spec['view']} at {key}")
        seen.add((case, view))
        starting = record['cases'][case]['additions'].get(view)
        if isinstance(starting, dict):
            _check_incompatible(task, spec, views)
            excluded.append((case, view, spec['model'], spec['view'], starting['incompatible']))
        if view in fitted:
            fitted[view].add(_lsst_id(spec))
        if view not in checked:
            width = _width(task, spec)
            if width is None and task in sweep.robo6_sweep.ADAPTERS:
                maximum = spec['configuration']['view']['maximum_width']
                if maximum is not None and views[view]['width'] > maximum:
                    raise ValueError(f"{task} check the fitted width of {spec['view']}")
            if view in fitted and width != 'fitted':
                raise ValueError(f"{task} check the fixed width of {spec['view']}")
            if width == 'fitted' and type(views[view]['width']) is int:
                # Retain a previously specified exact count. Every fit must then meet it.
                width = None
            if (spec['view'] != views[view]['name']
                    or width is not None and width != views[view]['width']):
                raise ValueError(f"{task} check the name and width of {spec['view']}")
            checked.add(view)
    if alone - seen:
        case, view = min(alone - seen)
        raise ValueError(f"{task} missing {len(alone - seen)} standalone fits including "
                         f"{views[view]['name']} for model and split {case}")
    for view, identities in fitted.items():
        if identities != views[view]['fitted_inputs'].keys():
            raise ValueError(f"{task} check the fitted inputs for {views[view]['name']} on each fold")
    if additions - paired:
        case, base, donor = min(additions - paired)
        raise ValueError(f"{task} missing {len(additions - paired)} separate whole additions including "
                         f"{views[base]['name']} with {views[donor]['name']} for model and split {case}")
    if fit_digest(fits) != record['fit_keys_sha256']:
        raise ValueError(f'{task} fit keys differ from the independent list')
    if 'requested' in record:
        if coverage is not None:
            coverage[task] = (sorted(deferred), sorted(available), waiting)
        if selection and (waiting or deferred):
            reasons = ['the common research views'] if waiting else []
            if deferred:
                noun = 'addition' if len(deferred) == 1 else 'additions'
                reasons.append(f'starting views for {len(deferred)} separate {noun}')
            raise ValueError(f"{task} waiting for {' and '.join(reasons)}. Keep hybrid searches closed.")
    if selection and task in sweep.robo6_sweep.ADAPTERS and any(
            spec['split'] != 'validation' and not spec['comparison'].get('source_only')
            for spec in fits.values()):
        raise ValueError('Check RoBo6 validation within the released training tracks before selection')
    if incompatible is not None and excluded:
        incompatible[task] = sorted(excluded)
    return len(alone), len(additions)


def _review_folds(task, record, fits, selection, coverage, incompatible):
    """A fitted conversion can need an intact addition in just one training fold."""
    if task in sweep.BEANS:
        from .sweep_beans import split_fits
    else:
        from .robo6_inventory import split_fits

    _object(record, ('folds',), f'{task} fold declarations')
    groups, declarations = split_fits(fits), record['folds']
    if not groups or not isinstance(declarations, dict) or groups.keys() != declarations.keys():
        name = 'BEANS' if task in sweep.BEANS else 'RoBo6'
        raise ValueError(f'Check the {name} fold declarations for {task}')
    n_alone = n_pairs = 0
    deferred, available, exclusions, waiting = [], [], [], False
    for fold, part in groups.items():
        one = declarations[fold]
        _object(one, ('views', 'cases', 'fit_keys_sha256', 'requested'), f'{task} fold {fold}')
        checked, excluded = {}, {}
        alone, pairs = verify_task(task, one, part, selection=selection, coverage=checked,
                                   incompatible=excluded)
        n_alone += alone
        n_pairs += pairs
        pending, other, needs_choice = checked[task]
        deferred.extend(pending)
        available.extend(other)
        waiting |= needs_choice
        exclusions.extend(excluded.get(task, ()))
    if coverage is not None:
        coverage[task] = (sorted(deferred), sorted(available), waiting)
    if incompatible is not None and exclusions:
        incompatible[task] = sorted(exclusions)
    return n_alone, n_pairs


def check_selected_pairs(task, record, fits, selected, models, views):
    """A model on one view and another model on a second view do not verify a third fit."""
    chosen = [fits[key] for key in selected]
    variants = {_digest(_model(spec)) for spec in chosen}
    inputs = {view_id(spec): spec['view'] for spec in chosen}
    if {spec['model'] for spec in chosen} != set(models) or set(inputs.values()) != set(views):
        raise ValueError(f'{task} check the selected model and view settings')
    seen = {(case_id(spec), view_id(spec)) for spec in chosen}
    # The resolver supplies the selected settings. The inventory, independently,
    # supplies the splits and which combinations are incompatible.
    cases = {case_id(spec): spec['model'] for spec in fits.values()
             if not spec['comparison'].get('source_only') and not sweep_pairs.augmented(spec)
             and _digest(_model(spec)) in variants}
    declared = record['cases'] if 'folds' not in record else {
        case: item for fold in record['folds'].values() for case, item in fold['cases'].items()}
    for case, model in cases.items():
        excluded = declared[case]['incompatible']
        for view, name in inputs.items():
            if view not in excluded and (case, view) not in seen:
                raise ValueError(f'{task} check the compatible fit for {model} on {name} '
                                 f'before hybrid review. Model and split {case}.')


def _unique(fields):
    data = {}
    for key, value in fields:
        if key in data:
            raise ValueError(f'Repeated inventory field {key}')
        data[key] = value
    return data


def required(settings):
    return {task for task in sweep.tasks(settings)
            if task in TASKS and sweep._fit_adapter(task, settings[sweep.STEP][task])
            is not sweep.lsst_sweep.Archive}


def _read(root, settings, tasks, candidate):
    """Read one inventory, including its checksum unless this is a preview."""
    if candidate is None:
        path = Path(root) / FILE
        if not settings.get(PIN):
            raise ValueError(f'Waiting for the independent list of views, additions and models. '
                             f'Check sweep-preview --inventory {FILE}')
        if path.is_symlink():
            raise ValueError(f'Use the reviewed {FILE} in this run')
    else:
        path = Path(candidate)
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    if candidate is None and digest != settings[PIN]:
        raise ValueError(f'{FILE} has changed since review')
    data = json.loads(content, object_pairs_hook=_unique)
    _object(data, ('schema', 'tasks'), 'initial fit inventory')
    records = data['tasks']
    if (data['schema'] not in (SCHEMA, REQUESTS) or not isinstance(records, dict)
            or not tasks or records.keys() != tasks):
        raise ValueError(f'Check every new prediction task in {FILE}. Expected {sorted(tasks)}.')
    with_requests = any(isinstance(r, dict) and ('requested' in r or 'folds' in r) for r in records.values())
    if with_requests != (data['schema'] == REQUESTS):
        raise ValueError(f'Use {REQUESTS} for a separate list of requested fits')
    return path, content, records


def reviewed_task(root, settings, task, fits, *, selection=False):
    """Recover the same inventory at review, even after the sweep has closed."""
    _, _, records = _read(root, settings, required(settings), None)
    verify_task(task, records[task], fits, selection=selection)
    if selection and task in sweep.lsst_step2_sweep.ADAPTERS:
        from experiments.lsst import initial

        # Selecting a starting view can follow the standalone fits. A later
        # review must also detect an addition missing from the request itself.
        initial.require_pairs(task, settings[sweep.STEP][task], validation_fits=fits)
    return records[task]


def selection_hold(root, settings, task, fits):
    """Finishing the first requested fits can still leave comparisons outstanding."""
    if task not in TASKS or sweep.SMOKE in settings:
        return None
    try:
        if task in required(settings):
            reviewed_task(root, settings, task, fits, selection=True)
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ImportError,
            OverflowError, RecursionError, RuntimeError) as exc:
        return f'Initial model selection held. {exc}'
    return None


def check(current, settings, *, candidate=None, known=None, coverage=None, incompatible=None):
    """Check the entire shared switch. A preview can also inspect an unsigned file."""
    tasks = required(settings)
    if not tasks and candidate is None and PIN not in settings:
        return {}
    path, content, records = _read(current.root, settings, tasks, candidate)
    scheduled = {sweep.PREFIX + task for task in sweep.tasks(settings)}
    planned = {key for key, row in current.state['rows'].items()
               if key.startswith(sweep.PREFIX) or row.get('kind') == sweep.STEP}
    if scheduled != planned:
        raise ValueError('Initial fit tasks differ from the saved plan. Check extend --all --dry-run.')
    report = {}
    for task in sorted(tasks):
        row = current.row(sweep.PREFIX + task)
        step = current.stage_of(row, sweep.STEP)
        if (row.get('kind') != sweep.STEP or row.get('dataset') != task or not step
                or len(row['stages']) != 1):
            raise ValueError(f'Check the initial fits for {task} before opening the shared switch')
        fits = known[1] if known and known[0] == task else sweep.units(task, settings)
        if fits.keys() != step['units'].keys():
            raise ValueError(f'{task} fit keys differ from the saved plan. Check extend --all --dry-run.')
        report[task] = verify_task(task, records[task], fits, coverage=coverage,
                                   incompatible=incompatible)
    if candidate is not None and path.read_bytes() != content:
        raise ValueError('The initial fit inventory changed during the preview')
    return report


def hold(current, settings, task, fits):
    try:
        check(current, settings, known=(task, fits))
    except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, ImportError,
            OverflowError, RecursionError, RuntimeError) as exc:
        return f'Initial model sweep held. {exc}'
    return None


def dispatch(root, settings, task, key):
    """A changed or lost inventory between claim and dispatch also holds the fit."""
    from .ledger import PapersLedger

    if sweep.SMOKE in settings or (not required(settings) and PIN not in settings):
        return
    current = PapersLedger(root)
    current.load()
    if current.settings() != settings:
        raise ValueError('Initial fit settings changed after claim')
    fits = sweep.units(task, settings)
    why = hold(current, settings, task, fits)
    if why or key not in fits:
        raise ValueError(why or 'Initial fit changed after claim')
