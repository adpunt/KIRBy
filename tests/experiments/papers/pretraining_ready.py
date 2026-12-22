"""Read the inputs and saved DNN search before spending a pretraining attempt."""
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import sqlite3
from tokenize import TokenError
from zipfile import BadZipFile, ZIP_STORED, ZipFile

from experiments.papers import plan, pretraining_files

STEP = 'search_' + plan.REPS_EXCLUDED_SEARCH
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, SyntaxError,
          OverflowError, sqlite3.Error)


def _input_revision(marker):
    from experiments.papers import audit, pretraining_artifacts

    stamp = audit._stamp(marker)
    if stamp[2] > 2 ** 20:
        raise ValueError(f'Unexpected search input file size at {marker}')
    return stamp, pretraining_artifacts.fingerprint(json.loads(marker.read_text()))


@lru_cache(maxsize=128)
def _inspect(path, task, fold, search_settings, revision, marker, input_revision, distance):
    """Only small summaries survive between objectives. Never load a pickled blueprint."""
    from experiments.papers import audit

    try:
        settings = json.loads(search_settings)
        choices, names = audit.complete_general(settings, task, STEP, plan.SEARCH_UNIT.format(fold=fold))
        if 'dnn' not in choices:
            raise ValueError('Missing DNN blueprint')
        # complete_general checked the record against the scores. Bind every
        # view, including the held-out molecules, to the same file revision.
        if audit._search_stamp(path) != revision or _input_revision(marker) != input_revision:
            raise ValueError('Search changed during verification')
        return None, choices['dnn'], names, input_revision[1]
    except ERRORS as exc:
        return str(exc), None, None, None


def inspect_fold(settings, task, fold, *, with_digest=False):
    from experiments.papers import audit, ledger, search_inputs
    from experiments.reduction_record import source_path
    from kirby.find_best_hybrid import _distance_identity_token

    why = ledger.excluded_search_hold(settings)
    if why:
        raise ValueError(why)
    if task not in plan.PRETRAINING_DATASETS or fold not in range(5):
        raise ValueError('Unknown pretraining prediction task or fold')
    cache = ledger.search_cache(settings, plan.REPS_EXCLUDED_SEARCH)
    path = source_path(cache, task, 5, fold)
    if any(p.is_symlink() for p in (path, path.parent, path.parent.parent)):
        raise ValueError(f'Linked search database at {path}')
    saved = json.dumps({k: settings[k] for k in ('cache_dir', 'n_outer_folds', 'aug_conditions',
                                                'searches')}, sort_keys=True)
    _, marker = search_inputs._paths(settings, task, plan.REPS_EXCLUDED_SEARCH, fold)
    why, choices, names, digest = _inspect(path, task, fold, saved, audit._search_stamp(path),
                                          marker, _input_revision(marker), _distance_identity_token())
    if why is not None:
        raise ValueError(why)
    return (choices, names, digest) if with_digest else (choices, names)


def _choice_metadata(path):
    """Read only the scalar unicode metadata written by write_feature_choice."""
    import numpy as np
    from kirby.stored_feature_choice import _REP_PREFIX
    from numpy.lib import format as npy

    try:
        with ZipFile(path) as archive:
            entries = [item for item in archive.infolist() if item.filename == 'meta.npy']
            if (len(entries) != 1 or entries[0].compress_type != ZIP_STORED
                    or not 0 < entries[0].file_size <= 2 ** 20):
                raise ValueError('Missing, duplicate or oversized feature choice metadata')
            with archive.open(entries[0]) as stream:
                if npy.read_magic(stream) != (1, 0):
                    raise ValueError('Unexpected feature choice metadata format')
                shape, _, dtype = npy.read_array_header_1_0(stream)
                # Check the declared shape and bytes before allocating anything
                # from an array header. No indices, networks or pickles are read.
                if (shape != () or dtype.kind != 'U' or not dtype.itemsize
                        or dtype.itemsize != entries[0].file_size - stream.tell()):
                    raise ValueError('Expected one feature choice metadata string')
                meta = json.loads(np.frombuffer(stream.read(dtype.itemsize), dtype=dtype, count=1).item())
            counts = meta['n_features_per_rep']
            expected = ['meta.npy', *(f'{_REP_PREFIX}{name}.npy' for name in counts)]
            if (type(meta['width']) is not int or meta['width'] <= 0
                    or any(type(n) is not int or n < 0 for n in counts.values())
                    or Counter(archive.namelist()) != Counter(expected)
                    or Counter(meta['rep_order']) != Counter(counts.keys())
                    or sum(counts.values()) != meta['width']):
                raise ValueError('Incomplete stored feature choice')
            return meta
    except (BadZipFile, EOFError, RuntimeError, TokenError) as exc:
        raise ValueError('Invalid feature choice metadata') from exc


def _stored_choice(root, task, objective, fold, result):
    from experiments.papers import audit, pretraining_artifacts, pretraining_inputs, pretraining_storage
    from experiments.reduced_search import clean_tier
    from kirby.find_best_hybrid import nested_cv_cache_namespace
    from kirby.stored_feature_choice import FORMAT

    if objective not in plan.PRETRAINING_OBJECTIVES or not re.fullmatch('[a-f0-9]{64}', result['network_id']):
        raise ValueError('Invalid pretraining objective or network')
    unit = plan.PRETRAINING_UNIT.format(objective=objective, fold=fold)
    report = plan.result_file(root, plan.PRETRAINING_STEP, task, unit)
    folder = report.with_suffix('.networks') / result['network_id']
    pretraining_artifacts.check_folder(folder)
    path = folder / 'feature_choice.npz'
    if Path(result['feature_choice']) != path or path.is_symlink() or not path.is_file():
        raise ValueError('Missing or unexpected stored feature choice')
    revision = audit._stamp(path)
    pretraining_storage.file(path)
    if pretraining_inputs.checked_digest(path) != result['feature_choice_sha256']:
        raise ValueError('Stored feature choice changed')
    meta = _choice_metadata(path)
    # The budget is a maximum. The network uses the actual selection width.
    if (type(result.get('n_features')) is not int or type(result.get('blueprint_budget')) is not int
            or not 0 < result['n_features'] <= result['blueprint_budget']):
        raise ValueError('Stored features differ from the pretraining report')
    expected = dict(format=FORMAT, dataset=task, fold=fold, n_outer_folds=5, seed=42,
                    search_namespace=nested_cv_cache_namespace(fold, 5, 42), tier='general',
                    condition_suffix=clean_tier(task).partition('__cond-')[2] or None,
                    model='dnn', aug_condition='none', aug_order=[], width=result['n_features'],
                    score_mean=result['blueprint_score_mean'], score_metric=result['metric'],
                    lower_is_better=result['lower_is_better'], n_train_molecules=result['n_train'],
                    extra={'step': plan.PRETRAINING_STEP, 'objective': objective})
    bp = meta['blueprint']
    fields = dict(reps=result['blueprint_reps'], budget=result['blueprint_budget'],
                  allocation_method=result['blueprint_allocation'], importance_method=result['blueprint_importance'])
    if (audit._stamp(path) != revision or any(meta[k] != v for k, v in expected.items())
            or any(bp[k] != v for k, v in fields.items())
            or ('rep_count' in bp and type(bp['rep_count']) is not int)):
        raise ValueError('Stored features differ from the pretraining report')
    # The writer omits rep_count when all views compete. The number of views
    # receiving features can be smaller and cannot identify this setting.
    return (meta['score_mean'], bp['budget'], bp['allocation_method'], bp['importance_method'],
            bp['internal_evaluator'], bp.get('rep_count'))


def _comparison(current, settings, task, fold):
    """Reuse verification across objectives only while all fold files are unchanged."""
    from experiments.papers import audit, full_budget, pretraining_searches
    from experiments.reduction_record import _revision

    unit = plan.SEARCH_UNIT.format(fold=fold)
    base, output, _ = pretraining_searches._location(Path(current.root).resolve(), task, unit)
    marker = base / 'inputs.json'
    before = audit._stamp(output)
    digest = json.loads(output.read_text())['reduction']['id']
    if not isinstance(digest, str) or not re.fullmatch('[a-f0-9]{16}', digest):
        raise ValueError('Invalid fold reduction identifier')
    paths = [full_budget._database(base / 'pruned', task, 5, fold)]
    for kind in ('full', 'reduced'):
        for model in plan._registered_models(task):
            cache = base / kind / model / digest
            pretraining_searches.full_check._plain(base, cache)
            paths.append(full_budget._database(cache, task, 5, fold))

    def revision():
        return (audit._stamp(output), audit._stamp(marker), _revision(paths),
                tuple(audit._search_stamp(p) for p in paths))

    stamp = revision()
    if before != stamp[0] or marker.is_symlink():
        raise ValueError('Changed comparison or linked inputs')
    key = (task, fold, plan.blueprint_search(settings), json.dumps(settings['searches'], sort_keys=True))
    if not hasattr(current, '_pretraining_comparisons'):
        current._pretraining_comparisons = {}
    cached = current._pretraining_comparisons.get(key)
    if cached and cached[0] == stamp:
        return cached[1]
    _, _, inputs, choices, fingerprint = pretraining_searches.selected(current.root, settings, task, fold)
    if revision() != stamp:
        raise ValueError('Comparison changed during verification')
    summary = choices, set(inputs['widths']), fingerprint
    current._pretraining_comparisons[key] = stamp, summary
    return summary


def hold(current, row, objective, fold, *, result=None):
    """Check a specific outer fold separately from the step's five-fold dependency."""
    settings = current.settings(False)
    why = pretraining_files.hold(settings.get('pretraining') or {}, objective)
    if why:
        return why
    task = row['dataset']
    try:
        source = plan.blueprint_search(settings)
        step = STEP if source == plan.REPS_EXCLUDED_SEARCH else plan.PRETRAINING_COMPARISON
        if not current.searches_ready(row, plan.PRETRAINING_STEP):
            return f'Waiting for all 5 {step} folds on {task}'
        if step == plan.PRETRAINING_COMPARISON:
            choices, names, digest = _comparison(current, settings, task, fold)
        elif result is None:
            inspect_fold(settings, task, fold)
        else:
            choices, names, digest = inspect_fold(settings, task, fold, with_digest=True)
        if result is not None:
            if result.get('search_inputs_sha256') != digest:
                raise ValueError('Stored pretraining search inputs differ from the current fold')
            choice = _stored_choice(current.root, task, objective, fold, result)
            if (choice not in choices or set(result['blueprint_reps']) != names
                    or result['aug_condition'] != 'none'):
                raise ValueError('Stored features or DNN score differ from the current search')
    except ERRORS as exc:
        return f'Pretraining held for {task} fold {fold}. {exc}'
    return None


def verify_result(current, task, objective, fold, data):
    why = hold(current, current.row(task), objective, fold, result=data)
    if why:
        raise ValueError(why)


def prepare(current, *, dataset=None):
    """Read files outside the ledger lock once per saved revision."""
    settings = current.settings()
    opened = settings.get('open')
    if not isinstance(opened, dict) or opened.get(plan.PRETRAINING_STEP) is not True:
        return
    if current.front_of_queue_left():
        return
    inputs = {}
    for task in plan.PRETRAINING_DATASETS:
        if dataset and dataset != task:
            continue
        row = current.state['rows'].get(task)
        if not row or not current.searches_ready(row, plan.PRETRAINING_STEP):
            continue
        step = current.stage_of(row, plan.PRETRAINING_STEP)
        if not step or step['status'] in ('done', 'empty', 'done_with_failures'):
            continue
        checked = set()
        for key, unit in step['units'].items():
            m = plan.PRETRAINING_UNIT_RE.fullmatch(key)
            if not m or not current.unit_runnable(unit) or m[2] in checked:
                continue
            if m[1] not in inputs:
                inputs[m[1]] = pretraining_files.hold(settings.get('pretraining') or {}, m[1])
            if inputs[m[1]]:
                continue
            checked.add(m[2])
            try:
                if plan.blueprint_search(settings) == plan.REPS_EXCLUDED_SEARCH:
                    inspect_fold(settings, task, int(m[2]))
                else:
                    _comparison(current, settings, task, int(m[2]))
            except ERRORS:
                # The ledger reports the same cached reason for the affected units.
                continue


def _missing(pt):
    from experiments.papers import pretraining_inputs
    for name, fields in pretraining_inputs.defaults().items():
        value = pt.get(name)
        if isinstance(fields, dict):
            for field in fields:
                if not isinstance(value, dict) or value.get(field) in (None, ''):
                    yield f'{name}.{field}'
        elif value is None:
            yield name


def _score_lines(data):
    """Show the matched comparisons once per rate, with no choice between rates."""
    from experiments.papers import pretraining_inputs as inputs

    fractions = inputs.FRACTIONS
    entries = [data['per_fraction'][f'{f:g}'] for f in fractions]
    metric = data['metric']
    yield (f"{data['dataset']} | fold {data['fold']} | {data['objective']} | {metric} | "
           f"{data['n_features']} features | {data['n_heldout']} held-out molecules | "
           f"{data['seconds'] / 3600:.4g} hours in this attempt")
    if data['objective'] == 'rdkit_descriptors':
        yield (f"Descriptor pretraining used {data['n_pretraining_molecules']:,} ChEMBL and ZINC15 molecules. "
               "ChemBERTa used 77,000,000 PubChem molecules. "
               "The comparison cannot separate the effects of source, molecule count and objective.")
    if data['objective'] == 'chembl_activity':
        scores = [f"{f:.0%} hidden {entry['no_further_training']['heldout_score']} {metric}"
                  for f, entry in zip(fractions, entries)]
        yield 'Before fine-tuning | ' + ' | '.join(scores)
    for rate in inputs.FINE_TUNING_RATES:
        key = f'{rate:g}'
        scratch = data['from_scratch_by_learning_rate'][key]['heldout_score']
        scores = [f"{f:.0%} hidden {entry['trained_further_by_learning_rate'][key]['heldout_score']} {metric}"
                  for f, entry in zip(fractions, entries)]
        yield (f'Learning rate {key} | from scratch {scratch} {metric} | fine-tuned | '
               + ' | '.join(scores))


def score_report(root, task):
    """Report completed units on one prediction task. Never fit, claim or choose a rate."""
    from experiments.papers import audit

    current = audit.Snapshot(root)
    current.load()
    st = current.settings()
    if (current.state.get('kind') != 'papers' or st.get('worker_smoke') or st.get('paper3_smoke')
            or task not in plan.PRETRAINING_DATASETS or task not in current.state['rows']):
        raise ValueError('Expected a pretraining prediction task in the Papers run')
    stage = current.stage_of(current.row(task), plan.PRETRAINING_STEP)
    expected = plan.pretraining_units(task, 5)
    if not stage or stage['units'].keys() != set(expected):
        raise ValueError(f'Check the pretraining plan for {task} before reporting scores')
    counts = Counter(unit['status'] for unit in stage['units'].values())
    lines, errors = [], []
    for key in expected:
        if stage['units'][key]['status'] != 'ok':
            continue
        try:
            data = audit.checked_result(current, task, plan.PRETRAINING_STEP, key)
            lines.extend(list(_score_lines(data)))
        except ERRORS as exc:
            errors.append(f'{task} {key} | unverified result | {exc}')
    if current.settings() != st:
        raise ValueError('Settings changed during the score check')
    print(f"{task} | {counts['ok'] - len(errors)} of {len(expected)} pretraining units verified | "
          + ' | '.join(f'{counts[k]} {k}' for k in audit.STATUSES))
    for line in lines + errors:
        print(line)
    return int(bool(errors or counts['failed'] or counts['skipped']))


def report(root):
    """Report saved units, dependencies and input checks even when both steps are closed."""
    from experiments.papers import audit, ledger, pretraining_inputs, search_inputs

    current = audit.Snapshot(root)
    current.load()
    if current.state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    st = current.settings()
    rows = current.state['rows']
    tasks = [ds for ds in plan.PRETRAINING_DATASETS if ds in rows]
    try:
        source = plan.blueprint_search(st)
    except ValueError as exc:
        print(exc)
        return 1
    step = plan.PRETRAINING_COMPARISON if source in plan.BLUEPRINT_SEARCHES else STEP
    totals = {step: Counter(), plan.PRETRAINING_STEP: Counter()}
    verified = Counter()
    problems = []
    if not tasks:
        problems.append('No pretraining prediction tasks in the run')
    if not st.get('worker_smoke') and set(tasks) != set(plan.PRETRAINING_DATASETS):
        problems.append('Missing prediction tasks | ' +
                        ', '.join(sorted(set(plan.PRETRAINING_DATASETS) - set(tasks))))
    search_error = ledger.excluded_search_hold(st)
    if search_error:
        problems.append(search_error)
    for ds, row in rows.items():
        if row['kind'] != 'dataset':
            continue
        expected = {step: {plan.SEARCH_UNIT.format(fold=i) for i in range(5)},
                    plan.PRETRAINING_STEP: set(plan.pretraining_units(ds, 5))}
        for name, keys in expected.items():
            if ds not in tasks:
                keys.clear()
            units = (current.stage_of(row, name) or {}).get('units', {})
            if units.keys() != keys:
                problems.append(f'{ds} {name} | {len(keys - units.keys())} missing units | '
                                f'{len(units.keys() - keys)} unexpected units')
            for key, unit in units.items():
                totals[name][unit['status']] += 1
                if (name == STEP and key in keys and not search_error
                        and unit['status'] in ('pending', 'failed')):
                    fold = int(plan.SEARCH_UNIT_RE.fullmatch(key)[1])
                    why = search_inputs.resume_hold(st, ds, plan.REPS_EXCLUDED_SEARCH, fold)
                    if why:
                        problems.append(f'{ds} {name} {key} | {why}')
                if key in keys and unit['status'] == 'ok':
                    try:
                        audit._verify_unit(current, ds, name, key)
                        verified[name] += 1
                    except ERRORS as exc:
                        problems.append(f'{ds} {name} {key} | {exc}')
    print(f'Run {root} | {len(tasks)} pretraining prediction tasks')
    if step == STEP:
        print('Pretraining search cache | ' + ledger.search_cache(st, plan.REPS_EXCLUDED_SEARCH))
    else:
        print(f'Pretraining DNN blueprint | {source} from {step}')
    for name, counts in totals.items():
        value = (st.get('open') or {}).get(name)
        gate = 'open' if value is True else 'closed' if value is False else 'missing or invalid gate'
        if type(value) is not bool:
            problems.append(f'Check open.{name}')
        print(f'{name} | {gate} | {sum(counts.values())} units | '
              + ' | '.join(f'{counts[k]} {k}' for k in audit.STATUSES)
              + f" | {verified[name]} verified out of {counts['ok']} completed units")
    pt = st.get('pretraining') or {}
    missing = list(_missing(pt))
    if missing:
        print('Missing pretraining settings | ' + ', '.join(missing))
    if pt.get('standardize_features') is not None and pt['standardize_features'] is not True:
        problems.append('pretraining.standardize_features must be true')
    losses = pt.get('losses')
    if isinstance(losses, dict):
        for objective, expected in pretraining_inputs.LOSSES.items():
            if losses.get(objective) is not None and losses[objective] != expected:
                problems.append(f'pretraining.losses.{objective} must be {expected}')
    if pt.get('further_training') is not None:
        try:
            training = pt['further_training']
            pretraining_inputs.check_further_training(training, ledger=True)
            rates = ' and '.join(f'{v:g}' for v in training['learning_rates'])
            print(f"Fine-tuning and training from scratch | learning rates {rates} "
                  f"| {training['batch_size']} samples per batch | patience {training['patience']} epochs "
                  f"| {training['frozen_layers']} frozen layers")
        except ERRORS as exc:
            problems.append(str(exc))
    for code in pretraining_inputs.CORPORA:
        if f'molecule_lists.{code}' in missing:
            continue
        try:
            count = pretraining_files.list_size(pt, code)
            print(f'{code} | {count:,} molecules after exclusions | '
                  f'{count * 2000 * 4 / 1e9:.2f} GB per matrix at 2,000 features')
        except ERRORS as exc:
            problems.append(f'{code} | {exc}')
    inputs = 0
    for objective in plan.PRETRAINING_OBJECTIVES:
        reason = pretraining_files.hold(pt, objective)
        print(f'{objective} | {reason or "input checks passed"}')
        inputs += int(reason is None)
    print(f'{verified[step]} of {len(tasks) * 5} required search folds verified. '
          'Each prediction task needs all 5 folds before pretraining.')
    for msg in problems:
        print(msg)
    print('Read only. The report cannot open a step or approve search reuse.')
    if problems or missing or inputs < len(plan.PRETRAINING_OBJECTIVES):
        return 1
    return int(any(c['failed'] or c['skipped'] for c in totals.values()))
