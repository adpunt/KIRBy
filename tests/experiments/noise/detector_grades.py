"""Verify injected and real-label n45 grades, including conditions without oracle fits."""
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from experiments.noise.noise_identity import archive_sha256, unavailable_input


REASON_REGRESSION_ONLY = ('regression only: it reads a numeric residual or a '
                          'spread (n44.REGRESSION_ONLY_DETECTORS)')
REASON_NO_FINITE = 'every score is nan or infinite'
REASON_NO_SETTING = 'no neighbour setting was built for this unit'
REASON_NO_LISTS = 'the neighbour lists of this setting were not built'
REASON_NO_NEIGHBOUR_SCORES = 'no setting and neighbour count gave a score'


def check_real_inputs(meta, models, inputs, scored):
    """Require held-out scores for each built input of every requested model."""
    if (meta.get('error') or set(meta['configurations']) != set(models)
            or any(meta['configurations'][m].get('available') is False for m in models)):
        raise ValueError('n45 missing a real-label model configuration')
    expected = {f'{mi}@{m}' for mi in inputs for m in models}
    if not scored or scored - expected or set(meta['not_scored']) != scored:
        raise ValueError('n45 incomplete real-label scores')
    # n07 returns None on a failed fit. Both this case and a caught exception
    # can be recorded beside valid scores from other detectors in an old fold.
    for space, reasons in meta['not_scored'].items():
        for key, why in reasons.items():
            if why not in (REASON_REGRESSION_ONLY, REASON_NO_FINITE, REASON_NO_SETTING,
                           REASON_NO_LISTS, REASON_NO_NEIGHBOUR_SCORES):
                raise ValueError(f'n45 real detector {key} failed for {space}: {why}')
    for space in expected - scored:
        reason = meta['unavailable'].get(space)
        if not unavailable_input(space.split('@')[0], reason):
            raise ValueError(f'n45 missing real-label scores for {space}: {reason}')


def check_real_scores(summary, path, models, inputs, folds, *, training_folds=None):
    """Verify the original-label detector inputs and the matching saved arrays."""
    try:
        if (summary.get('errors') or summary['models'] != models or summary['models_decided'] != models
                or sorted(summary['model_inputs']) != sorted(inputs)
                or set(summary['per_fold']) != set(map(str, folds))
                or path.is_symlink() or path.name != Path(summary['per_row_scores_file']).name
                or archive_sha256(path) != summary['per_row_scores_sha256']):
            raise ValueError('n45 incomplete real-label models or changed detector scores')
        from experiments.noise import n45_flags
        reasons = n45_flags.check_settings(summary, models, summary['task_type'], injected=False)
        used = set()
        for fold, meta in summary['per_fold'].items():
            scored = set(meta['scored_inputs'])
            if (sorted(scored) != meta['scored_inputs'] or min(meta['n_train'], meta['n_val']) < 1
                    or meta['n_train'] + meta['n_val'] != summary['n_samples']):
                raise ValueError('n45 inconsistent real-label training or held-out samples')
            check_real_inputs(meta, models, inputs, scored)
            train, held_out = n45_flags.checked_indices(meta, summary['n_samples'], held_out=True)
            if training_folds is not None and train != training_folds[fold]['train_indices']:
                raise ValueError('n45 real labels and injected labels use different training orders')
            expected = {space: reasons[m] for space in scored
                        if (m := space.rsplit('@', 1)[1]) in reasons}
            if expected != meta['flags_not_run']:
                raise ValueError('n45 unexpected reason for missing held-out flags')
            n45_flags.check_held_out(meta, train, held_out, summary['flag_settings'])
            used.update(scored)
        keys = summary['per_row_scores_keys']
        pairs = {(name, method) for name, method in keys.values()}
        if len(pairs) != len(keys) or used != {name for name, _ in pairs}:
            raise ValueError('n45 inconsistent real-label model inputs')
        with ZipFile(path) as archive:
            names = {f'{k}.npy' for k in keys} | {'labels.npy', 'exclusion_group.npy'}
            if 'curator_flag.npy' in archive.namelist():
                names.update({'curator_flag.npy', 'molecule_id.npy'})
            if sorted(names) != sorted(archive.namelist()):
                raise ValueError('n45 missing or unexpected saved detector scores')
    except (AttributeError, TypeError, KeyError, IndexError, OSError, BadZipFile) as exc:
        raise ValueError(f'n45 unreadable real-label scores at {path}: {exc}') from exc


def graded(value):
    """A failed call and a detector with a recorded reason are different outcomes."""
    return (isinstance(value, dict) and 'error' not in value
            and all(isinstance(value.get(k), dict) for k in
                    ('detection', 'flag_detection', 'not_graded', 'ceiling', 'oracle'))
            and bool(value['ceiling'])
            and any(value[k] for k in ('detection', 'flag_detection', 'not_graded'))
            and not any(k.endswith('|fit') for k in value.get('errors', {})))


def check_coverage(passes, folds, models, inputs, complete, unavailable, *, experiment='n45'):
    """Account for each requested input at the specific repetition where it was unavailable."""
    requested = {(fold, level, rep, model, space) for fold in folds for level, rep in passes
                 for model in models for space in inputs}
    omitted = set()
    for item in unavailable:
        key, reason = tuple(item['key']), item['reason']
        if (key not in requested or key in omitted or key in complete
                or not unavailable_input(key[-1], reason)):
            raise ValueError(f'{experiment} invalid unavailable input {key}: {reason}')
        omitted.add(key)
    missing = requested - complete - omitted
    if missing:
        kind = 'cleanup fit' if experiment == 'n44' else 'detector grade'
        raise ValueError(f'{experiment} missing or failed {kind} for {min(missing)}')
    if (not complete or complete - requested
            or {key[:-1] for key in complete} != {key[:-1] for key in requested}):
        if experiment == 'n44':
            raise ValueError('n44 missing model fits or unexpected cleanup fits')
        raise ValueError(f'{experiment} missing model grades or unexpected detector grades')


def grade_path(path, summary):
    return Path(path).with_name(f"{Path(path).stem}__{summary['result_layout']}.units.jsonl")


def _fingerprint(summary):
    flags = summary['set_precision_flags']
    return dict(layout=summary['result_layout'], input=summary['input_fingerprint'],
                settings=summary['neighbour_settings'], ks=summary['neighbour_ks'],
                schemes=summary['neighbour_schemes'], levels=summary['levels'],
                draws=list(range(summary['draws_per_nonzero_level'])),
                n_folds=summary['n_folds'], models=summary['models'],
                model_inputs=summary['model_inputs'],
                detectors=summary['detectors']['score'] + summary['detectors']['neighbour'],
                flag_shares=flags['flag_shares'], precisions=flags['precisions'],
                flag_seeds=flags['seeds'], controls=False, condition=summary['noise_condition'])


def saved_grades(path, summary):
    """Use the last matching record per key, as FoldCheckpoint does after a retry."""
    from experiments.noise.d_vs_dprime import jsonl_records
    grades = grade_path(path, summary)
    if grades.is_symlink() or not grades.is_file():
        raise ValueError(f'Missing detector grades at {grades}')
    try:
        fp = _fingerprint(summary)
        from experiments.noise import n45_flags
        detectors = summary['detectors']
        n45_flags.check_settings(detectors, summary['models'], summary['task_type'], injected=True)
        training = {}
        for fold in summary['folds_run']:
            meta = summary['folds'][str(fold)]
            train, _ = n45_flags.checked_indices(meta, summary['input_fingerprint']['n_samples'])
            training[fold] = (n45_flags.training_id(train), len(train))
        latest = {}
        for record in jsonl_records(grades):
            if record.get('fingerprint') != fp:
                continue
            key, value = tuple(record['ckpt_key']), record['value']
            if (not graded(value) or not isinstance(value.get('saved_score_keys'), list)
                    or not all(isinstance(k, str) and len(k) == 64 for k in value['saved_score_keys'])):
                latest.pop(key, None)
            else:
                # A retry replaces only its own result. Earlier broken records
                # must neither hide a successful retry nor validate a later failure.
                try:
                    order, count = training[key[0]]
                    n45_flags.check_injected(value, summary['noise_condition'], key, order,
                                             count, detectors)
                except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                    latest.pop(key, None)
                else:
                    latest[key] = value['saved_score_keys']
        check_coverage(summary['passes'], summary['folds_run'], summary['models'],
                       summary['model_inputs'], set(latest), summary['unavailable_model_inputs'])
        if (len(latest) != summary['units_computed_this_run'] + summary['units_resumed']
                or summary['models'] != summary['models_decided']):
            raise ValueError(f'{grades}: incomplete detector grades')
        return {digest for keys in latest.values() for digest in keys}
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'{grades}: malformed detector grades or summary ({exc})') from exc
