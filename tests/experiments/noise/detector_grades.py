"""Completion of injected n45 grades, including conditions with no oracle fits."""
from pathlib import Path

from experiments.noise.noise_identity import unavailable_input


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
        latest = {}
        for record in jsonl_records(grades):
            if record.get('fingerprint') != fp:
                continue
            key, value = tuple(record['ckpt_key']), record['value']
            if (not graded(value) or not isinstance(value.get('saved_score_keys'), list)
                    or not all(isinstance(k, str) and len(k) == 64 for k in value['saved_score_keys'])):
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
