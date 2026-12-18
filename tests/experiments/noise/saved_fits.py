"""Verify the standard n43 and n44 fits against the scores written for each pass."""
from experiments.noise.detector_grades import check_coverage
from experiments.noise.noise_identity import model_inputs


def cleanup_search_problem(selection, models):
    """A general result can still carry a failed distance or similarity search."""
    if not isinstance(selection, dict) or set(selection) != set(models):
        return 'incomplete model selection'
    for model, record in selection.items():
        if (not isinstance(record, dict) or record.get('available') is False
                or record.get('selection_scope') != 'fold_train_rows'):
            return f'missing selection for {model}'
        for why in (record.get('unavailable') or {}).values():
            if str(why).startswith('the per-fold ') and (
                    'search failed' in why or 'search raised' in why):
                return f'{model}: {why}'
    return None


def finished_cleanup_fit(value, *, allow_empty):
    if (not isinstance(value, dict) or 'error' in value or 'failed' in value
            or value.get('errors')
            or type(value.get('n_features')) is not int or value['n_features'] < 1
            or not isinstance(value.get('detector_spaces'), list)
            or 'own' not in value['detector_spaces']
            or not isinstance(value.get('detection'), dict)
            or not isinstance(value.get('saved_score_keys'), list)
            or type(value.get('rows_written')) is not int
            or not 0 <= value['rows_written'] <= len(value['saved_score_keys'])):
        return False
    if not value['saved_score_keys']:
        # A weight-only selection has no method on a model without sample
        # weights. A declined cleanup still writes its plain row.
        return allow_empty and value.get('rows_written') == 0 and value.get('base_scores') is None
    scores = value.get('base_scores')
    return isinstance(scores, dict) and 'score_D' in scores and 'score_clean' in scores


def _fingerprint(exp, summary):
    """Recreate the identity used by FoldCheckpoint without importing the fitting code."""
    fp = dict(layout=summary['result_layout'], input=summary['input_fingerprint'],
              levels=summary['levels'], draws=list(range(summary['draws_per_nonzero_level'])),
              n_folds=summary['n_folds'], condition=summary['noise_condition'])
    if exp == 'n43':
        return dict(fp, feature_spaces=summary['feature_spaces'], lnl_methods=summary['lnl_methods'],
                    n33_models=summary['n33_models'], n40_models=summary['n40_models'],
                    swaps=sorted(summary['n33_swaps']), settings=summary['similarity_settings'],
                    ks=summary['similarity_ks'], schemes=summary['similarity_schemes'])
    sim = summary['similarity']
    return dict(fp, settings=sim['settings_swept'], ks=sim['ks_swept'],
                schemes=sim['schemes_swept'], screen_top=sim['screen_top'],
                models=summary['models'], model_inputs=summary['model_inputs'],
                cleanups=sorted(summary['cleanups']), flag_shares=summary['flag_shares'],
                second_run=None, cutoff=None, passes=summary['passes'])


def _check_passes(dataset, exp, summary, complete):
    folds, passes = summary['folds_run'], summary['passes']
    if exp == 'n43':
        from experiments.decided_grid import decided_models
        from experiments.dataset_policy import DATASET_REGISTRY_DATA
        models = list(decided_models(dataset, 'general'))
        regression = DATASET_REGISTRY_DATA[dataset].task_type == 'regression'
        if (summary.get('models_decided') != models or summary.get('models_without_factory')
                or summary.get('n33_swaps_not_run') or summary.get('lnl_model') != 'dnn'
                or summary['n33_models'] != [m for m in models if regression and m != 'knn']
                or summary['n40_models'] != (models if regression else [])):
            raise ValueError(f'{dataset}: incomplete n43 model list')
        if complete != {(f, lv, rep) for f in folds for lv, rep in passes}:
            raise ValueError(f'{dataset}: missing or failed n43 fits')
        return
    models, spaces = model_inputs(dataset, summary['input_fingerprint']['noise_hybrid_roles'])
    if (models != summary['models'] or models != summary['models_decided']
            or sorted(spaces) != sorted(summary['model_inputs'])):
        raise ValueError(f'{dataset}: inconsistent n44 models or inputs')
    for fold in folds:
        selections = summary['folds'][str(fold)]['passes']
        for level, rep in passes:
            chosen = selections[f'{level:g}|{rep}']
            problem = cleanup_search_problem(chosen, models)
            if problem:
                raise ValueError(f'{dataset}: n44 selection on fold {fold}: {problem}')
    check_coverage(passes, folds, models, spaces, complete,
                   summary['unavailable_model_inputs'], experiment=exp)


def verify_fit_scores(path, dataset, exp, summary, seen):
    """Consume each saved score key exactly once. A retry replaces a failed record."""
    from experiments.noise.d_vs_dprime import jsonl_records
    try:
        fp = _fingerprint(exp, summary)
        latest = {}
        for record in jsonl_records(path):
            if record.get('fingerprint') != fp:
                continue
            key, fit = tuple(record['ckpt_key']), record['value']
            if (not isinstance(fit, dict) or 'failed' in fit or 'error' in fit
                    or fit.get('errors') or not fit.get('saved_score_keys')
                    or not isinstance(fit['saved_score_keys'], list)
                    or not isinstance(fit.get('detection'), dict)):
                latest.pop(key, None)
                continue
            if exp == 'n43':
                valid = (fit.get('spaces')
                         and fit['configuration'].get('selection_scope') == 'fold_train_rows')
            else:
                valid = finished_cleanup_fit(fit, allow_empty=False)
            latest[key] = fit['saved_score_keys'] if valid else None
        if (any(not keys for keys in latest.values()) or not latest
                or len(latest) != summary['units_computed_this_run'] + summary['units_resumed']):
            raise ValueError(f'{path}: incomplete or stale {exp} fits')
        _check_passes(dataset, exp, summary, set(latest))
        for key, digests in latest.items():
            for digest in digests:
                if digest not in seen:
                    raise ValueError(f'{path}: missing or repeated score for {key}')
                seen.remove(digest)
        if seen:
            raise ValueError(f'{path}: unexpected scores without a matching fit')
    except (AttributeError, KeyError, TypeError, IndexError) as exc:
        raise ValueError(f'{path}: malformed {exp} fit ({exc})') from exc
