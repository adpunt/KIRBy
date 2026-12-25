"""Validate saved Paper 3 noise results or run local crash checks on Seagate."""
from collections import OrderedDict
import hashlib
import json
import math
from pathlib import Path
import os
import signal
import stat
import subprocess
import sys
import tempfile
import time


LAYOUT_SUFFIX = '__paper3_20261216_v2'
STRUCTURE = ('sources', 'repeat_measurements', 'real_censoring')


def score_file(path, summary):
    suffix = '__second_run' if summary.get('cliff_definitions_named') is not None else ''
    return path.with_name(f"{path.stem}__{summary['result_layout']}{suffix}.rows.jsonl")


def score_count(summary):
    counts = summary.get('rows') or summary.get('similarity') or {}
    return counts.get('rows_on_disk_at_start', 0) + counts.get('rows_written_this_run', 0)


def expected_passes(summary):
    """The noise levels and repetitions for one injected condition."""
    condition = summary['noise_condition']
    passes = {(level, rep) for level in summary['levels'] if level
              for rep in range(summary['draws_per_nonzero_level'])}
    if 0 in summary['levels'] and (condition in ('gaussian', 'uniform')
            or summary['experiment'].startswith(('n46_', 'n47_'))):
        passes.add((0, 0))
    return passes


def _revision(path):
    # ARC and HTC can mount the same shared files under different device IDs.
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f'Expected a regular noise result file at {path}')
    return [info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _record(files, path, *, reduced=False, relative_to=None):
    if files is None:
        return
    revision = _revision(path)
    name = path.name if relative_to is None else str(path.relative_to(relative_to))
    if files.setdefault(name, revision) != revision:
        raise ValueError(f'{path} changed during verification')
    if reduced:
        from experiments.noise.noise_identity import _marker
        _record(files, _marker(path))


def _group_skip(dataset, condition, summary):
    from experiments.papers.plan import CHECKPOINT
    return (dataset not in CHECKPOINT and condition in ('grouped_flip', 'grouped_shifted')
            and summary.get('dataset', dataset) == dataset and summary.get('skipped') is True
            and summary.get('policy') == 'condition_needs_groups'
            and summary.get('noise_condition') == condition)


def files_current(path, files):
    """Check the exact files verified at completion without rereading the scores."""
    if not isinstance(files, dict) or path.name not in files:
        return False
    if len(files) == 1 and path.stem.endswith(('__grouped_flip', '__grouped_shifted')):
        # A missing scaffold grouping has only a summary. No fits or vectors
        # were requested for this condition.
        try:
            dataset, condition = path.stem.rsplit('__', 1)
            return (_revision(path) == files[path.name]
                    and _group_skip(dataset, condition, json.loads(path.read_text()))
                    and _revision(path) == files[path.name])
        except (OSError, ValueError, TypeError, AttributeError):
            return False
    if (path.parent.name.startswith(('n43_', 'n44_', 'n45_'))
            and path.parent.parent.name == 'noise'
            and not any(name.startswith(path.stem + '__') and name.endswith('.units.jsonl')
                        for name in files if isinstance(name, str))):
        return False
    try:
        # n16 stores its vectors below the n47 summaries. No other result
        # points outside its own directory. Reject older incomplete evidence.
        nested = {key for key in files if Path(key).name != key}
        if path.parent.name.startswith('n47_') and not path.stem.endswith('__labels_as_delivered'):
            from experiments.noise.importance_results import archives
            dataset, condition = path.stem.rsplit('__', 1)
            expected = archives(path, dataset, condition, 1 if condition == 'censoring' else 3)
            if nested != {str(p.relative_to(path.parent)) for p in expected}:
                return False
        elif nested:
            return False
        for name, saved in files.items():
            entry = path.parent / name
            if (name in nested and (entry.parent.is_symlink() or entry.parent.parent.is_symlink())
                    or _revision(entry) != saved):
                return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def training_identity(summary):
    """Compare labels, groups and split counts within each prediction task."""
    fp = summary.get('input_fingerprint')
    if not isinstance(fp, dict) or fp.get('labels_hash') is None or fp.get('n_splits') is None:
        raise ValueError('Missing training labels or split count')
    return [fp['labels_hash'], fp.get('groups_hash'), fp['n_splits']]


_verified_scores = OrderedDict()
_verified_grades = OrderedDict()


def _grade_keys(path, summary, files):
    """Read valid n45 grades before the ledger lock, even without oracle scores."""
    from experiments.noise.detector_grades import grade_path, saved_grades
    grades = grade_path(path, summary)
    _record(files, grades)
    key = (path.absolute(), tuple(_revision(path)), tuple(_revision(grades)))
    if key not in _verified_grades:
        keys = saved_grades(path, summary)
        if tuple(_revision(path)) != key[1] or tuple(_revision(grades)) != key[2]:
            raise ValueError(f'{path}: detector grades changed during verification')
        _verified_grades[key] = keys
        if len(_verified_grades) > 16:
            _verified_grades.popitem(last=False)
    return _verified_grades[key]


def _check_saved_scores(path, dataset, exp, condition, summary, scores, files, folds, grade_keys,
                        fit_path=None):
    """Compare saved scores with the requested passes and completed fits outside the lock."""
    from experiments.noise.d_vs_dprime import row_key
    from experiments.noise.noise_identity import key_digest
    from experiments.papers.review_fold0 import _records

    paths = [path, scores]
    if fit_path is not None:
        _record(files, fit_path)
        paths.append(fit_path)
    revisions = tuple(tuple(_revision(p)) for p in paths)
    key = (path.absolute(), dataset, exp, condition, tuple(folds), revisions, grade_keys)
    if key in _verified_scores:
        return
    rows = _records(path, dataset, exp, condition, summary, True, folds)
    if exp == 'n46' and condition == 'sources':
        from experiments.noise.structure_scores import check_structure_scores
        rows = check_structure_scores(rows, summary, dataset, condition, folds)
    elif exp == 'n47':
        from experiments.noise.measurement_scores import check_measurement_scores
        rows = check_measurement_scores(rows, summary, dataset, condition, folds)
    # Match the writer's full key. Keep just its digest for large cleanup files.
    seen = set()
    for number, record in enumerate(rows, 1):
        identity = row_key(record)
        digest = key_digest(identity)
        if digest in seen:
            raise ValueError(f"{scores} line {number}: duplicate fold {record['fold']} score for {identity}")
        seen.add(digest)
    if grade_keys is not None and seen != grade_keys:
        raise ValueError(f'{scores}: oracle scores disagree with the completed detector grades')
    if fit_path is not None:
        from experiments.noise.saved_fits import verify_fit_scores
        verify_fit_scores(fit_path, dataset, exp, summary, seen)
    if (revisions != tuple(tuple(_revision(p)) for p in paths)
            or files is not None and not files_current(path, files)):
        raise ValueError(f'{path}: noise files changed during verification')
    _verified_scores[key] = True
    if len(_verified_scores) > 16:
        _verified_scores.popitem(last=False)


def _check_variant_folds(saved, summary, spec, passes):
    """The summary names the definitions. Only the fold records include the chosen methods."""
    from experiments.noise.d_vs_dprime import jsonl_records
    missing = set(passes)
    for record in jsonl_records(saved):
        fp = record.get('fingerprint') or {}
        key = record.get('ckpt_key')
        if (isinstance(fp, dict) and fp.get('second_run') == spec and fp.get('cutoff') is None
                and fp.get('input') == summary['input_fingerprint']
                and fp.get('n44_request_id') == summary.get('n44_request_id')
                and fp.get('layout') == summary['result_layout']
                and all(fp.get(k) == summary.get(k) for k in ('models', 'model_inputs', 'levels', 'n_folds'))
                and fp.get('condition') == summary['noise_condition']
                and isinstance(key, list) and len(key) == 3 and type(key[0]) is type(key[2]) is int
                and type(key[1]) in (int, float) and tuple(key) in passes
                and isinstance(record.get('value'), dict)
                and set(record['value']) == set(summary['models'])):
            missing.discard(tuple(key))
        else:
            raise ValueError(f'{saved}: stale variant fold record')
    if missing:
        raise ValueError(f'{saved}: missing or stale variant fold records')


def _variant_definitions(path, summary, spec, passes, old):
    """Require each definition and both put-backs, including after a restart."""
    named = spec['cliff_definitions']
    definitions = {}
    for p in passes:
        fold, level, draw = p
        detail = summary.get('cliff_definitions_by_fold', {}).get(str(fold), {}).get(
            'passes', {}).get(f'level={level:g}|draw={draw}')
        if detail is None:
            if named != [old]:
                raise ValueError(f'{path}: missing cliff definitions for {p}')
            keys = {old}
        else:
            keys = set(detail['cliff_molecules'])
            refused = detail['refused']
            if (detail.get('named_but_not_built') or len(keys) != detail['n_definitions']
                    or not isinstance(refused, dict) or keys.intersection(refused)
                    or any(not isinstance(v, str) or not v for v in refused.values())
                    or old in keys or old in refused or not (keys or refused)
                    or named != 'all' and keys.union(refused) != set(named) - {old}):
                raise ValueError(f'{path}: inconsistent cliff definitions for {p}')
            if named != 'all' and old in named:
                keys.add(old)
        definitions[p] = {key: i for i, key in enumerate(keys)}
    return definitions


def _check_variant_rows(path, dataset, summary, spec, passes):
    """Check each plain setting and its controls, even if a restart changed row order."""
    from experiments.dataset_policy import DATASET_REGISTRY_DATA
    from experiments.noise import n44_detect_and_clean as n44
    from experiments.noise.d_vs_dprime import jsonl_records, gain

    info = DATASET_REGISTRY_DATA[dataset]
    condition = summary['noise_condition']
    clf = summary['task_type'] == 'classification'
    if (summary['task_type'] != info.task_type or summary['metric'] != info.metric
            or summary['lower_is_better'] is not info.lower_is_better):
        raise ValueError(f'{path}: wrong variant metric')
    methods = {}
    for selection in spec['results']:
        method = selection['method']
        det, cleanup = method.split('/')
        if (not n44.second_run_wants(spec, dataset, condition, det, cleanup)
                or clf and (det in n44.REGRESSION_ONLY_DETECTORS or det == n44.TWO_LEARNER_DETECTOR)
                or det == 'oracle' and condition not in n44.DETECTION_IS_DEFINED
                or det == n44.TWO_LEARNER_DETECTOR and det in summary.get('unavailable', {})
                or cleanup not in n44.cleanups_for(clf, takes_weight=True)):
            continue
        # Track the original, shuffled corrections and shuffled detector scores.
        label = clf and n44.CLEANUPS[cleanup]['shape'] == 'label'
        methods[method] = 1 | (0 if label else 2) | (0 if det == 'none' else 4)
    expected = {(p, method) for p in passes for method in methods
                if p[1] or not method.startswith('oracle/')}
    old = n44.OLD_N25_DEFINITION
    definitions = _variant_definitions(path, summary, spec, passes, old)
    inputs = {f'{m}:{mi}': m for m in summary['models'] for mi in summary['model_inputs']}
    flags = {'': 1, 'shuffled_twin': 2, 'shuffled_scores_twin': 4}
    put_backs = {'cliff_exempt': 1, 'random_exempt': 2}
    from experiments.papers.her2_results import check_noise_record, noise_groups
    groups = noise_groups(dataset, 'n44', summary, summary['folds_run'])
    seen, refused = {}, set()
    count = 0
    for count, row in enumerate(jsonl_records(path), 1):
        try:
            if groups is not None:
                check_noise_record(row, groups)
            p = row['fold'], row['level'], row['draw']
            method, twin_marker, suffix = row['method'].partition('__')
            family, detector, cleanup = method.split('/')
            det, _, params = detector.partition('@')
            selected = det + '/' + cleanup
            setting, cliff_marker, tag = row['method_setting'].partition('|cliff=')
            if (family != 'n44' or (p, selected) not in expected or suffix not in flags
                    or bool(params) != (det in ('oracle', n44.TWO_LEARNER_DETECTOR))
                    or (twin_marker and not suffix) or (cliff_marker and not tag)
                    or type(p[0]) is not int or type(p[2]) is not int or type(p[1]) not in (int, float)
                    or row['dataset'] != dataset or row['experiment'] != summary['experiment']
                    or row['noise_condition'] != condition or row['metric'] != summary['metric']
                    or row['lower_is_better'] is not summary['lower_is_better']
                    or inputs[row['model_input']] != row['model']
                    or not setting.startswith(('dspace=own|', 'dspace=hybrid|')) or '|arm=' in setting
                    or not isinstance(row['similarity_setting'], str)
                    or any(type(row[k]) not in (int, float) or math.isinf(row[k])
                           for k in ('score_D', 'score_Dprime', 'score_clean', 'gain'))):
                raise ValueError('wrong variant identity or score')
            delta = gain(row['score_D'], row['score_Dprime'], row['lower_is_better'])
            if delta != row['gain'] and not (math.isnan(delta) and math.isnan(row['gain'])):
                raise ValueError('inconsistent gain')
            key = (p, selected, method, row['model_input'], row['similarity_setting'], setting)
            position = 0
            if tag:
                name, _, side = tag.rpartition('|arm=')
                ids = definitions[p]
                position = 2 * ids[name] + put_backs[side]
            elif not suffix and math.isnan(row['score_Dprime']) and row.get('all_Dprime') is None:
                # A declined cleanup has no put-backs or controls. A fitted but
                # undefined metric still has an all_Dprime record.
                refused.add(key)
            bit = flags[suffix] << (3 * position)
            if seen.get(key, 0) & bit:
                raise ValueError('duplicate variant score')
            seen[key] = seen.get(key, 0) | bit
        except (KeyError, AttributeError, TypeError, ValueError) as exc:
            raise ValueError(f'{path} line {count}: invalid variant score ({exc})') from exc
    if count != score_count(summary):
        raise ValueError(f'{path}: wrong variant score count')
    # Check the original setting once and each definition twice.
    required = {(p, method): flags_for_method * (((1 << (3 * (1 + 2 * len(ids)))) - 1) // 7)
                for p, ids in definitions.items() for method, flags_for_method in methods.items()}
    for key, bits in seen.items():
        p, selected = key[:2]
        if key in refused:
            wanted = 1
        else:
            wanted = required[p, selected]
        if bits != wanted:
            raise ValueError(f'{path}: incomplete or unexpected variant put-back or control for {key}')
        expected.discard((p, selected))
    if expected:
        raise ValueError(f'{path}: missing selected variant method for {min(expected)}')


_verified_variants = OrderedDict()


def _check_variant(scores, dataset, summary, spec, folds, options, reduced_search_ids):
    """The worker checks before locking. Reuse only unchanged evidence inside the lock."""
    records = scores.with_suffix('').with_suffix('.folds.jsonl')

    def stamps():
        values = []
        for path in (records, scores):
            if not path.is_file():
                raise ValueError(f'{path}: missing variant evidence')
            st = path.stat()
            values.append((st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns))
        return tuple(values)

    before = stamps()
    identity = json.dumps([dataset, summary, spec, folds, options, reduced_search_ids], sort_keys=True)
    key = (scores.absolute(), before, hashlib.sha256(identity.encode()).digest())
    if key in _verified_variants:
        return
    passes = {(f, level, rep) for f in folds for level, rep in expected_passes(summary)}
    try:
        _check_variant_folds(records, summary, spec, passes)
        _check_variant_rows(scores, dataset, summary, spec, passes)
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'{scores}: malformed variant evidence ({exc})') from exc
    if before != stamps():
        raise ValueError(f'{scores}: variant evidence changed during verification')
    _verified_variants[key] = True
    if len(_verified_variants) > 8:
        _verified_variants.popitem(last=False)


def validate_result(path, dataset, unit_key, expected_folds, summary, *, options=None,
                    reduced_search_ids=None, first_files=None):
    """Check the summary and companions. Record every dependency for the fold 0 gate."""
    path = Path(path)
    exp, _, condition = unit_key.partition('__')
    folds = list(expected_folds)
    cutoff = spec = request_id = None
    if exp in ('n44_cutoff_sweep', 'n44_variant_cleanups'):
        from experiments.cliffs.required import n44_needs_definitions
        from experiments.papers.plan import cleanup_selections
        selected = cleanup_selections(dataset, {'paper3': options}).get(unit_key)
        if not selected:
            raise ValueError(f'{path}: missing or stale cleanup request')
        label, condition, digest, cutoff, spec = selected
        if n44_needs_definitions(spec):
            request_id = digest
        exp = 'n44'
        if (path.parent.parent.name != digest or path.parent.parent.parent.name != label
                or summary.get('skipped') or cutoff and folds != [cutoff['fold']]):
            raise ValueError(f'{path}: wrong cleanup request')

    def require(ok, reason):
        if not ok:
            raise ValueError(f'{path}: {reason}')

    stem = f'{dataset}__{condition}' if condition else dataset
    require(path.stem == stem, 'wrong prediction task or condition')
    require(summary.get('dataset', dataset) == dataset, 'wrong prediction task')
    if summary.get('skipped') and summary.get('policy') == 'condition_needs_groups':
        require(_group_skip(dataset, condition, summary), 'unexpected skipped condition')
        return
    require(str(summary.get('result_layout')).endswith(LAYOUT_SUFFIX), 'old noise result')
    require(not summary.get('skipped') and summary.get('result_status') == 'ok',
            'missing measurements')
    fp = summary.get('input_fingerprint') or {}
    if exp == 'n44':
        require(summary.get('n44_request_id') == fp.get('n44_request_id') == request_id,
                'missing or changed n44 request ID')
    if reduced_search_ids is not None:
        from experiments.noise.noise_identity import check_ids, hybrid_roles
        require(set(reduced_search_ids) == {dataset} and fp.get('reduced_search_ids') == reduced_search_ids,
                'missing or changed reduced search settings')
        inputs = dict(only_folds=folds, noise_hybrid_roles=hybrid_roles(dataset, options))
        if request_id is not None:
            inputs['n44_request_id'] = request_id
        from experiments.papers.additional_search import importance_identity
        from experiments.noise.noise_views import identity
        inputs.update(importance_identity(dataset))
        inputs.update(identity(dataset))
        for name, value in inputs.items():
            require(fp.get(name) == value, f'missing or changed {name}')
    require(fp.get('labels_hash') is not None and fp.get('n_splits') == 5,
            'missing training data identity or wrong outer split')
    if not condition and exp == 'n46':
        require(set(summary.get('conditions_written', {})) == set(STRUCTURE),
                'missing structure results')
        for name in STRUCTURE:
            part = path.with_name(f'{dataset}__{name}.json')
            _record(first_files, part)
            detail = json.loads(part.read_text())
            require(training_identity(detail) == training_identity(summary),
                    'inconsistent training labels, groups or split count')
            validate_result(part, dataset, f'n46__{name}', folds, detail, options=options,
                            reduced_search_ids=reduced_search_ids, first_files=first_files)
        return
    require(fp.get('only_folds') == folds, 'wrong requested folds')
    require(summary.get('experiment') == path.parent.name and path.parent.name.startswith(exp + '_'),
            'wrong experiment')
    if (condition in ('repeat_measurements', 'real_censoring') and summary.get('not_applicable')
            and 'noise_condition' not in summary):
        return
    if first_files is not None:
        from experiments.dataset_policy import DATASET_REGISTRY_DATA
        info = DATASET_REGISTRY_DATA[dataset]
        require(summary.get('metric') == info.metric and summary.get('lower_is_better') is info.lower_is_better,
                f'expected {info.metric} for {dataset}')
    require(summary.get('noise_condition', summary.get('part')) == condition, 'wrong noise condition')
    require(summary.get('n_folds') == 5, 'wrong outer fold count')
    if condition != 'real_censoring':
        require(summary.get('folds_run') == folds, 'wrong completed folds')
    require(not any('inject|' in k for k in summary.get('errors', {})), 'noise injection failed')
    if condition not in STRUCTURE and condition != 'labels_as_delivered':
        require(summary.get('draws_per_nonzero_level') == (1 if condition == 'censoring' else 3),
                'wrong repetition count')
        if cutoff is not None:
            levels = cutoff['levels']
        elif summary.get('task_type') == 'classification':
            from experiments.dataset_policy import CLASSIFICATION_NOISE_LEVELS
            levels = list(CLASSIFICATION_NOISE_LEVELS)
        else:
            small = (dataset in ('qm9', 'qm9_mu', 'qm9_alpha') or
                     summary.get('knn_group') == 'full_knn' or
                     ('knn_group' not in summary and fp['n_samples'] <= 5000))
            if condition == 'censoring':
                levels = [0, .10, .25, .40] if small else [0, .25]
            else:
                levels = [0, .5, 1, 1.5] if small else [0, 1]
        require(summary.get('levels') == levels, 'wrong noise levels')
        if exp in ('n43', 'n44', 'n45'):
            require({tuple(p) for p in summary.get('passes', [])} == expected_passes(summary),
                    'incomplete noise levels or repetitions')
        if exp == 'n44':
            variants = spec['cliff_definitions'] if spec is not None else None
            require(summary.get('cutoff_sweep') == cutoff, 'wrong cutoff sweep')
            require(summary.get('cliff_definitions_named') == variants, 'wrong variant cleanups')
            if cutoff is not None:
                require(summary.get('model_inputs') == ['hybrid'], 'wrong cutoff sweep representation')
            if variants is not None:
                require(not summary.get('n25_cliff_reference_error') and not any(
                    name.startswith(('cliff_definitions', 'cliff_context')) for name in summary.get('errors', {})),
                        'missing cliff definitions for the variant cleanups')
    grade_keys = None
    if exp == 'n45':
        require(summary.get('units_computed_this_run', 0) + summary.get('units_resumed', 0) > 0,
                'missing detector grades')
        graded = summary.get('summary', {})
        require(set(graded.get('ceiling', {})) == {f'{lv:g}' for lv, _ in expected_passes(summary)},
                'incomplete detector grading')
        if reduced_search_ids is not None:
            from experiments.noise.noise_identity import model_inputs
            models, spaces = model_inputs(dataset, fp['noise_hybrid_roles'])
            require(summary.get('models') == models and sorted(summary.get('model_inputs', [])) == sorted(spaces),
                    'incomplete detector models or inputs')
            grade_keys = frozenset(_grade_keys(path, summary, first_files))
            require(len(grade_keys) == score_count(summary), 'missing or unexpected oracle scores')
        if condition in ('gaussian', 'uniform'):
            real_path = path.with_name(f'{dataset}__real_noise.json')
            _record(first_files, real_path)
            real = json.loads(real_path.read_text())
            require(real.get('experiment') == summary['experiment'] and
                    real.get('input_fingerprint') == fp and 'database_disagreement' in real and
                    'curator_flag' in real, 'missing or stale grading of the labels as delivered')
            if not all(real[key].get('skipped') for key in ('database_disagreement', 'curator_flag')):
                per_fold = real.get('per_fold', {})
                require(set(per_fold) == set(map(str, folds))
                        and all(not v.get('error') for v in per_fold.values())
                        and real.get('per_row_scores_keys')
                        and path.with_name(f'{dataset}__real_noise_per_row.npz').is_file(),
                        'incomplete real-noise detector grades')
                if reduced_search_ids is not None:
                    from experiments.noise.detector_grades import check_real_scores
                    delivered = path.with_name(f'{dataset}__real_noise_per_row.npz')
                    _record(first_files, delivered, reduced=True)
                    check_ids(delivered, reduced_search_ids, inputs=inputs)
                    check_real_scores(real, delivered, models, spaces, folds,
                                      training_folds=summary['folds'])
        if condition in ('outlier_p05', 'outlier_only_p05', 'shift_only_p10', 'censoring'):
            require(score_count(summary) > 0, 'missing flags of known content')
        if not score_count(summary):
            # Some conditions have no flags of known content.
            return
    if exp == 'n47' and condition == 'gaussian':
        part = path.with_name(f'{dataset}__labels_as_delivered.json')
        _record(first_files, part)
        detail = json.loads(part.read_text())
        require(training_identity(detail) == training_identity(summary),
                'inconsistent training labels, groups or split count')
        validate_result(part, dataset, 'n47__labels_as_delivered', folds, detail, options=options,
                        reduced_search_ids=reduced_search_ids, first_files=first_files)
    if exp == 'n47' and condition != 'labels_as_delivered' and reduced_search_ids is not None:
        from experiments.noise.importance_results import archives, validate_importance
        vectors = archives(path, dataset, condition, summary['draws_per_nonzero_level'])
        for vector in vectors:
            _record(first_files, vector, relative_to=path.parent)
        validate_importance(summary, dataset, condition, folds, vectors)
    scores = score_file(path, summary)
    require(score_count(summary) > 0 and scores.is_file() and scores.stat().st_size,
            'missing held-out scores')
    _record(first_files, scores, reduced=reduced_search_ids is not None)
    if reduced_search_ids is not None:
        check_ids(scores, reduced_search_ids, inputs=inputs)
    from experiments.noise.d_vs_dprime import check_jsonl_tail
    check_jsonl_tail(scores)
    if spec is not None:
        _record(first_files, scores.with_suffix('').with_suffix('.folds.jsonl'))
        _check_variant(scores, dataset, summary, spec, folds, options, reduced_search_ids)
    elif first_files is not None or (reduced_search_ids is not None and cutoff is None):
        fit_path = None
        if exp in ('n43', 'n44') and cutoff is None and reduced_search_ids is not None:
            fit_path = scores.with_suffix('').with_suffix('.units.jsonl')
        _check_saved_scores(path, dataset, exp, condition, summary, scores, first_files, folds, grade_keys,
                            fit_path=fit_path)


def main():
    drive = Path('/Volumes/seagate')
    if not drive.is_mount():
        raise SystemExit('Mount /Volumes/seagate before running the checks')
    out = Path(tempfile.mkdtemp(dir=drive, prefix='paper3_noise_checks_'))
    print(out, flush=True)
    directory = Path(__file__).resolve().parents[1] / 'noise'
    repo = directory.parents[2]
    env = dict(os.environ, TMPDIR=str(out), MPLCONFIGDIR=str(out / 'mpl'),
               PYTHONDONTWRITEBYTECODE='1', KMP_DUPLICATE_LIB_OK='TRUE',
               PYTHONPATH=os.pathsep.join(map(str, (repo / 'src/noise_inject',
                                                    repo / 'tests', repo / 'src'))))
    failed = []
    for number in (43, 44, 45, 46, 47):
        path = out / f'n{number}.log'
        start = time.monotonic()
        with path.open('w') as log:
            proc = subprocess.Popen([sys.executable, '-B', '-u', f'_smoke_n{number}.py'],
                                    cwd=directory, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                status = proc.wait(150)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                status = 'timeout'
        lines = path.read_text(errors='replace').splitlines()
        print(f'n{number} {status} {time.monotonic() - start:.1f} seconds', flush=True)
        print(*[line for line in lines if 'FAIL' in line], *lines[-10:], sep='\n', flush=True)
        if status:
            failed.append(number)
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
