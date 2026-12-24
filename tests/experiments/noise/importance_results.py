"""Check the feature importance comparison saved inside each injected n47 result."""
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from experiments.noise.noise_identity import archive_sha256, unavailable_input


PAPERS_RESULT_SCHEMA = 'n16_papers_base1_v1'
DIRECTORY = Path('parts', 'n16_importance_under_noise')


def archives(summary_path, dataset, condition, count):
    directory = summary_path.parent / DIRECTORY
    return [directory / f'{dataset}__{condition}__r{rep}__vectors.npz' for rep in range(count)]


def _selections(result, summary, folds):
    """Match one base and the available distinct hybrids to each clean outer-fold search."""
    bases, hybrids = defaultdict(set), defaultdict(set)
    models = summary['models']
    if (result['models'] != models or result['admission_models'] != models
            or set(result['fold_configurations']) != set(map(str, folds))
            or set(result['fold_base_reps']) != set(map(str, folds))
            or result['n_fit_rows'] != max(summary['folds'][str(f)]['n_train'] for f in folds)):
        raise ValueError('n16 model list or training folds disagree with n47')
    for f in folds:
        original = summary['folds'][str(f)]
        configs = result['fold_configurations'][str(f)]
        if original.get('training_feature_names', {}) != result.get('training_feature_names', {}).get(str(f), {}):
            raise ValueError(f'n16 fold {f}: training features differ from n47')
        if (original['n_train'] + original['n_held_out'] != result['n_samples']
                or set(configs) != set(models)):
            raise ValueError(f'n16 incomplete model inputs for fold {f}')
        selected = defaultdict(list)
        for model in models:
            config = configs[model]
            clean = original['configurations'][model]
            if (config.get('admission_model_unavailable') or config.get('available') is False
                    or config['selection_scope'] != 'fold_train_rows'
                    or len(config['base']) != 1 or config['base'] != clean['base'][:1]
                    or config['hybrids'] != clean['hybrids']):
                raise ValueError(f'n16 fold {f}: wrong selection for {model}')
            base, = config['base']
            selected[base].append(model)
            bases[base].add(f)
            for rank, name in enumerate(('hybrid', 'hybrid__general2'), 1):
                available = name in config['neighbour_spaces']
                if (available != (name in clean['neighbour_spaces'])
                        or available != (len(config['hybrids']) >= rank)):
                    raise ValueError(f'n16 fold {f}: inconsistent {name} for {model}')
                if available:
                    hybrids[f'{model}.hybrid{rank}'].add(f)
                elif not unavailable_input(name, config['unavailable'].get(name)):
                    raise ValueError(f'n16 fold {f}: missing {name} for {model}')
        if result['fold_base_reps'][str(f)] != selected:
            raise ValueError(f'n16 fold {f}: missing or unexpected base representation')
    return bases, hybrids


def _comparisons(block, selected, levels, methods):
    names = {f'{level:g}' for level in levels} | {'floor_seed'}
    if set(block) != (set(methods) if selected else set()):
        raise ValueError('n16 missing or unexpected importance methods')
    for method, estimates in block.items():
        if set(estimates) != set(selected):
            raise ValueError(f'n16 incomplete inputs for {method}')
        for name, values in estimates.items():
            folds = selected[name]
            if set(values) != names or any(
                    value['n_folds'] != len(folds)
                    or sorted(item['fold'] for item in value['per_fold']) != sorted(folds)
                    for value in values.values()):
                raise ValueError(f'n16 incomplete levels or folds for {name} and {method}')


def _revision(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=16)
def _verify_bytes(path, revision, digest, inventory):
    """The worker reads the archives before locking. Check again only on change."""
    if archive_sha256(path) != digest:
        raise ValueError(f'n16 changed vector file {path}')
    with ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(k + '.npy' for k in inventory):
            raise ValueError(f'n16 missing or unexpected vectors in {path}')
    if _revision(path) != revision:
        raise ValueError(f'n16 changed vector file during verification at {path}')


def _check_archive(path, digest, recorded, required):
    """Compare the requested keys on every call, including when a summary changes."""
    if path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink():
        raise ValueError(f'n16 unexpected linked vector file {path}')
    if not required.issubset(recorded) or len(recorded) != len(set(recorded)):
        raise ValueError(f'n16 missing or unexpected vectors in {path}')
    _verify_bytes(path.absolute(), _revision(path), digest, tuple(recorded))


def _required_vectors(rep, condition, methods, levels, bases, hybrids):
    for kind, inputs in [('base', bases), ('hybrid_imp', hybrids)]:
        for name, folds in inputs.items():
            for fold in folds:
                for level in levels:
                    suffix = f'__{condition}__e{int(round(level * 1000)):04d}__f{fold}__r{rep}'
                    if kind == 'hybrid_imp':
                        for field in ('name', 'index'):
                            yield f'hybrid_src____all____{name}{suffix}__{field}'
                    for method in methods:
                        yield f'{kind}__{name}__{method}{suffix}'
                        if not level:
                            yield f'{kind}_floor__{name}__{method}{suffix}'


def validate_importance(summary, dataset, condition, folds, paths):
    """A requested subset of outer folds is valid even when n16.complete is false."""
    from kirby.find_best_hybrid import DEFAULT_IMPORTANCE_METHODS
    try:
        record = summary['n16']
        levels = summary['levels']
        methods = list(DEFAULT_IMPORTANCE_METHODS)
        reps = set(map(str, range(len(paths))))
        if (record.get('error') or record.get('errors') or record.get('skipped')
                or record.get('importance_methods_unavailable')
                or record.get('result_schema') != PAPERS_RESULT_SCHEMA
                or record['dataset'] != dataset or record['noise_condition'] != condition
                or record['arm'] != 'both' or record['importance_methods'] != methods
                or record['n_folds'] != summary['n_folds'] or record['folds_run'] != list(folds)
                or record['levels'] != levels or record['n_replicates'] != len(paths)
                or set(record['per_replicate']) != reps or set(record['vector_keys']) != reps
                or set(record['vector_sha256']) != reps
                or [Path(p).name for p in record['vector_files']] != [p.name for p in paths]):
            raise ValueError(f'{dataset}: missing, failed or mismatched n16 comparison for {condition}')
        stability = summary.get('c10', {}).get('feature_stability', {})
        if (stability and 'not_here' not in stability and len(folds) > 1
                and not summary['c10'].get('feature_widths')):
            raise ValueError(f'{dataset}: missing candidate widths for feature stability')
        bases, hybrids = _selections(record, summary, folds)
        for rep, path in enumerate(paths):
            block = record['per_replicate'][str(rep)]
            _comparisons(block['base'], bases, levels, methods)
            _comparisons(block['hybrid_importance'], hybrids, levels, methods)
            required = set(_required_vectors(rep, condition, methods, levels, bases, hybrids))
            _check_archive(path, record['vector_sha256'][str(rep)], record['vector_keys'][str(rep)], required)
    except (KeyError, AttributeError, TypeError, IndexError, OSError, BadZipFile) as exc:
        raise ValueError(f'{dataset}: unreadable n16 comparison for {condition} ({exc})') from exc
