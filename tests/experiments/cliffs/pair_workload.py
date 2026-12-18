"""Count requested classifier fits before allocating a worker. Never fit a model."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext

import numpy as np


def _counts(sweep, data, pairs, folds, axes, reps, limits):
    """Use the actual scaffold folds and training masks, including the held-out pairs."""
    counts = Counter()
    kinds = axes['pair_classifier_kinds']
    errors = []
    for fold, train, test in folds:
        def registry(kind, samples, multiplicity):
            for model in axes['pair_vector_models']:
                counts['fits'] += multiplicity
                limit = limits.get(model)
                if limit is not None and samples > limit:
                    counts[f'{model}_{kind}'] += multiplicity
                    counts['over_limit'] += multiplicity

        if 'per_molecule' in kinds:
            if len(np.unique(data['theirs'][train])) < 2:
                errors.append(f'fold {fold} has only one training class for molecules')
            elif len(test):
                registry('molecules', len(train), len(reps))
        counts['max_molecules'] = max(counts['max_molecules'], len(train))
        training, _ = sweep._pair_split(pairs, fold, train, len(data['smiles']))
        for cutoff in axes['pair_potency_cutoffs']:
            for rule in axes['pair_label_rules']:
                labels, kept = sweep.CP.pair_labels(pairs['delta'], cutoff, rule)
                selected = labels[training & kept]
                n = len(selected)
                n_pos = int(selected.sum())
                if min(n_pos, n - n_pos) < sweep.MIN_PER_CLASS or not (kept & ~training).any():
                    errors.append(f'fold {fold}, cutoff {cutoff} log units, {rule}, '
                                  f'{n_pos} positive and {n - n_pos} negative training pairs, '
                                  f'{int((kept & ~training).sum())} held-out pairs')
                    continue
                counts['max_pairs'] = max(counts['max_pairs'], n)
                if 'mmp_kernel' in kinds:
                    counts['fits'] += 1
                    counts['matrix_bytes'] = max(counts['matrix_bytes'],
                                                 sweep.CC.mmp_training_matrix_bytes(n))
                    try:
                        sweep.CC.check_mmp_memory(n)
                    except MemoryError:
                        counts['over_memory'] += 1
                if 'twin' in kinds:
                    counts['fits'] += len(reps)
                if 'pair_vector' in kinds:
                    registry('pairs', n, len(reps) * len(axes['pair_inputs']))
    return counts, errors


def _indices(args):
    from experiments.cliffs.cliff_pairs import build_pairs
    from experiments.cliffs.cliff_classifier_sweep import _canonical_order, _combined_scaffolds

    smiles, y, combined = args
    pairs = build_pairs(smiles, y)
    groups = _combined_scaffolds(_canonical_order(smiles)) if combined else None
    return {k: pairs[k] for k in ('i', 'j', 'delta')}, groups


def report(sweep, names, data_dir, rep_dir, axes, reps_wanted, workers=1):
    """Inspect the selected targets once, preserving their order for combined training."""
    from kirby.find_best_hybrid import DEFAULT_MODELS

    limits = {name: DEFAULT_MODELS[name].get('_max_samples')
              for name in axes['pair_vector_models']}
    scopes = axes['pair_training_scope']
    totals = Counter()
    problems, datasets, parts, groups = [], [], [], []
    keys = ('i', 'j', 'delta')
    print('No model fits. Matrix sizes exclude the classifier and representation memory.', flush=True)
    for model, limit in limits.items():
        if limit is not None:
            print(f'{model} registry limit {limit} training samples', flush=True)

    def check(name, data, pairs, folds, reps):
        counts, errors = _counts(sweep, data, pairs, folds, axes, reps, limits)
        totals.update(counts)
        problems.extend((name, e) for e in errors)
        print(f'{name} | {len(folds)} folds | {len(reps)} representations | '
              f'{counts["fits"]} fits | {counts["over_limit"]} fits over the registry limit | '
              f'largest training sets {counts["max_molecules"]} molecules, '
              f'{counts["max_pairs"]} pairs | largest training matrix '
              f'{counts["matrix_bytes"] / 2**30:.2f} GiB | {len(errors)} unavailable conditions',
              flush=True)

    if workers < 1:
        raise ValueError('A workload check needs at least one CPU')
    with (ProcessPoolExecutor(workers) if workers > 1 else nullcontext()) as executor:
        requests = []
        for name in names:
            data = sweep._load_target(name, data_dir, rep_dir)
            if 'refused' in data:
                problems.append((name, data['refused']))
                continue
            reps = reps_wanted or sorted(data['reps'])
            if not reps or set(reps).difference(data['reps']):
                problems.append((name, 'missing representations'))
                continue
            args = data['smiles'], data['y'], 'pooled' in scopes
            requests.append((name, data, reps, executor.submit(_indices, args) if executor else args))
        for name, data, reps, request in requests:
            pairs, scaffolds = request.result() if executor else _indices(request)
            if 'per_target' in scopes:
                folds = sweep.MA.scaffold_folds(data['reps'], data['y'], data['groups'])
                check(name, data, pairs, folds, reps)
            if 'pooled' in scopes:
                parts.append(pairs)
                datasets.append(data)
                groups.append(scaffolds)
    if 'pooled' in scopes:
        if len(datasets) != len(names):
            problems.append(('combined', 'missing target inputs'))
        else:
            reps = reps_wanted or sorted(set.union(*(set(d['reps']) for d in datasets)))
            data, _, folds = sweep._combined_inputs(names, datasets, reps,
                                                   groups=np.concatenate(groups))
            check('combined', data, sweep._combined_pairs(datasets, parts, keys), folds, reps)
    for name, error in problems:
        print(f'{name} | {error}')
    for model, limit in limits.items():
        if limit is not None:
            print(f'{model} above {limit} training samples | {totals[model + "_molecules"]} '
                  f'per-molecule fits | {totals[model + "_pairs"]} pair fits')
    print(f'{len(names)} targets | {totals["fits"]} requested fits on available conditions | '
          f'{totals["over_limit"]} fits over the registry limit | '
          f'{len(problems)} unavailable conditions or inputs. No files changed.')
    if totals['over_memory']:
        print(f'{totals["over_memory"]} training matrices need more memory than this allocation.')
    return int(bool(problems or totals['over_limit'] or totals['over_memory']))
