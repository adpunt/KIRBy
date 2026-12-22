"""Read the Paper 2 transfer list and check its source and target requirements.

    python3 -B tests/experiments/papers/blueprint_pairs.py [--run PATH] [--details]

The optional run supplies original build records. Add --views to check the
headers of shared views as well. Neither mode verifies feature identities.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import plan, representation_cache as views
from experiments import dataset_policy  # Registers the prediction tasks.
from experiments.complexity.complexity_helpers import DATASET_REPS
from kirby import registry
from kirby.find_best_hybrid import DEFAULT_MODELS


PAIR_FILE = Path(__file__).resolve().parents[1] / 'blueprint_transfer_pairs.txt'
# The pair file is the list named in PAPER_OUTLINE_NOTES.md. Check for
# truncation without generating extra pairs from the newer main task list.
EXPECTED_PAIRS = 105
QM9 = {'qm9', *(f'qm9_{p}' for p in registry.QM9_EXTRA_PROPERTIES)}
TRANSFER_ONLY = QM9.difference(plan.PAPER2_DATASETS)
KOENIG = {'flab_expression_koenig', 'flab_binding_koenig'}
GINKGO = {'ginkgo_acsins', 'ginkgo_colloidal', 'ginkgo_hic', 'ginkgo_titer'}
TASKS = QM9 | KOENIG | GINKGO | {
    'logd', 'herg_ki', 'adme_rlm', 'adme_mdr1', 'caco2',
    'abagym_EGFR', 'abagym_Ang2', 'ddg_combined',
}


def read_pairs(path):
    pairs = {}
    for line, text in enumerate(path.read_text().splitlines(), 1):
        fields = text.partition('#')[0].split()
        if not fields:
            continue
        if len(fields) != 2 or fields[0] == fields[1]:
            raise ValueError(f'Expected two different prediction tasks on line {line}')
        if not set(fields) <= TASKS:
            raise ValueError(f'Unregistered transfer task on line {line}')
        key = tuple(fields)
        if key in pairs:
            raise ValueError(f'Duplicate transfer pair on lines {pairs[key]} and {line}')
        pairs[key] = line
    if len(pairs) != EXPECTED_PAIRS:
        raise ValueError(f'Expected {EXPECTED_PAIRS} active transfer pairs, found {len(pairs)} pairs')
    return list(pairs)


def _task(name):
    info = registry.lookup(name)
    if info is None or (name not in plan.PAPER2_DATASETS and name not in TRANSFER_ONLY):
        raise ValueError(f'Unregistered prediction task {name}')
    entry = DATASET_REPS.get(name)
    general = entry.get('general') if isinstance(entry, dict) else None
    models = plan._registered_models(name)
    for label, values in [('views', general), ('models', models)]:
        if (not isinstance(values, (list, tuple)) or not values
                or any(not isinstance(v, str) or not v.strip() for v in values)
                or len(values) != len(set(values))):
            raise ValueError(f'{name} has missing, invalid or duplicate {label}')
    required = 'regressor' if info.task_type == 'regression' else 'classifier'
    skipped = dataset_policy.resolve_model_skips(name, 'none')
    for model in models:
        if model in skipped or not callable(DEFAULT_MODELS.get(model, {}).get(required)):
            raise ValueError(f'{name} cannot use the registered model {model}')
    return (info.domain, info.task_type, info.metric), set(general), models


def _sample_counts(root, tasks):
    """Use the stamped count only, never a registry size or a requested sample size."""
    from experiments.papers import ledger

    root = Path(root).resolve()
    current = ledger.PapersLedger(root)
    state = current.load()
    cache = root / 'cache'
    settings = current.settings()
    if (not isinstance(state, dict) or state.get('kind') != 'papers' or state.get('root') != str(root)
            or not isinstance(settings, dict) or settings.get('cache_dir') != str(cache)
            or not isinstance(state.get('rows'), dict)):
        raise ValueError('Expected a Papers run with its own cache')
    # All QM9 labels use the same sample and view folder. This does not
    # supply a search for another property.
    folders = set()
    for task in tasks.keys() & set(plan.PAPER2_DATASETS) & state['rows'].keys():
        row = state['rows'][task]
        if not isinstance(row, dict) or row.get('kind') != 'dataset' or row.get('dataset') != task:
            raise ValueError(f'Invalid Papers entry for {task}')
        folders.add(views.folder_name(task))
    counts = {}
    for name in sorted(folders):
        folder = cache / 'rep_cache' / name
        if not (folder / '_identity.json').exists():
            continue
        counts[name] = views._requested_order(folder)[0]
    return {t: counts.get(views.folder_name(t)) for t in tasks}


@dataclass(frozen=True)
class Pair:
    source: str
    target: str
    models: tuple
    shared_views: tuple
    source_count: int | None
    target_count: int | None

    @property
    def family(self):
        for label, tasks in [('QM9', QM9), ('Koenig', KOENIG), ('Ginkgo', GINKGO)]:
            if self.source in tasks and self.target in tasks:
                return label
        return None

    @property
    def direction(self):
        if self.source_count is None or self.target_count is None:
            return 'unknown'
        if self.source_count == self.target_count:
            return 'equal'
        return 'smaller' if self.source_count < self.target_count else 'larger'

    @property
    def transfer_only(self):
        return self.source in TRANSFER_ONLY or self.target in TRANSFER_ONLY


def check(run=None):
    pairs = read_pairs(PAIR_FILE)
    tasks = {name: _task(name) for name in sorted({t for pair in pairs for t in pair})}
    counts = _sample_counts(run, tasks) if run is not None else {}
    checked = []
    for source, target in pairs:
        a, source_views, source_models = tasks[source]
        b, target_views, target_models = tasks[target]
        if a != b:
            raise ValueError(f'{source} and {target} differ in domain, prediction type or metric')
        shared = tuple(sorted(source_views & target_views))
        # Use the order of the target models, as opig_blueprint_transfer does.
        models = tuple(m for m in target_models if m in source_models)
        if len(shared) < 2 or not models:
            raise ValueError(f'{source} and {target} need at least 2 shared views and 1 shared model')
        checked.append(Pair(source, target, models, shared, counts.get(source), counts.get(target)))
    return checked


def view_widths(run, pairs):
    """Check headers once per folder and view without dropping any mismatched view."""
    from functools import lru_cache
    import numpy as np

    cache = Path(run).resolve() / 'cache'

    @lru_cache(maxsize=None)
    def width(folder, name, samples):
        if samples is None:
            return None
        if folder.is_symlink() or folder.parent.is_symlink() or cache.is_symlink():
            raise ValueError(f'Expected a private view folder at {folder}')
        if name == views.ENTROPY_VIEW:
            info = views.entropy_cache_info(folder)
            if info is None:
                return None
            if info['n_samples'] != samples:
                raise ValueError(f'Different ESM-2 sample count at {folder}')
            return info['width']
        path = folder / (name + '.npy')
        before = views._stamp(path)
        if before is None:
            return None
        views.check_linked_array(path)
        matrix = np.load(path, mmap_mode='r', allow_pickle=False)
        views.check_vector(path, matrix, samples)
        if views._stamp(path) != before:
            raise ValueError(f'View changed during the transfer check at {path}')
        return matrix.shape[1]

    absent, mismatches = [], []
    for p in pairs:
        for name in p.shared_views:
            a = width(cache / 'rep_cache' / views.folder_name(p.source), name, p.source_count)
            b = width(cache / 'rep_cache' / views.folder_name(p.target), name, p.target_count)
            if a is None or b is None:
                absent.append((p, name, a, b))
            elif a != b:
                mismatches.append((p, name, a, b))
    return absent, mismatches


def report(pairs, *, details=False, widths=None):
    families = Counter(p.family for p in pairs if p.family)
    direction = Counter(p.direction for p in pairs)
    special = sorted(TRANSFER_ONLY.intersection(t for p in pairs for t in (p.source, p.target)))
    print(f'{len(pairs)} transfer pairs | {sum(len(p.models) for p in pairs)} model comparisons')
    print(f'{sum(p.transfer_only for p in pairs)} pairs include '
          f'{len(special)} properties without main pruned searches | {", ".join(special)}')
    print('Possible shared samples | ' + ' | '.join(
        f'{name} {n} pair{"s" if n != 1 else ""}' for name, n in sorted(families.items())))
    print(f'{sum("graph_kernel" in p.shared_views for p in pairs)} pairs need matching '
          'graph_kernel feature names and order')
    print(f'Source sample counts from original view builds | larger {direction["larger"]} pairs | '
          f'equal {direction["equal"]} pairs | smaller {direction["smaller"]} pairs | '
          f'unknown {direction["unknown"]} pairs')
    logd = [p for p in pairs if p.source in QM9 and p.target == 'logd']
    if logd:
        p = logd[0]
        measured = (f'{p.source_count} source samples and {p.target_count} target samples'
                    if p.direction != 'unknown' else 'sample counts need original build records')
        print(f'QM9 to LogD | {len(logd)} pairs | {measured}')
    if details:
        for p in pairs:
            notes = []
            if p.transfer_only:
                notes.append('outside the main run')
            if p.family:
                notes.append(f'possible shared samples in {p.family}')
            if 'graph_kernel' in p.shared_views:
                notes.append('check graph_kernel feature order')
            print(' | '.join([f'{p.source} -> {p.target}', f'models {", ".join(p.models)}',
                              f'views {", ".join(p.shared_views)}',
                              f'{p.source_count or "?"} to {p.target_count or "?"} samples',
                              f'source size {p.direction}', *notes]))
    if widths is not None:
        absent, different = widths
        print(f'View comparisons across pairs | {len(different)} different widths | '
              f'{len(absent)} comparisons missing files or build records')
        for p, name, source, target in different + (absent if details else []):
            print(f'{p.source} -> {p.target} | {name} | '
                  f'{source or "?"} source features | {target or "?"} target features')
        print('Equal widths still need matching feature names and order.')
    print('Read-only check. No jobs submitted or results approved.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, help='Use original view build counts in this Papers run')
    parser.add_argument('--details', action='store_true', help='Show all pairs in file order')
    parser.add_argument('--views', action='store_true', help='Check shared view headers in --run')
    args = parser.parse_args(argv)
    try:
        if args.views and args.run is None:
            raise ValueError('--views requires --run')
        pairs = check(args.run)
        report(pairs, details=args.details, widths=view_widths(args.run, pairs) if args.views else None)
    except (OSError, TypeError, KeyError, ValueError, EOFError, OverflowError) as exc:
        print(f'Check the transfer list or build records | {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
