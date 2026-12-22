"""Prepare the independent MoleculeACE comparison for the regular Papers worker."""
import argparse
from pathlib import Path
import shutil
import sys

TESTS = Path(__file__).resolve().parents[2]
if str(TESTS) not in sys.path:
    sys.path.insert(0, str(TESTS))

from experiments.cliffs import pair_checkpoints
from experiments.papers import check_moleculeace_files as benchmark
from experiments.papers import ledger, plan

UNIT = 'opig_moleculeace_cliff_check'
NAME = f'opig:{UNIT}'


def check_plan(current, settings):
    """An isolated comparison has no vector tasks. Check the exact plan and inputs."""
    rows = current.state['rows']
    if (settings.get('worker_smoke') is not True or settings.get('paper3_smoke')
            or {k for k, v in settings['open'].items() if v} != {'paper3'}
            or settings.get('n_outer_folds') != 5 or set(rows) != {NAME}):
        raise ValueError('Expected a separate MoleculeACE check with all five folds')
    row = rows[NAME]
    step = current.stage_of(row, 'paper3')
    if (row.get('kind') != 'opig' or row.get('dataset') != UNIT or row.get('datasets') != []
            or len(row['stages']) != 1 or not step or step.get('after') or set(step['units']) != {UNIT}):
        raise ValueError('Unexpected work in the MoleculeACE check')
    directory = current.root / 'comparisons' / 'moleculeace_benchmark'
    files = benchmark.sources(directory)
    if (directory.is_symlink() or directory.parent.is_symlink() or any(f.is_symlink() for f in files)
            or settings['moleculeace_check'] != {f.name: pair_checkpoints._file(f) for f in files}):
        raise ValueError('Private MoleculeACE files differ from the verified inputs')


def prepare(source, root, data):
    """Copy only the benchmark, leaving the production plan and results unchanged."""
    source = source.resolve(strict=True)
    data = data.resolve(strict=True)
    if root.is_symlink() or root.resolve().is_relative_to(data):
        raise ValueError('Choose a new folder outside the MoleculeACE inputs')
    root = root.resolve()
    settings = ledger._smoke_settings(source, root)
    original = ledger.PapersLedger(source)
    state = original.load()
    if (state.get('kind') != 'papers' or Path(state['root']).resolve() != source
            or not set(plan.PAPER3_DATASETS).issubset(state['rows'])
            or source.name == 'run_2026_11_03'):
        raise ValueError('Use the production Papers run for the source')
    row = state['rows'].get(NAME)
    planned = dict(plan.comparison_rows(plan.PAPER3_DATASETS))[NAME]
    step = original.stage_of(row, 'paper3') if row else None
    if (not step or set(step['units']) != {UNIT} or step.get('after')
            or any(row.get(k) != planned[k] for k in ('kind', 'dataset', 'datasets'))
            or planned['datasets'] or planned['stages'][0].get('after')):
        raise ValueError('Expected the independent MoleculeACE comparison in the source plan')

    # The worker checks the search setting for every Paper 3 command. This
    # comparison has no search dependencies and consumes no search results.
    if settings.get('experiments_search') is None:
        settings['experiments_search'] = 'pruned'
    reason = ledger.experiment_search_hold(settings)
    if reason:
        raise ValueError(reason)
    settings.update(worker_smoke=True, shared_cache=None, model_sweep={})
    settings['open'] = {key: key == 'paper3' for key in plan.GATED_STEPS}

    files = benchmark.sources(data)
    digests = {f.name: pair_checkpoints._file(f) for f in files}
    settings['moleculeace_check'] = digests
    count = sum(len(benchmark.read_source(f)[0]) for f in files)
    if count != 48714:
        raise ValueError(f'Expected 48,714 MoleculeACE measurements, found {count:,}')
    # Publish the ledger only after all files have been checked. An incomplete
    # copy has no settings or claimable work. Never link to the shared CSVs.
    root.mkdir(parents=True, exist_ok=False)
    folder = root / 'comparisons' / 'moleculeace_benchmark'
    folder.mkdir(parents=True)
    for path in files:
        target = folder / path.name
        with path.open('rb') as src, target.open('xb') as dst:
            shutil.copyfileobj(src, dst)
        if pair_checkpoints._file(target) != digests[path.name]:
            raise ValueError(f'Changed MoleculeACE input during copy of {path.name}')
    current = ledger.PapersLedger(root)
    current.init({NAME: planned}, settings, pointer=False)
    print(f'MoleculeACE | {len(files)} targets | {count:,} measurements | {root}')
    print('Isolated check only. No job submitted. Production settings unchanged.')
    return current


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--run', required=True, type=Path)
    parser.add_argument('--data-dir', required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        prepare(args.source, args.run, args.data_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
