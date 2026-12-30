"""Prepare the independent MoleculeACE comparison for the regular Papers worker."""
import argparse
import json
import os
import re
from tempfile import TemporaryDirectory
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
    expected = settings['moleculeace_check']
    if not isinstance(expected, dict):
        raise ValueError('Missing record of the verified MoleculeACE inputs')
    verify_private(directory, expected)


def source_hashes(directory):
    return {p.name: pair_checkpoints._file(p) for p in benchmark.sources(directory)}


def _appledouble(path, expected):
    """macOS writes binary metadata beside each copied target on external drives."""
    if (not path.name.startswith('._') or path.with_name(path.name[2:]) not in expected
            or path.is_symlink() or not path.is_file()):
        return False
    with path.open('rb') as stream:
        return stream.read(8) == bytes.fromhex('0005160700020000')


def private_files(directory):
    """Check the names without reading molecular data during job allocation."""
    if directory.parent.is_symlink() or directory.is_symlink() or not directory.is_dir():
        raise ValueError('Waiting for the 30 checked MoleculeACE files. Use paper3-start --moleculeace-check.')
    paths = benchmark.sources(directory)
    expected = set(paths)
    if {p for p in directory.glob('*.csv')
            if p.name != 'datasets.csv' and not _appledouble(p, expected)} != expected:
        raise ValueError(f'Unexpected CSV files in {directory}')
    for path in paths:
        if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1 or not path.stat().st_size:
            raise ValueError(f'Expected a private MoleculeACE file at {path}')
    return paths


def checked_sources(directory, expected=None):
    """Require evidence from the isolated check without reading all CSVs during allocation."""
    files = private_files(directory)
    marker = directory / '_checked_sources.json'
    if marker.is_symlink() or (marker.exists() and
            (not marker.is_file() or marker.stat().st_nlink != 1 or marker.stat().st_size > 65536)):
        raise ValueError(f'Expected a private MoleculeACE input record at {marker}')
    if marker.exists():
        record = json.loads(marker.read_text())
        if expected is not None and expected != record:
            raise ValueError(f'Different MoleculeACE input record at {marker}')
        expected = record
    if expected is None:
        raise ValueError('Waiting for the checked MoleculeACE input record. Use paper3-start --moleculeace-check.')
    if (not isinstance(expected, dict) or set(expected) != {p.name for p in files}
            or any(not isinstance(value, str) or not re.fullmatch('[0-9a-f]{64}', value)
                   for value in expected.values())):
        raise ValueError(f'Incomplete MoleculeACE input record at {directory}')
    return files, expected


def _verified_sources(directory, expected=None):
    files, checked = checked_sources(directory, expected)
    if {p.name: pair_checkpoints._file(p) for p in files} != checked:
        raise ValueError(f'MoleculeACE files differ from the checked inputs in {directory}')
    return files, checked


def verify_private(directory, expected=None):
    files, _ = _verified_sources(directory, expected)
    return files


def saved_progress(root, settings):
    """Count reusable targets without fitting, publishing a result or claiming work."""
    if settings.get('paper3_smoke') or settings.get('n_outer_folds') != 5:
        raise ValueError('Expected five training folds for the MoleculeACE comparison')
    directory = root / 'comparisons' / 'moleculeace_benchmark'
    files, checked = _verified_sources(directory, settings.get('moleculeace_check'))
    inputs = {p.stem: checked[p.name] for p in files}
    output = plan.result_file(root, 'paper3', NAME, UNIT)
    partial = Path(str(output) + '.partial.jsonl')
    fold_file = Path(str(output) + '.folds.jsonl')
    if partial.is_symlink() or (partial.exists() and
            (not partial.is_file() or partial.stat().st_nlink != 1)):
        raise ValueError(f'Expected a private MoleculeACE progress file at {partial}')
    saved = {}
    if partial.exists():
        from experiments.noise import cliff_rules as cr
        from experiments.opig_moleculeace_cliff_check import read_partial
        identity = dict(named_only=False, gap=cr.GAP_COMPARISON, per_fold=True, smoke=False)
        before = partial.stat()
        saved, _ = read_partial(partial, identity, inputs=inputs, folds=list(range(5)), count_only=True)
        after = partial.stat()
        if (before.st_ino, before.st_size, before.st_mtime_ns) != (
                after.st_ino, after.st_size, after.st_mtime_ns):
            raise ValueError('MoleculeACE progress changed during the check. Read the latest count.')
    count = len(saved)
    left = len(inputs) - count
    detail = f'{left} targets left' if left else 'final comparison still needs verification'
    if left and (fold_file.exists() or fold_file.is_symlink()):
        from collections import Counter
        from experiments.opig_moleculeace_cliff_check import FoldProgress
        progress = FoldProgress(fold_file, inputs)
        remaining = Counter(name for name, _ in progress.records if name not in saved)
        if remaining:
            totals = ', '.join(f'{name} {n}/5' for name, n in sorted(remaining.items()))
            detail += f' | saved folds on unfinished targets before checking splits | {totals}'
    return f'MoleculeACE | {count} of {len(inputs)} targets saved on all five training folds | {detail}'


def verified_comparison(isolated):
    """Reread the same five-fold result for the login report and the production preview."""
    from slurm_scripts.see_every_kind import paper_status

    settings = isolated.settings()
    check_plan(isolated, settings)
    result = plan.result_file(isolated.root, 'paper3', NAME, UNIT)
    if result.is_symlink() or (result.exists() and
                               (not result.is_file() or result.stat().st_nlink != 1)):
        raise ValueError('Expected a private MoleculeACE result file')
    status, detail = paper_status(isolated, NAME, 'paper3', UNIT)
    if status != 'FINISHED':
        raise ValueError(f'Finish the five-fold MoleculeACE check first. {status} {detail}')
    return settings['moleculeace_check']


def checked_inputs(current, check):
    """Only the thirty input files can pass from an isolated check to production."""
    check = Path(check)
    if check.is_symlink() or check.resolve().is_relative_to(current.root.resolve()):
        raise ValueError('Use the separate MoleculeACE check outside the production run')
    from slurm_scripts.see_every_kind import papers_ledger

    isolated = papers_ledger(check)
    expected = verified_comparison(isolated)
    origin = isolated.root / 'comparisons' / 'moleculeace_benchmark'
    destination = current.root / 'comparisons' / 'moleculeace_benchmark'
    if destination.parent.is_symlink() or destination.is_symlink():
        raise ValueError('Expected private production folders for MoleculeACE')
    if destination.exists():
        verify_private(destination, expected)
    return origin, expected


def copy_inputs(current, origin, expected):
    """Publish verified CSVs together. Never copy a score or replace existing inputs."""
    row = current.row(NAME)
    step = current.stage_of(row, 'paper3')
    directory = current.root / 'comparisons' / 'moleculeace_benchmark'
    if directory.parent.is_symlink() or directory.is_symlink():
        raise ValueError('Expected private production folders for MoleculeACE')
    marker = directory / '_checked_sources.json'
    if directory.exists():
        verify_private(directory, expected)
        if marker.exists():
            return
    if row.get('claim') or step['units'][UNIT]['status'] != 'pending' or step['units'][UNIT]['attempts']:
        raise ValueError('Check earlier MoleculeACE work before adding inputs')
    if directory.exists():
        # An older copy can be used only after the completed check verifies every file.
        # Publish the record under the ledger lock without replacing any supplied CSV.
        from experiments.papers.representation_cache import _write_record
        _write_record(marker, json.dumps(expected, sort_keys=True).encode())
        return
    directory.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix='.moleculeace_') as tmp:
        pending = Path(tmp) / directory.name
        pending.mkdir()
        for path in private_files(origin):
            shutil.copyfile(path, pending / path.name)
        (pending / '_checked_sources.json').write_text(json.dumps(expected, sort_keys=True))
        verify_private(pending, expected)
        if directory.exists() or directory.is_symlink():
            raise ValueError('Production MoleculeACE files changed during the copy')
        os.rename(pending, directory)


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
