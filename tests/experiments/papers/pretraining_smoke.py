"""Preview or prepare a private worker check from five fresh searches with exclusions.

This does not fit a model or start a worker. The new ledger retains all four
objectives and five outer folds. Production jobs and claims are never copied.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import ledger, plan, pretraining_files, pretraining_inputs, pretraining_ready
from experiments.papers import audit, pretraining_smoke_inputs, pretraining_smoke_views
from experiments.papers import pretraining_storage as storage
from experiments.papers import saved_search, search_inputs
from experiments.papers.check_antibody_views import _check_run


SEARCH = plan.REPS_EXCLUDED_SEARCH
STEP = pretraining_ready.STEP


def _source(source, task):
    if source.name == 'run_2026_11_03' or source.is_symlink():
        raise ValueError('Use the fresh production run for this check')
    reader = ledger.PapersLedger(source.resolve())
    reader.load()
    settings = _check_run(reader)
    if (settings.get('worker_smoke') or task not in plan.PRETRAINING_DATASETS
            or task not in reader.state['rows']):
        raise ValueError('Expected a production pretraining prediction task')
    required = STEP if plan.blueprint_search(settings) == SEARCH else plan.PRETRAINING_COMPARISON
    ledger.check_extension_caches(settings)
    row = reader.row(task)
    if row.get('claim') is not None or row.get('dataset') != task or row['kind'] != 'dataset':
        raise ValueError(f'Expected an unclaimed prediction task for {task}')
    for name, keys in (('reps', {'reps'}), (required, {plan.SEARCH_UNIT.format(fold=i) for i in range(5)})):
        step = reader.stage_of(row, name)
        if (not step or step['status'] != 'done' or set(step['units']) != keys
                or any(u['status'] != 'ok' for u in step['units'].values())):
            raise ValueError(f'Waiting for {len(keys)} completed {name} units on {task}')
    return reader


def _stamp(path):
    if not storage.file(path).is_file() or not path.stat().st_size:
        raise ValueError(f'Missing, empty or linked search input at {path}')
    return audit._search_stamp(path) if path.suffix == '.db' else audit._stamp(path)


def _scores(cache, namespace, record):
    """Use the worker's filenames. The worker checks exact input hashes at load time."""
    from kirby.find_best_hybrid import (DEFAULT_N_FOLDS, _baseline_cache_path, _cache_root_override,
                                        _fold_score_cache_path)

    grid = record['general']
    with _cache_root_override(cache):
        evaluators = set()
        for model in grid['models']:
            evaluators.update(ev for _, _, _, ev, _ in saved_search._order(grid, record['widths'], model))
            for name in record['view_order']:
                yield _baseline_cache_path(namespace, name, model, record['metric'],
                                           DEFAULT_N_FOLDS, record['seed'])
        for i in range(record['inner_folds']):
            for evaluator in sorted(evaluators):
                # Only the clean 16-digit fold hashes. A named noise condition
                # with the same evaluator and fold cannot fill a missing score.
                pattern = _fold_score_cache_path(namespace, 'alloc', i, evaluator, '[0-9a-f]' * 16)
                files = sorted(pattern.parent.glob(pattern.name))
                if not files:
                    raise ValueError(f'Missing inner allocation scores for {pattern}')
                yield from files


def _cache(settings):
    if plan.blueprint_search(settings) == SEARCH:
        return Path(ledger.search_cache(settings, SEARCH))
    return Path(settings['cache_dir']).parent


def _inventory(settings, task):
    cache = _cache(settings)
    files, records = {}, []
    for fold in range(5):
        if plan.blueprint_search(settings) != SEARCH:
            from experiments.papers import pretraining_searches as checks
            unit = plan.SEARCH_UNIT.format(fold=fold)
            base, report, _ = checks._location(cache, task, unit)
            chosen, grid, record, _, _ = checks.selected(cache, settings, task, fold)
            records.append(record)
            for path in (report, base / 'inputs.json'):
                files[path] = _stamp(path)
            data = json.loads(report.read_text())
            stores = [base / 'pruned'] + [base / kind / model / data['reduction']['id']
                                         for model, kind, _ in checks._grids(data['pruned'], data['reduction'])]
            for folder in stores:
                db = checks.full_budget._database(folder, task, 5, fold)
                files[db] = _stamp(db)
            if plan.blueprint_search(settings) == 'pruned':
                saved = checks.reduction_record.standard_search(
                    checks.full_budget._database(chosen, task, 5, fold), task, grid, verify_only=True)
                grid = dict(grid, internal_evaluators=sorted({s.values[2] for s in saved.scores}))
            for path in _scores(chosen, db.stem, dict(record, general=grid)):
                files[path] = _stamp(path)
            continue
        db, marker = search_inputs._paths(settings, task, SEARCH, fold)
        files[db], files[marker] = _stamp(db), _stamp(marker)
        record, _ = search_inputs._saved(settings, task, SEARCH, fold)
        pretraining_ready.inspect_fold(settings, task, fold)
        records.append(record)
        for path in _scores(cache, db.stem, record):
            files[path] = _stamp(path)
    for field in ('labels_sha256', 'groups_sha256', 'views_sha256', 'view_order', 'widths'):
        if any(r[field] != records[0][field] for r in records):
            raise ValueError(f'Different {field} across the five outer folds')
    for field in ('train_sha256', 'heldout_sha256'):
        if len({r[field] for r in records}) != 5:
            raise ValueError(f'Repeated {field} across the five outer folds')
    if any(_stamp(path) != stamp for path, stamp in files.items()):
        raise ValueError('Search inputs changed during verification')
    return {p.relative_to(cache): s for p, s in files.items()}


def _copy_file(source, dest, expected):
    """The new ledger remains absent until all copies have been checked."""
    if _stamp(source) != expected:
        raise ValueError(f'Search changed before copying {source}')
    storage.directory(dest.parent)
    digest = hashlib.sha256()
    with storage.open_file(source, 'rb') as inp, storage.open_file(dest, 'xb') as out:
        while block := inp.read(1024 * 1024):
            digest.update(block)
            out.write(block)
    if (_stamp(source) != expected or _stamp(dest)[2] != expected[2]
            or pretraining_inputs.digest(dest) != digest.hexdigest()):
        raise ValueError(f'Search changed during the copy of {source}')
    return digest.hexdigest()


def _copy_comparisons(src, dest, settings, task, files):
    """Rebuild the private reports because copied databases have different file revisions."""
    from experiments.papers import pretraining_searches as checks

    hashes = {}
    for fold in range(5):
        unit = plan.SEARCH_UNIT.format(fold=fold)
        base, output, _ = checks._location(dest, task, unit)
        prefix = base.relative_to(dest)
        original = json.loads((src / output.relative_to(dest)).read_text())
        old = original['reduction']['id']
        pending = []
        for path, stamp in files.items():
            if not path.is_relative_to(prefix):
                continue
            rel = path.relative_to(prefix)
            if rel.parts[0] in ('full', 'reduced'):
                pending.append((path, stamp))
            else:
                hashes[str(path)] = _copy_file(src / path, dest / path, stamp)
        reduction = checks.reduction_record.pretraining_fold_record(base / 'pruned', task, fold)
        new = reduction['id']
        for path, stamp in pending:
            kind, model, identifier, *tail = path.relative_to(prefix).parts
            if identifier != old:
                raise ValueError('Different pretraining search before copy')
            target = prefix / kind / model / new / Path(*tail)
            hashes[str(target)] = _copy_file(src / path, dest / target, stamp)
        report = checks._report(settings, base, task, fold, fit=False)
        for key in ('source_key', 'id'):
            original['reduction'][key] = reduction[key]
        for model, kind, _ in checks._grids(original['pruned'], reduction):
            original[kind][model]['db'] = report[kind][model]['db']
        if checks.full_check._json(report) != checks.full_check._json(original):
            raise ValueError('Copied scores differ from the original pretraining comparison')
        checks.full_check._save(dest, output, report)
        hashes[str(output.relative_to(dest))] = pretraining_inputs.digest(output)
        selected, _, _, _, _ = checks.selected(dest, settings, task, fold)
        (selected / 'rep_cache').symlink_to(Path(settings['cache_dir']) / 'rep_cache',
                                           target_is_directory=True)
    if set(hashes) != {str(p) for p in _inventory(settings, task)}:
        raise ValueError('Incomplete private pretraining comparison')
    return hashes


def _corpora(pt):
    """Keep the exact validated builds, including ChEMBL labels, across the copy."""
    records = {}
    for name in ('chembl_activity', 'rdkit_descriptors'):
        code = pretraining_inputs.CORPUS[name]
        if pt['molecule_lists'].get(code) is None:
            continue
        reason = pretraining_files.hold(pt, name, list_only=True)
        if reason:
            raise ValueError(f'{name} | {reason}')
        path = pretraining_inputs.molecule_path(pt, name)
        # manifest reuses the digests checked by hold for unchanged files.
        record = pretraining_inputs.manifest(path, name)
        encoded = json.dumps(record, sort_keys=True).encode()
        records[code] = dict(path=str(path), manifest_sha256=hashlib.sha256(encoded).hexdigest(),
                             molecules_sha256=record['molecules_sha256'])
        if name == 'chembl_activity':
            records[code]['activity_sha256'] = record['activity_sha256']
    return records


def _inputs(settings, objective, lists):
    pt = pretraining_files.normalized(settings['pretraining'])
    if lists is not None:
        if len(lists) != 2 or any(not str(p).strip() for p in lists):
            raise ValueError('Supply both molecule lists')
        for code, path in zip(pretraining_inputs.CORPORA, lists):
            original = pt['molecule_lists'].get(code)
            if original and Path(original).absolute() != Path(path).absolute():
                raise ValueError(f'Check the existing {code} molecule list')
            pt['molecule_lists'][code] = str(Path(path).absolute())
    for name in plan.PRETRAINING_OBJECTIVES if lists is not None else (objective,):
        reason = pretraining_files.hold(pt, name)
        if reason:
            raise ValueError(f'{name} | {reason}')
    settings['pretraining'] = pt
    return _corpora(pt)


def _view_records(settings, task):
    return pretraining_smoke_views._snapshot(
        Path(settings['cache_dir']), Path(settings['shared_cache']), task)


def recorded_source(settings, root, task):
    """Check the small source record even if its settings key was lost."""
    path = Path(root) / 'pretraining_source.json'
    if 'pretraining_check_sha256' not in settings:
        try:
            path.lstat()
        except FileNotFoundError:
            return None  # An ordinary ledger with its own searches.
    with storage.open_file(path, 'rb') as stream:
        record = stream.read(2 ** 20 + 1)
    if (len(record) > 2 ** 20 or settings.get('worker_smoke') is not True
            or hashlib.sha256(record).hexdigest() != settings.get('pretraining_check_sha256')):
        raise ValueError(f'Changed pretraining source record at {path}')
    data = json.loads(record)
    if (not isinstance(data, dict) or data.get('task') != task
            or Path(settings['cache_dir']) != Path(root) / 'cache'
            or data.get('unit') not in plan.pretraining_units(task, 5)):
        raise ValueError(f'Changed task inputs for {task}')
    if not isinstance(data.get('corpora'), dict) or not data['corpora']:
        raise ValueError(f'Missing pretraining molecule list records at {path}')
    return data


def verify_inputs(settings, root, task):
    """Verify both the selected molecule lists and the private copies before dispatch."""
    data = recorded_source(settings, root, task)
    if data is None:
        return
    if data.get('corpora') != _corpora(pretraining_files.normalized(settings['pretraining'])):
        raise ValueError(f'Changed pretraining molecule lists for {task}')
    pretraining_smoke_inputs.verify_files(settings, task, data['inputs'])
    cache = _cache(settings)
    files = _inventory(settings, task)
    hashes = data.get('sha256')
    if not isinstance(hashes, dict) or hashes.keys() != {str(p) for p in files}:
        raise ValueError(f'Incomplete copy of the saved search for {task}')
    # Use the worker's inventory, never filenames supplied by the source record.
    for relative in files:
        copied = cache / relative
        # Keep these many smaller files out of the molecule list digest cache.
        if pretraining_inputs.digest(copied) != hashes[str(relative)]:
            raise ValueError(f'Changed pretraining search copy at {copied}')
    if any(_stamp(cache / relative) != stamp for relative, stamp in files.items()):
        raise ValueError(f'Changed pretraining search copy during verification for {task}')


def prepare(source, run, task, unit, *, lists=None, write=False):
    if (not str(source).strip() or not str(run).strip()
            or task not in plan.PRETRAINING_DATASETS or unit not in plan.pretraining_units(task, 5)):
        raise ValueError('Name two folders, a pretraining prediction task and one planned unit')
    source, root = Path(source), Path(run).resolve()
    if root.name == 'run_2026_11_03' or Path(run).is_symlink():
        raise ValueError('Use a new private folder for the check')
    reader = _source(source, task)
    original = reader.settings(False)
    isolated = ledger._smoke_settings(reader.root, root)
    ledger.check_new_paths(root, isolated)
    if dict(isolated, cache_dir=original['cache_dir']) != original:
        raise ValueError('Production settings changed during the check')
    objective = plan.PRETRAINING_UNIT_RE.fullmatch(unit)[1]
    corpora = _inputs(isolated, objective, lists)
    audit._verify_views(reader, task)
    records = _view_records(original, task)
    raw, raw_size = pretraining_smoke_inputs.snapshot(original, task)
    files = _inventory(original, task)
    private = records[2]
    size = raw_size + sum(s[2] for s in files.values()) + sum(s[2] for s, _ in private.values())
    available = shutil.disk_usage(next(p for p in root.parents if p.is_dir())).free
    print(f'{task} | 5 verified outer folds | {len(files)} search files | '
          f'{len(private)} private views | {len(raw)} task files | {size / 2**20:.1f} MiB to copy | '
          f'{available / 2**30:.1f} GiB free before copying and training')
    if not write:
        print('Preview only. No folder created and no worker started.')
        return
    if available < size:
        raise ValueError('Insufficient free space for the task files, searches and private views')

    isolated['worker_smoke'] = True
    isolated['open'] = {key: key == plan.PRETRAINING_STEP for key in isolated['open']}
    # Avoid importing a different task file or a writable directory link from
    # the shared cache. Only the checked views can retain their original links.
    ledger._smoke_caches(dict(isolated, shared_cache=None), root, [], plan.SEARCHES)
    pretraining_smoke_views.copy_views(original, isolated, task)
    pretraining_smoke_inputs.copy_inputs(original, isolated, task, raw)
    src, dest = _cache(original), _cache(isolated)
    required = STEP if plan.blueprint_search(original) == SEARCH else plan.PRETRAINING_COMPARISON
    if required == STEP:
        hashes = {str(path): _copy_file(src / path, dest / path, stamp) for path, stamp in files.items()}
    else:
        hashes = _copy_comparisons(src, dest, isolated, task, files)
    latest = _source(reader.root, task)
    pretraining_smoke_inputs.verify_files(original, task, raw)
    if (latest.settings(False) != original or _view_records(original, task) != records
            or _inventory(original, task) != files):
        raise ValueError('Source settings or files changed during the copy')
    row = plan.build_row(task, settings=isolated)
    row['priority'] = reader.row(task)['priority']

    class Preview(audit.Snapshot):
        def settings(self, reload=True):
            return isolated

    checked = Preview(root)
    checked.state = dict(kind='papers', root=str(root), rows={task: row})
    for name in ('reps', required):
        step = checked.stage_of(row, name)
        step.update(status='done', ended=ledger.now())
        for item in step['units'].values():
            item.update(status='ok', ended=step['ended'])
    audit._verify_views(checked, task)
    step = checked.stage_of(row, plan.PRETRAINING_STEP)
    if unit not in checked.runnable_units(row, step, only_unit=unit):
        raise ValueError(f'The isolated ledger still holds {task} {unit}')
    record = json.dumps(dict(source=str(reader.root), task=task, unit=unit, inputs=raw, corpora=corpora,
                             sha256=hashes), indent=1).encode()
    with storage.open_file(root / 'pretraining_source.json', 'xb') as out:
        out.write(record)
    isolated['pretraining_check_sha256'] = hashlib.sha256(record).hexdigest()
    verify_inputs(isolated, root, task)
    ledger.PapersLedger(root).init({task: row}, isolated, pointer=False)
    print(f'Isolated worker check at {root}. No production change or fit.')
    print('The worker check allows 600 seconds. A timeout leaves the fit unverified.')
    print(shlex.join(['python3', 'tests/slurm_scripts/see_every_kind.py', 'pretraining',
                      '--run', str(root), '--dataset', task, '--unit', unit, '--unit-timeout', '600']))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True)
    parser.add_argument('--run', required=True)
    parser.add_argument('--dataset', choices=plan.PRETRAINING_DATASETS, required=True)
    parser.add_argument('--unit', required=True)
    parser.add_argument('--lists', nargs=2, metavar=('CHEMBL', 'CHEMBL_ZINC15'),
                        help='Explicit files for this isolated check if the production paths are unset')
    parser.add_argument('--prepare', action='store_true', help='Create the isolated ledger')
    args = parser.parse_args(argv)
    try:
        prepare(args.source, args.run, args.dataset, args.unit, lists=args.lists, write=args.prepare)
    except pretraining_ready.ERRORS as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
