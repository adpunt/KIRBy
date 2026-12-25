"""Read saved work after Slurm confirms a time limit. Never claim or retry work."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import (audit, full_budget, full_check, job_status, ledger, main_augmentation,
                                 plan, pretraining_searches, representation_cache, search_inputs)


def pruned_counts(path, inputs, method):
    """Count recorded predictive and distance scores separately from pruning votes.

    These counts are evidence of progress only. The winning settings still
    require the completed search, including the pruning records.
    """
    if not path.exists():
        return 'no pruned database yet'
    before = audit._search_stamp(path)
    counts = Counter()
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro&immutable=1', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        db.execute('PRAGMA query_only=ON')
        for item in db.execute("""SELECT tier,objective,model,aug_strategy,labels_hash,groups_hash,
                metric,ranking_metric,score_mean,score_std,fold_scores_json,budget,n_features,metrics_json,
                length(blueprint) AS has_blueprint
                FROM results WHERE rep_subset='all'"""):
            if (item['aug_strategy'] != method
                    or any(item[k] != inputs[k] for k in ('labels_hash', 'groups_hash'))):
                raise ValueError(f'Changed method, labels or groups at {path}')
            if full_budget.audit._scores(item, item['metric']) != inputs['inner_folds']:
                raise ValueError(f'Changed number of training folds at {path}')
            counts[item['tier'], item['objective'], item['model']] += 1
    if before != audit._search_stamp(path):
        raise ValueError(f'Database changed during the check at {path}')
    detail = ', '.join(f'{t} {o} {m} {n}' for (t, o, m), n in sorted(counts.items()))
    return f'{sum(counts.values())} recorded scores' + (f' ({detail})' if detail else '')


def search_progress(db, inputs, method, *, general_only=False):
    from experiments.papers import pruning_progress

    scores = pruned_counts(db, inputs, method)
    partial = list(pruning_progress.counts(db, inputs, method, general_only=general_only))
    if not partial:
        return scores
    return ' | '.join([scores, *partial, 'The next job checks which pruning scores it can reuse.'])


def comparison_counts(base, task, fold, source, reduction):
    """Only the matching reduced list can name the full and reduced comparison files."""
    for model, kind, grid in pretraining_searches._grids(source, reduction):
        dest = base / kind / model / reduction['id']
        full_check._plain(base, dest)
        db = full_budget._database(dest, task, 5, fold)
        if db.exists():
            saved, total = full_budget._read(db, task, model, source, grid, partial=True)
        else:
            saved = 0
            total = sum(1 for _ in full_budget.saved_search._order(grid, source['widths'], model))
        yield f'{model} {kind} {saved}/{total} checked, {total - saved} left'


def pretraining(root, settings, task, key):
    base, _, fold = pretraining_searches._location(root, task, key)
    db = full_budget._database(base / 'pruned', task, 5, fold)
    path = base / 'inputs.json'
    full_check._plain(base, path)
    if not path.exists() and not search_inputs._unrecorded_work(db):
        return 'no search file yet'
    if path.stat().st_size > 2 ** 20:
        raise ValueError(f'Unexpected input record size at {path}')
    inputs = json.loads(path.read_text())
    pretraining_searches._inputs(settings, task, fold, inputs, path)
    count = search_progress(db, inputs, 'none', general_only=True)
    if not any((base / kind).exists() for kind in ('full', 'reduced')):
        return f'{count} | no full or reduced comparison file yet'
    source, reduction = pretraining_searches._comparison_source(settings, base, task, fold)
    return ' | '.join([count, *comparison_counts(base, task, fold, source, reduction)])


def sequences(root, task):
    from experiments.papers import check_antibody_views
    from kirby.representations.protein import _cached_papers_3di, _seq_hash

    cache = root / 'cache'
    folder = cache / 'prostt5_3di'
    full_check._plain(root, folder)
    heavy, light = check_antibody_views._sequences(task, cache)
    if not len(heavy) or len(heavy) != len(light):
        raise ValueError(f'Check the antibody sequences for {task}')
    seen = {}
    for value in (*heavy, *light):
        sequence = value.upper().strip()
        if sequence:
            digest = _seq_hash(sequence)
            if seen.setdefault(digest, sequence) != sequence:
                raise ValueError(f'Different sequences share a ProstT5 key for {task}')
    saved = sum(_cached_papers_3di(folder / f'checked_v2_{digest}.3di', sequence) is not None
                for digest, sequence in seen.items())
    return f'ProstT5 {saved}/{len(seen)} unique sequences verified, {len(seen) - saved} left'


def comparison_progress(root, settings, task, step, key):
    """Recover the exact comparison directory from the verified pruned scores."""
    if step == plan.FULL_CHECK_STEP:
        model, fold, budget, source, cache = full_check._request(root, settings, task, key, verify=True)
        grid = full_budget._check(task, fold, model, budget, source, 5)
    else:
        from experiments.papers import reduced_check
        current = audit.Snapshot(root)
        current.load()
        if current.settings() != settings:
            raise ValueError('Settings changed while checking reduced scores')
        model, fold, source, _, grid, cache = reduced_check.request(current, task, key, verify_only=True)
    db = full_budget._database(cache, task, 5, fold)
    if db.exists():
        saved, total = full_budget._read(db, task, model, source, grid, partial=True)
    else:
        saved = 0
        total = len(full_budget._methods(source, task)) * sum(
            1 for _ in full_budget.saved_search._order(grid, source['widths'], model))
    return f'{saved}/{total} comparison scores checked, {total - saved} left'


def saved_work(root, settings, task, step, key):
    if step == 'paper3' and key == 'opig_moleculeace_cliff_check':
        from experiments.papers import moleculeace_check
        if task == moleculeace_check.NAME:
            return moleculeace_check.saved_progress(root, settings)
    if task not in plan.PAPER2_DATASETS:
        return 'check the calculation log'
    if step == 'reps':
        folder = root / 'cache' / 'rep_cache' / representation_cache.folder_name(task)
        full_check._plain(root, folder)
        names = representation_cache.required_views(task)
        found = [name for name in names if representation_cache.view_present(folder, name)]
        count = f'{len(found)}/{len(names)} view files present'
        if task.startswith('flab_') and any(k in names and k not in found for k in ('saprot', 'saprot_cdr')):
            count += ' | ' + sequences(root, task)
        return count
    if step == plan.PRETRAINING_COMPARISON:
        return pretraining(root, settings, task, key)
    if step in (plan.FULL_CHECK_STEP, plan.REDUCED_STEP):
        return comparison_progress(root, settings, task, step, key)
    if step in ('search_pruned', 'search_fast'):
        search = step.removeprefix('search_')
        fold, method = main_augmentation.parse(settings, task, step, key)
        inputs, _ = search_inputs._saved(settings, task, search, fold, method)
        if inputs is None:
            return 'no search input record yet'
        db, _ = search_inputs._paths(settings, task, search, fold, method)
        full_check._plain(root, db)
        if search == 'fast':
            return pruned_counts(db, inputs, method) if db.exists() else 'no fast database yet'
        return search_progress(db, inputs, method)
    return 'check the calculation log'


def report(root):
    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    if (current.state.get('kind') != 'papers' or current.state['root'] != str(root)
            or Path(settings['cache_dir']) != root / 'cache' or (root / 'cache').is_symlink()):
        raise ValueError('Use the Papers run with its private cache')
    count = issues = 0
    for _, step, task, key, unit, status, *_ in job_status._checked_claims(current.state):
        if status == 'unconfirmed':
            print(f'Check | {task} {step} {key} | Slurm did not confirm this job. No files checked.')
            issues += 1
        if status != 'timeout':
            continue
        count += 1
        job = unit['job'].split(':')[1]
        title = f'{job} | {task} {step} {key}'
        label = 'Saved'
        try:
            note = saved_work(root, settings, task, step, key)
        except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, RecursionError) as exc:
            label, note = 'Check', str(exc)
        # A new job may have resumed work before the read was finished.
        current.load()
        if (current.stage_of(current.row(task), step)['units'][key] != unit
                or current.settings() != settings):
            label, note = 'Changed', 'attempt or settings changed during check, read the new status'
        print(f'{label} | {title} | {note}', flush=True)
        issues += int(label == 'Check')
    print(f'{count} confirmed timeouts in the saved running entries. No attempts changed or jobs submitted.')
    return int(issues != 0)


if __name__ == '__main__':
    from slurm_scripts.papers_early_checks import session
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    args = parser.parse_args()
    session()
    sys.exit(report(args.run.resolve(strict=True)))
