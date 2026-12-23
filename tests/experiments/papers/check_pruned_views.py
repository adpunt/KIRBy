"""Prepare an isolated pruned search using completed antibody views."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import ledger, plan, pretraining_smoke_views, search_start
from experiments.papers import representation_cache as views
from experiments.papers.check_antibody_views import _check_run


def _source(source, task):
    current = ledger.PapersLedger(source)
    current.load()
    settings = _check_run(current)
    row = current.state['rows'].get(task)
    if (source.name == 'run_2026_11_03' or settings.get('worker_smoke')
            or not row or row.get('kind') != 'dataset' or row.get('dataset') != task
            or row.get('claim') or task in (settings.get('future_work') or [])):
        raise ValueError('Use an unclaimed antibody task in the new production run')
    step = current.stage_of(row, 'reps')
    if (not step or step['status'] != 'done' or set(step['units']) != {'reps'}
            or step['units']['reps']['status'] != 'ok'):
        raise ValueError(f'Waiting for a completed view build for {task}')
    why = (ledger.search_settings_hold(settings, 'pruned') or search_start.pending(task)
           or plan.model_sweep.selection_hold(current, task, settings))
    if why or settings.get('aug_conditions') != ['none']:
        raise ValueError(why or 'Check the augmentation settings in the source run')
    ledger.check_extension_caches(settings)
    return settings, step, row['priority']


def prepare(source, root, task):
    from kirby.representations.mutation import MUTATION_REPS

    if task not in plan.PAPER2_DATASETS or plan.dataset_info(task)[0] != 'antibody':
        raise ValueError('Select a registered antibody prediction task')
    names = views.required_views(task)
    if set(names).intersection({views.ENTROPY_VIEW, *MUTATION_REPS, *views.COMPONENT_VIEWS}):
        raise ValueError('Use the ordinary worker check for views requiring additional inputs')
    if source.is_symlink() or root.is_symlink():
        raise ValueError('Use separate private folders for the source and check')
    source, root = source.resolve(strict=True), root.resolve()
    original, step, priority = _source(source, task)
    settings = ledger._smoke_settings(source, root)
    ledger.check_new_paths(root, settings)
    if dict(settings, cache_dir=original['cache_dir']) != original:
        raise ValueError('Source settings changed before copying views')

    settings['worker_smoke'] = True
    settings['open'] = {key: key == 'search_pruned' for key in settings['open']}
    row = plan.build_row(task, settings=settings)
    row['priority'] = priority
    # Leave the view directory empty for the verified copies. The regular
    # reps unit will check the samples and values before any search can run.
    ledger._smoke_caches(settings, root, [], plan.SEARCHES)
    pretraining_smoke_views._copy_verified_views(original, settings, task)
    if _source(source, task) != (original, step, priority):
        raise ValueError('Source settings or view build changed during the copy')
    ledger.PapersLedger(root).init({task: row}, settings, pointer=False)
    print(f'{task} | {len(names)} views | isolated run {root}')
    print('Check the views with the reps unit before the pruned search. No job submitted.')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--dataset', required=True)
    args = parser.parse_args(argv)
    try:
        prepare(args.source, args.run, args.dataset)
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
