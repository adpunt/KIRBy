"""Preview or save explicitly requested C33 comparisons while both papers stay closed."""
import hashlib
import json


def arguments(parser):
    parser.add_argument('--task', action='extend', nargs='+', required=True,
                        help='name each prediction task with the same decision')
    parser.add_argument('--folds', action='extend', type=int, nargs='+', required=True,
                        help='outer folds approved for C33, in plan order')
    parser.add_argument('--add-folds', action='extend', type=int, nargs='+',
                        help='explicitly add 3 4 to a named C33 comparison planned for 0 1 2')
    parser.add_argument('--settings-from', required=True, choices=('training_fold',),
                        help='use the Pruned settings of each training fold separately')
    parser.add_argument('--augmentation', action='extend', required=True, nargs='+', choices=('none',),
                        help='C33 uses original views. The Pruned searches stay unchanged.')
    parser.add_argument('--apply', metavar='PREVIEW_ID',
                        help='save only the named comparisons after checking the preview')


def _describe(settings, tasks):
    from experiments.papers import budget_schedule, main_augmentation

    choices = budget_schedule.decisions(settings)
    for task in tasks:
        folds = choices[task]['folds']
        methods = main_augmentation.methods(settings, task)
        pruned = ', '.join('original' if m == 'none' else m for m in methods)
        print(f'{task} | Pruned {pruned} | C33 original | outer folds {", ".join(map(str, folds))}')
        if 'planned_folds' in choices[task]:
            print(f'{task} | Add C33 folds 3 and 4 to folds 0, 1 and 2. The smallest training set '
                  'across all five determines the sample-based feature counts, including on folds 0 to 2.')
        missing = sorted(set(range(settings['n_outer_folds'])) - set(folds))
        if missing:
            print(f'{task} | Predictions needing all five C33 folds would wait for folds '
                  + ', '.join(map(str, missing)))
    print('C33 can start after the required Pruned searches on each named task. '
          'Each fold uses its own training samples to choose settings.')
    print('Every eligible C33 budget can win by inner validation against Pruned '
          'on the same training fold. Both papers stay closed to other new work.')


def start(root, args):
    """Bind the review to this run, the saved settings and the explicit choices.

    Pruned searches can progress between preview and confirmation. Repeat the plan
    and prior-attempt checks under the worker lock before changing the settings.
    """
    from experiments.papers import budget_schedule, ledger, paper_start
    from experiments.papers.master_run import _unique

    if len(args.task) != len(set(args.task)):
        raise ValueError('Name each C33 task once')
    choices = {task: dict(folds=args.folds, settings_from=args.settings_from,
                          c33_augmentation=args.augmentation) for task in args.task}
    if args.add_folds is not None:
        for entry in choices.values():
            entry.update(planned_folds=args.folds, folds=[*args.folds, *args.add_folds])
    current = ledger.PapersLedger(root)
    path = current.root / ledger.SETTINGS_NAME
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError('Expected a separate settings file')
    before = path.read_bytes()
    settings = json.loads(before, object_pairs_hook=_unique)
    if not isinstance(settings, dict) or current.load().get('kind') != 'papers':
        raise ValueError('Expected a Papers run and its settings')
    current._settings = settings
    proposed = budget_schedule.proposal(current, choices=choices)
    _describe(proposed, args.task)
    if settings == proposed:
        print('The named C33 comparisons are already selected. No changes or submissions.')
        return
    review = [str(current.root.resolve()), hashlib.sha256(before).hexdigest(), choices]
    token = hashlib.sha256(json.dumps(review, sort_keys=True).encode()).hexdigest()[:20]
    if args.apply is None:
        print(f'Preview only | --apply {token} | no settings changed or jobs submitted.')
        return
    if args.apply != token:
        raise ValueError('The run, settings or C33 choices differ. Preview again.')
    with current.locked(write=False):
        if (current.state.get('kind') != 'papers' or path.read_bytes() != before
                or budget_schedule.proposal(current, choices=choices) != proposed):
            raise ValueError('The plan or settings changed. Preview again.')
        paper_start.store_settings(path, proposed, before)
    print('Saved the named C33 comparisons. Eligible workers can take them. No jobs submitted.')
