"""Use the verified full search at the budget selected for each model and fold."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from typing import NamedTuple


SETTING = 'use_full_winners'
FIELD = 'full_winners_sha256'


def enabled(settings):
    value = settings.get(SETTING, False)
    if type(value) is not bool:
        raise ValueError(f'Expected true or false for {SETTING}')
    if value and settings.get('experiments_search') != 'pruned':
        raise ValueError('Full winners require the budget selected by pruning')
    return value


def prediction_source(settings):
    """Describe the saved source without inferring a choice from an open comparison."""
    if enabled(settings):
        return ('Check prediction source | This run explicitly uses Full at the budget chosen by Pruned. '
                'Both papers call for Pruned and Reduced. Keep earlier results separate.')
    source = settings.get('experiments_search')
    if source != 'pruned':
        return f'Check prediction source | {source or "unset"} | Both papers call for Pruned and Reduced.'
    return ('Both papers | Best hybrid from Pruned, or from Reduced when the experiment '
            'requires a new search. Full is a comparison only.')


class Comparison(NamedTuple):
    model: str
    budget: int
    db: Path
    stamp: tuple
    report: Path
    revision: tuple
    digest: str


def unchanged(comparisons):
    from experiments.papers import audit

    for entry in comparisons:
        if (entry.db.is_symlink() or entry.report.is_symlink()
                or audit._search_stamp(entry.db) != entry.stamp
                or audit._stamp(entry.report) != entry.revision):
            raise ValueError(f'Full search changed while reading {entry.report}')


def comparisons(root, settings, task, fold, *, verify=False):
    """Check the reports when claiming work. Verify all scores before loading a blueprint."""
    from experiments.papers import audit, full_check, plan

    root = Path(root).resolve()
    entries = []
    for unit in plan.full_check_units(task, settings['n_outer_folds']):
        model, index = full_check._unit(task, unit)
        if index != fold:
            continue
        path = plan.result_file(root, plan.FULL_CHECK_STEP, task, unit)
        if not path.is_file():
            raise ValueError(f'Waiting for the full search on {task}, {model}, fold {fold}')
        revision = audit._stamp(path)
        data = full_check.existing(root, settings, task, unit)
        if data is None or data['full_gain'] < 0:
            raise ValueError(f'Check the full score against the pruned score for {task} {unit}')
        db = Path(data['db'])
        stamp = audit._search_stamp(db)
        digest = hashlib.sha256(full_check._json([
            task, unit, data['budget'], data['source']['source_sha256'], data['scores_sha256']
        ]).encode()).hexdigest()
        entry = Comparison(model, data['budget'], db, stamp, path, revision, digest)
        if verify:
            _verified(root, json.dumps(settings, sort_keys=True), task, unit, entry)
        entries.append(entry)
    if not entries:
        raise ValueError(f'No full comparisons planned for {task} fold {fold}')
    unchanged(entries)
    return tuple(entries)


@lru_cache(maxsize=512)
def _verified(root, encoded, task, unit, entry):
    from experiments.papers import full_check

    full_check.validate(root, json.loads(encoded), task, unit, json.loads(entry.report.read_text()))
    unchanged([entry])


def identity(settings, task):
    """Keep results from different sets of full scores separate, including on resume."""
    root = Path(settings['cache_dir']).parent
    folds = [0] if settings.get('paper3_smoke') else range(settings['n_outer_folds'])
    keys = [entry.digest for fold in folds
            for entry in comparisons(root, settings, task, fold)]
    return hashlib.sha256(json.dumps(keys).encode()).hexdigest()
