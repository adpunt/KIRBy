"""Inspect saved pruning scores after a time limit without running the search."""
import io
import pickle
import pickletools

from experiments.papers import audit, full_check, full_search_audit, saved_search


class _SkipBlueprint:
    """Ignore the saved model instructions. Only configuration keys and scores are needed."""
    __slots__ = ()

    def __setstate__(self, state):
        pass


class _Scores(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) == ('kirby.find_best_hybrid', 'Blueprint'):
            return _SkipBlueprint
        raise ValueError(f'Unexpected saved object {module}.{name}')


def _read(path):
    # The normal restart reader can discard a stale file. Reporting must leave it alone.
    if path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
        raise ValueError(f'Check pruning file {path}')
    before = audit._stamp(path)
    raw = path.read_bytes()
    if before != audit._stamp(path):
        raise ValueError(f'Pruning file changed during the check at {path}')
    try:
        for code, _, position in pickletools.genops(raw):
            if code.name in {'EXT1', 'EXT2', 'EXT4', 'REDUCE', 'INST', 'OBJ', 'PERSID', 'BINPERSID'}:
                raise ValueError(f'Unexpected instruction {code.name}')
        if position + 1 != len(raw):
            raise ValueError('Trailing data')
        value = _Scores(io.BytesIO(raw)).load()
    except (pickle.UnpicklingError, ValueError, TypeError, EOFError, IndexError, OverflowError,
            AttributeError) as exc:
        raise ValueError(f'Cannot read pruning scores at {path}. {exc}') from exc
    if not isinstance(value, dict) or not isinstance(value.get('payload'), dict):
        raise ValueError(f'Missing pruning scores at {path}')
    return value


def _count(path, db, inputs, tier, objective, method, grid):
    record = _read(path)
    expected = dict(kind='search', dataset_name=db.stem, tier=tier, aug_strategy=method,
                    objective=objective, condition_suffix=inputs['condition'],
                    labels_hash=int(inputs['labels_hash']), groups_hash=int(inputs['groups_hash']),
                    n_folds=inputs['inner_folds'], seed=inputs['seed'],
                    rep_names=tuple(sorted(inputs['widths'])), budgets=tuple(grid['budgets']))
    meta = record.get('_cache_meta')
    if not isinstance(meta, dict) or any(k not in meta or meta[k] != v for k, v in expected.items()):
        raise ValueError(f'Check pruning inputs at {path}')
    allowed = {('all', a, b, i, model, e, n)
               for model in grid['models']
               for a, b, i, e, n in saved_search._order(grid, inputs['widths'], model)}
    entries = record['payload'].get('fold0_results')
    if not isinstance(entries, list):
        raise ValueError(f'Check pruning scores at {path}')
    from kirby.find_best_hybrid import _valid_pruning_score
    vote = meta.get('pruning_vote_folds')
    if vote is not None and (type(vote) is not int or vote < 1):
        raise ValueError(f'Invalid number of pruning folds at {path}')
    seen = set()
    for key, result in entries:
        scores = result.get('fold_scores') if isinstance(result, dict) else None
        # Older input records can omit the schedule. Report only what is
        # present. The search checks its own schedule before reusing scores.
        n = min(vote, inputs['inner_folds']) if vote else (
            len(scores) if isinstance(scores, list) else 0)
        if (key not in allowed or key in seen or not _valid_pruning_score(result, n)):
            raise ValueError(f'Check pruning configurations and scores at {path}')
        seen.add(key)
    return len(seen), len(allowed)


def counts(db, inputs, method, *, general_only=False):
    """Count saved first-fold scores separately from scores over all inner folds."""
    searches = full_search_audit._searches(inputs['task'], grids=(inputs['general'], inputs['distance']))
    for (tier, objective), (name, _, grid) in searches.items():
        if general_only and name != 'general':
            continue
        report = audit._pruning_path(db, tier, inputs['condition'], method)
        path = report.with_name(report.name.removesuffix('.pruning.json') + '.ckpt.pkl')
        full_check._plain(db.parent.parent, path)
        if not path.exists():
            continue
        saved, possible = _count(path, db, inputs, tier, objective, method, grid)
        yield f'{name} pruning scores saved for {saved} of {possible} initial configurations'
