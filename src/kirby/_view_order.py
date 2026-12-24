"""Select the highest scoring views without treating an undefined score as a tie."""
from math import isfinite


def ranked(names, scores, *, by_name=False):
    """Keep the existing tie order. Undefined scores come after all finite scores."""
    def value(name):
        score = scores.get(name)
        return score if score is not None and isfinite(score) else float('-inf')

    return sorted(sorted(names) if by_name else names, key=value, reverse=True)


def changed_selections(names, scores, counts):
    """Compare sets because the hybrid receives the selected views in input order."""
    names = tuple(names)
    if not scores or all(scores.get(k) is not None and isfinite(scores[k]) for k in names):
        return {}
    # Older fits could not compare None with a numeric score.
    before = sorted(names, key=lambda k: scores[k] if scores.get(k) is not None
                    else float('-inf'), reverse=True)
    after = ranked(names, scores)
    return {n: (tuple(before[:n]), tuple(after[:n])) for n in counts
            if n and n < len(names) and set(before[:n]) != set(after[:n])}


def changes(rep_sets, evaluators, counts, folds, cache, metric, *,
            fold_reps=None, geometry_key=None):
    """Only flag a saved fit if the change can alter the selected views."""
    affected = {}
    if not any(counts):
        return affected
    for i in range(folds):
        for ev in evaluators:
            scores = cache.get((i, ev, metric)) if metric else None
            if scores is None:
                scores = cache.get((i, ev))
            if not scores and geometry_key is not None:
                scores = cache.get((i, geometry_key))
            for name, reps in rep_sets.items():
                names = dict.fromkeys(reps)
                if fold_reps:
                    names.update(dict.fromkeys(fold_reps.get(i, {})))
                for n, (_, chosen) in changed_selections(names, scores, counts).items():
                    affected.setdefault((name, ev, n), {})[i] = tuple(sorted(chosen))
    return affected


def check(blueprint, expected, context):
    """Require the corrected view selection when older scores could disagree."""
    if getattr(blueprint, '_corrected_view_sets', None) != expected:
        raise ValueError(f'{context} has scores from a different selection of views. '
                         'Check the views with undefined scores before reusing these fits.')


def resume(saved, affected):
    """Replay pruning when a saved vote could have used different views."""
    previous = saved.get('corrected_view_sets', {})
    if previous == affected:
        return saved

    def unchanged(key):
        lookup = key[0], key[5], key[6]
        return previous.get(lookup) == affected.get(lookup)

    return {'fold0_done': False,
            'fold0_results': [(k, r) for k, r in saved.get('fold0_results', ()) if unchanged(k)]}
