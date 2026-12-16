"""Replay selection on saved scores. Cross-validation training rows overlap,
so withholding a score does not give an independent test set.
"""
import ast
from dataclasses import replace
from statistics import fmean

from experiments.framework.compare_reduction_rules import calibrated


def selected_singles(ref, held, matched):
    """Choose one view per model using the other folds, breaking ties by name.

    Pass matched_folds() output. Omit a model if any view is missing.
    """
    required = dict(ast.literal_eval(ref.identity['rep_pool']))
    selected = {}
    for model, views in matched.items():
        if views and views.keys() == required.keys():
            def key(name):
                folds = views[name]
                return -ref.direction * fmean(folds[:held] + folds[held + 1:]), name
            selected[model] = float(views[min(views, key=key)][held])
    return selected


def selected_scores(ref, held, lists, grid, single):
    """Select on all other folds, then report each choice's score on held.

    Pass a complete historical search, lists determined without the held
    scores, and held single view scores by model. Choose across all budgets.
    Exact ties use the calibrated replay order (budget, evaluator, allocation,
    importance, then representation count in grid order). The reduced search
    includes every combination allowed by its lists, even if pruning removed it.
    """
    if not ref.scores or not 0 <= held < len(ref.scores[0].folds):
        raise ValueError('invalid held fold')
    original = {}
    training = []
    for s in ref.scores:
        if len(s.folds) != len(ref.scores[0].folds):
            raise ValueError('inconsistent fold counts')
        key = s.group, s.values
        if key in original:
            raise ValueError(f'duplicate configuration {key}')
        original[key] = s
        folds = s.folds[:held] + s.folds[held + 1:]
        training.append(replace(s, folds=folds, mean=fmean(folds)))
    pruned = calibrated(replace(ref, scores=training), grid)
    reduced = [s for s in training if s.inside(lists)]
    direction = ref.direction

    def order(s):
        imp, alloc, evaluator, count = s.values
        return (-direction * s.mean, s.budget, evaluator, alloc, imp,
                grid['rep_counts'].index(count))

    result = {}
    for model in grid['models']:
        result[model] = {'single': single.get(model)}
        for name, scores in [('full', training), ('pruned', pruned.scores), ('reduced', reduced)]:
            choice = min((s for s in scores if s.model == model), key=order, default=None)
            if choice is None:
                raise ValueError(f'no {name} configurations for {model}')
            result[model][name] = float(original[choice.group, choice.values].folds[held])
    return result
