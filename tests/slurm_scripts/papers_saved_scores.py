"""Read saved Pruned results, keeping the method and training fold on every score."""
import argparse
import csv
from contextlib import redirect_stdout
from datetime import datetime
import json
from pathlib import Path
import tempfile

from experiments.papers import audit, budget_folds, ledger, main_augmentation as aug
from experiments.papers import pruned_features, pruned_winners, search_inputs, search_report

# The last ARC check of all recorded scores. Only the terminal display uses this
# date. Older results are checked and included in both files on every invocation.
LAST_CHECK = datetime(2026, 12, 30, 16, 14, 53)
STEP = 'search_pruned'


def _finished(current, cfg):
    """Take one snapshot. Running claims, including timeouts, cannot supply scores."""
    state = current.load()
    if state['kind'] != 'papers' or state['root'] != str(current.root):
        raise ValueError('Check the Papers run location')
    groups = {}
    for task, entry in state['rows'].items():
        if entry['kind'] != 'dataset':
            continue
        steps = [s for s in entry['stages'] if s['name'] == STEP]
        if len(steps) != 1 or entry['dataset'] != task:
            raise ValueError(f'Check the Pruned plan for {task}')
        items = steps[0]['units']
        if set(items) != set(aug.keys(cfg, task, range(cfg['n_outer_folds']))):
            raise ValueError(f'Check the planned methods and folds for {task}')
        for key, item in items.items():
            if item['status'] == 'ok':
                fold, method = aug.parse(cfg, task, STEP, key)
                groups.setdefault((task, fold), {})[method] = item
    return groups


def _stamp(root, cfg, task, fold, method):
    db, inputs = search_inputs._paths(cfg, task, 'pruned', fold, method)
    winners = pruned_winners._file(root, task, fold, method)
    return (audit._search_stamp(db), audit._stamp(inputs), audit._stamp(winners),
            audit.pruning_revisions(db, task, method))


def _check(current, cfg, task, fold, method, item):
    marker = _stamp(current.root, cfg, task, fold, method)
    f, m, source = search_report._verified_method(current, cfg, task, aug.key(fold, method))
    if (f, m, source['task'], source['fold']) != (fold, method, task, fold):
        raise ValueError('Wrong task, fold or method')
    db = pruned_winners._database(cfg, task, fold, method)
    costs = list(budget_folds._costs(db, source, item.get('seconds'), method=method))
    if marker != _stamp(current.root, cfg, task, fold, method):
        raise ValueError('Pruned result changed during verification')
    return source, costs, marker


def _best(source):
    scores = budget_folds._fold_scores(source)
    choose = min if source['lower_is_better'] else max
    score = choose(scores.values())
    budgets = [n for n, s in scores.items() if s == score]
    if 2000 not in budgets:
        outcome = 'smaller'
    elif len(budgets) > 1:
        outcome = 'tied'
    else:
        outcome = 'outright'
    return score, outcome


def _summary(source, costs, method, item):
    """Keep exact ties across models and budgets. Widths are means rounded down."""
    label = 'original' if method == 'none' else method
    best, outcome = _best(source)
    by_model = {}
    for row in costs:
        result = source['models'][row['model']]
        if row['budget'] in result['top_budgets']:
            by_model.setdefault(row['model'], []).append(dict(
                requested=row['budget'], min_width=row['min_features'], max_width=row['max_features']))
    models = {model: dict(score=data['score'], widths=by_model[model])
              for model, data in source['models'].items()}
    return dict(task=source['task'], fold=source['fold'], method=label, metric=source['metric'],
                lower_is_better=source['lower_is_better'], best=best, at_2000=outcome, models=models,
                attempts=item['attempts'], ended=item.get('ended'),
                seconds=budget_folds._seconds(item.get('seconds')),
                source_sha256=source['source_sha256'], undefined=source.get('undefined_spearman', {}))


def _recent(ended):
    try:
        return datetime.fromisoformat(ended) > LAST_CHECK
    except (ValueError, TypeError):
        return True


def _line(row):
    scores = []
    for model, result in row['models'].items():
        budgets = ','.join(str(w['requested']) for w in result['widths'])
        scores.append(f"{model} {result['score']:.8g} at {budgets}")
    return (f"{row['task']} fold {row['fold']} | {row['method']} | {row['metric']} | "
            + ' | '.join(scores) + ' | ' + search_report._time(row['seconds']))


def _table(path, costs):
    with path.open('x', newline='', encoding='utf-8') as output:
        if costs:
            writer = csv.DictWriter(output, list(costs[0]), delimiter='\t', lineterminator='\n')
            writer.writeheader()
            writer.writerows(costs)


def _comparison(sources, required):
    """No comparative winner until the original and all requested additions agree on inputs."""
    if set(sources) != set(required):
        return None
    combined = aug.combine({m: sources[m] for m in required})
    best, outcome = _best(combined)
    winners = ['original' if m == 'none' else m for m in required if _best(sources[m])[0] == best]
    return dict(task=combined['task'], fold=combined['fold'], metric=combined['metric'],
                best=best, winning_methods=winners, at_2000=outcome)


def read(current, *, features=False):
    """Verify each recorded method independently. Keep failures separate from missing results."""
    cfg = current.settings()
    before = _finished(current, cfg)
    checked, costs, comparisons, stamps, errors = [], [], [], {}, []
    for (task, fold), items in sorted(before.items()):
        sources = {}
        required = aug.methods(cfg, task)
        for method in required:
            if method not in items:
                continue
            try:
                source, times, marker = _check(current, cfg, task, fold, method, items[method])
                row = _summary(source, times, method, items[method])
                if features and method != 'none':
                    try:
                        path = pruned_winners._database(cfg, task, fold, method)
                        row['winning_features'] = pruned_features.winners(path, source, method)
                    except search_report.ERRORS as exc:
                        row['features_unavailable'] = str(exc)
                stamps[task, fold, method] = marker
                checked.append(row)
                costs.extend(dict(method=row['method'], **t) for t in times)
                sources[method] = source
            except search_report.ERRORS as exc:
                errors.append(f"{task} fold {fold} {search_report._method_name(method)} | {exc}")
        try:
            result = _comparison(sources, required)
            if result is not None:
                comparisons.append(result)
        except search_report.ERRORS as exc:
            errors.append(f'{task} fold {fold} | Cannot compare methods | {exc}')

    for key, marker in stamps.items():
        if marker != _stamp(current.root, cfg, *key):
            raise ValueError(f'Check saved scores again. Result changed during verification for {key}.')
    after = _finished(current, cfg)
    if current.settings() != cfg or any(
            after.get(key, {}).get(m) != entry for key, items in before.items() for m, entry in items.items()):
        raise ValueError('A checked attempt or the settings changed. Repeat the score check.')
    count = sum(map(len, before.values()))
    return dict(recorded=count, checked=checked, compared=comparisons, errors=errors,
                new_finishes=sum(map(len, after.values())) - count), costs


def _model_times(path, costs):
    with path.open('x', encoding='utf-8') as out, redirect_stdout(out):
        print('Used features are means over the inner folds rounded down. '
              'Uncapped additions can exceed the request.')
        print('Scores use the best setting at each budget. Time uses settings measured at both budgets.')
        for method in ('original', *aug.METHODS):
            matches = [c for c in costs if c['method'] == method]
            if matches:
                budget_folds._print_costs(matches, label=method)


def _added_features(checked, method):
    """Count each tied setting separately. No fold count is inferred from a mean."""
    items = [r for r in checked if r['method'] == method]
    if not items:
        return
    winners = [w for r in items for w in r.get('winning_features', ())]
    missing = sum('unavailable' in w for w in winners)
    failed = sum('features_unavailable' in r for r in items)
    added = [s['added'] for w in winners for s in w.get('inner_folds', ())]
    line = f'{method} | best per model including ties | '
    if added:
        line += (f'added features in {sum(n > 0 for n in added)} of {len(added)} checked inner fits'
                 f' | {min(added)} to {max(added)} added per fit')
    else:
        line += 'no complete feature counts'
    if missing or failed:
        line += f' | unavailable counts for {missing} winners and {failed} searches. Check scores.json.'
    print(line)


def report(current, output, *, features=False):
    data, costs = read(current, features=features)
    checked, paired = data['checked'], data['compared']
    # Publish only after rechecking the attempts and the result files.
    _table(output / 'budget_times.tsv', costs)
    _model_times(output / 'model_times.txt', costs)
    with (output / 'scores.json').open('x', encoding='utf-8') as fh:
        json.dump(data, fh, allow_nan=False, indent=2)
    newer = [r for r in checked if _recent(r['ended'])]
    print(f"Pruned | {len(checked)} of {data['recorded']} recorded searches verified | "
          f"{len(paired)} {'fold' if len(paired) == 1 else 'folds'} with all required methods verified")
    for name in ('original', 'capped', 'uncapped', 'all methods together'):
        items = paired if name == 'all methods together' else [r for r in checked if r['method'] == name]
        if not items:
            continue
        wins = sum(r['at_2000'] == 'outright' for r in items)
        ties = sum(r['at_2000'] == 'tied' for r in items)
        print(f'{name} | 2,000 requested features won outright on {wins} of {len(items)} folds | {ties} ties')
    if features:
        for method in aug.METHODS:
            _added_features(checked, method)
    if newer:
        newer.sort(key=lambda r: r['ended'] or '')
        print(f'{len(newer)} finishes since the 30 December check or without a finish time'
              ' | best inner validation score at requested features | latest attempt time')
        print(*(_line(row) for row in newer[-8:]), sep='\n')
        if len(newer) > 8:
            print('Last eight shown. Full scores in scores.json.')
    added = {(r['task'], r['fold']) for r in checked if r['method'] != 'original'}
    recent = {(r['task'], r['fold']) for r in newer[-8:]}
    matched = [r for r in paired if (r['task'], r['fold']) in added & recent]
    best_by_method = {(r['task'], r['fold'], r['method']): r['best'] for r in checked}
    for result in matched[-8:]:
        label = f"{result['task']} fold {result['fold']}"
        if features:
            scores = [f"{method} {best_by_method[k]:.8g}" for method in ('original', *aug.METHODS)
                      if (k := (result['task'], result['fold'], method)) in best_by_method]
            label = 'Pruned | ' + label + ' | ' + ' | '.join(scores)
        print(f"{label} | best across all methods | "
              f"{result['metric']} {result['best']:.8g} | {', '.join(result['winning_methods'])}")
    print('Scores and matched times |', output)
    if data['new_finishes']:
        print(f"{data['new_finishes']} further finishes during verification. Check those next time.")
    if data['errors']:
        for error in data['errors']:
            print('Check saved result |', error)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    root = parser.parse_args().run
    from slurm_scripts.papers_early_checks import session
    session(root)
    if root != root.resolve() or root.name != 'run_2026_12_18_72fe9ec7':
        raise ValueError('Use the December Papers run')
    output = Path(tempfile.mkdtemp(prefix='pruned_scores.', dir=root.parent))
    print('Verifying saved Pruned results. No fitting or changes to the ledger.', flush=True)
    return report(ledger.PapersLedger(root), output, features=True)


if __name__ == '__main__':
    raise SystemExit(main())
