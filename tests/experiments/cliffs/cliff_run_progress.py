#!/usr/bin/env python3
"""How far the three cliff runs have got, read from their output files only.

HER ASK, 2026-11-28: "I set those up, but I need to get a sense of progres".

This script fits and scores nothing. It opens the files the three runs write and prints what
is in them, so it is safe to run on the login node while all three jobs are going:

  the eight-hybrid comparison      <root>/cliff_tbd2*/scores.jsonl
  the four cliff units             <root>/cliff_*fold/<unit>/<dataset>.json
                                   and <root>/cliff_tbd3/<unit>/<dataset>.json
  the pair-classifier sweep        <root>/cliff_pair_sweep/cliff_classifier_sweep.partial.jsonl

UPDATED 2026-12-03, when the runs moved from interactive sessions to queued jobs
(tests/slurm_scripts/cliffs_job.sh). Three things changed. The output directory now carries
the outer fold count, because the fold count is not in the resume key, so one dataset's
3-fold and 1-fold files must not share a directory: cliff_3fold, cliff_1fold,
cliff_tbd2_3fold, cliff_tbd2_1fold. All four cliff units run, not two. And the older
cliff_tbd2 and cliff_tbd3 directories are still read, since the interactive runs wrote
there.

"Last wrote" is minutes since the file was last changed. A run that is working writes within
the last few minutes; a run whose last write was an hour ago has either finished or died, and
the shell it ran in is what says which.

    python tests/experiments/cliffs/cliff_run_progress.py

Pass --root to read somewhere else. The defaults are the server's own paths.
"""
from __future__ import annotations

import argparse
import json
from statistics import median
import time
from pathlib import Path

if __package__:
    from . import pair_checkpoints
else:
    import pair_checkpoints

SERVER_ROOT = '/data/stat-ecr/scat9264'

#: The datasets the eight-hybrid comparison and the two cliff units were started on.
EXPECTED_DATASETS = ('herg_ki', 'caco2', 'logd', 'qm9')

#: Every unit run_dataset.py gives the cliffs category, in dependency order. The same
#: four names as cliffs_helpers.SINGLE_DATASET_EXPERIMENTS, typed out rather than imported
#: so this file stays standard-library only and runs on a login node.
EXPECTED_UNITS = ('cliff_sets', 'definition_agreement',
                  'error_by_cliff_status', 'cliff_aware_cleanup')

#: Where the eight-hybrid comparison's scores land, newest naming first.
TBD2_DIRS = ('cliff_tbd2_3fold', 'cliff_tbd2_1fold', 'cliff_tbd2')

#: Where the four cliff units' files land, newest naming first.
UNIT_DIRS = ('cliff_3fold', 'cliff_1fold', 'cliff_tbd3')

#: MoleculeACE ships 30 targets, so the pair sweep's denominator is 30 unless --targets cut it.
MOLECULEACE_TARGETS = 30


def _age(path):
    """Minutes since this file was last written, or None if it is not there."""
    path = Path(path)
    if not path.exists():
        return None
    return (time.time() - path.stat().st_mtime) / 60.0


def _age_text(minutes):
    if minutes is None:
        return 'no file yet'
    if minutes < 90:
        return f'last wrote {minutes:.0f} min ago'
    return f'last wrote {minutes / 60:.1f} hours ago'


def eight_hybrid(root):
    """The eight-hybrid comparison, which feeds TBD2, which representations."""
    print('=' * 72)
    print('The eight-hybrid comparison, feeds TBD2 (which representations)')
    paths = [Path(root) / d / 'scores.jsonl' for d in TBD2_DIRS]
    for path in paths:
        print(f'  {path}' + ('' if path.exists() else '   no file'))
    if not any(path.exists() for path in paths):
        print('  no file in any of them: this run has written no scores')
        return
    for path in paths:
        if path.exists():
            _one_tbd2_file(path)


def _one_tbd2_file(path):
    print(f'  --- {path}')

    per_dataset = {}
    broken = 0
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                broken += 1          # a line cut off by a killed session
                continue
            seen = per_dataset.setdefault(
                row.get('dataset', '?'),
                {'rows': 0, 'folds': set(), 'hybrids': set()})
            seen['rows'] += 1
            seen['folds'].add(row.get('fold'))
            seen['hybrids'].add(row.get('hybrid'))

    total = sum(entry['rows'] for entry in per_dataset.values())
    print(f'  {total} rows, {_age_text(_age(path))}')
    if broken:
        print(f'  {broken} line(s) cut off mid-write, which a rerun redoes')
    print('  One row is one hybrid, on one dataset, on one fold, under one coefficient,')
    print('  for one noise condition, level and repetition.')
    for name in sorted(per_dataset):
        entry = per_dataset[name]
        folds = sorted(f for f in entry['folds'] if f is not None)
        names = sorted(h for h in entry['hybrids'] if h)
        print(f'    {name}: {entry["rows"]} rows, folds {folds}, '
              f'{len(names)} hybrid names')
        for hybrid in names:
            print(f'      {hybrid}')
    missing = [d for d in EXPECTED_DATASETS if d not in per_dataset]
    if missing:
        print(f'    not started: {", ".join(missing)}')


def cliff_units(root):
    """The four cliff units, which feed TBD3, TBD5 and TBD6."""
    print('=' * 72)
    print('The four cliff units, feed TBD3, TBD5 and TBD6')
    print('  Each unit writes one file per dataset, at the END of that dataset.')
    print('  A dataset still running has no file, so no file is not the same as no work.')
    dirs = [Path(root) / d for d in UNIT_DIRS]
    for out in dirs:
        print(f'  {out}' + ('' if out.exists() else '   no directory'))
    if not any(out.exists() for out in dirs):
        print('  no directory in any of them: these runs have written nothing')
        return

    #: {dataset: [where its files were found]}, so "not started" counts every directory.
    seen = {d: [] for d in EXPECTED_DATASETS}
    for out in dirs:
        if not out.exists():
            continue
        print(f'  --- {out}')
        for unit in EXPECTED_UNITS:
            done = []
            for dataset in EXPECTED_DATASETS:
                path = out / unit / f'{dataset}.json'
                if path.exists():
                    size = path.stat().st_size / 1024
                    done.append(f'{dataset} ({size:.0f} KB, '
                                f'{_age_text(_age(path))})')
                    seen[dataset].append(out.name)
            print(f'    {unit}: {len(done)} file(s)')
            for text in done:
                print(f'      {text}')
        errors = out / '_errors'
        if errors.exists():
            files = sorted(p.name for p in errors.glob('*.json'))
            if files:
                print(f'    ⛔ error reports in {errors}: {", ".join(files)}')

    nothing = [d for d in EXPECTED_DATASETS if not seen[d]]
    if nothing:
        print(f'  no file for these datasets in any directory: {", ".join(nothing)}')


def summarise(results):
    """One record per classifier and held-out group, with its per-target spread.

    No average over targets. Each number is a per-target median, so
    the lowest is the worst target that classifier faced and the highest is the best, which is
    what her instruction of 2026-11-28 asks for: "I would only in practice use the BEST one".
    """
    per_target = {}
    for res in results:
        for row in res.get('rows') or []:
            # A combined score from the old format cannot recover scores by target.
            if row['target'] == 'pooled' or row.get('matthews_correlation') is None:
                continue
            key = (row['classifier_kind'], row['model'],
                   row['representation'], row['pair_input'],
                   row['potency_cutoff_log_units'], row['label_rule'],
                   row['held_out_group'], row['pair_training_scope'])
            per_target.setdefault(key, {}).setdefault(
                row['target'], []).append(row['matthews_correlation'])

    out = []
    for key, by_target in per_target.items():
        medians = sorted(float(median(v)) for v in by_target.values())
        out.append({
            'classifier_kind': key[0], 'model': key[1],
            'representation': key[2], 'pair_input': key[3],
            'potency_cutoff_log_units': key[4], 'label_rule': key[5],
            'held_out_group': key[6], 'pair_training_scope': key[7],
            'n_targets_scored': len(medians),
            'matthews_lowest_target': medians[0],
            'matthews_median_target': float(median(medians)),
            'matthews_highest_target': medians[-1]})
    out.sort(key=lambda r: -r['matthews_median_target'])
    return out


def read_attempts(path):
    if not path.exists():
        return
    with path.open('rb') as f:
        for line in f:
            try:
                yield json.loads(line)
            except (ValueError, RecursionError):
                continue


def print_comparison(summary, show_all=False):
    by_setting = {}
    for r in summary:
        if r['held_out_group'] == 'held_out_molecules':
            continue
        setting = tuple(r[k] for k in ('pair_training_scope', 'classifier_kind',
                        'model', 'representation', 'pair_input',
                        'potency_cutoff_log_units', 'label_rule'))
        by_setting.setdefault(setting, {})[r['held_out_group']] = r
    if not by_setting:
        print('No held-out pair scores by target yet.')
        return
    print('Matthews correlation across targets, lowest / median / highest (targets scored)')
    print('Neither seen                  One seen                      Both seen                     Training, classifier, model, representation, input, cutoff, label rule')
    def score(r):
        if r is None:
            return 'unavailable'
        return (f"{r['matthews_lowest_target']:.4f} {r['matthews_median_target']:.4f} "
                f"{r['matthews_highest_target']:.4f} ({r['n_targets_scored']})")
    ordered = sorted(by_setting.items(), key=lambda item: -item[1].get(
        'neither_seen', {}).get('matthews_median_target', -2))
    for setting, groups in ordered if show_all else ordered[:15]:
        print(''.join(f'{score(groups.get(g)):<30}' for g in
                      ('neither_seen', 'one_seen', 'both_seen')), *setting)
    if not show_all and len(ordered) > 15:
        print('Showing 15 settings by median with neither molecule seen. Use --all-pairs for all.')


def _pair_attempt(record):
    """Keep the same target medians as summarise without retaining every fold."""
    identity = record['_identity']
    if ('implementation' in identity or '_sha256' in record) and not pair_checkpoints.intact(record):
        raise ValueError('Damaged classifier record')
    names = identity['targets']
    scopes = identity['axes']['pair_training_scope']
    name = record['target']
    combined = name == 'pooled'
    scope = 'pooled' if combined else 'per_target'
    scores = record['rows']
    errors = record.get('errors', {})
    if (not isinstance(name, str) or not isinstance(names, list) or not names
            or not all(isinstance(n, str) and n for n in names)
            or len(set(names)) != len(names) or (not combined and name not in names)
            or not isinstance(scopes, list) or scope not in scopes
            or record.get('pair_training_scope', scope) != scope
            or not isinstance(scores, list) or not isinstance(errors, dict)
            or type(identity.get('smoke', False)) is not bool):
        raise ValueError('Unexpected target or sweep settings')
    if identity.get('smoke'):
        return 'smoke'
    if combined and any(r['target'] == 'pooled' for r in scores):
        return 'legacy'
    folds = set()
    for r in scores:
        value = r['matthews_correlation']
        if (r['target'] not in names or (not combined and r['target'] != name)
                or r['pair_training_scope'] != scope
                or r['held_out_group'] not in ('neither_seen', 'one_seen', 'both_seen',
                                               'held_out_molecules')
                or type(r['fold']) is not int or r['fold'] not in range(5)
                or (value is not None and (type(value) not in (float, int) or not -1 <= value <= 1))):
            raise ValueError('Unexpected score or fold')
        folds.add(r['fold'])
    if folds == {0} and not errors:
        return 'fold0'
    if record.get('refused') and scores:
        raise ValueError('Refused target with scores')
    if ('implementation' in identity and not errors and not record.get('refused')
            and not pair_checkpoints.complete(record, identity, name, range(5))):
        raise ValueError('Incomplete classifier fits')
    summary = summarise([record]) if not errors and folds == set(range(5)) else []
    return dict(refused=record.get('refused'), summary=summary, folds=sorted(folds), errors=len(errors),
                first_error=next(iter(errors.values()), None))


def _print_attempt(identity, results, show_all):
    names = identity['targets']
    scopes = identity['axes']['pair_training_scope']
    summary = []
    if 'per_target' in scopes:
        refused = [n for n in names if results.get(n, {}).get('refused')]
        scored = [n for n in names if results.get(n, {}).get('summary')]
        # Each individual target contributes one median per setting.
        summary = summarise(dict(rows=[dict(r, target=n,
                                            matthews_correlation=r['matthews_median_target'])
                                       for r in results[n]['summary']]) for n in scored)
        print(f'{len(scored)} of {len(names)} targets with scores, {len(refused)} refused')
        for name in refused:
            print('REFUSED', name, results[name]['refused'])
        print('No result yet', ', '.join(n for n in names if n not in results) or 'none')
    if 'pooled' in scopes:
        combined = results.get('pooled', {})
        summary.extend(combined.get('summary', []))
        print('Training across targets', combined.get('refused') or (
            'scores saved' if combined.get('summary') else 'no scores yet'))
    print_comparison(summary, show_all)
    for name, result in results.items():
        if not result['refused'] and len(result['folds']) < 5:
            print(name, 'recorded folds', result['folds'], 'of 5 expected folds')
        if result['errors']:
            print(name, result['errors'], 'errors', result['first_error'])


def _pair_files(out, partial):
    journals = [p for p in out.glob('cliff_classifier_sweep.*.fold*.fits.jsonl')
                if not p.is_symlink() and p.is_file() and p.stat().st_size]
    if journals:
        latest = max(journals, key=lambda p: p.stat().st_mtime_ns)
        print(f'{len(journals)} files with individual fits. Latest {latest.name} | '
              f'{_age_text(_age(latest))}. Completion unverified.')
    folds = sorted(p.name for p in out.glob('cliff_classifier_sweep.*.fold*.json')
                   if not p.is_symlink() and p.is_file())
    print(f'Saved fold files = {len(folds)}. Fold files alone do not verify target scores.')
    if folds:
        print('Fold files include', ', '.join(folds[:5]))
    final = out / 'cliff_classifier_sweep.json'
    if final.is_symlink() or not final.is_file():
        print('No regular final report at', final)
        return
    size = final.stat().st_size
    print(f'Final report {final} | {size} bytes | {_age_text(_age(final))}')
    if not size:
        print('Empty final report.')
        return
    if (not partial.is_symlink() and partial.is_file()
            and final.stat().st_mtime_ns < partial.stat().st_mtime_ns):
        print('The partial file is newer than the final report.')
    # The writer puts session timing before per_target, which repeats every score.
    # A header cannot establish completion or identify a particular attempt.
    with final.open('rb') as stream:
        prefix, separator, _ = stream.read(65536).partition(b'"per_target":')
    if separator:
        try:
            seconds = json.loads(prefix.rstrip().removesuffix(b',') + b'}')['seconds']
            if type(seconds) in (float, int) and 0 <= seconds < float('inf'):
                print(f'Final report header lists {seconds} seconds for one session.')
        except (ValueError, TypeError, KeyError, RecursionError):
            pass
    print('Final report scores and completion unverified. Check Slurm for elapsed time.')


def pair_sweep(root, show_all=False):
    out = Path(root) / 'cliff_pair_sweep'
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    if out.is_symlink():
        print('Use the parent of the actual pair classifier output folder.', out)
        return
    if not out.is_dir():
        print('Missing pair classifier output folder', out)
        return
    _pair_files(out, partial)
    if partial.is_symlink() or not partial.is_file():
        print('No regular partial file at', partial)
        return
    print(partial, _age_text(_age(partial)))
    attempts = {}
    latest_inputs = {}
    unversioned = set()
    ignored = dict(smoke=0, legacy=0, fold0=0, invalid=0)
    with partial.open('rb') as stream:
        for line in stream:
            if line.isspace():
                continue
            record = None  # Release the previous target before decoding the next one.
            try:
                record = json.loads(line)
                if (isinstance(record, dict) and '_identity' not in record
                        and isinstance(record.get('target'), str) and record.get('target')
                        and (record.get('rows') or record.get('refused'))):
                    unversioned.add(record['target'])
                    continue
                result = _pair_attempt(record)
                if isinstance(result, str):
                    ignored[result] += 1
                    continue
                # A target restored after a missing input has its own file hash.
                # Compare the latest attempt per target under the same settings.
                request = dict(record['_identity'])
                inputs = request.pop('inputs', {})
                if not isinstance(inputs, dict):
                    raise ValueError('Invalid classifier inputs')
                key = json.dumps(request, sort_keys=True, allow_nan=False)
                latest_inputs.setdefault(key, {}).update(inputs)
                result['inputs'] = inputs
                attempts.setdefault(key, {})[record['target']] = result
            except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
                ignored['invalid'] += 1
    if unversioned:
        print('Earlier target records without saved settings, excluded from scores |',
              ', '.join(sorted(unversioned)))
    if not attempts and not unversioned and not any(ignored.values()):
        print('Empty partial file.')
    for reason, text in [('invalid', 'invalid or incomplete records'),
                         ('smoke', 'smoke records'),
                         ('fold0', 'records with only fold 0'),
                         ('legacy', 'earlier combined records without target names')]:
        if ignored[reason]:
            print(f"Excluded {text} = {ignored[reason]}.")
    if not attempts:
        print('No verified target records in', partial)
    for index, (key, results) in enumerate(attempts.items(), 1):
        if len(attempts) > 1:
            print(f'Separate sweep settings {index} of {len(attempts)} | '
                  f'{pair_checkpoints.digest(json.loads(key))[:12]}')
        for name, result in list(results.items()):
            stale = [n for n, digest in result['inputs'].items()
                     if latest_inputs[key][n] != digest]
            if stale:
                print(f'Excluded {name} scores after input changes for {", ".join(stale)}.')
                del results[name]
        _print_attempt(json.loads(key), results, show_all)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', default=SERVER_ROOT,
                    help='the directory holding cliff_tbd2, cliff_tbd3 and '
                         f'cliff_pair_sweep (default {SERVER_ROOT})')
    ap.add_argument('--pairs-only', action='store_true')
    ap.add_argument('--all-pairs', action='store_true')
    a = ap.parse_args(argv)
    if not a.pairs_only:
        eight_hybrid(a.root)
        cliff_units(a.root)
    pair_sweep(a.root, a.all_pairs)
    print('=' * 72)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
