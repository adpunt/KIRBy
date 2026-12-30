#!/usr/bin/env python3
"""
Every cliff rule in this suite, scored against MoleculeACE's own cliff labels
(OPIG - van Tilborg, Alenicheva & Grisoni 2022).

WHY THIS EXPERIMENT EXISTS. A rule that decides which molecules are activity
cliffs cannot be scored against anything this repo computes, because every such
quantity is another rule. MoleculeACE ships 30 ChEMBL targets with a
`cliff_mol` column its own authors produced. That is the only per-molecule cliff
label in reach that no rule here wrote, so it is the only answer key available.

WHAT THIS IS AND IS NOT. It is a measurement of how far each rule sits from
MoleculeACE's rule, on 48,714 molecules over 30 targets (the files as fetched; 48,707 is the figure quoted for the paper). It is NOT a measurement
of which rule is correct: `cliff_mol` is the output of one published rule
(similarity at or above 0.90 on any of ECFP Tanimoto, scaffold-ECFP Tanimoto or
scaled Levenshtein on the SMILES, with a 1-log-unit potency difference), not a
reading of nature. Two consequences, and both belong in any write-up:

  In the whole-target check our `moleculeace` rule should recover `cliff_mol` almost exactly, because it
  is an independent implementation of the same published definition. How close
  it comes is the check that `cliff_rules.py` is right. A Matthews correlation
  well below 1.0 there is a defect in our code, not a finding about cliffs.

  Every OTHER rule's distance from `cliff_mol` is a disagreement between two
  definitions. It says which rules are near MoleculeACE's and which are far,
  and by how many molecules in each direction. It does not rank them.

WHAT IT PRODUCES, per target and pooled over the 30:
  for each similarity criterion crossed with each label-gap criterion in
  cliff_rules, the molecules both call cliffs, the molecules only ours does,
  the molecules only MoleculeACE does, and the Matthews correlation. Counts in
  both directions are reported beside the correlation because the two sets can
  be very different sizes and a correlation alone hides which way a
  disagreement runs.

WHAT IT DOES NOT DO. No model is fitted. MoleculeACE's own `split` column is
read and discarded: this lab does not use random or published splits, and no
split is needed for the original benchmark. Paper 3 recomputes the rules on
each scaffold fold's training molecules. Published flags may include partners
outside that fold, so exact agreement is no longer expected.

THE DATA. The 30 CSVs come from molML/MoleculeACE on GitHub, from
MoleculeACE/Data/benchmark_data/ and not from its `old/` or `raw/`
subdirectories. They are downloaded once into --data-dir (default on
/Volumes/seagate) and read from there afterwards, so a rerun needs no network.
An installed MoleculeACE package is used instead when --data-dir is empty and
the package is importable. Columns, verified 2026-11-02 against the file
served: smiles, exp_mean [nM], y, cliff_mol, split, y [pEC50/pKi]. The
pActivity column `y [pEC50/pKi]` is the label, which is the column
build_moleculeace.py also reads; `cliff_mol` is the column
build_moleculeace.py:10 lists as verified and then does not read.

Usage:
    # Fetch the 30 CSVs and score every rule on all of them
    python tests/experiments/opig_moleculeace_cliff_check.py

    # Two targets, for a crash check
    python tests/experiments/opig_moleculeace_cliff_check.py \\
        --targets CHEMBL214_Ki,CHEMBL204_Ki

    # Only the named rules, not the full grid
    python tests/experiments/opig_moleculeace_cliff_check.py --named-only

Reference:
    van Tilborg, Alenicheva & Grisoni (2022). J. Chem. Inf. Model. 62:5938.
    https://github.com/molML/MoleculeACE
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
DATA_DEFAULT = '/Volumes/seagate/moleculeace_benchmark'
OUT_DEFAULT = 'tests/results/comparisons/opig_moleculeace_cliff_check.json'

sys.path.insert(0, os.path.join(REPO, 'src'))
sys.path.insert(0, os.path.join(REPO, 'tests'))
sys.path.insert(0, os.path.join(REPO, 'tests', 'experiments'))

from experiments.noise import cliff_rules as cr  # noqa: E402

GITHUB_TREE = ('https://api.github.com/repos/molML/MoleculeACE/git/trees/'
               'main?recursive=1')
GITHUB_RAW = 'https://raw.githubusercontent.com/molML/MoleculeACE/main/'
BENCHMARK_DIR = 'MoleculeACE/Data/benchmark_data/'

SMILES_COL = 'smiles'
# The pActivity column, the one build_moleculeace.py also reads.
Y_COL = 'y [pEC50/pKi]'
CLIFF_COL = 'cliff_mol'

# Criteria that read a loaded representation or a sequence. None applies here:
# these CSVs carry SMILES and a label and nothing else, so the criteria that
# need a representation matrix, a sequence or a shipped pair list are out by
# the data, not by a choice. cliff_rules.available_similarity_criteria says so
# per target and the reasons are stored in the result file.


# ---------------------------------------------------------------------------
# The data
# ---------------------------------------------------------------------------

def list_benchmark_files():
    """The 30 CSV names directly inside benchmark_data, from the GitHub tree.

    `old/` and `raw/` hold 30 more each and are deliberately skipped: the
    paper's benchmark is the top-level set.
    """
    with urllib.request.urlopen(GITHUB_TREE, timeout=60) as fh:
        tree = json.load(fh)
    if 'tree' not in tree:
        raise RuntimeError(f'GitHub returned no tree: {str(tree)[:300]}')
    names = []
    for entry in tree['tree']:
        path = entry['path']
        if not path.startswith(BENCHMARK_DIR) or not path.endswith('.csv'):
            continue
        rest = path[len(BENCHMARK_DIR):]
        if '/' in rest or rest == 'datasets.csv':
            continue
        names.append(rest)
    return sorted(names)


def fetch(data_dir, names=None, verbose=True):
    """Download any missing CSV into data_dir. Returns the local paths."""
    os.makedirs(data_dir, exist_ok=True)
    if names is None:
        have = sorted(f for f in os.listdir(data_dir) if f.endswith('.csv'))
        names = have if len(have) >= 30 else list_benchmark_files()
    paths = []
    for name in names:
        dest = os.path.join(data_dir, name)
        if not os.path.exists(dest) or os.path.getsize(dest) == 0:
            url = GITHUB_RAW + BENCHMARK_DIR + name
            try:
                with urllib.request.urlopen(url, timeout=120) as fh:
                    body = fh.read()
            except urllib.error.URLError as exc:
                raise RuntimeError(f'could not fetch {name}: {exc}') from exc
            # Written whole, then moved, so an interrupted download does not
            # leave a short file that the next run reads as complete.
            tmp = dest + '.part'
            with open(tmp, 'wb') as out:
                out.write(body)
            os.replace(tmp, dest)
            if verbose:
                print(f'  fetched {name} ({len(body)} bytes)', flush=True)
        paths.append(dest)
    return paths


def installed_package_files():
    """The same 30 CSVs from an installed MoleculeACE, or an empty list."""
    import glob
    try:
        import MoleculeACE
    except Exception:
        return []
    base = os.path.dirname(MoleculeACE.__file__)
    hits = glob.glob(os.path.join(base, 'Data', 'benchmark_data', '*.csv'))
    return sorted(p for p in hits if not p.endswith('datasets.csv'))


def read_target(path):
    """(smiles, pActivity, cliff_mol) from one benchmark CSV.

    A row whose label will not parse is dropped and counted, rather than given
    a stand-in value.
    """
    smiles, y, cliff, dropped = [], [], [], 0
    with open(path, newline='') as fh:
        reader = csv.DictReader(fh)
        missing = [c for c in (SMILES_COL, Y_COL, CLIFF_COL)
                   if c not in (reader.fieldnames or [])]
        if missing:
            raise ValueError(f'{os.path.basename(path)} has no column(s) '
                             f'{missing}; found {reader.fieldnames}')
        for row in reader:
            try:
                value = float(row[Y_COL])
            except (TypeError, ValueError):
                dropped += 1
                continue
            smiles.append(row[SMILES_COL])
            y.append(value)
            flag = str(row.get(CLIFF_COL, '')).strip().lower()
            cliff.append(flag in ('1', '1.0', 'true', 'yes'))
    return (smiles, np.asarray(y, dtype=float), np.asarray(cliff, dtype=bool),
            dropped)


# ---------------------------------------------------------------------------
# Scoring one target
# ---------------------------------------------------------------------------

class FoldProgress:
    """Preserve finished training folds when an interruption splits a target."""

    def __init__(self, path, inputs, *, force=False):
        from experiments.cliffs import pair_checkpoints as files

        self.path = Path(path)
        self.inputs = inputs
        self.records = {}
        self.rules = files._file(Path(cr.__file__))
        self.implementation = files._file(Path(__file__))
        self._check_path()
        if not self.path.exists():
            return
        if force:
            self.path.rename(self.path.with_name(f'{self.path.name}.prior-{time.time_ns()}'))
            return
        before = self.path.stat()
        with self.path.open('rb') as stream:
            for line in stream:
                try:
                    item = json.loads(line)
                except (ValueError, RecursionError):
                    continue
                if not files.intact(item):
                    continue
                name, fold = item.get('target'), item.get('fold')
                if (not isinstance(name, str) or name not in inputs
                        or type(fold) is not int or fold not in range(5)
                        or item.get('input') != inputs[name] or item.get('rules') != self.rules
                        or item.get('implementation') != self.implementation
                        or item.get('gap') != cr.GAP_COMPARISON):
                    continue
                try:
                    self._check(item)
                except (KeyError, TypeError, ValueError):
                    continue
                self.records[name, fold] = item
        after = self.path.stat()
        if (not os.path.samestat(before, after) or before.st_size != after.st_size
                or before.st_mtime_ns != after.st_mtime_ns):
            raise ValueError('MoleculeACE fold results changed during the check')

    def _check_path(self):
        if self.path.is_symlink() or (self.path.exists() and (
                not self.path.is_file() or self.path.stat().st_nlink != 1)):
            raise ValueError(f'Expected a private MoleculeACE fold file at {self.path}')

    @staticmethod
    def _check(item):
        from experiments.papers.paper3_results import check_benchmark_target
        result = item['result']
        if result['n_molecules'] != item['n_train']:
            raise ValueError('Different training sample count for this MoleculeACE fold')
        record = dict(target=item['target'], scope='per_fold', n_molecules=item['n_molecules'],
                      per_fold=[result], rows=result['rows'])
        check_benchmark_target(record, [item['fold']])

    def request(self, name, fold, train, held):
        from experiments.cliffs import pair_checkpoints as files
        return dict(target=name, input=self.inputs[name], fold=fold, n_molecules=len(train) + len(held),
                    n_train=len(train), training=files.digest(train.tolist()), held_out=files.digest(held.tolist()),
                    rules=self.rules, implementation=self.implementation, gap=cr.GAP_COMPARISON)

    def previous(self, request):
        item = self.records.get((request['target'], request['fold']))
        if item and all(item.get(k) == v for k, v in request.items()):
            return item['result']
        return None

    def save(self, request, result, source):
        from experiments.cliffs import pair_checkpoints as files
        item = dict(request, result=result)
        self._check(item)
        if files._file(Path(source)) != item['input']:
            raise ValueError(f'Changed MoleculeACE input while scoring {source}')
        self._check_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        files.append(self.path, files.sealed(item))
        self.records[item['target'], item['fold']] = item


def score_target(path, named_only=False, verbose=True, *, progress=None):
    papers = os.getenv('KIRBY_PAPER3') == '1' and bool(os.getenv('KIRBY_PAPERS_RUN'))
    if papers:
        from experiments.cliffs import pair_checkpoints as files
        from experiments.papers.check_moleculeace_files import read_source
        source = files._file(Path(path))
        smiles, y, flags = read_source(Path(path))
        their_cliff, dropped = np.asarray(flags, dtype=bool), 0
    else:
        smiles, y, their_cliff, dropped = read_target(path)
    name = os.path.basename(path)[:-4]
    whole = cr.CliffContext(y, smiles=smiles, dataset_name=name)
    if os.environ.get('KIRBY_PAPER3') != '1':
        return _score_rows(whole, their_cliff, dropped, named_only, verbose)
    from experiments.similarity_metrics.build_moleculeace import scaffolds
    from experiments.cliffs.moleculeace_agreement import scaffold_folds

    groups = scaffolds(whole.mols)
    folds = scaffold_folds({'scaffold': groups[:, None]}, y, groups)
    checks = []
    for fold, train, held in folds:
        if papers and set(groups[train]).intersection(groups[held]):
            raise ValueError(f'Shared scaffold in MoleculeACE training and held-out samples for {name} fold {fold}')
        request = progress.request(name, fold, train, held) if progress is not None else None
        saved = progress.previous(request) if progress is not None else None
        checks.append((fold, train, request, saved))

    # Each fingerprint depends on a single molecule. Keep the two ECFP4
    # widths distinct. All pairs, cutoffs and label gaps are calculated in
    # the training subset, including the percentile and nearest neighbor rules.
    if not named_only and sum(saved is None for _, _, _, saved in checks) > 1:
        for kind in ('ecfp4', 'maccs', 'rdkit'):
            whole.bits(kind)
        for kind in ('ecfp4', 'scaffold'):
            whole.bits(kind, n_bits=1024)
    records = []
    for fold, train, request, saved in checks:
        if saved is not None:
            records.append(saved)
            print(f'  {name} training fold {fold} resumed', flush=True)
            continue
        result = _score_rows(cr.subset_context(whole, train), their_cliff[train],
                             dropped, named_only, verbose)
        result.update(scope='per_fold', fold=fold)
        for row in result['rows']:
            row.update(scope='per_fold', fold=fold, similarity_used_labels=False)
        if progress is not None:
            progress.save(request, result, path)
            print(f'  {name} training fold {fold} saved', flush=True)
        records.append(result)
    target = dict(target=name, scope='per_fold', n_molecules=len(y), per_fold=records,
                  rows=[row for result in records for row in result['rows']])
    if not papers:
        return target
    if files._file(Path(path)) != source:
        raise ValueError(f'Changed MoleculeACE input while scoring {name}')
    # Equally sized scaffolds can be ordered differently on another machine.
    # Keep the actual order with the scores, including folds read back above.
    target['_moleculeace_input'] = source
    target['fold_indices'] = [dict(fold=i, training_indices=train.tolist(), held_out_indices=held.tolist())
                              for i, train, held in folds]
    return files.sealed(target)


def _similarity_for_fold(ctx, name):
    # cliff_sets accepts a callable and makes its own copy before applying
    # the gap rule. Keep only one set of pairs while trying the gap rules.
    pairs = cr.SIMILARITY_CRITERIA[name](ctx)

    def criterion(current):
        if current is not ctx:
            raise ValueError('Different training molecules for this similarity criterion')
        return pairs

    criterion.label = name
    return criterion


def _score_rows(ctx, their_cliff, dropped, named_only, verbose):
    name, smiles, y = ctx.dataset_name, ctx.smiles, ctx.labels
    available, excluded = cr.available_similarity_criteria(ctx)

    if named_only:
        wanted = {(s, g) for s, g in cr.RULES.values()}
    else:
        wanted = {(s, g) for s in available for g in cr.GAP_CRITERIA}

    rows, errors = [], {}
    criterion = None
    for s, g in sorted(wanted):
        if s not in available:
            errors[f'{s}__{g}'] = excluded.get(s, 'not available')
            continue
        try:
            if criterion is None or criterion.label != s:
                criterion = _similarity_for_fold(ctx, s)
            got = cr.cliff_sets(ctx, criterion, g)
        except Exception as exc:
            errors[f'{s}__{g}'] = f'{type(exc).__name__}: {exc}'
            continue
        score = cr.score_against_labels(got['molecule_mask'], their_cliff)
        rows.append({
            'similarity': s, 'gap': g,
            'n_cliff_molecules_ours': got['n_cliff_molecules'],
            'pct_cliff_molecules_ours': got['pct_cliff_molecules'],
            'n_cliff_pairs_ours': got['n_cliff_pairs'],
            'n_similar_pairs': got['n_similar_pairs'],
            'gap_cutoff_label_units': got['gap_info'].get('cutoff_label_units'),
            **score})

    # The named rules, pulled out by name.
    named = {}
    for rule, (s, g) in cr.RULES.items():
        hit = next((r for r in rows
                    if r['similarity'] == s and r['gap'] == g), None)
        named[rule] = hit or {'unavailable': excluded.get(s)
                              or errors.get(f'{s}__{g}') or 'not computed'}

    result = {
        'target': name,
        'n_molecules': int(len(y)),
        'n_rows_dropped_unparseable_label': dropped,
        'n_unique_smiles': len(set(smiles)),
        'n_cliff_molecules_moleculeace': int(their_cliff.sum()),
        'pct_cliff_molecules_moleculeace': (
            100.0 * float(their_cliff.sum()) / len(y) if len(y) else 0.0),
        'label_median_absolute_deviation': float(
            np.median(np.abs(y - np.median(y)))),
        'similarity_criteria_available': available,
        'similarity_criteria_excluded': excluded,
        'rows': rows, 'named_rules': named, 'errors': errors,
    }
    if verbose:
        theirs = result['n_cliff_molecules_moleculeace']
        print(f"  {name}: {len(y)} molecules, MoleculeACE calls {theirs} "
              f"({result['pct_cliff_molecules_moleculeace']:.1f}%) cliffs",
              flush=True)
        ours = named.get('moleculeace')
        if ours and 'unavailable' not in ours:
            print(f"    our moleculeace rule: {ours['n_cliff_molecules_ours']} "
                  f"molecules, both {ours['both']}, ours only "
                  f"{ours['ours_only']}, theirs only {ours['theirs_only']}, "
                  f"Matthews "
                  f"{(ours['matthews_correlation'] if ours['matthews_correlation'] is not None else float('nan')):.4f}",
                  flush=True)
    return result


# ---------------------------------------------------------------------------
# Pooling over targets
# ---------------------------------------------------------------------------

def pool(results):
    """One row per rule, summed over targets, plus the per-target spread.

    The Matthews correlation is NOT averaged across targets: it is recomputed
    from the pooled counts, and the per-target values are reported as a median
    with their range so a mean cannot hide a target where a rule failed.
    """
    acc = {}
    for res in results:
        for row in res['rows']:
            key = (row.get('fold'), row['similarity'], row['gap'])
            a = acc.setdefault(key, {
                'similarity': row['similarity'], 'gap': row['gap'],
                'n_targets': 0, 'n_molecules': 0, 'both': 0, 'ours_only': 0,
                'theirs_only': 0, 'neither': 0, 'per_target_mcc': []})
            if 'fold' in row:
                a.update(fold=row['fold'], scope=row['scope'])
            a['n_targets'] += 1
            for field in ('n_molecules', 'both', 'ours_only', 'theirs_only',
                          'neither'):
                a[field] += int(row[field])
            if row['matthews_correlation'] is not None:
                a['per_target_mcc'].append(float(row['matthews_correlation']))

    out = []
    for a in acc.values():
        tp, fp, fn, tn = (a['both'], a['ours_only'], a['theirs_only'],
                          a['neither'])
        den = float((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)) ** 0.5
        mcc = ((tp * tn - fp * fn) / den) if den > 0 else None
        per = sorted(a.pop('per_target_mcc'))
        out.append({**a,
                    'n_cliff_molecules_ours': tp + fp,
                    'n_cliff_molecules_moleculeace': tp + fn,
                    'recall_of_their_cliffs': (tp / (tp + fn)) if (tp + fn) else None,
                    'share_of_ours_in_theirs': (tp / (tp + fp)) if (tp + fp) else None,
                    'matthews_correlation_pooled': mcc,
                    'matthews_correlation_per_target_median': (
                        float(np.median(per)) if per else None),
                    'matthews_correlation_per_target_min': (
                        per[0] if per else None),
                    'matthews_correlation_per_target_max': (
                        per[-1] if per else None),
                    'n_targets_with_a_correlation': len(per)})
    # A correlation of zero is defined and ranks above a negative correlation.
    out.sort(key=lambda r: (r['matthews_correlation_pooled'] is not None,
                            r['matthews_correlation_pooled']), reverse=True)
    return out


def print_pooled(pooled, limit=20):
    print('\n  pooled over the targets, best agreement with MoleculeACE\'s '
          'own labels first.')
    print('  "ours only" and "theirs only" are molecules. The correlation is '
          'recomputed from the pooled counts,')
    print('  and the median is over targets, so a rule that fails on one '
          'target cannot hide in the pool.\n')
    header = (f"    {'similarity':30s} {'gap':32s} {'ours':>7s} "
              f"{'theirs':>7s} {'both':>7s} {'oursOnly':>9s} "
              f"{'theirsOnly':>11s} {'MCC':>7s} {'medMCC':>7s} {'minMCC':>7s}")
    print(header)
    for r in pooled[:limit]:
        def _f(v):
            return 'n/a' if v is None else f'{v:7.4f}'
        print(f"    {r['similarity']:30s} {r['gap']:32s} "
              f"{r['n_cliff_molecules_ours']:>7d} "
              f"{r['n_cliff_molecules_moleculeace']:>7d} {r['both']:>7d} "
              f"{r['ours_only']:>9d} {r['theirs_only']:>11d} "
              f"{_f(r['matthews_correlation_pooled'])} "
              f"{_f(r['matthews_correlation_per_target_median'])} "
              f"{_f(r['matthews_correlation_per_target_min'])}")


def read_partial(path, identity, *, inputs=None, folds=None, count_only=False):
    """Use the same completed targets for the next attempt and the progress report."""
    if inputs is not None:
        from experiments.papers.paper3_results import check_benchmark_target

    done = {}
    separator = ''
    with open(path, 'rb') as fh:
        for line in fh:
            # Preserve an interrupted record when appending the next complete target.
            if inputs is not None and not line.endswith(b'\n'):
                separator = '\n'
            try:
                rec = json.loads(line)
            except (ValueError, RecursionError):
                continue
            if not isinstance(rec, dict) or rec.get('_identity') != identity:
                continue
            target = rec.get('target')
            if not isinstance(target, str):
                continue
            if inputs is not None:
                if target not in inputs or rec.get('_moleculeace_input') != inputs[target]:
                    continue
                # The restart marker belongs only to the progress file.
                rec.pop('_identity')
                try:
                    if identity['named_only']:
                        from experiments.papers.paper3_results import check_benchmark_indices
                        check_benchmark_indices(rec)
                    else:
                        check_benchmark_target(rec, folds)
                except ValueError as exc:
                    if not count_only:
                        print(f'  Ignoring incomplete comparison for {target}. {exc}', flush=True)
                    continue
            done[target] = None if count_only else rec
    return done, separator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--targets', default=None,
                    help='comma-separated CSV stems, for example '
                         'CHEMBL214_Ki. Default: all 30.')
    ap.add_argument('--data-dir', default=DATA_DEFAULT,
                    help=f'where the CSVs live. Default {DATA_DEFAULT}')
    ap.add_argument('--output', default=OUT_DEFAULT)
    ap.add_argument('--named-only', action='store_true',
                    help='score only the named rules in cliff_rules.RULES, '
                         'not every similarity-by-gap pairing')
    ap.add_argument('--force-rerun', action='store_true',
                    help='discard targets finished by an earlier attempt '
                         '(<output>.partial.jsonl) and recompute every one')
    ap.add_argument('--no-fetch', action='store_true',
                    help='never reach the network; use --data-dir or an '
                         'installed MoleculeACE package only')
    args = ap.parse_args()

    names = ([t.strip() + '.csv' if not t.strip().endswith('.csv')
              else t.strip() for t in args.targets.split(',')]
             if args.targets else None)
    paper3 = os.environ.get('KIRBY_PAPER3') == '1'
    papers = paper3 and bool(os.environ.get('KIRBY_PAPERS_RUN'))
    if papers:
        from experiments.cliffs import pair_checkpoints
        from experiments.papers.paper3_results import MOLECULEACE_TARGETS, check_benchmark_target

        folds = [0] if os.environ.get('KIRBY_PAPER3_SMOKE') == '1' else list(range(5))

        expected = sorted(f'{name}.csv' for name in MOLECULEACE_TARGETS)
        if names is not None and sorted(names) != expected:
            print('Expected all 30 distinct MoleculeACE targets for Papers', file=sys.stderr)
            return 2

    paths = []
    if args.no_fetch:
        if os.path.isdir(args.data_dir):
            paths = sorted(os.path.join(args.data_dir, f)
                           for f in os.listdir(args.data_dir)
                           if f.endswith('.csv') and f != 'datasets.csv')
        if not paths and not papers:
            paths = installed_package_files()
        if names:
            keep = set(names)
            paths = [p for p in paths if os.path.basename(p) in keep]
        if not paths and papers:
            print(f'Missing private MoleculeACE files in {args.data_dir}', file=sys.stderr)
            return 2
        if not paths:
            print(f'no CSVs in {args.data_dir} and MoleculeACE is not '
                  f'importable. Drop --no-fetch to download them.')
            return 2
    else:
        paths = fetch(args.data_dir, names)

    if papers:
        if sorted(Path(p).name for p in paths) != expected:
            print('Expected all 30 distinct MoleculeACE CSV files for Papers', file=sys.stderr)
            return 2
        inputs = {Path(p).stem: pair_checkpoints._file(Path(p)) for p in paths}

    print('=' * 78)
    print('CLIFF RULES AGAINST MOLECULEACE\'S OWN LABELS')
    print('  van Tilborg, Alenicheva & Grisoni 2022, JCIM 62:5938')
    print(f'  targets: {len(paths)}')
    which = ('the named ones' if args.named_only
             else 'every similarity criterion by every gap criterion')
    print(f'  rules: {which}')
    if os.environ.get('KIRBY_PAPER3') == '1':
        print('  Published flags can include partners outside each training fold.')
    print('=' * 78)

    # Resume. Each target is appended to <output>.partial.jsonl as soon as it
    # finishes and read back on the next attempt, so an interrupted run of 30
    # targets does not start over. The identity carries whether the full grid
    # or only the named rules was asked for, because the two produce different
    # rows for the same target. --force-rerun discards the file.
    partial = args.output + '.partial.jsonl'
    identity = dict(named_only=args.named_only, gap=cr.GAP_COMPARISON,
                    per_fold=paper3, smoke=os.environ.get('KIRBY_PAPER3_SMOKE') == '1')
    done = {}
    separator = ''
    if papers and (os.path.islink(partial) or (os.path.exists(partial) and
            (not os.path.isfile(partial) or os.stat(partial).st_nlink != 1))):
        print(f'Expected a private MoleculeACE progress file at {partial}', file=sys.stderr)
        return 1
    if os.path.exists(partial) and not args.force_rerun:
        options = dict(inputs=inputs, folds=folds) if papers else {}
        done, separator = read_partial(partial, identity, **options)
        if done:
            print(f'  resuming: {len(done)} target(s) already finished in '
                  f'{partial}')
    elif args.force_rerun and os.path.exists(partial):
        if papers:
            os.rename(partial, f'{partial}.prior-{time.time_ns()}')
        else:
            os.remove(partial)

    scoring = {}
    if papers and not args.named_only and len(folds) > 1:
        scoring['progress'] = FoldProgress(args.output + '.folds.jsonl', inputs,
                                           force=args.force_rerun)
    completed = len(done)
    if papers:
        print(f'MoleculeACE progress: {completed}/{len(paths)} targets saved', flush=True)
    t0 = time.time()
    results, failed = [], []
    for path in paths:
        target = os.path.basename(path)[:-4]
        if target in done:
            results.append(done[target])
            print(f'  {target}: already done, read back', flush=True)
            continue
        try:
            res = score_target(path, named_only=args.named_only, **scoring)
            if papers and not args.named_only:
                check_benchmark_target(res, folds)
        except Exception as exc:
            print(f'  FAILED {os.path.basename(path)}: '
                  f'{type(exc).__name__}: {exc}')
            failed.append(os.path.basename(path))
            continue
        if papers:
            if res.get('target') != target or pair_checkpoints._file(Path(path)) != inputs[target]:
                print(f'Changed MoleculeACE input while scoring {target}', file=sys.stderr)
                return 1
            res['_moleculeace_input'] = inputs[target]
        results.append(res)
        os.makedirs(os.path.dirname(partial) or '.', exist_ok=True)
        with open(partial, 'a') as fh:
            fh.write(separator + json.dumps({**res, '_identity': identity},
                                            default=float) + '\n')
            separator = ''
        if papers:
            completed += 1
            print(f'MoleculeACE progress: {completed}/{len(paths)} targets saved', flush=True)

    if papers and failed:
        print(f'Incomplete comparison. Kept {len(results)} targets for the next attempt.', file=sys.stderr)
        return 1
    pooled = pool(results) if results else []
    if paper3:
        for fold in sorted({r['fold'] for r in pooled}):
            print(f'Training fold {fold}')
            print_pooled([r for r in pooled if r['fold'] == fold])
    else:
        print_pooled(pooled)

    payload = {
        'experiment': 'opig_moleculeace_cliff_check',
        'source': 'van Tilborg, Alenicheva & Grisoni 2022, JCIM 62:5938; '
                  'CSVs from molML/MoleculeACE, benchmark_data (not old/ or '
                  'raw/)',
        'what_cliff_mol_is': (
            'MoleculeACE\'s own per-molecule cliff flag: similarity at or '
            'above 0.90 on any of ECFP Tanimoto, scaffold-ECFP Tanimoto or '
            'scaled Levenshtein on the SMILES, with a 1-log-unit potency '
            'difference. It is one published rule, not a reading of nature.'),
        'how_to_read_it': (
            'Our moleculeace rule is an independent implementation of the '
            'same definition, so its agreement is a check on cliff_rules.py. '
            'Every other rule\'s distance from cliff_mol measures how far two '
            'definitions sit apart and in which direction; it does not rank '
            'them.'),
        'split_column_ignored': (
            'The published split is ignored. Paper 3 compares the training '
            'molecules separately in each scaffold fold.'),
        'scope': 'per_fold' if paper3 else 'whole_dataset',
        'gap_comparison': cr.GAP_COMPARISON,
        'named_only': bool(args.named_only),
        'n_targets': len(results),
        'targets_failed': failed,
        'seconds': round(time.time() - t0, 1),
        'pooled': pooled,
        'per_target': results,
    }
    out = args.output
    if papers:
        # A previously finished target can change while another is scoring.
        for path in paths:
            if pair_checkpoints._file(Path(path)) != inputs[Path(path).stem]:
                print(f'Changed MoleculeACE input before saving {path}', file=sys.stderr)
                return 1
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    if papers:
        from experiments.papers.representation_cache import _write_record
        _write_record(Path(out), json.dumps(payload, indent=2, default=float).encode())
    else:
        with open(out, 'w') as fh:
            json.dump(payload, fh, indent=2, default=float)
    print(f'\n  written {out} ({payload["seconds"]}s, {len(results)} targets'
          + (f', {len(failed)} failed' if failed else '') + ')')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
