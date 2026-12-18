#!/usr/bin/env python3
"""Which molecules are in a cliff pair, under every definition, per fold.

THIS IS THE PRODUCER. The other three experiments in this folder read its
stored per-molecule flags rather than recomputing them, so a cliff set that two
of them disagree about cannot exist.

ONE ROW IS one definition on one fold: a coefficient on a representation, cut
at a fixed value or at a share of pairs, crossed with one way of saying how far
apart the labels have to be. Its numbers are the pairs the similarity side
passed, the pairs the gap side also passed, the molecules in at least one of
them, and the gap that produced them in the dataset's own label units.

WHAT THE COUNTS ARE FOR, and what they are not. Her outline says of the
per-molecule cliff counts scattered through the old experiments: "I want to get
rid of these numbers". They are here because a cutoff cannot be chosen without
them -- TBD6 is stated as a share of molecules, so the share IS the setting --
and they are not a result. Nothing downstream reports them as a finding.

WHAT NO ROW CLAIMS. Not which definition is right. Every count is a count of a
stated rule, and a rule that calls more molecules cliffs is not thereby better.
The two experiments that score a definition against something outside it are
the agreement ones.

A HYBRID ROW'S SIMILARITY SIDE READ THE LABELS. A hybrid's features are chosen
using them. Under definition_scope 'per_fold' the labels it read are the fold's
training labels only, so no held-out label reaches the definition; under
'whole_dataset' every label did. Every row carries both
`similarity_used_labels` and `definition_scope`.

Usage, as a unit of the papers ledger:
    python tests/experiments/run_dataset.py cliffs herg_ki \\
        --experiments cliff_sets
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for _p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from experiments._shared import (get_domain_metric,                 # noqa: E402
                                 input_fingerprint,
                                 save_experiment_results)
from experiments.noise import cliff_rules as cr                     # noqa: E402
from experiments.noise import noise_timing                          # noqa: E402
from experiments.noise.cliff_census import _spread, own_repeat_spread  # noqa: E402
from experiments.papers.model_limits import training_size           # noqa: E402
from experiments.cliffs import definitions as D                     # noqa: E402
from experiments.cliffs import settings as S                        # noqa: E402
from experiments.cliffs import search_identity

EXP_ID = 'cliff_sets'

#: The per-molecule flags go in their own file beside the json, because the
#: json would otherwise carry a boolean vector per row.
MASK_SUFFIX = '__molecule_flags.npz'

#: ⛔ ONE BLOCK PER (fold, scope), NOT ONE ARRAY PER DEFINITION. A dataset's
#: settings can ask for 12,740 definitions, and two definition scopes over five
#: folds is 127,400 flags: as one npz member each that is 127,400 zip members,
#: which np.savez_compressed writes one at a time. They go in instead as one
#: array of shape (definitions, molecules), bit-packed along the molecules, with
#: the definition keys beside it. At 1,412 molecules one block is 1.8 MB and the
#: whole file is about 18 MB.
MASK_BLOCK_FIELDS = ('flags', 'keys', 'n_molecules')

#: Which molecules are paired, under every definition, in a second file. Added
#: 2026-11-16: n47's check of whether cliffs come in groups or as lone pairs
#: moves here, under every definition (AC_GRID_TEST_PLAN.md N1, 2026-11-09:
#: "that seems like a much better option"). Every definition on one similarity
#: criterion shares one list of similar pairs ordered by label gap, and its
#: cliff pairs are the last n of that list, so one block per (fold, scope)
#: holds each criterion's list once and each definition's n beside its key.
PAIR_SUFFIX = '__cliff_pairs.npz'


def mask_file(output_dir, dataset_name):
    return Path(output_dir) / EXP_ID / f'{dataset_name}{MASK_SUFFIX}'


def pack_masks(masks):
    """{block name: array} for np.savez_compressed, from
    {(fold, scope): {definition key: flag}}."""
    out = {'gap_comparison': cr.GAP_COMPARISON, **search_identity.arrays()}
    for (fold, scope), here in masks.items():
        if not here:
            continue
        keys = sorted(here)
        n = len(here[keys[0]])
        flags = np.zeros((len(keys), n), dtype=bool)
        for i, k in enumerate(keys):
            flags[i] = here[k]
        stem = f'{int(fold)}|{scope}'
        out[f'{stem}|flags'] = np.packbits(flags, axis=1)
        out[f'{stem}|keys'] = np.asarray(keys)
        out[f'{stem}|n_molecules'] = np.asarray([n])
    return out


def load_masks(output_dir, dataset_name):
    """{f'{fold}|{scope}|{definition key}': per-molecule flag} written by a
    past run, or None where the file is not there. The other experiments read
    this, so they never recompute a cliff set this one already produced."""
    p = mask_file(output_dir, dataset_name)
    if not p.exists():
        return None
    out = {}
    with np.load(p, allow_pickle=False) as z:
        search_identity.check_arrays(z, search_identity.dispatched_ids(), p)
        if z.get('gap_comparison') != cr.GAP_COMPARISON:
            raise ValueError(f'{p} predates inclusive gaps. Rerun cliff_sets.')
        stems = sorted({k.rsplit('|', 1)[0] for k in z.files
                        if k.endswith('|flags')})
        for stem in stems:
            n = int(z[f'{stem}|n_molecules'][0])
            flags = np.unpackbits(z[f'{stem}|flags'], axis=1, count=n)
            for i, key in enumerate(z[f'{stem}|keys']):
                out[f'{stem}|{str(key)}'] = flags[i].astype(bool)
    return out


def pair_file(output_dir, dataset_name):
    return Path(output_dir) / EXP_ID / f'{dataset_name}{PAIR_SUFFIX}'


def matched_pair_file(output_dir, dataset_name):
    return Path(output_dir) / EXP_ID / f'{dataset_name}__matched_pairs.npz'


def save_matched_pairs(output_dir, dataset_name, smiles, pairs):
    """Store structural matches only. Each fold computes its own activity gaps."""
    path = matched_pair_file(output_dir, dataset_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    indices = np.asarray([(int(i), int(j)) for i, j, *_ in pairs],
                         dtype=np.int32).reshape(-1, 2)
    from tempfile import NamedTemporaryFile
    with NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        np.savez_compressed(handle, smiles=np.asarray(smiles, dtype=str), pairs=indices)
    Path(handle.name).replace(path)
    return path


def prepare_matched_pairs(data, output_dir, dataset_name):
    """Build structural matches independently of the per-fold hybrid searches."""
    smiles = data.get('smiles')
    if smiles is None:
        raise ValueError(f'{dataset_name} has no SMILES for matched pairs')
    pairs = data.get('mmp_pairs')
    path = matched_pair_file(output_dir, dataset_name)
    if pairs is None:
        labels = np.asarray(data['labels']).ravel()
        if path.exists():
            with np.load(path) as z:
                if not np.array_equal(smiles, z['smiles']):
                    raise ValueError(f'{path} has different SMILES or molecule order')
                pairs = [(int(i), int(j), float(abs(labels[i] - labels[j])))
                         for i, j in z['pairs']]
            data['mmp_pairs'] = pairs
            return path
        else:
            pairs = D.matched_pairs(smiles, labels)
        data['mmp_pairs'] = pairs
    return save_matched_pairs(output_dir, dataset_name, smiles, pairs)


def pack_pairs(pairs):
    """{block name: array} from {(fold, scope): {definition key: (the
    criterion's gap-ordered pair array, n cliff pairs)}}."""
    out = {'gap_comparison': cr.GAP_COMPARISON, **search_identity.arrays()}
    for (fold, scope), here in pairs.items():
        if not here:
            continue
        keys = sorted(here)
        lists, index, ids = [], [], {}
        for k in keys:
            arr = here[k][0]
            if id(arr) not in ids:
                ids[id(arr)] = len(lists)
                lists.append(np.asarray(arr, dtype=np.int32).reshape(-1, 2))
            index.append(ids[id(arr)])
        stem = f'{int(fold)}|{scope}'
        lengths = np.asarray([len(a) for a in lists], dtype=np.int64)
        out[f'{stem}|pairs'] = (np.concatenate(lists) if lists
                                else np.zeros((0, 2), np.int32))
        out[f'{stem}|list_ends'] = np.cumsum(lengths)
        out[f'{stem}|keys'] = np.asarray(keys)
        out[f'{stem}|list_of_key'] = np.asarray(index, dtype=np.int64)
        out[f'{stem}|n_pairs_of_key'] = np.asarray(
            [int(here[k][1]) for k in keys], dtype=np.int64)
    return out


def load_pairs(output_dir, dataset_name):
    """{f'{fold}|{scope}|{definition key}': (n_cliff_pairs, 2) array of
    molecule positions i < j, in the same positions as the molecule flags},
    or None where the file is not there."""
    p = pair_file(output_dir, dataset_name)
    if not p.exists():
        return None
    out = {}
    with np.load(p, allow_pickle=False) as z:
        search_identity.check_arrays(z, search_identity.dispatched_ids(), p)
        if z.get('gap_comparison') != cr.GAP_COMPARISON:
            raise ValueError(f'{p} predates inclusive gaps. Rerun cliff_sets.')
        stems = sorted({k.rsplit('|', 1)[0] for k in z.files
                        if k.endswith('|pairs')})
        for stem in stems:
            pairs, ends = z[f'{stem}|pairs'], z[f'{stem}|list_ends']
            starts = np.concatenate([[0], ends[:-1]])
            for key, li, n in zip(z[f'{stem}|keys'], z[f'{stem}|list_of_key'],
                                  z[f'{stem}|n_pairs_of_key']):
                block = pairs[starts[li]:ends[li]]
                out[f'{stem}|{str(key)}'] = block[len(block) - int(n):] if n else block[:0]
    return out


def mask_key(fold, definition_key):
    return f'{int(fold)}|{definition_key}'


def folds_of(data, config):
    from experiments.noise.noise_helpers import noise_outer_folds
    return noise_outer_folds(data, {'n_splits': 5, **config})


# Adelaide, 2026-11-16: "keep track of timing". The whole run is one 'run'
# line in <output_dir>/cliff_sets/<dataset>__all.timing.jsonl.gz, with one
# line per fold and definition scope inside it.
@noise_timing.logged_run(EXP_ID)
def run(data, config, output_dir, dataset_name, **kwargs):
    """Every definition on every outer fold, counts and per-molecule flags."""
    print('\n' + '=' * 70)
    print('CLIFF SETS: every definition, per fold')
    print('=' * 70)

    stored = S.read()
    labels = np.asarray(data['labels']).ravel()
    is_clf = data.get('task_type') == 'classification'
    metric_name, _metric_fn, lower_is_better = get_domain_metric(data)
    scopes = S.values('definition_scope', stored)
    folds, n_folds = folds_of(data, config)

    limit = _max_pair_rows()
    # The per-fold context is restricted to training rows before D.masks
    # builds any pair matrix. A whole-dataset context uses every row.
    pair_rows = len(labels)
    if tuple(scopes) == ('per_fold',):
        pair_rows = training_size(dataset_name, [(tr, va) for _, tr, va in folds], pair_rows)
    if pair_rows > limit:
        gb = pair_rows ** 2 * 4 / 1e9
        why = (f'{pair_rows} molecules is over the suite\'s own limit on '
               f'building a pairwise matrix ({limit}, n35.MAX_PAIR_ROWS). One '
               f'similarity matrix at this size is {gb:.1f} GB of 32-bit '
               f'numbers and a definition needs two live at once.')
        print(f'  REFUSED: {why}', flush=True)
        out = {'meta': {'dataset': dataset_name, 'refused': why,
                        'n_molecules': int(len(labels))},
               'rows': [], 'result_status': 'skipped', 'skipped': True}
        save_experiment_results(out, output_dir, EXP_ID, dataset_name,
                                metric_name=metric_name,
                                lower_is_better=lower_is_better,
                                fingerprint=input_fingerprint(data, config))
        return out

    if data.get('smiles') is not None:
        prepare_matched_pairs(data, output_dir, dataset_name)
    spread, spread_info = own_repeat_spread(dataset_name, labels, data=data)
    rows, errors, masks, pairs = [], {}, {}, {}
    fold_records, cost_records = [], []

    for scope in scopes:
        for fold_i, train_idx, val_idx in folds:
            t0 = time.time()
            print(f'\n  fold {fold_i} of {n_folds}, definition scope {scope}: '
                  f'{len(train_idx)} training and {len(val_idx)} held-out '
                  f'molecules', flush=True)
            # The per-fold hybrid searches are inside context_for_fold and
            # are the expensive part of a fold, so they get their own line.
            with noise_timing.timed('context_and_hybrid_searches',
                                    fold=int(fold_i), definition_scope=scope):
                ctx, whole, record = D.context_for_fold(
                    data, dataset_name, train_idx=train_idx, fold_i=fold_i,
                    n_folds=n_folds, stored=stored, scope=scope)
            for name, why in (record['hybrids_refused'] or {}).items():
                print(f'    no hybrid for {name}: {why}', flush=True)
            defs = D.expand(ctx, stored=stored, scope=scope)
            print(f'    {len(defs)} definitions', flush=True)
            with noise_timing.timed('definition_sweep', fold=int(fold_i),
                                    definition_scope=scope,
                                    n_definitions=len(defs)):
                got, errs, cost = D.masks(ctx, defs, verbose=False,
                                          keep_pairs=True)
            t_pairs = time.time()
            for key, why in errs.items():
                errors[f'{scope}|{fold_i}|{key}'] = why
            for d in defs:
                if d.key not in got:
                    continue
                mask, counts = got[d.key]
                grouping = D.pair_grouping(int(counts['n_molecules']),
                                           counts['cliff_pairs'])
                pairs.setdefault((int(fold_i), scope), {})[d.key] = (
                    counts['cliff_pairs_of_criterion'],
                    int(counts['n_cliff_pairs']))
                rows.append(D.row(d, counts, record, extra={
                    'grouping': grouping,
                    'definition_scope': scope,
                    'gap_over_own_repeat_spread': (
                        float(counts['gap_info'].get('cutoff_label_units')
                              / spread)
                        if (spread and counts['gap_info'].get(
                            'cutoff_label_units')) else None),
                    'own_repeat_spread_label_units': spread,
                }))
                if mask is not None:
                    masks.setdefault((int(fold_i), scope), {})[d.key] = mask
            record['seconds'] = round(time.time() - t0, 1)
            # What the pairs and the grouping check cost on top of the sweep:
            # the gap ordering is inside D.masks, timed with it; this is the
            # grouping per definition and the bookkeeping.
            record['seconds_grouping_check'] = round(time.time() - t_pairs, 2)
            record['n_definitions'] = len(defs)
            record['n_definitions_that_did_not_run'] = len(errs)
            fold_records.append(record)
            cost_records.append({'fold': int(fold_i), 'scope': scope,
                                 'seconds': record['seconds'], **cost})
            print(f"    {len(defs) - len(errs)} definitions in "
                  f"{record['seconds']}s, "
                  f"{cost['n_similarity_criteria']} similarity criteria, "
                  f"{cost['megabytes_freed']:.0f} MB of matrices freed",
                  flush=True)

    meta = {
        'dataset': dataset_name,
        'n_molecules': int(len(labels)),
        'n_unique_smiles': (len(set(map(str, data['smiles'])))
                            if data.get('smiles') is not None else None),
        'task_type': data.get('task_type'),
        'label_is_class_mismatch': is_clf,
        'label_spread': _spread(labels),
        'label_median_absolute_deviation': float(
            np.median(np.abs(labels - np.median(labels)))),
        'own_repeat_spread': spread_info,
        'metric': metric_name, 'lower_is_better': lower_is_better,
        'n_outer_folds': int(n_folds),
        'folds_run': [int(f) for f, _, _ in folds],
        'definition_scopes_run': list(scopes),
        'per_fold': fold_records,
        'cost': cost_records,
        'gap_comparison': cr.GAP_COMPARISON,
        'settings': S.record(stored),
        'kramer_noise_floor_pki': cr.KRAMER_NOISE_FLOOR_PKI,
    }
    result = {
        'meta': meta, 'rows': rows, 'errors': errors,
        'what_one_row_is': (
            'one cliff definition on one fold: a coefficient on a '
            'representation, cut at a fixed value or at a share of pairs, '
            'crossed with one way of saying how far apart the labels have to '
            'be. The gap is in the label\'s own units.'),
        'what_no_row_claims': (
            'which definition is right. A rule that calls more molecules '
            'cliffs is not thereby better; the agreement experiments are the '
            'ones that score a definition against something outside it.'),
        'the_counts_are_a_setting_not_a_result': (
            'the share of molecules in a cliff pair is how TBD6 is stated, so '
            'it is here to choose a cutoff with. It is not reported as a '
            'finding.'),
    }
    if data.get('smiles') is not None and data.get('mmp_pairs') is not None:
        meta['matched_pair_file'] = str(matched_pair_file(output_dir, dataset_name))
        meta['n_matched_pairs'] = len(data['mmp_pairs'])
    if pairs:
        t_w = time.time()
        pp = pair_file(output_dir, dataset_name)
        pp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(pp, **pack_pairs(pairs))
        meta['cliff_pair_file'] = str(pp)
        meta['cliff_pair_file_bytes'] = int(pp.stat().st_size)
        meta['seconds_writing_cliff_pairs'] = round(time.time() - t_w, 2)
        meta['how_the_pairs_are_stored'] = (
            'one block per fold and definition scope: every similarity '
            'criterion\'s similar pairs ordered by label gap, once, and per '
            'definition key which list it reads and how many pairs from the '
            'end of it are its cliff pairs. cliff_sets.load_pairs unpacks it.')
        print(f'  cliff pairs written to {pp}, '
              f'{pp.stat().st_size / 1e6:.1f} MB', flush=True)
    if masks:
        p = mask_file(output_dir, dataset_name)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(p, **pack_masks(masks))
        n_flags = sum(len(v) for v in masks.values())
        meta['molecule_flag_file'] = str(p)
        meta['n_molecule_flags_stored'] = n_flags
        meta['n_molecule_flag_blocks'] = len(masks)
        meta['how_the_flags_are_stored'] = (
            'one array per fold and definition scope, of shape (definitions, '
            'molecules), bit-packed along the molecules, with the definition '
            'keys beside it. cliff_sets.load_masks unpacks it.')
        print(f'\n  {n_flags} per-molecule flags in {len(masks)} block(s) '
              f'written to {p}', flush=True)
    save_experiment_results(result, output_dir, EXP_ID, dataset_name,
                            metric_name=metric_name,
                            lower_is_better=lower_is_better,
                            fingerprint=input_fingerprint(data, config))
    print(f'\n  {len(rows)} rows, {len(errors)} definitions did not run',
          flush=True)
    for k, v in list(errors.items())[:5]:
        print(f'    {k}: {v}')
    return result


def _max_pair_rows():
    """The row count above which the suite does not build a pairwise matrix.

    n35.MAX_PAIR_ROWS, which carries its own reason, so this file does not set
    a second limit."""
    from experiments.noise.n35_near_duplicate_disagreement import MAX_PAIR_ROWS
    return int(MAX_PAIR_ROWS)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dataset')
    ap.add_argument('--output', default='tests/results/cliffs')
    ap.add_argument('--matched-pairs-only', action='store_true',
                    help='store structural matches without running any hybrid search')
    ap.add_argument('--folds', default=None,
                    help='comma-separated fold numbers, for a crash check')
    a = ap.parse_args(argv)
    from experiments._shared import load_data
    import experiments.dataset_policy  # noqa: F401
    if a.folds:
        os.environ['KIRBY_NOISE_ONLY_FOLDS'] = a.folds
    data = load_data(a.dataset)
    if a.matched_pairs_only:
        path = prepare_matched_pairs(data, a.output, a.dataset)
        print(f"{a.dataset}: {len(data['mmp_pairs'])} matched pairs in {path}")
        return 0
    run(data, {}, a.output, a.dataset)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
