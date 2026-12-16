#!/usr/bin/env python3
"""Smoke for the grouped label flip (code name `grouped_flip`), built 2026-12-16.

What it checks, on labels and scaffold groups made here, with no dataset and no
search:

 1. Paper 3 includes grouped_flip.
 2. Every flipped label sits inside a chosen scaffold group; outside them nothing
    moves.
 3. Inside a chosen group every flip goes the SAME way: one target class per
    group, and no label leaves that class.
 4. The groups chosen do not change with the flip rate, and the chosen groups
    cover about `group_fraction` of the molecules.
 5. The injector receives the groups through the whole chain -- inject_condition,
    noise_spec_for, inject_train_labels, make_noisy_train_labels -- and the
    corrupted mask the experiments read lands on chosen groups only.
 6. Omitting the groups raises instead of injecting plain noise under a grouped
    name, and a flip rate above the condition's ceiling raises rather than
    quietly delivering less.
 7. The level is a flip rate: the share of labels that moved tracks the
    level asked for.

Run:  python tests/experiments/noise/_smoke_grouped_flip.py
"""
import os
import sys
import tempfile
import time
import warnings

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS', 'KIRBY_LGBM_THREADS'):
    os.environ.setdefault(_v, '1')
os.environ.setdefault('KMP_DUPLICATE_LIB_OK', 'TRUE')
_here = os.path.dirname(os.path.abspath(__file__))
_repo = os.path.abspath(os.path.join(_here, '..', '..', '..'))
_base = ('/Volumes/seagate' if os.path.ismount('/Volumes/seagate')
         else os.path.join(_repo, 'scratchpad'))
_tmp = tempfile.mkdtemp(prefix='grouped_flip_smoke_', dir=_base)
os.environ['KIRBY_CACHE_DIR'] = os.path.join(_tmp, 'cache')

sys.path.insert(0, os.path.join(_here, '..', '..', '..', 'src'))
sys.path.insert(0, os.path.join(_here, '..', '..', '..', 'src', 'noise_inject'))
sys.path.insert(0, os.path.join(_here, '..', '..'))
warnings.filterwarnings('ignore')

import numpy as np

# kirby.registry FIRST, and not because of anything here: in the working tree of
# 2026-12-16, find_best_hybrid.py:87 imports kirby.registry at module scope while
# registry.py:396 calls verify_registry() at module scope, which imports
# find_best_hybrid back. `import experiments._shared` on its own therefore raises
# ImportError (BUILTIN_METRICS from a partially initialised module). Importing
# registry first breaks the cycle. Neither file is touched by the grouped flip.
import kirby.registry  # noqa: F401

t_all = time.time()
failures = []


def check(cond, msg):
    print(('  ok   ' if cond else '  FAIL ') + msg, flush=True)
    if not cond:
        failures.append(msg)


# 400 molecules in 40 scaffold groups of 10, labels 0/1 at about half and half.
rng = np.random.RandomState(0)
N, N_GROUPS = 400, 40
groups = np.repeat(np.arange(N_GROUPS), N // N_GROUPS).astype(np.int64)
y = rng.randint(0, 2, size=N).astype(np.int64)

import noiseInject
from noiseInject import NoiseInjectorClassification

_ni = os.path.realpath(noiseInject.__file__)
print(f'noiseInject loaded from {_ni}')
check(os.path.join('KIRBy', 'src', 'noise_inject') in _ni,
      'the copy under test is KIRBy/src/noise_inject (pip has a second clone '
      'installed; this script puts KIRBy\'s first on sys.path)')
from kirby.noise_spec import (ALL_CLASSIFICATION_STRATEGIES,
                              CLASSIFICATION_STRATEGIES, GROUPED_STRATEGIES,
                              REGRESSION_STRATEGIES, NoiseSpec,
                              make_noisy_train_labels)

print('\n1. the name is registered, and in the Paper 3 noise grid')
check('grouped_flip' in ALL_CLASSIFICATION_STRATEGIES,
      'grouped_flip is in ALL_CLASSIFICATION_STRATEGIES')
check('grouped_flip' in GROUPED_STRATEGIES,
      'grouped_flip is in GROUPED_STRATEGIES, so it receives the scaffold groups')
check('grouped_flip' not in REGRESSION_STRATEGIES,
      'grouped_flip is not a regression condition')
spec = NoiseSpec(strategy='grouped_flip', target_effective_noise=0.05,
                 noise_seed=3, selection_seed=11)
check(spec.is_classification and spec.needs_groups,
      f'NoiseSpec accepts it: {spec.spec_id}, needs_groups={spec.needs_groups}')
check('grouped_flip' not in CLASSIFICATION_STRATEGIES,
      'grouped_flip is NOT in CLASSIFICATION_STRATEGIES, the swept tuple')

from experiments.noise import noise_helpers as H
clf_data = {'task_type': 'classification'}
check('grouped_flip' in H.conditions_for_task(clf_data),
      f'conditions_for_task: {H.conditions_for_task(clf_data)}')
check('grouped_flip' in H.conditions_for_task(clf_data, promoted=True),
      'conditions_for_task(promoted=True) includes grouped_flip')
check('grouped_flip' in H.decided_conditions(clf_data),
      'decided_conditions includes grouped_flip')
print('\n2-4. what the injector does')
inj = NoiseInjectorClassification(strategy='grouped_flip', random_state=0,
                                  selection_state=11)
y_noisy = inj.inject(y, 0.6, groups=groups, group_fraction=0.2)
moved = y_noisy != y
hit_groups = set(np.unique(groups[moved]).tolist())
share_moved = float(moved.mean())
print(f'     {int(moved.sum())} of {N} labels moved '
      f'({100 * share_moved:.1f}% of molecules), in {len(hit_groups)} groups '
      f'of {N_GROUPS}')
check(moved.any(), 'some labels moved')

# Every molecule outside the chosen groups keeps its label. The chosen groups
# are read back from the injector's own plan, not from the labels that moved.
plan = inj._grouped_flip_targets(y, groups=groups, group_fraction=0.2)
chosen = sorted({int(groups[w[0]]) for _, w in plan if len(w)})
outside = ~np.isin(groups, chosen)
check(not moved[outside].any(),
      f'no label outside the {len(chosen)} chosen groups moved '
      f'({int(moved[outside].sum())} did)')

one_way = True
for gid in chosen:
    g_mask = groups == gid
    to = np.unique(y_noisy[g_mask & moved])
    if len(to) > 1:
        one_way = False
    # No label leaves the class the group is pushed toward.
    if len(to) == 1 and (y[g_mask & moved] == to[0]).any():
        one_way = False
check(one_way, 'every flip inside one group goes toward one class, '
                'and no label leaves that class')

covered = float(np.isin(groups, chosen).mean())
check(abs(covered - 0.2) < 0.051,
      f'the chosen groups cover {100 * covered:.1f}% of the molecules '
      f'(group_fraction 0.2)')

inj2 = NoiseInjectorClassification(strategy='grouped_flip', random_state=99,
                                   selection_state=11)
plan2 = inj2._grouped_flip_targets(y, groups=groups, group_fraction=0.2)
chosen2 = sorted({int(groups[w[0]]) for _, w in plan2 if len(w)})
check(chosen == chosen2,
      'the same selection seed picks the same groups whatever the flip seed, '
      'so the flip rates nest')

print('\n5. the groups reach the injector through the experiment chain')
# Classification noise is injected before splitting.
tr = np.arange(0, 320)
chosen_tr = chosen
levels = (0.02, 0.05, 0.08)
rates = []
for lev in levels:
    sp = NoiseSpec(strategy='grouped_flip', target_effective_noise=lev,
                   noise_seed=3, selection_seed=11)
    y_tr_noisy, _ = make_noisy_train_labels(y, sp, tr, is_clf=True, groups=groups)
    m = y_tr_noisy != y[tr]
    full, _ = make_noisy_train_labels(y, sp, np.arange(N), is_clf=True, groups=groups)
    check(np.array_equal(y_tr_noisy, full[tr]), 'training labels match the same molecules before splitting')
    rates.append(float((full != y).mean()))
    in_chosen = np.isin(groups[tr], chosen_tr)
    check(not m[~in_chosen].any(),
          f'level {lev}: every moved training label is in one of the '
          f'{len(chosen_tr)} groups chosen before splitting')
print(f'     level -> share of labels moved: '
      + ', '.join(f'{l:.2f} -> {r:.4f}' for l, r in zip(levels, rates)))
check(rates == sorted(rates) and rates[0] < rates[-1],
      'the share of labels moved rises with the level')
check(all(abs(r - l) < 0.02 for r, l in zip(rates, levels)),
      'each share lands within 0.02 of the level asked for')

print('\n5b. inject_condition, the one call every noise experiment uses')
# Real SMILES so dataset_policy.noise_groups_for builds Murcko scaffolds rather
# than returning None. 24 scaffolds, 8 molecules each.
cores = ['c1ccccc1', 'c1ccncc1', 'C1CCCCC1', 'c1ccc2ccccc2c1', 'c1cscc1',
         'C1CCNCC1', 'c1ccc(cc1)-c1ccccc1', 'c1cc2cccc3cccc1c23',
         'C1CCOC1', 'c1ccc2[nH]ccc2c1', 'C1CCCC1', 'c1ccc2ncccc2c1',
         'c1ccc2occc2c1', 'C1CCCNC1', 'c1cnc2ccccc2c1', 'C1COCCN1',
         'c1ccc2sccc2c1', 'C1CCCCCC1', 'c1cnccn1', 'C1CNCCN1',
         'c1ccc2[nH]nnc2c1', 'C1CCCCCCC1', 'c1cc2ccccc2cc1', 'C1COCCO1']
tails = ['', 'C', 'CC', 'CCC', 'CO', 'CCO', 'CN', 'CCN']
smiles = [c + t for c in cores for t in tails]
y_s = rng.randint(0, 2, size=len(smiles)).astype(np.int64)
data = {'task_type': 'classification', 'labels': y_s, 'smiles': smiles}
from experiments.dataset_policy import noise_groups_for
g_s, n_groups_s, largest_s = noise_groups_for(data)
check(g_s is not None and n_groups_s > 1,
      f'{len(smiles)} molecules fall into {n_groups_s} scaffold groups, '
      f'largest {100 * largest_s:.1f}% of them')
tr_s = np.arange(0, int(0.8 * len(smiles)))
y_n, mask, prov = H.inject_condition(data, 'bace', 'grouped_flip', 0.05, 0,
                                     train_idx=tr_s)
check(prov.get('condition') == 'grouped_flip',
      f"inject_condition kept the name: condition={prov.get('condition')!r}, "
      f"level_unit={prov.get('level_unit')!r}")
check(mask.any() and float(mask.mean()) < 0.2,
      f'{int(mask.sum())} of {len(tr_s)} training labels are marked damaged '
      f'({100 * float(mask.mean()):.2f}%)')
check(len(np.unique(g_s[tr_s][mask])) < n_groups_s,
      f'the damaged labels sit in {len(np.unique(g_s[tr_s][mask]))} scaffold '
      f'groups of {n_groups_s}, not all of them')
check(np.array_equal(mask, y_n != y_s[tr_s]),
      'the damaged mask is exactly the labels that changed')
y_n0, mask0, _ = H.inject_condition(data, 'bace', 'grouped_flip', 0.0, 0,
                                    train_idx=tr_s)
check(not mask0.any() and np.array_equal(y_n0, y_s[tr_s]),
      'level 0 returns the labels as delivered')

print('\n6. the ways it refuses')
try:
    NoiseInjectorClassification(strategy='grouped_flip',
                                random_state=0).inject(y, 0.3)
    check(False, 'injecting with no groups should raise')
except ValueError as e:
    check('group assignment' in str(e), f'no groups raises: {str(e)[:60]}...')

try:
    sp = NoiseSpec(strategy='grouped_flip', target_effective_noise=0.40,
                   noise_seed=3, selection_seed=11)
    make_noisy_train_labels(y, sp, np.arange(0, 320), is_clf=True, groups=groups)
    check(False, 'a level above the ceiling should raise')
except ValueError as e:
    check('can flip at most' in str(e),
          f'level 0.40 above the ceiling raises: {str(e)[:90]}...')

ceiling = inj.reachable_flip_rate(y, groups=groups, group_fraction=0.2)
print(f'     ceiling at group_fraction 0.2 on these labels: {ceiling:.4f} '
      f'(share of all {N} labels)')
check(0.0 < ceiling < 0.2, 'the ceiling is a share of labels, under 0.2')

try:
    make_noisy_train_labels(y, spec, np.arange(0, 320), is_clf=True, groups=None)
    check(False, 'make_noisy_train_labels with no groups should raise')
except ValueError as e:
    check('scaffold-group id per molecule' in str(e),
          'make_noisy_train_labels with no groups raises')

print('\n7. the six flip models are untouched')
for name in CLASSIFICATION_STRATEGIES:
    sp = NoiseSpec(strategy=name, target_effective_noise=0.10, noise_seed=3,
                   selection_seed=11)
    y_tr_noisy, _ = make_noisy_train_labels(y, sp, np.arange(0, 320),
                                            is_clf=True, groups=groups)
    r = float((y_tr_noisy != y[:320]).mean())
    check(0.0 < r < 0.5, f'{name}: {100 * r:.1f}% of training labels moved')

print(f'\n{time.time() - t_all:.0f}s in all')
if failures:
    print(f'{len(failures)} FAILED')
    sys.exit(1)
print('all passed')
