#!/usr/bin/env python3
"""Crash check for the grouped label flip (code name `grouped_flip`), 2026-12-16.

Eight checks, on labels and scaffold groups made here, no dataset and no search:

 1. Only labels inside the chosen scaffold families move; outside them nothing
    moves. The chosen families are recovered from a run at flip probability 1.0,
    not read out of the injector's own plan.
 2. The chosen families cover about the share of training molecules asked for
    (`group_fraction`), at 0.2 and at 0.4.
 3. Inside one family every flip goes the same way: the moved labels all arrive
    at one class, and none of them started there.
 4. Passing no scaffold groups raises, rather than injecting ungrouped noise
    under a grouped name.
 5. At flip rate 0 the training labels come back exactly as delivered and the
    damaged mask is all False.
 6. A molecule gets the same draw in every fold it trains in -- the rule
    tests/test_noise_is_a_property_of_the_molecule.py gates for regression. Two
    measurements: the real per-fold path, and the same path with the flip
    probability and the family selection held fixed across folds. The six
    existing flip models are measured beside it on the same folds.
 7. The whole chain, through experiments.noise.noise_helpers.inject_condition on
    192 molecules with real SMILES.

Run:  python tests/experiments/noise/_smoke_grouped_flip_checks.py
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
         else '/private/tmp/claude-501/s/250334186976/scratchpad')
_tmp = tempfile.mkdtemp(prefix='grouped_flip_checks_', dir=_base)
os.environ['KIRBY_CACHE_DIR'] = os.path.join(_tmp, 'cache')

# No sys.path entry for src/noise_inject. `import noiseInject` is left to
# resolve the way a real run resolves it, which on this workstation on
# 2026-12-16 is /Users/apunt/repos/NoiseInject, a second clone of the same
# repository. Putting src/noise_inject on the path here made these checks pass
# against a copy nothing else loads: src/noise_inject is in KIRBy's .gitignore,
# so it reaches neither a pull on the server nor any other run on this machine.
sys.path.insert(0, os.path.join(_repo, 'src'))
sys.path.insert(0, os.path.join(_repo, 'tests'))
warnings.filterwarnings('ignore')

import numpy as np
from sklearn.model_selection import GroupKFold

# kirby.registry FIRST, and not because of the grouped flip: in the working tree
# of 2026-12-16, find_best_hybrid.py:87 imports kirby.registry at module scope
# while registry.py:396 calls verify_registry() at module scope, which imports
# find_best_hybrid back, so `import experiments._shared` raises ImportError on
# its own. Neither file is touched by the grouped flip.
import kirby.registry  # noqa: F401

t_all = time.time()
failures = []


def check(cond, msg):
    print(('  ok   ' if cond else '  FAIL ') + msg, flush=True)
    if not cond:
        failures.append(msg)


import noiseInject
from noiseInject import NoiseInjectorClassification

print(f'noiseInject loaded from {os.path.realpath(noiseInject.__file__)}')
# What a run imports has to be a copy that HAS the grouped flip in it, whichever
# clone that is. Asserting the path was src/noise_inject instead is what let the
# earlier checks pass against a copy no run loads.
check(hasattr(NoiseInjectorClassification, '_grouped_flip')
      and 'selection_state' in __import__('inspect').signature(
          NoiseInjectorClassification.__init__).parameters,
      'the copy a run imports has the grouped flip and takes selection_state')

from kirby.noise_spec import (NoiseSpec, calibrate, make_noisy_labels,
                              make_noisy_train_labels)
from kirby.noise_spec import CLASSIFICATION_STRATEGIES

# 400 molecules in scaffold families of uneven size (7 to 13), labels 0/1 at
# about half and half -- uneven because real Murcko families are uneven and the
# selection rule counts molecules, not families.
rng = np.random.RandomState(0)
sizes = [7 + (i % 7) for i in range(40)]
groups = np.repeat(np.arange(len(sizes)), sizes).astype(np.int64)
N = len(groups)
y = rng.randint(0, 2, size=N).astype(np.int64)
print(f'{N} molecules in {len(sizes)} scaffold families of {min(sizes)}-'
      f'{max(sizes)} molecules, {int(y.sum())} of them labelled 1')

SEL = 11


def families_hit(y_clean, y_noisy):
    """The scaffold families holding at least one moved label."""
    moved = y_noisy != y_clean
    return set(np.unique(groups[moved]).tolist()), moved


print('\n1. nothing moves outside the chosen families')
inj1 = NoiseInjectorClassification(strategy='grouped_flip', random_state=0,
                                   selection_state=SEL)
y_all_flipped = inj1.inject(y, 1.0, groups=groups, group_fraction=0.2)
chosen, moved_full = families_hit(y, y_all_flipped)
print(f'     at flip probability 1.0: {int(moved_full.sum())} of {N} labels '
      f'moved, in {len(chosen)} families of {len(sizes)}')
check(0 < len(chosen) < len(sizes),
      f'{len(chosen)} families of {len(sizes)} are chosen, not all of them')

for p, seed in ((0.5, 1), (0.9, 2)):
    inj = NoiseInjectorClassification(strategy='grouped_flip', random_state=seed,
                                      selection_state=SEL)
    y_n = inj.inject(y, p, groups=groups, group_fraction=0.2)
    hit, moved = families_hit(y, y_n)
    outside = ~np.isin(groups, sorted(chosen))
    check(hit <= chosen and not moved[outside].any(),
          f'flip probability {p}, flip seed {seed}: every moved label is in a '
          f'chosen family ({int(moved[outside].sum())} outside), '
          f'{int(moved.sum())} moved in {len(hit)} families')

print('\n2. the chosen families cover the share asked for')
for f in (0.2, 0.4):
    inj = NoiseInjectorClassification(strategy='grouped_flip', random_state=0,
                                      selection_state=SEL)
    y_n = inj.inject(y, 1.0, groups=groups, group_fraction=f)
    hit, _ = families_hit(y, y_n)
    covered = float(np.isin(groups, sorted(hit)).mean())
    # The rule stops at the closest approach to f and families run to 13
    # molecules of 400, so one family of slack is 0.0325.
    check(abs(covered - f) <= 0.033,
          f'group_fraction {f}: the {len(hit)} families holding a moved label '
          f'cover {100 * covered:.1f}% of the {N} molecules')

print('\n3. the flips inside one family go one way')
one_way, both_ways = 0, []
for gid in sorted(chosen):
    g_mask = groups == gid
    m = g_mask & moved_full
    if not m.any():
        continue
    arrived = np.unique(y_all_flipped[m]).tolist()
    started = np.unique(y[m]).tolist()
    if len(arrived) == 1 and arrived[0] not in started:
        one_way += 1
    else:
        both_ways.append((gid, arrived, started))
check(not both_ways and one_way > 0,
      f'{one_way} families moved labels, each toward one class only and none '
      f'away from it' + (f'; two-way families: {both_ways[:3]}' if both_ways else ''))

print('\n4. no scaffold groups raises')
try:
    NoiseInjectorClassification(strategy='grouped_flip',
                                random_state=0).inject(y, 0.3)
    check(False, 'the injector with no groups should raise')
except ValueError as e:
    check('group assignment' in str(e),
          f'the injector with no groups raises ValueError: {str(e)[:70]}...')
except Exception as e:
    check(False, f'the injector with no groups raised {type(e).__name__}: {e}')

spec = NoiseSpec(strategy='grouped_flip', target_effective_noise=0.03,
                 noise_seed=3, selection_seed=SEL)
try:
    make_noisy_train_labels(y, spec, np.arange(320), is_clf=True, groups=None)
    check(False, 'make_noisy_train_labels with no groups should raise')
except ValueError as e:
    check('scaffold-group id per molecule' in str(e),
          f'make_noisy_train_labels with no groups raises ValueError: '
          f'{str(e)[:70]}...')
except Exception as e:
    check(False, f'make_noisy_train_labels with no groups raised '
                 f'{type(e).__name__}: {e}')

print('\n5. flip rate 0 returns the labels as delivered')
tr0 = np.arange(320)
spec0 = NoiseSpec(strategy='grouped_flip', target_effective_noise=0.0,
                  noise_seed=3, selection_seed=SEL)
y0, _ = make_noisy_train_labels(y, spec0, tr0, is_clf=True, groups=groups)
check(np.array_equal(y0, y[tr0]),
      f'make_noisy_train_labels at level 0: {int((y0 != y[tr0]).sum())} of '
      f'{len(tr0)} training labels moved')

print('\n6. the same molecule gets the same draw in every fold it trains in')
LEVEL = 0.03
gkf = GroupKFold(n_splits=5)
folds = [tr for tr, _ in gkf.split(np.zeros((N, 1)), y, groups)]


def disagreements(condition, held_fixed):
    """Molecule-fold pairs whose flip disagrees with the molecule's first fold.

    held_fixed: inject with the flip probability and the family selection of
    fold 0 in every fold, so only the per-molecule draw can differ.
    """
    sp = NoiseSpec(strategy=condition, target_effective_noise=LEVEL,
                   noise_seed=3, selection_seed=SEL)
    needs_groups = sp.needs_groups
    first = {}
    bad = pairs = 0
    fixed_mag = None
    if held_fixed:
        g_ref = groups[folds[0]] if needs_groups else None
        fixed_mag = calibrate(y[folds[0]], sp, is_clf=True, groups=g_ref)
    for tr in folds:
        if held_fixed:
            y_col = make_noisy_labels(
                y, sp, is_clf=True, magnitude=fixed_mag,
                groups=(groups if needs_groups else None),
                reference_groups=(groups[folds[0]] if needs_groups else None))
            y_tr = np.asarray(y_col)[tr]
        else:
            y_tr, _ = make_noisy_train_labels(
                y, sp, tr, is_clf=True,
                groups=(groups if needs_groups else None))
        flipped = np.asarray(y_tr) != y[tr]
        for pos, f in zip(tr, flipped):
            pairs += 1
            if pos not in first:
                first[pos] = bool(f)
            elif first[pos] != bool(f):
                bad += 1
    return bad, pairs


print('     condition           per-fold path   selection+rate held fixed')
rows = []
for cond in ('grouped_flip',) + tuple(CLASSIFICATION_STRATEGIES):
    bad_real, pairs = disagreements(cond, held_fixed=False)
    bad_fixed, _ = disagreements(cond, held_fixed=True)
    rows.append((cond, bad_real, bad_fixed, pairs))
    print(f'     {cond:<20}{bad_real:>5} of {pairs:<6}{bad_fixed:>10} of {pairs}')
gf = [r for r in rows if r[0] == 'grouped_flip'][0]
check(gf[2] == 0,
      f'grouped_flip with the flip probability and the family selection of fold '
      f'0 used in every fold: {gf[2]} of {gf[3]} molecule-fold pairs disagree '
      f'with the molecule\'s first training fold')
check(gf[1] == 0,
      f'grouped_flip on the real per-fold path: {gf[1]} of {gf[3]} '
      f'molecule-fold pairs disagree with the molecule\'s first training fold')
for cond, bad_real, bad_fixed, pairs in rows[1:]:
    check(bad_real == 0,
          f'{cond} on the real per-fold path: {bad_real} of {pairs} '
          f'molecule-fold pairs disagree')

print('\n7. end to end through inject_condition')
from experiments.noise import noise_helpers as H
from experiments.dataset_policy import noise_groups_for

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
g_s, n_groups_s, largest_s = noise_groups_for(data)
check(g_s is not None and n_groups_s > 1,
      f'{len(smiles)} molecules fall into {n_groups_s} scaffold families, '
      f'largest {100 * largest_s:.1f}% of the molecules')
tr_s = np.arange(int(0.8 * len(smiles)))

y_n, mask, prov = H.inject_condition(data, 'bace', 'grouped_flip', 0.05, 0,
                                     train_idx=tr_s)
check(prov.get('condition') == 'grouped_flip',
      f"inject_condition kept the name: condition={prov.get('condition')!r}, "
      f"level_unit={prov.get('level_unit')!r}")
check(np.array_equal(mask, np.asarray(y_n) != y_s[tr_s]),
      f'the damaged mask is exactly the training labels that moved '
      f'({int(mask.sum())} of {len(tr_s)})')
hit_s = set(np.unique(g_s[tr_s][mask]).tolist())
check(0 < len(hit_s) < n_groups_s,
      f'the damaged labels sit in {len(hit_s)} scaffold families of '
      f'{n_groups_s}')

y_n0, mask0, prov0 = H.inject_condition(data, 'bace', 'grouped_flip', 0.0, 0,
                                        train_idx=tr_s)
check(not mask0.any() and np.array_equal(np.asarray(y_n0), y_s[tr_s]),
      f'inject_condition at level 0: mask all False '
      f'({int(mask0.sum())} True) and the labels as delivered')


# 8. Held-out molecules can be given the same condition on a scaffold-aware
#    split. A scaffold-aware fold puts a whole family on one side, so the
#    training families and the held-out families share no family: choosing the
#    families among the TRAINING molecules and then looking for them among the
#    held-out molecules found none, and the injector raised. grouped_shifted,
#    the regression condition of the same shape, is measured on the same split.
print('\n8. held-out molecules get the condition on a scaffold-aware split')
from kirby.noise_spec import TrainingNoise

_r = np.random.RandomState(0)
_n, _nfam = 400, 50
_g = np.repeat(np.arange(_nfam), _n // _nfam)
_yc = _r.randint(0, 2, _n)
_fams = _r.permutation(_nfam)
_te = np.where(np.isin(_g, _fams[:10]))[0]
_tr = np.where(~np.isin(_g, _fams[:10]))[0]
_shared = len(set(_g[_tr].tolist()) & set(_g[_te].tolist()))
check(_shared == 0,
      f'the split is scaffold-aware: {len(_tr)} training and {len(_te)} '
      f'held-out molecules share {_shared} scaffold families')
for _s, _y, _clf, _p in [('grouped_flip', _yc, True, {'group_fraction': 0.4}),
                         ('grouped_shifted', _r.randn(_n).astype(float), False, {})]:
    _spec = NoiseSpec(strategy=_s, target_effective_noise=0.05, noise_seed=7,
                      selection_seed=11, params=_p)
    try:
        _out = TrainingNoise(_y, _spec, _clf, groups=_g).held_out(_te, _tr)
        _moved = int((np.asarray(_out) != _y[_te]).sum())
        check(True, f'{_s}: held_out returned, {_moved} of {len(_te)} '
                    f'held-out labels moved')
    except Exception as _e:
        check(False, f'{_s}: held_out raised {type(_e).__name__}: '
                     f'{str(_e)[:90]}')

print(f'\n{time.time() - t_all:.1f}s in all')
if failures:
    print(f'{len(failures)} FAILED')
    sys.exit(1)
print('all passed')
