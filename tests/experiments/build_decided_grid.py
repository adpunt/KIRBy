"""Write tests/experiments/decided_grid.json from the owner's DECISIONS.md.

    python tests/experiments/build_decided_grid.py

WHY A GENERATED FILE. DECISIONS.md lives in scratchpad/precompute_cuts/ and is
not committed, so the server never sees it. Every experiment reads the
committed JSON through decided_grid.decided_search(); this script is the only
thing that reads DECISIONS.md. Re-run it after any DECISION cell changes and
commit the JSON.

WHAT IT READS. Only the sections whose DECISION cells are filled: Step 1,
Step 2 (v3), Step 3 (v2), the fast-tier table, Step 4, Step 5 (v3), Step 6,
Step 7, Step 8, Step 9. The earlier proposal tables are ignored.

"KEEP ALL STORED". Several decisions say "keep all stored methods" or "keep all
stored rep counts". Which members were stored is read from stored_sets.json
beside DECISIONS.md: the distinct allocation methods, importance methods,
representation counts and internal evaluators present in the slim copies of
result_db (/Volumes/seagate/slim_precompute, pulled 2026-10-03), augmentation
'none', per dataset and per search ('general', 'general_distance').
"""
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# build() imports experiments.dataset_policy, kirby.models.ts_defaults and
# kirby.find_best_hybrid for the per-series and per-time-step rows. Run as the
# docstring says (python tests/experiments/build_decided_grid.py) neither
# package is on the path, so the script raised ModuleNotFoundError before
# writing anything.
for _p in (REPO / 'src', REPO / 'tests', REPO / 'tests' / 'experiments'):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
CUTS_DIR = REPO / 'scratchpad' / 'precompute_cuts'
DECISIONS = CUTS_DIR / 'DECISIONS.md'
STORED = CUTS_DIR / 'stored_sets.json'
OUT = Path(__file__).resolve().parent / 'decided_grid.json'

GENERAL_BUDGETS = [10, 25, 50, 100, 250, 500, 1000, 2000]
DISTANCE_BUDGETS = [10, 25, 50, 100, 250, 500]
GENERAL_EVALUATORS = ['match', 'rf', 'lightgbm', 'dnn']
ALL_ALLOC = ['performance_weighted', 'power_2', 'softmax_T1', 'rank_exp_d0.3',
             'wglobal_power2']
ALL_IMP = ['deeplift', 'lightgbm_gain', 'treeshap']


def _section(text, heading_prefix):
    """Rows of the first markdown table after the heading starting with prefix."""
    lines = text.splitlines()
    start = next(i for i, l in enumerate(lines)
                 if l.startswith('## ') and l[3:].startswith(heading_prefix))
    rows, in_table = [], False
    for l in lines[start + 1:]:
        if l.startswith('## '):
            break
        if l.startswith('|'):
            cells = [c.strip() for c in l.strip().strip('|').split('|')]
            if not in_table:
                in_table = True          # header row
                continue
            if set(''.join(cells)) <= set('-: '):
                continue                 # separator row
            rows.append(cells)
        elif in_table:
            break
    if not rows:
        raise ValueError(f'no table under "## {heading_prefix}"')
    return rows


def _bold(cell):
    m = re.search(r'\*\*(.+?)\*\*', cell)
    if not m:
        raise ValueError(f'no bold DECISION in cell {cell!r}')
    return m.group(1).strip()


def _range(lo_hi, grid):
    lo, hi = (int(x) for x in lo_hi.split('-'))
    return [b for b in grid if lo <= b <= hi]


def _split(s):
    return [x for x in s.split('/') if x and x != 'none']


def _rc_value(s):
    return None if s in ('', 'all') else int(s)


def _rc_list(stored, cut):
    cut = {_rc_value(c) for c in cut}
    order = [2, 3, 5, None]
    have = {_rc_value(s) for s in stored}
    return [r for r in order if r in have and r not in cut]


def _ordered(values, order):
    return [v for v in order if v in values]


def build():
    text = DECISIONS.read_text()
    stored = json.loads(STORED.read_text())
    out = {}

    for r in _section(text, 'Step 1:'):
        out[r[0]] = {'models': _bold(r[-1]).split('+')}

    # Adelaide, 22 December 2026. Retain LightGBM and use DNN in place of
    # the October SVM on the vector TATA task. The distance search uses kNN.
    out['nt_promoter_tata']['models'] = ['lightgbm', 'dnn']

    budgets = {r[0]: _range(_bold(r[-1]), GENERAL_BUDGETS)
               for r in _section(text, 'Step 2 (v3')}

    fast = {r[0] for r in _section(text, 'Fast-tier datasets')}

    imp = {}
    for r in _section(text, 'Step 3 (v2'):
        d = _bold(r[-1])
        st = stored[r[0]]['general']['importance_method']
        if d.startswith('cut '):
            imp[r[0]] = _ordered(set(st) - set(_split(d[4:])), ALL_IMP)
        elif d == 'keep all stored methods' or d.startswith('lightgbm_gain only'):
            imp[r[0]] = _ordered(set(st), ALL_IMP)
        else:
            raise ValueError(f'Step 3 {r[0]}: unread decision {d!r}')

    alloc = {}
    for r in _section(text, 'Step 4:'):
        ds = r[0].split(' (')[0]
        d = _bold(r[-1])
        st = stored[ds]['general']['allocation_method']
        if d.startswith('cut '):
            alloc[ds] = _ordered(set(st) - set(_split(d[4:])), ALL_ALLOC)
        elif (d == 'keep all stored methods'
              or d.startswith('stored three methods only')
              or d.startswith('HELD')):
            # HELD (suzuki): the cut is not taken, so every stored method runs.
            alloc[ds] = _ordered(set(st), ALL_ALLOC)
        else:
            raise ValueError(f'Step 4 {ds}: unread decision {d!r}')

    evals = {}
    for r in _section(text, 'Step 5 (v3'):
        d = _bold(r[-1])
        if d.startswith('cut '):
            evals[r[0]] = [e for e in GENERAL_EVALUATORS if e not in _split(d[4:])]
        elif d == 'keep all four evaluators':
            evals[r[0]] = list(GENERAL_EVALUATORS)
        else:
            raise ValueError(f'Step 5 {r[0]}: unread decision {d!r}')

    rcs = {}
    for r in _section(text, 'Step 6:'):
        d = _bold(r[-1])
        st = stored[r[0]]['general']['rep_count']
        if d.startswith('cut '):
            rcs[r[0]] = _rc_list(st, _split(d[4:]))
        elif d == 'keep all stored rep counts':
            rcs[r[0]] = _rc_list(st, [])
        else:
            raise ValueError(f'Step 6 {r[0]}: unread decision {d!r}')

    dist = {}
    for r in _section(text, 'Step 7:'):
        ds, brange, icut, acut, ecut, rcut, dec = r
        d = _bold(dec)
        if not d.startswith('as proposed'):
            raise ValueError(f'Step 7 {ds}: unread decision {d!r}')
        if 'allocation cut HELD' in d:
            acut = 'none'
        st = stored[ds]['general_distance']
        dist[ds] = {
            'budgets': _range(brange, DISTANCE_BUDGETS),
            'importance_methods': _ordered(
                set(st['importance_method']) - set(_split(icut)), ALL_IMP),
            'allocation_methods': _ordered(
                set(st['allocation_method']) - set(_split(acut)), ALL_ALLOC),
            'internal_evaluators': [
                e for e in ['knn', 'rf', 'dnn', 'lightgbm', 'svm']
                if e in st['internal_evaluator'] and e not in _split(ecut)],
            'rep_counts': _rc_list(st['rep_count'], _split(rcut)),
        }

    aug_keep = {}
    for r in _section(text, 'Step 8:'):
        d = _bold(r[1])
        if d.startswith('cut'):
            aug_keep[r[0]] = []
        elif d.startswith('keep uncapped'):
            aug_keep[r[0]] = ['uncapped']
        else:
            raise ValueError(f'Step 8 {r[0]}: unread decision {d!r}')

    knn = {}
    for r in _section(text, 'Step 9:'):
        d = _bold(r[1])
        knn[r[0]] = d == 'run'

    for ds, entry in out.items():
        g = {
            'models': list(entry['models']),
            'budgets': budgets[ds],
            'importance_methods': imp[ds],
            'allocation_methods': alloc[ds],
            'internal_evaluators': evals[ds],
            'rep_counts': rcs[ds],
            # Step 8 keeps augmentation on the distance search only; whether
            # the general search keeps it too is OPEN in DECISIONS.md, so the
            # general search runs 'none' alone until she decides.
            'aug_conditions': ['none'],
            'speed': 'fast' if ds in fast else 'full',
        }
        searches = {'general': g}
        if ds in dist:
            searches['general_distance'] = dict(
                dist[ds],
                models=list(entry['models']) + (['knn'] if knn[ds] else []),
                aug_conditions=['none'] + aug_keep[ds],
                speed='fast' if ds in fast else 'full')
        out[ds] = searches

    # suzuki (Adelaide, 2026-10-05): power_2 and performance_weighted score
    # identically on 132 of 144 stored general configurations per model and
    # 147 of 180 distance ones, so they build (nearly) the same hybrid. One
    # is dropped: power_2. The rest of the HELD allocation cut stays uncut.
    for kind in ('general', 'general_distance'):
        if kind in out['suzuki']:
            out['suzuki'][kind]['allocation_methods'] = [
                a for a in out['suzuki'][kind]['allocation_methods'] if a != 'power_2']

    # herg_ic50 (Adelaide, 2026-10-05, option a): not one of the 41, no row
    # in DECISIONS.md. Same target and same 10 representations as herg_ki
    # (noise_helpers.REP_LIST_FROM), so it takes herg_ki's decided models and
    # settings for both searches.
    out['herg_ic50'] = json.loads(json.dumps(out['herg_ki']))

    # chembl_qsar (opig_activity_cliff_qsar's three ChEMBL targets): nothing
    # stored, no DECISIONS.md row. Adelaide, 2026-10-05: settings from a
    # similar dataset (herg_ki: small-molecule binding affinity), two models
    # from simple local fits (default settings, chembl_qsar's pruned
    # representations, 5 scaffold folds, mae). Best mae per model: lightgbm
    # first on all three targets; second dnn on fxa and d2, svm on mpro.
    # Fits on fxa and d2 covered 4 and 2 representations when this was set.
    # Script and logs: session scratchpad qsar_fits/.
    out['chembl_qsar'] = json.loads(json.dumps(out['herg_ki']))
    for kind in out['chembl_qsar']:
        knn_tail = ['knn'] if 'knn' in out['chembl_qsar'][kind]['models'] else []
        out['chembl_qsar'][kind]['models'] = ['lightgbm', 'dnn'] + knn_tail

    # One name per ChEMBL target (Adelaide, 2026-11-01), so the run list
    # plans one row per target: chembl_qsar's settings for each.
    #
    # Its own two models per target (Adelaide, 2026-11-04), replacing the
    # lightgbm + dnn pair above on these three names. Each of dnn, lightgbm,
    # svm, rf and xgboost was scored on 5 scaffold folds, rmse, on three
    # inputs: ECFP4, PDV, and a hybrid from one fixed recipe reused across
    # every model and fold (fold 0's lightgbm recipe from the October server
    # run; no model had a search of its own, so those hybrid scores do not
    # stand in for a searched hybrid). tests/experiments/model_choice_test.py,
    # run on the server 2026-11-04.
    #
    # The DNN on fxa and mpro as well (Adelaide, 2026-12-16): d2's pair already
    # held it, fxa's and mpro's did not, so neither of those two targets had a
    # network among its models. Added to the pair rather than replacing a member
    # of it, so fxa runs three models and mpro runs three.
    CHEMBL_QSAR_MODELS = {'d2': ['dnn', 'svm'],
                          'fxa': ['svm', 'lightgbm', 'dnn'],
                          'mpro': ['lightgbm', 'rf', 'dnn']}
    from kirby.datasets.chembl_qsar import TARGETS as CHEMBL_QSAR_TARGETS
    for t in CHEMBL_QSAR_TARGETS:
        assert f'chembl_qsar_{t}' not in out, t
        row = json.loads(json.dumps(out['chembl_qsar']))
        for kind in row:
            knn_tail = ['knn'] if 'knn' in row[kind]['models'] else []
            row[kind]['models'] = list(CHEMBL_QSAR_MODELS[t]) + knn_tail
        out[f'chembl_qsar_{t}'] = row

    # No distance search was ever stored for these three, so Step 7 has no row.
    # Adelaide, 2026-10-05: give them a distance search with their general
    # search's settings and budgets of 100 to 500 features. Models are the
    # two decided ones plus knn where Step 9 runs it.
    for ds in ('bindingdb_kd', 'kiba', 'lhasa_herg'):
        g = out[ds]['general']
        assert 'general_distance' not in out[ds], ds
        out[ds]['general_distance'] = dict(
            g, budgets=[b for b in DISTANCE_BUDGETS if 100 <= b <= 500],
            models=list(g['models']) + (['knn'] if knn[ds] else []),
            aug_conditions=['none'] + aug_keep[ds])

    # Multi-view classification benchmarks (kirby.datasets.multiview): no
    # DECISIONS.md row. Adelaide, 2026-10-23: the search's normal settings --
    # find_best_hybrid's five default downstream models and its default
    # importance methods, allocation methods, internal evaluators and
    # representation counts -- with budgets of 10 to 2000 features. General
    # search only; nothing here measures neighbours.
    for ds in ('mfeat', 'caltech101_7', 'caltech101_20', 'nuswide_object',
               'reuters'):
        assert ds not in out, ds
        out[ds] = {'general': {
            'models': ['dnn', 'lightgbm', 'rf', 'svm', 'xgboost'],
            'budgets': list(GENERAL_BUDGETS),
            'importance_methods': list(ALL_IMP),
            'allocation_methods': list(ALL_ALLOC),
            'internal_evaluators': list(GENERAL_EVALUATORS),
            'rep_counts': [2, 3, 5, None],
            'aug_conditions': ['none'],
            'speed': 'full',
        }}

    # QM9 properties other than the gap (Adelaide, 2026-10-30, for the
    # blueprint transfer): the same molecules and pool as qm9, so qm9's
    # decided models and settings for both searches.
    from kirby.registry import QM9_EXTRA_PROPERTIES
    for p in QM9_EXTRA_PROPERTIES:
        assert f'qm9_{p}' not in out, p
        out[f'qm9_{p}'] = json.loads(json.dumps(out['qm9']))

    # ── Per-series and per-time-step entries, 29 of them, two rows each ────
    #
    # No DECISIONS.md row: these were wired on 2026-12-16 and DECISIONS.md was
    # written on 2026-11-18. Without a row here every search raises
    # UndecidedSearch, even under KIRBY_SEARCH_SPACE=full, because the models
    # still come from entry['general']['models'] (decided_grid.py:302-314).
    #
    # THE MODELS ARE HER PLACEHOLDER PAIRS, not a choice made here. Brief
    # section 6: "Placeholder defaults, kept in their own list so no vector run
    # changes: S = QUANT + FCN; T = LightGBM + LSTM", and "The same pair is the
    # downstream models and the internal evaluators", and "Fast and full tiers
    # for S and T both use the placeholder pair until her framework experiments
    # choose the real defaults". The pairs are read from
    # kirby.models.ts_defaults rather than written again here, so the record and
    # the engine cannot drift apart.
    #
    # THE IMPORTANCE METHODS ARE EVERY METHOD ON HER LIST FOR THAT KIND. Brief
    # section 7: "With the flag off, the default importance list for S or T, in
    # both fast and full, is every method above for that kind. She has not
    # chosen her final 3 yet." Read from kirby.importance.ts_methods.
    #
    # ALLOCATION METHODS AND VIEW COUNTS KEEP THE VECTOR LISTS (brief section 6,
    # that sentence). A view count at or above the pool size resolves to None
    # (find_best_hybrid.py:7592-7599), so with the one raw view of brief section
    # 8 the list [2, 3, 5, None] is one configuration, not four; it becomes four
    # again when she adds the extra views.
    #
    # ⛔ THE BUDGET LIST IS THE VECTOR ONE AND SHE HAS NOT NAMED AN S OR T
    # BUDGET. No document in S_AND_T_IMPLEMENTATION gives a budget list for
    # these datasets; the budget counts features (brief section 7), and these
    # views are 1 to 221 features wide (UCR Crop 1, RoBo6 2, Speck 4, LSST 6,
    # BEANS bats 20, LOBench 40, corporate bonds 81, FI-2010 144, Qlib 157,
    # MASTER 221, the option panel 46). So every budget at or above a view's
    # width selects that whole view. The vector list is used because it is the
    # list every other dataset searches and because nothing is cut; narrowing it
    # to the widths would be a cut she has not made.
    #
    # GENERAL SEARCH ONLY. The distance search is knn and nothing else
    # (decided_grid._knn_only_distance, her sentence of 2026-11-04), and knn is
    # a distance between two samples, which is what dataset_policy's
    # PER_SERIES_SKIP_EXPERIMENTS calls undefined on a view with a time axis.
    # With the transformation into vectors on it would be defined, and she has
    # not asked for it on these datasets, so neither row gets one.
    #
    # WITH THE FLAG ON (the _tabular rows) IT IS A VECTOR RUN. Brief section 5:
    # "Flag on: the whole run is vector input, with the vector defaults: vector
    # models, vector internal evaluators, vector importance methods (00 line
    # 89)." So those rows carry find_best_hybrid's own five-model list and the
    # vector lists on every axis, exactly as the multiview block above does.
    from experiments.dataset_policy import (PER_SERIES_DATASET_NAMES,
                                            PER_TIME_STEP_DATASET_NAMES,
                                            TABULAR_TRANSFORMATION_SUFFIX)
    from kirby.models.ts_defaults import default_models_for
    # ts_importance_methods_for, NOT ts_methods.default_importance_methods_for.
    # The second returns the bare method name ('ts_saliency_abs'); the search
    # computes and stores one name per (method, network) pair
    # ('ts_saliency_abs@fcn_placeholder'), which is what
    # find_best_hybrid.ts_importance_methods_for returns and what
    # _resolve_importance_methods accepts. With the bare names in the grid,
    # apply_decided_grid narrowed every per-series and per-time-step search to
    # names no run can compute. 51 names for per-series, 45 for per-time-step.
    from kirby.find_best_hybrid import ts_importance_methods_for
    _VECTOR_DEFAULT_MODELS = ['dnn', 'lightgbm', 'rf', 'svm', 'xgboost']
    for names, input_kind in ((PER_SERIES_DATASET_NAMES, 'per_series'),
                              (PER_TIME_STEP_DATASET_NAMES, 'per_time_step')):
        pair = default_models_for(input_kind)
        methods = ts_importance_methods_for(input_kind)
        for ds in names:
            assert ds not in out, ds
            out[ds] = {'general': {
                'models': list(pair),
                'budgets': list(GENERAL_BUDGETS),
                'importance_methods': list(methods),
                'allocation_methods': list(ALL_ALLOC),
                'internal_evaluators': list(pair),
                'rep_counts': [2, 3, 5, None],
                'aug_conditions': ['none'],
                'speed': 'full',
            }}
            out[ds + TABULAR_TRANSFORMATION_SUFFIX] = {'general': {
                'models': list(_VECTOR_DEFAULT_MODELS),
                'budgets': list(GENERAL_BUDGETS),
                'importance_methods': list(ALL_IMP),
                'allocation_methods': list(ALL_ALLOC),
                'internal_evaluators': list(GENERAL_EVALUATORS),
                'rep_counts': [2, 3, 5, None],
                'aug_conditions': ['none'],
                'speed': 'full',
            }}
    return out


def main():
    table = build()
    payload = {
        '_source': ('generated by tests/experiments/build_decided_grid.py from '
                    'scratchpad/precompute_cuts/DECISIONS.md and stored_sets.json; '
                    'do not edit by hand'),
        'datasets': table,
    }
    OUT.write_text(json.dumps(payload, indent=1, sort_keys=True) + '\n')
    n_dist = sum('general_distance' in v for v in table.values())
    print(f'wrote {OUT.relative_to(REPO)}: {len(table)} datasets, '
          f'{n_dist} with a distance search decided')


if __name__ == '__main__':
    sys.exit(main())
