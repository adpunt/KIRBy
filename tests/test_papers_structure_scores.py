"""Synthetic n46 scores, checkpoints and selections. No searches or fits."""
from itertools import product
from pathlib import Path
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.decided_grid import decided_models
from experiments.noise import noise_identity
from experiments.noise.structure_scores import check_structure_scores


TASK = 'logd'


def _sources(folds=(0,), group='fast_knn'):
    from experiments.noise import n46_structure_specific_fixes as n46
    from experiments.noise.noise_helpers import DECIDED_LEVELS
    n39 = n46.n39
    models = [m for m in decided_models(TASK) if m != 'knn']
    roles = noise_identity.hybrid_roles(TASK, {})
    roles['hybrid_bits'] = 'both'
    inputs = ['base_1', 'hybrid', 'hybrid__general2', 'hybrid_bits']
    levels = list(DECIDED_LEVELS[group][1:])
    summary = dict(dataset=TASK, experiment=n46.EXP_ID, noise_condition='sources',
                   metric='rmse', lower_is_better=True,
                   models=models, models_decided=models, model_inputs=inputs,
                   folds_run=list(folds), knn_group=group, sigma_e_levels=levels,
                   n_sources=n39.N_SOURCES, count_distributions=list(n39.COUNT_DISTRIBUTIONS),
                   rhos=list(n39.RHOS), tau_fracs_of_sigma_e=list(n39.TAU_FRACS),
                   has_repeat_measurements=False, real_data_block=[], errors={},
                   input_fingerprint=dict(noise_hybrid_roles=roles, only_folds=list(folds)),
                   unavailable={}, source_exceptions={})
    passes = n39._passes(TASK, n39.COUNT_DISTRIBUTIONS, levels, n39.RHOS,
                         n39.TAU_FRACS, n39.NOISE_DRAWS)
    rows = []
    for f, (cd, lv, rho, tf, draw), m, mi, method in product(
            folds, passes, models, inputs, n39.ARMS):
        if method in ('clean', n39.ARM_TO_BEAT):
            continue
        rows.append(dict(dataset=TASK, experiment=n46.EXP_ID, fold=f,
                         noise_condition='sources|' + n39.cond_key(cd, rho, tf),
                         level=lv, draw=draw, model=m, model_input=f'{m}:{mi}',
                         method=f'sources/{method}', method_setting=f'n_sources={n39.N_SOURCES}',
                         similarity_setting=n46.NO_NB, metric='rmse', lower_is_better=True,
                         score_D=1., score_Dprime=.9, score_clean=.8))
    summary['rows'] = dict(rows_on_disk_at_start=0, rows_written_this_run=len(rows))
    return summary, rows


def _check(summary, rows):
    return list(check_structure_scores(iter(rows), summary, TASK, 'sources', summary['folds_run']))


@pytest.mark.parametrize('folds,group', [((0,), 'full_knn'), ((1, 2, 3, 4), 'fast_knn')])
def test_read_every_source_score_once(folds, group):
    summary, rows = _sources(folds, group)
    checked = _check(summary, rows)
    assert len(checked) == len(rows)
    assert all(a is b for a, b in zip(checked, rows))
    with pytest.raises(ValueError, match='missing'):
        _check(summary, rows[:-1])
    with pytest.raises(ValueError, match='missing'):
        _check(summary, [r for r in rows if not (r['draw'] == 2 and r['fold'] == folds[-1])])


@pytest.mark.parametrize('change', ['duplicate', 'kind', 'level', 'draw', 'fold', 'setting',
                                    'model', 'input', 'missing_rho', 'model_list', 'refusal', 'real',
                                    'dataset', 'metric', 'count', 'missing_clean'])
def test_reject_inconsistent_sources(change):
    summary, rows = _sources()
    if change == 'duplicate':
        rows[-1] = rows[0]
    elif change == 'kind':
        rows[0]['noise_condition'] = 'sources|other'
    elif change == 'level':
        rows[0]['level'] = 0.
    elif change == 'draw':
        rows[0]['draw'] = 3
    elif change == 'fold':
        rows[0]['fold'] = 1
    elif change == 'setting':
        rows[0]['method_setting'] = 'n_sources=9'
    elif change == 'model':
        rows[0]['model'] = 'other'
    elif change == 'input':
        rows[0]['model_input'] = 'hybrid'
    elif change == 'missing_rho':
        summary['rhos'].pop()
        rows = [r for r in rows if 'rho0.7' not in r['noise_condition']]
    elif change == 'model_list':
        removed = summary['models'].pop()
        rows = [r for r in rows if r['model'] != removed]
    elif change == 'refusal':
        rows[0]['score_Dprime'] = float('nan')
    elif change == 'real':
        summary['has_repeat_measurements'] = True
    elif change == 'dataset':
        rows[0]['dataset'] = 'other'
    elif change == 'metric':
        rows[0]['lower_is_better'] = False
    elif change == 'count':
        summary['rows']['rows_on_disk_at_start'] = 1
    elif change == 'missing_clean':
        rows[0]['score_clean'] = None
    with pytest.raises(ValueError):
        _check(summary, rows)


def test_unavailable_input_requires_an_exact_pass_and_reason():
    summary, rows = _sources()
    name = 'herg_ic50|rho0|tau0'
    config = summary['models'][0] + ':hybrid__general2'
    rows = [r for r in rows if not (r['noise_condition'] == 'sources|' + name
                                    and r['model_input'] == config and r['draw'] == 0)]
    key = f'fold0|{name}|1.0|0|{config}'
    reason = 'the per-fold general search gave this model fewer than 2 hybrids with distinct features'
    summary['unavailable'] = {key: reason}
    summary['rows']['rows_written_this_run'] = len(rows)
    assert _check(summary, rows) == rows
    for wrong in ({key: 'the hybrid build failed'}, {key.replace('|0|', '|1|'): reason},
                  {'fold0|' + config: reason}):
        summary['unavailable'] = wrong
        with pytest.raises(ValueError):
            _check(summary, rows)


def test_undefined_variance_omits_two_methods_and_keeps_the_n19_reference():
    summary, rows = _sources()
    name = 'herg_ic50|rho0|tau0'
    label = f'fold0|{name}|1.0|0'
    keep = []
    for r in rows:
        if r['noise_condition'] == 'sources|' + name and r['draw'] == 0:
            if 'within_var' in r['method']:
                continue
            if r['method'] == 'sources/weights_n19_fitted':
                r['score_Dprime'] = float('nan')
        keep.append(r)
    summary['source_exceptions'][label] = dict(distinct_counts=1, residual_df=0)
    summary['rows']['rows_written_this_run'] = len(keep)
    assert _check(summary, keep) == keep
    with pytest.raises(ValueError):
        _check(summary, keep[1:])
    summary['source_exceptions'][label]['residual_df'] = 1
    with pytest.raises(ValueError):
        _check(summary, keep)


def test_retry_requires_previously_saved_and_new_scores(tmp_path, monkeypatch):
    from experiments.noise import n46_structure_specific_fixes as n46
    monkeypatch.setattr(noise_identity, 'expected_ids', lambda exp, ds: {ds: 'a' * 64})
    _, rows = _sources()
    first, second = rows[:2]
    key = [0, 'herg_ic50', 1., 0., 0., 0, first['model'], 'base_1']

    def load():
        return n46._Ckpt(tmp_path, TASK, 'sources', {'test': True})

    ck = load()
    ck.sink.write([first])  # killed before the checkpoint
    ck = load()
    u = ck.unit(ds=TASK, metric=None, task_type='regression', condition=first['noise_condition'],
                level=1., draw=0, fold=0, model=first['model'], mi=first['model_input'],
                X_tr=np.ones((3, 1)), X_va=None, y0=[1, 2, 3], y_clean=None, y_val=[1],
                g_tr=None, factory=None, takes_weight=True)
    u.record['sources_pass'] = {'offset_info': {'residual_df': 0}}
    u.not_applicable('sources/weights_within_var', 'variance unavailable')
    assert ck.sink.is_done(first, [first['model']])
    ck.sink.write([second])
    ck.put(key, u, time.time())
    ck.units.put(['real', 0], {'fold': 0})
    ck = load()
    assert ck.done(key) and ck.done(key) and ck.done(['real', 0])
    assert ck.summary()['units_resumed'] == 1
    assert ck.na_log == {'sources/weights_within_var': {'variance unavailable': 1}}
    assert ck.source_exceptions == {'fold0|herg_ic50|rho0|tau0|1.0|0': {'residual_df': 0}}
    path = Path(ck.sink.path)
    lines = path.read_bytes().splitlines(keepends=True)
    for line in lines:
        path.write_bytes(line)
        assert not load().done(key)


@pytest.mark.parametrize('saved_selection', [False, True])
def test_resume_real_observations_before_skipping_source_fits(monkeypatch, saved_selection):
    from experiments.noise import n46_structure_specific_fixes as n46
    n39 = n46.n39
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n46')
    ck = n46._Ckpt(None, TASK, 'sources', {})
    data = {'labels': np.arange(10.), 'task_type': 'regression'}
    models = [m for m in decided_models(TASK) if m != 'knn']
    entries = dict.fromkeys(models)
    real = {'fold': 0, 'per_configuration': {'previous': {'n19_intercept_a': .2}}}
    ck.units.put(['real', 0], real)
    if saved_selection:
        ck.units.put(['selection', 0], dict(configurations=n46._fold_record(entries), unavailable={}))
    passes = n39._passes(TASK, n39.COUNT_DISTRIBUTIONS, n46.decided_levels(data, TASK, 'gaussian'),
                         n39.RHOS, n39.TAU_FRACS, n39.NOISE_DRAWS)
    for p, model, mi in product(passes, models, n46.MODEL_INPUTS):
        ck.units.put([0, *p, model, mi], dict(record={'sources_pass': {}}))
    monkeypatch.setattr(n46, '_Ckpt', lambda *a: ck)
    monkeypatch.setattr(n46, '_work_data', lambda *a: (data, None, np.arange(10), {}))
    monkeypatch.setattr(n46, 'noise_outer_folds', lambda *a: ([(0, range(8), [8, 9])], 5))
    monkeypatch.setattr(n46, '_models', lambda *a: (models, models, dict.fromkeys(models)))
    monkeypatch.setattr(n46.nc, 'fit_takes_sample_weight', lambda factory: True)
    monkeypatch.setattr(n46, 'input_fingerprint', lambda *a: {})
    monkeypatch.setattr(n46, 'get_domain_metric', lambda data: ('rmse', None, True))
    monkeypatch.setattr(n46, '_selection_entries', lambda *a: entries)
    monkeypatch.setattr(n46, 'pass_configurations', lambda *a, **kw: (None, {}))
    monkeypatch.setattr(n46, 'fold_model_inputs', lambda *a, **kw: ({}, {}, {}))
    monkeypatch.setattr(n39, 'count_shares', lambda cd: (None, 'synthetic'))
    monkeypatch.setattr(n39, 'real_pairs', lambda *a, **kw: pytest.fail('repeated real observations'))
    monkeypatch.setattr(n39, 'draw_structure', lambda *a: pytest.fail('repeated source draw'))
    result = n46._run_sources(data, {}, None, TASK)
    assert result['real_data_block'] == [real]
    assert result['folds']['0'] == n46._fold_record(entries)
    assert result['units_resumed'] == len(passes) * len(models) * len(n46.MODEL_INPUTS)
