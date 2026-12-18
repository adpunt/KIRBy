"""Synthetic n47 records. No searches, fits or dataset loading."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise.d_vs_dprime import rows_for
from experiments.noise.measurement_scores import check_measurement_scores


def _scores(score):
    return dict(rmse=score, mae=.3, r2=.4, spearman=float('nan'), pearson=.6)


def _row(fold, method, setting, score, clean, *, treated=None, condition='none',
         level=None, draw=0, model='svm', space='base_1'):
    scores = dict(score_D=score, score_clean=clean, all_D=_scores(score), all_clean=_scores(clean),
                  score_Dprime=float('nan') if treated is None else treated,
                  all_Dprime=None if treated is None else _scores(treated))
    row, = rows_for({model: scores}, metric=('rmse', None, True),
                    dataset='logd', experiment='n47', method=method, method_setting=setting,
                    model_input=space, similarity_setting='none', noise_condition=condition,
                    level=level, draw=draw, fold=fold)
    return row


def _summary(folds, rows, **fields):
    return dict(experiment='n47_noise_measurements', task_type='regression', metric='rmse',
                lower_is_better=True, folds_run=list(folds), n_folds=5,
                rows=dict(rows_on_disk_at_start=len(rows) // 2,
                          rows_written_this_run=len(rows) - len(rows) // 2), **fields)


def _injected(folds=(0,), condition='gaussian'):
    records, rows, unavailable = [], [], {}
    ref, injected = {}, {}
    for fold in folds:
        f = f'f{fold}'
        for model in ('svm', 'dnn'):
            for space in ('base_1', 'hybrid'):
                if space == 'hybrid' and model == 'dnn':
                    unavailable[f'{f}|{model}|{space}'] = 'no stored hybrid'
                    continue
                for level, draw in [(0., 0), (1., 0), (1., 1), (1., 2)]:
                    clean = .5 + .01 * fold + (.02 * level if space == 'hybrid' else 0.)
                    score = clean + level * (.1 + draw * .05)
                    rows.append(_row(fold, 'c10_score_drop', 'no_treatment', score, clean,
                                     condition=condition, level=level, draw=draw, model=model, space=space))
                    records.append(dict(fold=fold, model=model, space=space, condition=condition,
                                        level=level, draw=draw, heldout_score=score,
                                        heldout_score_clean_labels_same_features=clean,
                                        heldout_mse=score ** 2, injected_variance=level))
                    pair = dict(score=score, mse=score ** 2)
                    if level:
                        injected.setdefault(space, {}).setdefault('1', {}).setdefault(model, {})[
                            f'l1d{draw}{f}'] = dict(pair, injected_variance=level, fold=f)
                    else:
                        ref.setdefault(space, {}).setdefault(model, {})[f] = pair
    summary = _summary(folds, rows, noise_condition=condition, levels=[0., 1.],
                       draws_per_nonzero_level=3, models=['svm', 'dnn'],
                       configuration_spaces=['base_1', 'hybrid'], unavailable=unavailable,
                       c10=dict(records=records))
    if condition == 'gaussian':
        summary['n27_injected'] = dict(per_fold=dict(reference=ref, injected=injected))
    return rows, summary


def _delivered(folds=(0,), *, twins=False):
    rows, errors, configs = [], [], {}
    shares, alphas = [.25, .5, .7, .8, .9, 1.], [.25, .5, 1.]
    lambdas, draws = [.5, 1., 2.], [0, 1, 2]
    ref, removal, moves = {}, {}, {}
    for fold in folds:
        f = f'f{fold}'
        clean = .45 + .01 * fold
        configs[str(fold)] = dict(svm=dict(n_features={'base_1': 64},
            configurations_unavailable=dict(hybrid='no stored hybrid'),
            held_out_score_correct_labels={'base_1': clean}))
        ref[f] = dict(score=clean, mse=clean ** 2)
        for share in shares[:-1]:
            for draw in range(20):
                score = clean + draw * .001 + .1 * (1 - share)
                removal.setdefault(f'{share:g}', {}).setdefault('svm', {}).setdefault(f'r{draw}', {})[
                    f] = dict(score=score, mse=score ** 2)
                rows.append(_row(fold, 'n27_removal_cost', f'share={share:g}|draw=r{draw}',
                                 clean, clean, treated=score, draw=draw))
        for alpha in alphas:
            score = clean + .01 * alpha
            moves.setdefault(f'{alpha:g}', {}).setdefault('svm', {})[f] = dict(score=score, mse=score ** 2)
            rows.append(_row(fold, 'n27_move_toward_oof', f'alpha={alpha:g}', clean, clean, treated=score))
            if twins:
                for suffix in ('random_twin', 'shuffled_twin'):
                    rows.append(_row(fold, 'n27_move_toward_oof__' + suffix, f'alpha={alpha:g}',
                                     clean, clean, treated=score + .03))
        if fold == 4:
            errors.append(dict(fold=fold, refused='over MAX_PAIR_ROWS', models={}, model_error={}, simex={}))
            continue
        rows.append(_row(fold, 'n37_model_error', 'labels_as_delivered', clean, clean))
        grid = None if fold == 2 else .012345678
        simex = dict(not_run='no positive Gamma intercept')
        if grid is not None:
            simex = dict(s2_grid=grid, per_draw={})
            for lam in lambdas:
                points = dict(mse=[], held_out_score=[])
                simex['per_draw'][f'{lam:g}'] = points
                for draw in draws:
                    score = clean + .03 * lam + draw * .05
                    if draw == 1 and lam == .5:
                        score = float('nan')  # The original row survives outside the SIMEX curve.
                    else:
                        points['mse'].append(score ** 2)
                        points['held_out_score'].append(score)
                    rows.append(_row(fold, 'n37_simex', f'lambda={lam:g}|s2_grid={grid:.6g}',
                                     score, clean, level=lam, condition='simex_gaussian', draw=draw))
        error = dict(held_out_score=clean, mse=clean ** 2 + 1e-16)
        errors.append(dict(fold=fold, models=configs[str(fold)], simex_s2_grid=grid,
                           model_error=dict(svm=dict(base_1=error)), simex=dict(svm=dict(base_1=simex))))
    n27 = dict(shares=shares, repeats=20, alphas=alphas, fold_configurations=configs,
               per_fold=dict(reference=dict(base_1=dict(svm=ref)), removal_cost=dict(base_1=removal),
                             relabelled=dict(base_1=moves)))
    n37 = dict(per_fold=errors, models=['svm'], simex_lambdas=lambdas, simex_draws=draws)
    return rows, _summary(folds, rows, part='labels_as_delivered', n27=n27, n37=n37)


def _read(rows, summary, folds=(0,)):
    return check_measurement_scores(iter(rows), summary, 'logd',
                                    summary.get('part') or summary['noise_condition'], folds)


@pytest.mark.parametrize('folds', [(0,), (1, 2, 3, 4)])
@pytest.mark.parametrize('kind', ['gaussian', 'outlier_p05', 'delivered', 'twins'])
def test_measurements_match_in_any_file_order_and_preserve_the_input_rows(kind, folds):
    data = _delivered(folds, twins=kind == 'twins') if kind in ('delivered', 'twins') else _injected(folds, kind)
    rows, summary = json.loads(json.dumps(data))
    rows.reverse()
    checked = list(_read(rows, summary, folds))
    assert len(checked) == len(rows)
    assert all(a is b for a, b in zip(checked, rows))


def test_undefined_correlation_preserves_the_same_held_out_mse():
    rows, summary = _injected(condition='outlier_p05')
    summary.update(metric='spearman', lower_is_better=False)
    for row, fit in zip(rows, summary['c10']['records']):
        row.update(metric='spearman', lower_is_better=False, score_D=float('nan'), score_clean=.6)
        row['all_clean']['spearman'] = .6
        fit.update(heldout_score=None, heldout_score_clean_labels_same_features=.6)
    assert len(list(_read(rows, summary))) == len(rows)
    rows[1]['all_D']['rmse'] += .1
    with pytest.raises(ValueError, match='MSE'):
        list(_read(rows, summary))


@pytest.mark.parametrize('part', ['injected', 'removal', 'simex'])
def test_extra_success_in_the_summary_has_no_corresponding_score(part):
    if part == 'injected':
        rows, summary = _injected()
        ref = summary['n27_injected']['per_fold']['reference']['base_1']['svm']
        ref['f1'] = ref['f0']
    else:
        rows, summary = _delivered()
        if part == 'removal':
            draws = summary['n27']['per_fold']['removal_cost']['base_1']['0.5']['svm']
            draws['r20'] = draws['r0']
        else:
            measured = summary['n37']['per_fold'][0]['simex']['svm']
            measured['hybrid'] = measured['base_1']
    with pytest.raises(ValueError, match='n47'):
        list(_read(rows, summary))


@pytest.mark.parametrize('case', ['missing', 'duplicate', 'renamed', 'wrong space', 'fold', 'metric',
                                  'damaged', 'clean', 'treatment', 'MSE', 'injected', 'summary', 'count'])
def test_damage_requires_the_same_fit_even_when_other_models_cover_the_draw(case):
    rows, summary = _injected()
    record = summary['c10']['records'][1]
    if case == 'missing':
        rows.pop(1)
        summary['rows']['rows_on_disk_at_start'] -= 1
    elif case == 'duplicate':
        rows[1] = rows[-1]
    elif case == 'renamed':
        rows[1]['method_setting'] = 'other'
    elif case == 'wrong space':
        rows[1]['model_input'] = 'hybrid__general2'
    elif case == 'fold':
        rows[1]['fold'] = 3
    elif case == 'metric':
        rows[1]['lower_is_better'] = False
    elif case == 'damaged':
        rows[1].update(score_D=1.1, all_D=_scores(1.1))
    elif case == 'clean':
        record['heldout_score_clean_labels_same_features'] += .1
    elif case == 'treatment':
        rows[1]['score_Dprime'] = .2
    elif case == 'MSE':
        record['heldout_mse'] += .1
    elif case == 'injected':
        summary['n27_injected']['per_fold']['injected']['base_1']['1']['svm']['l1d0f0']['score'] += .01
    elif case == 'summary':
        summary['c10']['records'].pop(1)
        rows.pop(1)
        summary['rows']['rows_on_disk_at_start'] -= 1
    else:
        summary['rows']['rows_on_disk_at_start'] += 1
    with pytest.raises(ValueError, match='n47'):
        list(_read(rows, summary))


@pytest.mark.parametrize('case', ['reference', 'removal', 'relabel', 'twin', 'gain', 'missing repeat',
                                  'draw order', 'simex', 'grid', 'model error', 'missing score', 'folds'])
def test_delivered_matches_the_specific_treatment_and_draw(case):
    rows, summary = _delivered(twins=True)
    n27 = summary['n27']['per_fold']
    fold = summary['n37']['per_fold'][0]
    if case == 'reference':
        n27['reference']['base_1']['svm']['f0']['score'] += .1
    elif case == 'removal':
        n27['removal_cost']['base_1']['0.25']['svm']['r1']['f0']['score'] += .1
    elif case == 'relabel':
        n27['relabelled']['base_1']['1']['svm']['f0']['mse'] += .1
    elif case == 'twin':
        next(r for r in rows if r['method'].endswith('__random_twin'))['method_setting'] = 'alpha=2'
    elif case == 'gain':
        rows[1]['gain'] += .01
    elif case == 'missing repeat':
        del n27['removal_cost']['base_1']['0.9']['svm']['r17']
    elif case == 'draw order':
        rows[-1]['draw'], rows[-3]['draw'] = rows[-3]['draw'], rows[-1]['draw']
    elif case == 'simex':
        fold['simex']['svm']['base_1']['per_draw']['0.5']['held_out_score'][1] += .01
    elif case == 'grid':
        fold['simex_s2_grid'] = None
    elif case == 'model error':
        fold['model_error']['svm']['base_1']['mse'] += .01
    elif case == 'missing score':
        rows.pop(-2)
        summary['rows']['rows_written_this_run'] -= 1
    else:
        summary['n37']['per_fold'] = []
    with pytest.raises(ValueError, match='n47'):
        list(_read(rows, summary))
