"""Small checks for the Paper 3 cliff settings, search reuse and recovery."""
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'tests'), str(ROOT / 'tests/experiments')]
from experiments import _shared as shared
from experiments.cliffs import definitions as D, hybrid_metric_scores as H, settings as S
from experiments.cliffs import error_by_cliff_status as E, cliff_sets as P
from experiments.noise import noise_helpers as nh


def check_reuse():
    reps = {'a': np.eye(30), 'b': 1 - np.eye(30)}
    data = dict(reps=reps, labels=np.arange(30.), groups=np.arange(30),
                domain='molecular', task_type='regression')
    search = SimpleNamespace()
    with patch.object(shared, 'fold_searches', return_value={'none': search}) as calls, \
            patch.object(shared, 'get_best_for_downstream', return_value={'blueprint': object()}), \
            patch.object(shared, 'get_model_factories', return_value={}), \
            patch.object(shared, 'fold_hybrid_scoring_kwargs', return_value={}), \
            patch.object(shared, 'build_fold_hybrid', return_value=(None, reps['a'], {})):
        built, refused = D.restricted_hybrids(
            data, 'example', train_idx=np.arange(24), fold_i=0, n_folds=5,
            models=['rf'], objectives=['predictive'], fixed_grid={'example': True})
        assert not refused, refused
        assert calls.call_count == 1
        assert built['hybrid_counts__rf'][0] is built['hybrid_bits__rf'][0]
        reps['b'] = 2 * reps['b']
        D.restricted_hybrids(
            data, 'example', train_idx=np.arange(24), fold_i=0, n_folds=5,
            models=['rf'], objectives=['predictive'], fixed_grid={'example': True})
        assert calls.call_count == 3


def check_settings():
    stored = dict(coefficients=['manhattan', 'dice', 'minkowski_p0.5'],
                  coefficient_rules={'dice': {'representations': ['ecfp4']},
                                     'minkowski_p0.5': {'max_molecules': 5000}})
    assert list(S.coefficients_for(stored, 5001, 'hybrid', 'binary')) == ['manhattan']
    assert len(list(S.coefficients_for(stored, 5000, 'ecfp4', 'binary'))) == 3
    assert H.recovery_percent(1., 2., 1.5) == 50.
    assert H.recovery_percent(1., 1.01, .7) is None
    assert H.recovery_percent(2., 1., 1.) == 0.
    with patch.object(nh, 'noise_outer_folds') as folds:
        P.folds_of({}, {})
        assert folds.call_args.args[1]['n_splits'] == 5
    ctx = D.cr.CliffContext(np.array([1., 3., 4.]), smiles=['CC', 'CCC', 'CC'])
    flag = E.held_out_cliff_flag(ctx, [0, 1], [2], np.ones((3, 3), bool), 2., 'same_as_training')
    assert not flag.any()


def check_error_split():
    import os
    import tempfile
    from sklearn.linear_model import LinearRegression
    from experiments import decided_grid as grid
    from experiments.cliffs import _smoke_units as fixture
    data = fixture.made_up_dataset()
    data['mmp_pairs'] = [(0, 1, .1)]
    setting = dict(fixture.SETTINGS, error_by_cliff_status_model_inputs=['hybrid'])

    def inputs(data, dataset, model, entry, *, train_idx, val_idx, **kwargs):
        x = data['reps']['cont_a']
        return {'hybrid': (x[train_idx], x[val_idx])}, {}, {}

    with tempfile.TemporaryDirectory(dir='/Volumes/seagate' if os.path.ismount('/Volumes/seagate') else os.environ['TMPDIR']) as folder, \
            patch.dict(os.environ, KIRBY_NOISE_ONLY_FOLDS='0', KIRBY_CACHE_DIR=folder), \
            patch.object(S, 'read', return_value=setting), \
            patch.object(grid, 'decided_models', return_value=['example']), \
            patch.object(nh, 'fold_configurations', return_value={}), \
            patch.object(nh, 'fold_model_inputs', inputs), \
            patch.object(E, 'get_model_factories', return_value={'example': LinearRegression}):
        result = E.run(data, {'n_splits': 5}, folder, 'made_up')
        assert result['meta']['n_rows'] > 0, result['errors']
        import json
        saved = json.loads((Path(folder) / E.EXP_ID / 'made_up.json').read_text())
        assert saved.get('result_status') != 'empty'
        assert result['meta']['per_fold'][0]['fits'] == ['example|hybrid']


def check_cleanup():
    from experiments.cliffs import cliff_aware_cleanup as C, _smoke_units as fixture
    import os
    data = fixture.made_up_dataset()
    for ds, condition, model, detector, cleanup, setting in [
            ('herg_ki', 'outlier_p05', 'dnn', 'activity_cliff_aware', 'remove', 'flag_share=0.05'),
            ('herg_ki', 'gaussian', 'svm', 'activity_cliff_aware', 'move_confidence', ''),
            ('logd', 'outlier_p05', 'dnn', 'neighbor_residual', 'oof_smooth', ''),
            ('qm9', 'outlier_p05', 'dnn', 'none', 'shrink_flagged_one_weight', 'flag_share=0.1'),
            ('qm9', 'gaussian', 'dnn', 'activity_cliff_aware', 'move_confidence', '')]:
        assert C.five_test_configurations(ds, condition, model, 'hybrid__general2', {
            'outlier_detection_method': detector, 'label_handling_method': cleanup,
            'label_handling_setting': setting}, prediction_cleanup='move_confidence',
            shrink_cleanup='shrink_flagged_one_weight')
    train = np.arange(72)
    with patch.dict(os.environ, KIRBY_NOISE_PROMOTE='cliff_aware_cleanup'):
        passes = list(C.training_passes(data, 'herg_ki', train, conditions=['gaussian']))
        assert len(passes) == 10
        assert passes[0][0] is data
        for changed, condition, level, repetition in passes[1:]:
            assert condition == 'gaussian' and level > 0
            assert np.array_equal(changed['labels'][72:], data['labels'][72:])
            assert not np.array_equal(changed['labels'][train], data['labels'][train])
    assert C.cross_check([True, False], [False, True])['n_outliers_that_are_cliff_molecules'] == 0


if __name__ == '__main__':
    check_reuse()
    check_settings()
    check_error_split()
    check_cleanup()
    print('Paper 3 cliff checks passed')
