"""Check Paper 3 noise settings and the labels sent to the per-fold search."""
from unittest.mock import patch
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ['KIRBY_PAPER3'] = '1'

import numpy as np

from experiments.noise import (
    n43_noise_aware_training as n43, n44_detect_and_clean as n44,
    n45_detector_grading as n45, n46_structure_specific_fixes as n46,
    n47_noise_measurements as n47, noise_helpers as nh, similarity_space as ss,
)
from kirby.noise_spec import ALL_CLASSIFICATION_STRATEGIES

reg = dict(task_type='regression', labels=np.arange(12), reps={})
for mod in (n43, n44, n45):
    assert mod.default_conditions({'task_type': 'classification'}) == list(ALL_CLASSIFICATION_STRATEGIES)
    assert 'outlier_only_p05' in mod.default_conditions(reg)
    assert not set(mod.default_conditions(reg)) & set(nh.PAPER3_CUT_CONDITIONS)
assert len(n43.LNL_METHODS) == 9 and 'weighted_hybrid' in n43.FEATURE_SPACES
assert not n44.CONFORMAL_FLAG_SETTINGS
assert not {'conformal_bh', 'conformal_rescaled'} & set(n45.SCORE_DETECTORS)
assert n45.BASE_INPUTS == ('base_1',)
assert n44.MODEL_INPUTS == n45.MODEL_INPUTS == n46.MODEL_INPUTS == n47.CONFIGURATION_SPACES
for names in ss.GROUP_SPACES.values():
    assert not any(s.startswith('base_2') for s in names)
for ds in n44.CUTOFF_DATASETS:
    assert n44.cutoff_sweep(reg, ds, fold=3, conditions=['gaussian'],
                            levels=[0.5], cleanups=['remove'])['fold'] == 3
with patch.dict('os.environ', KIRBY_NOISE_PROMOTE='n44', KIRBY_PAPER3='1'):
    large = dict(reg, labels=range(6000))
    for ds in nh.CLEAN_BASE_DATASETS:
        assert nh.decided_levels(large, ds, 'gaussian') == nh.DECIDED_LEVELS['full_knn']
        assert nh.decided_levels(large, ds, 'censoring') == nh.DECIDED_CENSORING_LEVELS['full_knn']
    assert nh.decided_levels(large, 'logd', 'gaussian') == nh.DECIDED_LEVELS['fast_knn']
    with patch.object(n46, 'sweep_conditions') as sweep:
        n46.run(reg, {}, None, 'herg_ic50')
        assert sweep.call_args.kwargs['default_conditions'] == list(n46.STRUCTURE_PASSES)
assert nh.REP_LIST_FROM['herg_ic50'] == 'herg_ki'
assert len(n43.decided_models('herg_ic50', 'general')) == 2
tr = np.array([1, 3, 5, 10])
va = np.array([2, 4, 6])
with patch.object(nh, 'fold_configurations', return_value={}) as search:
    for delta in (0, 0.25, 0.5):
        nh.pass_configurations(reg, 'herg_ki', 0, tr, 5, tr + delta)
        labels = search.call_args.kwargs['train_labels']
        if delta:
            assert np.array_equal(labels[tr], tr + delta)
            assert np.array_equal(labels[va], va)
        else:
            assert labels is None
    assert len({c.kwargs['condition_suffix'] for c in search.call_args_list}) == 3
assert np.array_equal(reg['labels'], np.arange(12))
roles = ss.hybrid_roles(json.dumps(dict(hybrid_bits='neighbors',
                                        hybrid_counts__svm='both',
                                        hybrid_counts__dnn='configuration')))
with patch.object(ss, 'RESTRICTED_ROLES', roles):
    data = dict(reg, reps={k: np.arange(24).reshape(12, 2) for k in roles})
    data['reps']['hybrid_bits'] %= 2
    built, missing, _ = nh.fold_model_inputs(data, 'herg_ki', 'svm', {}, train_idx=tr,
                                             val_idx=va, y_train=tr, spaces=tuple(roles))
    assert set(built) == set(roles) and not missing
from experiments._shared import save_experiment_results
clf = dict(reg, task_type='classification')
with TemporaryDirectory(dir='/Volumes/seagate' if os.path.ismount('/Volumes/seagate') else os.environ['TMPDIR']) as directory:
    for module in (n46, n47):
        status = (n46.run if module == n46 else n47._run_one_condition)(
            clf, {}, directory, 'smoke', noise_condition='uniform')
        save_experiment_results(status, directory, module.EXP_ID, 'smoke',
                                filename_suffix='uniform')
        filename = Path(directory) / module.EXP_ID / 'smoke__uniform.json'
        result = json.loads(filename.read_text())
        assert result['result_status'] == 'skipped', result
        assert not nh.previous_noise_layout(module.EXP_ID, result)
        assert nh.previous_noise_layout(module.EXP_ID, dict(result, result_layout='old'))
    old = dict(result, result_layout='old')
    filename.write_text(json.dumps(old))
    def rerun(*args, **kwargs):
        return result

    with patch.object(nh, 'noise_timing', wraps=nh.noise_timing):
        index = nh.sweep_conditions(
            rerun, n47.EXP_ID, clf, {'n_splits': 5}, directory,
            'smoke', ['uniform'], {})
    assert index['conditions_run_this_time'] == ['uniform']
    assert json.loads(filename.read_text())['result_layout'] == n47.RESULT_LAYOUT
    options = dict(fold=3, conditions=['gaussian'], levels=[0.5], cleanups=['remove'])
    with patch.dict('os.environ', KIRBY_N44_CUTOFF_SWEEP=json.dumps(options)):
        with patch.object(n44, 'sweep_conditions') as sweep:
            n44.run(reg, {'n_splits': 5}, directory, 'herg_ki')
            args = sweep.call_args
            assert args.args[3]['only_folds'] == [3]
            assert args.kwargs['kwargs']['cutoff'] == options
            assert args.args[4] != directory
print('Paper 3 noise checks passed')
