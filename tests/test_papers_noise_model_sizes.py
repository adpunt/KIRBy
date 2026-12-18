"""Exercise the model checks at the hERG IC50 fold sizes without fitting."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import _shared
from experiments.noise import noise_helpers as h


class ModelListChecked(Exception):
    pass


def test_limits_use_the_largest_requested_training_set(monkeypatch):
    folds = [(0, range(9606), range(2402)), (4, range(9607), range(2401))]
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    assert h.model_sample_count(folds, 12008) == 12008
    monkeypatch.setenv('KIRBY_PAPERS_RUN', '1')
    assert h.model_sample_count(folds[:1], 12008) == 9606
    assert h.model_sample_count(folds, 12008) == 9607


@pytest.mark.parametrize('experiment', ['n43', 'n44', 'n46_injected', 'n46_sources'])
def test_svm_eligible_on_training_folds(monkeypatch, experiment, tmp_path):
    from experiments.noise import n43_noise_aware_training as n43
    from experiments.noise import n44_detect_and_clean as n44
    from experiments.noise import n46_structure_specific_fixes as n46
    module = {'n43': n43, 'n44': n44}.get(experiment, n46)
    ds = 'herg_ic50'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0,4')
    data = dict(dataset_name=ds, labels=np.arange(12008, dtype=float),
                reps={}, groups=np.arange(12008), domain='molecular', task_type='regression')
    work = dict(data, labels=np.arange(9802, dtype=float), groups=np.arange(9802))
    monkeypatch.setattr(n46, '_work_data', lambda *a: (work, 'mean', None, None))

    def factories(models, task_type, n_samples):
        assert n_samples == (7842 if module is n46 else 9607)
        assert set(_shared.get_model_factories(models, task_type, n_samples=n_samples)) == {'svm', 'dnn'}
        raise ModelListChecked

    monkeypatch.setattr(module, 'get_model_factories', factories)
    args = data, {'n_splits': 5}, tmp_path, ds
    with pytest.raises(ModelListChecked):
        if experiment == 'n46_injected':
            n46._run_injected(*args, 'censoring')
        elif experiment == 'n46_sources':
            n46._run_sources(*args)
        else:
            module._run_one_condition(*args, noise_condition='gaussian')


def test_ineligible_svm_cannot_silently_leave_dnn_only(monkeypatch):
    from experiments.noise import n46_structure_specific_fixes as n46
    monkeypatch.setenv('KIRBY_PAPERS_RUN', '1')
    with pytest.raises(ValueError, match='svm.*10001 training samples'):
        n46._models('herg_ic50', {}, 10001)
