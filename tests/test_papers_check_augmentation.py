"""Exercise the two fits, read the saved scores and reconstruct the selected features."""
from pathlib import Path

import numpy as np
import pytest

from experiments.papers import check_augmentation as check, main_augmentation as aug, search_inputs


def test_check_reads_both_methods_and_validates_training_inputs(tmp_path, monkeypatch):
    rng = np.random.default_rng(646)
    train, test = np.arange(64), np.arange(64, 80)
    views = {name: rng.normal(size=(80, 12)) for name in ('first', 'second')}
    extra = {name: rng.normal(size=(80, 3)) for name in aug.donors('logd')}
    data = dict(reps=views, labels=next(iter(extra.values()))[:, 0].copy(),
                groups=np.repeat(np.arange(40), 2), augmentations=extra)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_RESULT_DB', '1')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    monkeypatch.setenv('KIRBY_STANDARD_PRUNED', '1')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'calibrated')
    saved = search_inputs.record('logd', data, train, test, fold=0, n=5, seed=42, suffix=None)
    example = dict(allocation_method='power_2', importance_method='lightgbm_gain',
                   internal_evaluator='lightgbm', rep_count=None)
    original = dict(models=dict(svm=dict(top_budgets=[10], budgets={'10': dict(winners=[example])})))
    (model, grid), = check.requests(original)
    for method in aug.METHODS:
        root = tmp_path / method
        root.mkdir()
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(root))
        result = check.fit('logd', model, grid, data, train, test, saved, method, root)
        assert result['method'] == method and result['model'] == 'svm'
        assert result['metric'] == 'rmse' and np.isfinite(result['score'])
        assert 0 < result['added'] <= result['features']
        assert Path(result['db']).is_relative_to(root)
    with pytest.raises(ValueError, match='Different samples'):
        check.fit('logd', model, grid, data, train, test[::-1], saved, method, root)
