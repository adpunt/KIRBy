"""Exercise the two fits, read the saved scores and reconstruct the selected features."""
import json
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
    from experiments import _shared
    from kirby.find_best_hybrid import BUILTIN_METRICS, get_model

    rebuild = _shared.build_fold_hybrid
    def check_rebuild(views, held, labels, bp, **kwargs):
        assert type(kwargs['model']) is type(get_model(model, 'regression'))
        assert (kwargs['metric_fn'], kwargs['lower_is_better']) == BUILTIN_METRICS['rmse']
        assert kwargs['precomputed_alloc_scores'] is bp.rep_scores
        np.testing.assert_array_equal(labels, data['labels'][train])
        np.testing.assert_array_equal(kwargs['groups'], data['groups'][train])
        return rebuild(views, held, labels, bp, **kwargs)
    monkeypatch.setattr(_shared, 'build_fold_hybrid', check_rebuild)
    for method in aug.METHODS:
        root = tmp_path / method
        root.mkdir()
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(root))
        result = check.fit('logd', model, grid, data, train, test, saved, method, root)
        assert result['method'] == method and result['model'] == 'svm'
        assert result['metric'] == 'rmse' and np.isfinite(result['score'])
        assert 0 < result['added'] <= result['features']
        assert Path(result['db']).is_relative_to(root)
    monkeypatch.setattr(_shared, 'search_on_fold', lambda *a, **k: pytest.fail('repeated fit'))
    (root / 'check.json').rename(root / 'interrupted.json')
    resumed = check.fit('logd', model, grid, data, train, test, saved, method, root)
    assert resumed['score'] == result['score'] and resumed['added'] == result['added']
    monkeypatch.setattr(_shared, 'build_fold_hybrid', lambda *a, **k: pytest.fail('repeated rebuild'))
    assert check.fit('logd', model, grid, data, train, test, saved, method, root) == resumed
    (root / 'check.json').write_text(json.dumps(dict(resumed, added=0)))
    with pytest.raises(ValueError, match='Changed saved'):
        check.fit('logd', model, grid, data, train, test, saved, method, root)
    with pytest.raises(ValueError, match='Changed training'):
        check.fit('logd', model, dict(grid, budgets=[25]), data, train, test, saved, method, root)
    with pytest.raises(ValueError, match='Different samples'):
        check.fit('logd', model, grid, data, train, test[::-1], saved, method, root)


def test_capped_and_uncapped_ignore_outer_test_labels_when_features_are_added(tmp_path, monkeypatch):
    """The four ARC examples kept zero. Exercise a donor that carries the signal."""
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_RESULT_DB', '1')
    monkeypatch.setenv('KIRBY_TUNE', '0')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    rng = np.random.default_rng(646)
    task = 'herg_ki'
    train, held = np.arange(64), np.arange(64, 80)
    views = {name: rng.normal(size=(80, 12)) for name in ('first', 'second')}
    extra = {name: rng.normal(size=(80, 3)) for name in aug.donors(task)}
    labels = next(iter(extra.values()))[:, 0].copy()
    grid = check.added_grid()
    assert grid == dict(models=['svm'], budgets=[10], allocation_methods=['power_2'],
                        importance_methods=['lightgbm_gain'], internal_evaluators=['lightgbm'],
                        rep_counts=[None])

    def fits(folder, y):
        data = dict(reps=views, labels=y, groups=np.repeat(np.arange(40), 2), augmentations=extra)
        saved = search_inputs.record(task, data, train, held, fold=0, n=5, seed=42, suffix=None)
        scores = {}
        for method in ('capped', 'uncapped'):
            cache = folder / method
            cache.mkdir(parents=True)
            monkeypatch.setenv('KIRBY_CACHE_DIR', str(cache))
            result = check.fit(task, 'svm', grid, data, train, held, saved, method, cache, verify_selection=True)
            assert result['feature_signature'] and result['selection_sha256']
            assert result['added'] > 0 and result['metric'] == 'rmse'
            if method == 'capped':
                assert result['features'] <= result['budget']
            else:
                assert result['features'] > result['budget']
            assert check.fit(task, 'svm', grid, data, train, held, saved, method, cache, verify_selection=True) == result
            scores[method] = {k: result[k] for k in ('features', 'added', 'admission_scores', 'score')}
        return scores

    scores = fits(tmp_path / 'original', labels)
    changed = labels.copy()
    changed[held] = 1000. * np.arange(len(held))
    assert fits(tmp_path / 'changed', changed) == scores


def test_resume_checks_code_before_reading_scores(tmp_path, monkeypatch):
    proof = dict(run=str(tmp_path), revision='before', version='3.11', versions={},
                 machine='x86_64', files={}, settings={'SLURM_JOB_ID': '1', 'OMP_NUM_THREADS': '1'})
    monkeypatch.setattr(check, 'evidence', lambda root: proof)
    with check._session(tmp_path, tmp_path, False):
        with pytest.raises(ValueError, match='already running'):
            with check._session(tmp_path, tmp_path, True):
                pytest.fail('Same check started twice')
    proof['settings']['SLURM_JOB_ID'] = '2'
    with check._session(tmp_path, tmp_path, True):
        assert len(list(tmp_path.glob('environment*.json'))) == 2
    proof['revision'] = 'after'
    with pytest.raises(ValueError, match='Changed revision'):
        with check._session(tmp_path, tmp_path, True):
            pytest.fail('Changed code')
    (tmp_path / 'outside').symlink_to(tmp_path.parent)
    with pytest.raises(ValueError, match='without links'):
        with check._session(tmp_path, tmp_path, True):
            pytest.fail('Unsafe link')


def test_private_augmentation_sources_survive_a_change_of_allocation(tmp_path, monkeypatch):
    import hashlib

    marker = tmp_path / '.kirby-augmentation.json'
    source = tmp_path / 'src' / 'example.py'
    source.parent.mkdir()
    source.write_text('value = 1')
    setup = tmp_path / 'setup.sh'
    setup.write_text('true')
    hashes = {p.relative_to(tmp_path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (setup, source)}
    marker.write_text(json.dumps(hashes, sort_keys=True))
    monkeypatch.setattr(check.subprocess, 'check_output', lambda *a, **kw: pytest.fail('No Git here'))
    first = check._revision(tmp_path, [source])
    assert first == 'files-' + check._digest(hashes)
    assert check._revision(tmp_path, [source]) == first
    extra = tmp_path / 'new.py'
    extra.write_text('value = 3')
    with pytest.raises(ValueError, match='private'):
        check._revision(tmp_path, [source])
    extra.unlink()
    setup.write_text('false')
    with pytest.raises(ValueError, match='private'):
        check._revision(tmp_path, [source])
    setup.write_text('true')
    with pytest.raises(ValueError, match='private'):
        check._revision(tmp_path, [extra])
    source.write_text('value = 2')
    with pytest.raises(ValueError, match='private'):
        check._revision(tmp_path, [source])
    source.unlink()
    source.symlink_to(setup)
    with pytest.raises(ValueError, match='private'):
        check._revision(tmp_path, [source])
