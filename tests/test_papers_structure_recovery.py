"""Recover LogD fold 0 from n46 source checkpoints and verify the saved index."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.noise import noise_identity
from experiments.papers import additional_search, check_noise


TASK = 'logd'


def _mock_fits(monkeypatch, n46, shared, models):
    """Keep the source draws, folds, method calls and score files real."""
    calls = []
    entries = {m: {'base': ['synthetic']} for m in models}

    def count_shares(name):
        # The normal count reader can open a second dataset.
        counts = (list(n46.n39.HERG_IC50_COUNT_FALLBACK.values())
                  if name == 'herg_ic50' else [1] * n46.n39.MAX_SOURCES_PER_MOLECULE)
        return np.array(counts) / sum(counts), 'synthetic'

    def matrices(data, *args, train_idx, val_idx, spaces, **kwargs):
        x = data['reps']['synthetic']
        return dict.fromkeys(spaces, (x[train_idx], x[val_idx])), {}, {}

    class Mean:
        def fit(self, x, y, sample_weight=None):
            self.mean = np.average(y, weights=sample_weight)
            return self

    def factories(names, *args, **kwargs):
        return dict.fromkeys(names, Mean)

    def score(dataset, model, factory, x, y, val_x, val_y, metric, fn,
              sample_weight=None, **kwargs):
        calls.append(model)
        mean = factory().fit(x, y, sample_weight).mean
        value = float(fn(val_y, np.full(len(val_y), mean)))
        return value, {metric: value}

    monkeypatch.setattr(n46.n39, 'count_shares', count_shares)
    monkeypatch.setattr(n46.n39, 'fit_offsets', lambda mol, src, val, n, **kw:
                        (np.zeros(n), 1., {'method': 'synthetic'}))
    monkeypatch.setattr(n46.nc, 'cached_oof_predict', lambda ds, x, y, *args, **kw:
                        np.full(len(y), np.mean(y)))
    monkeypatch.setattr(n46, '_selection_entries', lambda *args: entries)
    monkeypatch.setattr(n46, 'pass_configurations', lambda data, *args, **kw:
                        (entries, data['reps']))
    monkeypatch.setattr(n46, 'fold_model_inputs', matrices)
    monkeypatch.setattr(n46, 'get_model_factories', factories)
    monkeypatch.setattr(shared, 'get_model_factories', factories)
    monkeypatch.setattr(n46.dvd, '_fit_score', score)
    return calls


def test_logd_sources_recover_one_score_then_validate_fold_zero(tmp_path, monkeypatch):
    from experiments import _shared

    ids = {TASK: 'a' * 64}
    roles = noise_identity.hybrid_roles(TASK, {})
    models, spaces = noise_identity.model_inputs(TASK, roles)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_N_FOLDS', '5')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n46')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(roles))
    monkeypatch.delenv('KIRBY_NOISE_CONTROLS', raising=False)
    monkeypatch.delenv(additional_search.EXTRA, raising=False)
    monkeypatch.setenv(additional_search.REDUCED, json.dumps({'datasets': [TASK], 'records': ids}))
    from experiments.noise import n46_structure_specific_fixes as n46

    # Other tests may already have imported n46 outside a Papers worker.
    suffix = n46.paper3_layout(n46.EXP_ID)
    monkeypatch.setattr(n46, 'RESULT_LAYOUT', n46.RESULT_LAYOUT.removesuffix(suffix) + suffix)
    monkeypatch.setattr(n46, 'MODEL_INPUTS', tuple(spaces))
    calls = _mock_fits(monkeypatch, n46, _shared, models)
    n = 5028
    data = dict(dataset_name=TASK, task_type='regression', domain='molecular',
                labels=np.linspace(-3, 4, n), groups=np.arange(n) // 4,
                reps={'synthetic': np.arange(n, dtype=float)[:, None]})
    config = {'n_splits': 5, 'only_folds': [0]}
    index = tmp_path / n46.EXP_ID / f'{TASK}.json'
    source = index.with_name(f'{TASK}__sources.json')
    scores = check_noise.score_file(source, {'result_layout': n46.RESULT_LAYOUT})

    def write():
        summary = n46.run(data, config, tmp_path, TASK)
        _shared.save_experiment_results(summary, tmp_path, n46.EXP_ID, TASK,
                                        fingerprint=_shared.input_fingerprint(data, config))

    def verify():
        files = {}
        check_noise._record(files, index)
        check_noise.validate_result(index, TASK, 'n46', [0], json.loads(index.read_text()),
                                    options={}, reduced_search_ids=ids, first_files=files)
        assert check_noise.files_current(index, files)
        return files

    def interrupt(*args, **kwargs):
        assert kwargs['filename_suffix'] == 'sources'
        raise InterruptedError('before writing the source summary')

    with monkeypatch.context() as interrupted:
        interrupted.setattr(_shared, 'save_experiment_results', interrupt)
        with pytest.raises(InterruptedError, match='source summary'):
            write()
    assert not source.exists() and not index.exists()
    original = scores.read_bytes().splitlines(keepends=True)
    units = 36 * len(models) * len(spaces)
    assert len(original) == units * 6
    for attempt in range(2):
        # First after the interrupted write, then after a successful review.
        scores.write_bytes(b''.join(original[:-1]))
        if attempt:
            assert not check_noise.files_current(index, files)
            with pytest.raises(ValueError, match='missing|count|expected'):
                verify()
        calls.clear()
        write()
        files = verify()
        detail = json.loads(source.read_text())
        assert detail['units_computed_this_run'] == 1
        assert detail['units_resumed'] == units - 1
        assert detail['rows']['rows_written_this_run'] == 1
        assert detail['rows']['rows_on_disk_at_start'] == len(original) - 1
        assert calls == [json.loads(original[-1])['model']] * 3
        assert scores.read_bytes().splitlines(keepends=True) == original
