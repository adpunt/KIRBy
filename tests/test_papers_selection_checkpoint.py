"""Simulated interruptions during the C17 ranking and model fits."""
from pathlib import Path
import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import feature_selection_results as checks, paper2, selection_checkpoint
from test_papers_feature_selection_results import LIMITS, TASK, _writer, c17


def test_experiment_settings_override_login_and_hold_only_c17(monkeypatch, tmp_path):
    row = dict(dataset=TASK)
    worker = dict.fromkeys(checks.VARIABLES.values(), '9000')
    verify = worker.copy()
    paper2.command('python', tmp_path, TASK, 'c17', {}, verify, verify_only=True)
    assert not set(verify).intersection(checks.VARIABLES.values())
    assert 'c17_mrmr' in paper2.hold({}, row, {}, 'c17')
    for values in (None, {}, dict.fromkeys(checks.VARIABLES, 0),
                   dict.fromkeys(checks.VARIABLES, True), dict.fromkeys(checks.VARIABLES, 3.5)):
        settings = dict(paper2=dict(c17_mrmr=values))
        assert 'c17_mrmr' in paper2.hold(settings, row, {}, 'c17')
        assert paper2.hold(settings, row, {}, 'c18') is None
        with pytest.raises(ValueError, match='c17_mrmr'):
            paper2.command('python', tmp_path, TASK, 'c17', settings, worker.copy())
        if values is not None:
            with pytest.raises(ValueError, match='c17_mrmr'):
                paper2.command('python', tmp_path, TASK, 'c17', settings, worker.copy(), verify_only=True)
    options = dict(zip(checks.VARIABLES, LIMITS))
    settings = dict(paper2=dict(c17_mrmr=options))
    assert paper2.hold(settings, row, {}, 'c17') is None
    paper2.command('python', tmp_path, TASK, 'c17', settings, worker)
    for name, value in worker.items():
        monkeypatch.setenv(name, value)
    assert checks.from_environment() == options


def _progress(directory, X, y, *, limits=LIMITS, reverse=False, model=1):
    tr = np.arange(len(y) - 2)
    if reverse:
        tr = tr[::-1]
    return selection_checkpoint.SelectionCheckpoint(
        dict(labels=y, reps={'x': X}, groups=np.arange(len(y)), task_type='regression'),
        {}, directory, TASK, folds=[(tr, np.arange(len(y)-2, len(y)))],
        factories={'m': lambda: SimpleNamespace(setting=model)}, grid={}, metric='rmse', lower=True,
        budgets=[10], widths={'x': X.shape[1]}, limits=limits, version='test', seed=42)


@pytest.mark.parametrize('change', ['feature', 'label', 'limits', 'order', 'model'])
def test_changed_input_cannot_reuse_a_ranking(tmp_path, change):
    X = np.arange(240).reshape((20, 12))
    y = np.arange(20)
    key = dict(kind='ranking', fold=0)
    _progress(tmp_path, X, y).save(list(range(10)), **key)
    assert _progress(tmp_path, X, y).read(**key) == list(range(10))
    if change == 'feature':
        X[3, 7] += 1
    elif change == 'label':
        y[4] += 1
    assert _progress(tmp_path, X, y, limits=(201, 2000, 2000) if change == 'limits' else LIMITS,
                     reverse=change == 'order', model=2 if change == 'model' else 1).read(**key) is None


@pytest.mark.parametrize('prefilter', [None, 140])
def test_ranking_resumes_blocks_in_original_order_without_changing_ties(
        tmp_path, monkeypatch, prefilter):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    width = 153
    X = np.tile(np.arange(width), (30, 1))
    y = np.arange(30) + width
    calls = []
    stop = [None]

    def estimate(feature, target, **kw):
        pair = (int(feature[0, 0]), int(target[0]))
        calls.append(pair)
        if len(calls) == stop[0]:
            raise TimeoutError('simulated wall')
        return (pair[0] * pair[1]) % 7 / 8

    def run(checkpoint):
        return c17._greedy_mrmr(X, y, budget=10, max_features=prefilter,
                                checkpoint=checkpoint, fold=0)

    monkeypatch.setattr(c17, 'estimate_mutual_information_knn', estimate)
    expected = run(None)
    order = calls.copy()
    calls.clear()
    completed = width + selection_checkpoint.ESTIMATES_PER_WRITE
    stop[0] = completed + 3
    with pytest.raises(TimeoutError):
        run(_progress(tmp_path, X, y))
    assert calls == order[:stop[0]]
    stop[0] = None
    calls.clear()
    assert run(_progress(tmp_path, X, y)) == expected
    assert calls == order[completed:]
    calls.clear()
    assert run(_progress(tmp_path, X, y)) == expected and calls == []


def test_finished_budgets_survive_interruption_and_corrupt_score_is_rebuilt(
        monkeypatch, tmp_path, capsys):
    write = _writer(monkeypatch, tmp_path)
    score = c17._model_score
    fitted = []

    def interrupt(x, *args, **kwargs):
        if x.shape[1] == 50:
            raise TimeoutError('simulated wall')
        return score(x, *args, **kwargs)

    monkeypatch.setattr(c17, '_model_score', interrupt)
    with pytest.raises(TimeoutError):
        write()
    file, = tmp_path.glob('*/*.partial.jsonl')
    records = list(map(json.loads, file.read_text().splitlines()))
    completed = [r['key']['budget'] for r in records[1:] if r['key']['kind'] == 'fits']
    assert completed == [10, 25]

    def record(x, *args, **kwargs):
        fitted.append(x.shape[1])
        return score(x, *args, **kwargs)

    monkeypatch.setattr(c17, '_model_score', record)
    monkeypatch.setattr(c17, '_greedy_mrmr', lambda *a, **kw: pytest.fail('repeated ranking'))
    data = write()
    checks.validate(data, TASK, 5, *LIMITS)
    log = capsys.readouterr().out
    assert log.count('resumed mRMR ranking') == 5
    assert log.count('resumed all models') == 2
    fitted.clear()
    repeat = write()
    assert not fitted
    assert repeat['per_budget'] == data['per_budget'] and repeat['summary'] == data['summary']
    records = list(map(json.loads, file.read_text().splitlines()))
    item = next(r for r in records[1:] if r['key'] == dict(kind='fits', fold=0, budget=25))
    item['payload']['checksum'] = 'damaged'
    file.write_text(''.join(json.dumps(r) + '\n' for r in records))
    repaired = write()
    assert len(fitted) == 12
    assert repaired['per_budget'] == data['per_budget']
    fitted.clear()
    checks.validate(write(), TASK, 5, *LIMITS)
    assert not fitted
