"""Paper 3 n43 recovery using synthetic binary labels and deterministic predictions."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.noise import noise_identity
from experiments.papers import additional_search, check_noise


TASK = 'tz_her2_binary'


@pytest.fixture
def trial(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'src/noise_inject'))
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    identity = {}
    additional_search.configure_identity(identity, TASK, 'paper3', 'n43__uniform')
    for name, value in identity.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    monkeypatch.setenv('KIRBY_NOISE_N_FOLDS', '5')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n43')
    monkeypatch.setenv('KIRBY_NOISE_HYBRID_ROLES', json.dumps(noise_identity.hybrid_roles(TASK, {})))
    ids = {TASK: 'b' * 64}
    monkeypatch.delenv(additional_search.EXTRA, raising=False)
    monkeypatch.setenv(additional_search.REDUCED, json.dumps({'datasets': [TASK], 'records': ids}))
    from experiments.noise import n43_noise_aware_training as n43

    suffix = n43.paper3_layout(n43.EXP_ID)
    monkeypatch.setattr(n43, 'RESULT_LAYOUT', n43.RESULT_LAYOUT.removesuffix(suffix) + suffix)
    n = 5000
    data = dict(dataset_name=TASK, task_type='classification', domain='antibody',
                labels=np.arange(n) % 2, groups=np.arange(n) // 4,
                edit_distances=np.arange(n) % 3,
                reps={'synthetic': (np.arange(n) % 11 / 11.)[:, None]})
    path = tmp_path / n43.EXP_ID / f'{TASK}__uniform.json'
    scores = check_noise.score_file(path, {'result_layout': n43.RESULT_LAYOUT})
    calls, searches = [], []

    def search(*args, **kw):
        searches.append(kw['fold_i'])
        return dict(base=['synthetic'], hybrids=[{'label': 'first'}],
                    recipes={'hybrid': ('first', 'none')},
                    unavailable={'hybrid__general2': 'the per-fold dnn search gave fewer '
                                 'than 2 hybrids with distinct features'})

    def matrices(data, dataset, model, entry, *, train_idx, val_idx, spaces, **kw):
        x = data['reps']['synthetic']
        return ({sp: (x[train_idx], x[val_idx]) for sp in spaces if sp not in entry['unavailable']},
                entry['unavailable'], {'base_1': 'synthetic', 'hybrid': 'first'})

    def method(name, **kwargs):
        def predict(x, y, val, labels):
            calls.append(name)
            details = {'suspicion_scores': x[:, 0]} if name == 'early_learning' else {}
            return {'y_pred': val[:, 0], 'metadata': details}
        return SimpleNamespace(train_and_predict=predict)

    monkeypatch.setattr(n43.n09, '_dnn_fold_entry', search)
    monkeypatch.setattr(n43, 'pass_configurations', lambda data, *args, **kw: (None, data['reps']))
    monkeypatch.setattr(n43, 'fold_model_inputs', matrices)
    monkeypatch.setattr(n43.n09, '_weighted_copy', lambda *a, **kw:
                        (kw['X_hyb_tr'], kw['X_hyb_va'], None))
    monkeypatch.setattr(n43.n09, '_run_baseline', lambda x, y, val, labels, **kw: val[:, 0])
    monkeypatch.setattr(n43, 'get_lnl_method', method)

    def write():
        n43.run(data, {'n_splits': 5, 'only_folds': [0]}, tmp_path, TASK,
                noise_condition='uniform', force_rerun=True)
        return json.loads(path.read_text())

    return SimpleNamespace(module=n43, path=path, scores=scores, calls=calls,
                           searches=searches, write=write, ids=ids)


def test_n43_recovers_a_missing_score_and_rechecks_failed_search(trial, monkeypatch):
    n43 = trial.module
    run_unit = n43.run_unit
    before_checkpoint = {}

    def interrupt(u, *args, **kwargs):
        run_unit(u, *args, **kwargs)
        if u.level:
            before_checkpoint.update(u.record)
            raise RuntimeError('interrupted unit')

    with monkeypatch.context() as interrupted:
        interrupted.setattr(n43, 'run_unit', interrupt)
        with pytest.raises(ValueError, match='interrupted unit'):
            trial.write()
    assert not trial.path.exists()
    original = trial.scores.read_bytes().splitlines(keepends=True)
    methods = set(n43.LNL_METHODS) - n43.REGRESSION_ONLY_LNL
    per_pass = 3 * len(methods)
    assert len(original) == 2 * per_pass
    # Remove a score from the completed pass. The next pass wrote all its
    # scores, including detection grades, before the interruption.
    lost = original.pop(per_pass - 1)
    trial.scores.write_bytes(b''.join(original))
    trial.calls.clear()
    first = trial.write()
    assert first['units_computed_this_run'] == 16
    assert trial.calls[0] == json.loads(lost)['method'].split('/')[1]
    assert len(trial.calls) == 1 + 14 * per_pass
    assert first['unavailable']['n33/*'] and first['unavailable']['n40/*']
    assert first['unavailable']['fold0|level=0|draw=0|hybrid__general2']
    assert not first['errors']
    complete = trial.scores.read_bytes().splitlines(keepends=True)
    assert len(complete) == 16 * per_pass
    assert complete[:2 * per_pass] == [*original, lost]
    checkpoint = Path(first['checkpoint']['units'])
    recovered = next(v['value'] for v in map(json.loads, checkpoint.read_text().splitlines())
                     if v['ckpt_key'] == [0, first['levels'][1], 0])
    assert recovered['detection'] == before_checkpoint['detection']
    assert recovered['detection']['base_1']['early_learning']['detection_n_training'] > 0
    assert recovered['base_scores'] == before_checkpoint['base_scores']
    check_noise.validate_result(trial.path, TASK, 'n43__uniform', [0], first,
                                options={}, reduced_search_ids=trial.ids)

    # A previously failed search could be the last checkpoint for this key.
    stale = json.loads(checkpoint.read_text().splitlines()[-1])
    stale['value'] = {'failed': 'earlier search failure'}
    with checkpoint.open('a') as fh:
        fh.write(json.dumps(stale) + '\n')
    trial.scores.write_bytes(b''.join(complete[:-1]))
    trial.calls.clear()
    trial.searches.clear()
    second = trial.write()
    assert second['units_resumed'] == 15
    assert second['units_computed_this_run'] == 1
    assert trial.searches == [0]
    assert len(trial.calls) == 1
    assert trial.scores.read_bytes().splitlines(keepends=True) == complete
    assert second['noise_provenance'] == first['noise_provenance']
    assert second['unavailable'] == first['unavailable']
    trial.calls.clear()
    third = trial.write()
    assert third['units_resumed'] == 16
    assert third['units_computed_this_run'] == 0
    assert not trial.calls
    assert third['unavailable'] == second['unavailable']
    assert third['noise_provenance'] == second['noise_provenance']
    assert third['summary_by_level'] == first['summary_by_level']


def test_n43_interrupted_n40_keeps_only_the_diagnostics_for_each_fit(tmp_path, monkeypatch):
    from experiments.noise import n43_noise_aware_training as n43

    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv(additional_search.EXTRA, raising=False)
    monkeypatch.setenv(additional_search.REDUCED, json.dumps(
        {'datasets': ['synthetic'], 'records': {'synthetic': 'a' * 64}}))
    args = (tmp_path, n43.EXP_ID, 'synthetic', 'gaussian')
    sink = n43.n07.RowSink(*args)
    units = n43.n07.FoldCheckpoint(*args, tag='units')
    y = np.arange(100, dtype=float)
    u = n43._Unit(ds='synthetic', sink=sink, task_type='regression', condition='gaussian',
                  metric=('rmse', lambda a, b: np.sqrt(np.mean((a - b) ** 2)), True),
                  level=1., draw=0, fold=0, y0=y, y_clean=y, y_val=y, g_tr=None,
                  cmask=None, errors=n43._PapersErrors(), unavailable={})
    u.record['n40']['base_1'] = {
        'tuned': {'lightgbm': {name: {'params': {}, 'chose_default': np.bool_(True)}
                                for name in ('retuned', 'tuned_clean_reused')}},
        'seed_avg': {'lightgbm': {'n_seeds': np.int64(n43.n40.SEED_AVG_N),
                                  'mean_sd_across_seeds': .3}},
        'stack_weights': {'lightgbm': .25, 'dnn': .75},
        'gp': {'ml_noise_normalised': .2, 'ml_noise_label_units': .4,
               'cv_noise_label_units': .8}}
    for name in ('retuned', 'tuned_clean_reused', 'seed_avg', 'stack',
                 'gp_ml_nugget', 'gp_nugget_cv'):
        u.emit(f'n40/{name}', 'synthetic', 'lightgbm', 'base_1',
               lambda: y, lambda: y + 1, lambda: y + 2)
    rows = list(map(json.loads, Path(sink.path).read_text().splitlines()))
    assert rows[-1]['n43_diagnostics'] == {'cv_noise_label_units': .8}
    assert set(rows[-2]['n43_diagnostics']) == {'ml_noise_normalised', 'ml_noise_label_units'}
    interrupted = n43._interrupted_records(n43.n07.RowSink(*args), units)
    recovered = interrupted[units._k([0, 1., 0])]
    assert recovered['n40'] == n43.convert_numpy(u.record['n40'])
    assert recovered['base_scores'] == u.record['base_scores']


@pytest.mark.parametrize('failure', ['dnn search', 'network fit', 'weighted build'])
def test_n43_failures_cannot_record_success(trial, monkeypatch, failure):
    n43 = trial.module

    def fail(*args, **kwargs):
        raise RuntimeError(failure)

    if failure == 'dnn search':
        entry = {'failed': failure}
        monkeypatch.setattr(n43.n09, '_DNN_ENTRY_MEMO', {'synthetic': entry})
        monkeypatch.setattr(n43.n09, '_dnn_fold_entry', lambda *args, **kwargs: entry)
    elif failure == 'network fit':
        monkeypatch.setattr(n43, 'get_lnl_method', fail)
    else:
        monkeypatch.setattr(n43.n09, '_weighted_copy', fail)
    with pytest.raises(ValueError, match=failure):
        trial.write()
    if failure == 'dnn search':
        assert not n43.n09._DNN_ENTRY_MEMO
    assert not trial.path.exists()
    assert not trial.scores.exists() or not trial.scores.stat().st_size
    assert not list(trial.path.parent.glob('*.units.jsonl'))
