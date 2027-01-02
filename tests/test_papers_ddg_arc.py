"""Use synthetic training data and a temporary ledger. No Slurm or live results."""
from copy import deepcopy
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np
import pytest

from _papers_search_fixture import write_views
from experiments.orchestrate import runner
from experiments.papers import (check_ginkgo, clean_read, enable_augmentation, full_search_audit,
                                ledger, main_augmentation as aug, search_inputs)
from kirby import hybrid
from test_papers_paper2_start import december  # noqa: F401

fh = importlib.import_module('kirby.find_best_hybrid')
path = Path(__file__).resolve().parents[1] / 'PAPERS_LEDGER_REVIEW' / 'ddg_arc.py'
spec = importlib.util.spec_from_file_location('ddg_arc', path)
ddg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ddg)
TASK, STEP = ddg.TASK, ddg.STEP
KEY = 'search_f2__uncapped'
HEADER = '=== 2027-01-02 18:19:19 python -u /tests/experiments/orchestrate/search_unit.py ddg_combined --fold 2 --n-folds 5\n'
ERROR = ('RuntimeError: Incomplete search at dnn/performance_weighted/deeplift/b=250/ev=rf: '
         'ddg_combined__ocv5f2s42 inner fold 3 failed to build a hybrid with representation count 2, '
         'internal evaluator rf. Invalid uncapped prediction score with 10 augmentation features')


@pytest.mark.parametrize('job', ['', ' ', '1,2', 'all', '0', '123\n'])
def test_no_unscoped_lookup(monkeypatch, job):
    monkeypatch.setenv('SLURM_JOB_ID', job)
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setattr(ddg.subprocess, 'check_output', lambda *a, **kw: pytest.fail('queried Slurm'))
    with pytest.raises(ValueError, match='interactive'):
        ddg.allocation()


def test_current_session_only(monkeypatch):
    monkeypatch.setenv('SLURM_JOB_ID', '1234')
    monkeypatch.setenv('SLURM_CLUSTER_NAME', 'arc')
    monkeypatch.setenv('SLURM_JOB_PARTITION', 'interactive')
    monkeypatch.setattr(ddg.socket, 'gethostname', lambda: 'arc-c297.example')
    good = '1234|interactive|RUNNING|3:57:01|4|16G|arc-c297'

    def query(args, **kwargs):
        assert args[:4] == ['squeue', '-h', '-j', '1234']
        return output

    monkeypatch.setattr(ddg.subprocess, 'check_output', query)
    output = good
    assert ddg.allocation() == good
    for output in (good + '\n' + good, good.replace('16G', '8G'), good.replace('1234', '1235'),
                   good.replace('297', '296'), good.replace('3:57:01', '04:10')):
        with pytest.raises(ValueError):
            ddg.allocation()


def test_private_code_uses_only_the_december_revision(tmp_path, monkeypatch):
    import io
    import tarfile

    path = tmp_path / 'checkout'
    path.mkdir()
    monkeypatch.setattr(ddg, 'REPO', path)
    names = ('src/kirby/hybrid.py', 'tests/experiments/papers/check_ginkgo.py',
             'tests/antibody_baseline_survey.py')

    def output(args, cwd):
        assert cwd == path
        assert args[:6] == ['git', '--no-pager', 'archive', '--format=tar', ddg.REVISION, '--']
        archive = io.BytesIO()
        with tarfile.open(fileobj=archive, mode='w') as stream:
            for name in names:
                entry = tarfile.TarInfo(name)
                entry.size = 4
                stream.addfile(entry, io.BytesIO(b'pass'))
        return archive.getvalue()

    monkeypatch.setattr(ddg.subprocess, 'check_output', output)
    code = ddg.private_code(tmp_path)
    assert all((code / name).read_bytes() == b'pass' for name in names)
    assert not list(path.iterdir())
    for index, extra in enumerate(('../escape.py', 'tests/views.pkl', '/abs.py')):
        names = (extra,)
        folder = tmp_path / str(index)
        folder.mkdir()
        with pytest.raises(ValueError, match='only Python'):
            ddg.private_code(folder)
    assert not (tmp_path / '0' / 'escape.py').exists()
    names = ()
    with pytest.raises(ValueError, match='Incomplete December worker'):
        ddg.private_code(path)


def test_read_only_paths(tmp_path, monkeypatch):
    monkeypatch.setattr(ddg, 'RUN', tmp_path / 'saved')
    monkeypatch.setattr(ddg, 'REPO', tmp_path / 'repo')
    for root in ddg.RUN, ddg.REPO:
        p = root / 'fit'
        ddg.protect('open', (p, 'r', os.O_RDONLY))
        for event, args in [('open', (p, 'w', os.O_WRONLY)), ('sqlite3.connect', (str(p),)),
                            ('os.remove', (p, -1)), ('os.rename', (tmp_path / 'log', p))]:
            with pytest.raises(PermissionError):
                ddg.protect(event, args)
    ddg.protect('open', (tmp_path / 'report.log', 'w', os.O_WRONLY))


def failed_log(root, method='uncapped'):
    key = aug.key(2, method)
    log = runner.log_path(root, TASK, STEP, key)
    log.parent.mkdir(exist_ok=True, parents=True)
    log.write_text(HEADER + ERROR.replace('uncapped', method) + '\n')
    return dict(status='failed', attempts=2, rc=1, log=str(log), job='arc:11:host:22')


def test_match_only_latest_attempt_and_exact_key(tmp_path):
    item = failed_log(tmp_path)
    case = ddg.failure(tmp_path, item, 2, 'uncapped')
    assert (case['model'], case['inner'], case['count'], case['added']) == ('dnn', '3', '2', '10')
    assert ddg.failure(tmp_path, dict(item, status='running'), 2, 'uncapped') is None
    for change in [HEADER + 'KeyboardInterrupt: stopped', HEADER + ERROR.replace('s42', 's51'),
                   HEADER + ERROR.replace('uncapped', 'capped'), HEADER + ERROR.replace('f2s', 'f1s'),
                   HEADER + ERROR.replace('ev=rf', 'ev=gp'), 'TypeError: a different failure']:
        Path(item['log']).write_text(HEADER + ERROR + '\n' + change + '\n')
        assert ddg.failure(tmp_path, item, 2, 'uncapped') is None


class Predict:
    def __init__(self, width=0, error=False):
        self.width = width
        self.error = error

    def fit(self, x, y):
        if self.error and x.shape[1] >= self.width:
            raise ValueError('fit rejected')
        return self

    def predict(self, x):
        return np.zeros(len(x)) if x.shape[1] >= self.width else x[:, 0]


@pytest.mark.skipif(hasattr(hybrid, 'ConstantAugmentation'), reason='Diagnostic runs on the December worker')
@pytest.mark.parametrize('error', [False, True])
def test_identical_error_observed_before_worker_discards_reason(monkeypatch, error):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'isolated')
    x = np.arange(20.).reshape(10, 2)
    y = np.arange(10.)
    metric = fh.BUILTIN_METRICS['spearman'][0]
    with ddg.observe(hybrid) as events:
        score = hybrid._evaluate_allocation(x, x, y, y, model=Predict(error=error), metric_fn=metric)
        with pytest.raises(hybrid.PapersEvaluatorError, match='Invalid capped prediction score'):
            hybrid._augmentation_score(score, hybrid.OBJECTIVE_PREDICTIVE, 'capped', 5)
    assert sys.gettrace() is None
    assert len(events) == 1 and events[0][:3] == ('capped', 5, None)
    assert ('fit rejected' if error else 'constant predictions') in events[0][-1]


def test_nonfinite_predictions_are_not_constant():
    assert 'non-finite values' in ddg.describe([0, 1, 3], [1, np.nan, 1], None)
    assert 'constant labels' in ddg.describe([1, 1], [0, 0], None)
    assert 'varying predictions' in ddg.describe([1, 2], [7, 4], None)
    assert 'check shapes' in ddg.describe([1, 2], [[7], [4]], None)


def write_fold_scores(cfg, saved, data, train, method, inner=3, *, fold=2, evaluator='rf', importance='deeplift'):
    from kirby.hybrid import internal_holdout_split
    cache = aug.cache(cfg, 'pruned', method)
    db, _ = search_inputs._paths(cfg, TASK, 'pruned', fold, method)
    y, g = data['labels'][train], data['groups'][train]
    fit, _ = check_ginkgo._inner_splits(y, g, saved)[inner]
    it, iv = internal_holdout_split(len(fit), y[fit], g[fit], dataset_name=db.stem)
    reps = {name: v[train][fit] for name, v in data['reps'].items()}
    digest = fh._fold_input_hash(reps, y[fit], it, iv)
    meta = clean_read.allocation_meta('spearman', evaluator, inner, digest)
    scores = {name: 0.8 - i * .05 for i, name in enumerate(reps)}
    values = dict(default_scores=scores, metric_scores={name: scores for name in meta['metrics']})
    with fh._cache_root_override(cache):
        path = fh._fold_score_cache_path(db.stem, 'alloc', inner, evaluator, digest)
        fh._save_cache_with_meta(path, meta, values)
        digest = fh._fold_input_hash({k: x[it] for k, x in reps.items()}, y[fit][it])
        path = fh._fold_score_cache_path(db.stem, 'importance', inner, importance, digest)
        meta = dict(kind='fold_importance', method=importance, fold_idx=inner, input_hash=digest)
        fh._save_cache_with_meta(path, meta, {k: np.arange(x.shape[-1]) + 1. for k, x in reps.items()})
    return path


@pytest.fixture
def failure(december, monkeypatch):
    from experiments.noise import noise_helpers
    run = december
    cfg = run.settings()
    cfg['experiments_search'] = 'pruned'
    (run.root / ledger.SETTINGS_NAME).write_text(json.dumps(cfg))
    write_views(cfg, TASK)
    token = enable_augmentation.change(run.root, list(aug.METHODS))
    enable_augmentation.change(run.root, list(aug.METHODS), token)
    run.load()
    cfg = run.settings()
    rng = np.random.default_rng(300)
    data = dict(labels=rng.normal(size=250), groups=np.repeat(np.arange(50), 5),
                reps={v: rng.normal(size=(250, 180)) for v in sorted(full_search_audit._representations(TASK))},
                augmentations={v: rng.normal(size=(250, 40)) for v in aug.donors(TASK)})
    train, held = fh.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'], 5, 42, 'regression')[2]
    with monkeypatch.context() as p:
        for k, v in ledger.settings_env(cfg, 'pruned').items():
            p.setenv(k, v)
        p.setenv('KIRBY_STANDARD_PRUNED', '1')
        p.setenv('KIRBY_TUNE', '0')
        p.setenv('KIRBY_PAPERS_RUN', str(run.root))
        p.setenv(aug.VARIABLE, 'uncapped')
        saved = search_inputs.record(TASK, deepcopy(data), train, held, fold=2, n=5, seed=42,
                                     suffix=None, method='uncapped')
    _, inputs = search_inputs._paths(cfg, TASK, 'pruned', 2, 'uncapped')
    inputs.parent.mkdir(exist_ok=True, parents=True)
    inputs.write_text(json.dumps(saved))
    path = write_fold_scores(cfg, saved, data, train, 'uncapped')
    with run.locked():
        units = run.stage_of(run.row(TASK), STEP)['units']
        units[KEY].update(failed_log(run.root))
        units['search_f1__capped']['status'] = 'running'
        units['search_f3__uncapped']['status'] = 'ok'
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda task: (deepcopy(data), ()))
    return run, data, path


@pytest.mark.skipif(hasattr(hybrid, 'ConstantAugmentation'), reason='Diagnostic runs on the December worker')
def test_exact_failed_fit_and_unchanged_ledger(failure, monkeypatch):
    run, data, path = failure
    models = []
    monkeypatch.setattr(fh, 'get_model', lambda name, kind: models.append(name) or Predict(260))
    original = {p: p.read_bytes() for p in run.root.rglob('*') if p.is_file()}
    result = ddg.check(run.root)
    assert len(result) == 2
    assert 'Fold 2 uncapped | inner 3 | dnn | 10 added | constant predictions' in result[0]
    assert 'comparisons reported 1' in result[1]
    assert models == ['dnn']
    assert {p: p.read_bytes() for p in run.root.rglob('*') if p.is_file()} == original
    assert sys.gettrace() is None


def test_reject_changed_views_and_missing_scores(failure, monkeypatch):
    run, data, path = failure
    monkeypatch.setattr(fh, 'get_model', lambda *a: pytest.fail('No fitting'))
    x = next(iter(data['augmentations'].values()))
    x[1, 1] *= -1
    assert 'Changed samples' in ddg.check(run.root)[0]
    x[1, 1] *= -1
    path.unlink()
    assert 'missing importance' in ddg.check(run.root)[0]


@pytest.mark.skipif(hasattr(hybrid, 'ConstantAugmentation'), reason='Diagnostic runs on the December worker')
def test_logged_knn_with_capped_additions(failure, monkeypatch):
    run, data, path = failure
    cfg = run.settings()
    method = 'capped'
    key = aug.key(1, method)
    item = failed_log(run.root, method)
    log = runner.log_path(run.root, TASK, STEP, key)
    item.update(log=str(log))
    header = HEADER.replace('--fold 2', '--fold 1')
    error = ('RuntimeError: Incomplete search at knn/performance_weighted/treeshap/b=10/ev=knn: '
             'ddg_combined__ocv5f1s42 inner fold 3 failed to build a hybrid with representation count 2, '
             'internal evaluator knn. Invalid capped prediction score with 9 augmentation features')
    log.write_text(header + error + '\n')
    with run.locked():
        units = run.stage_of(run.row(TASK), STEP)['units']
        units[KEY]['status'] = 'running'
        units[key].update(item)
    train, held = fh.nested_cv_outer_folds(data['reps'], data['labels'], data['groups'], 5, 42, 'regression')[1]
    with monkeypatch.context() as p:
        for name, value in ledger.settings_env(cfg, 'pruned').items():
            p.setenv(name, value)
        p.setenv('KIRBY_STANDARD_PRUNED', '1')
        p.setenv('KIRBY_TUNE', '0')
        p.setenv('KIRBY_PAPERS_RUN', str(run.root))
        p.setenv(aug.VARIABLE, method)
        saved = search_inputs.record(TASK, deepcopy(data), train, held, fold=1, n=5, seed=42,
                                     suffix=None, method=method)
    _, inputs = search_inputs._paths(cfg, TASK, 'pruned', 1, method)
    inputs.parent.mkdir(exist_ok=True, parents=True)
    inputs.write_text(json.dumps(saved))
    write_fold_scores(cfg, saved, data, train, method, fold=1, evaluator='knn', importance='treeshap')
    predictions = []

    class ThirdConstant(Predict):
        def predict(self, x):
            predictions.append(x.shape[1])
            return np.zeros(len(x)) if len(predictions) == 3 else x[:, 0]

    monkeypatch.setattr(fh, 'get_model', lambda name, kind: ThirdConstant())
    result = ddg.check(run.root)
    assert 'Fold 1 capped | inner 3 | knn | 9 added | constant predictions' in result[0]
    assert predictions == [10, 10, 10]


def test_changed_attempt_annuls_diagnosis(failure, monkeypatch):
    run, _, _ = failure

    def changed(*args):
        with run.locked():
            run.stage_of(run.row(TASK), STEP)['units'][KEY]['attempts'] += 1
        return 'constant predictions'

    monkeypatch.setattr(ddg, 'replay', changed)
    result = ddg.check(run.root)
    assert 'Discard this check' in result[0]
    assert 'constant predictions' not in result[0]
