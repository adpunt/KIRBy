"""Replay the two AC-SINS failures with synthetic training data in a private ledger."""
from contextlib import redirect_stdout
from importlib import import_module
import json
import os
from unittest.mock import patch

import numpy as np
import pytest

from _papers_search_fixture import write_views
from test_papers_retry_failed_searches import matching_worker
from experiments.noise import noise_helpers
from experiments.papers import antibody_diagnostic as diag, check_ginkgo as check, clean_read
from experiments.papers import ledger, plan, retry_failed_searches as retry, search_inputs, search_start
from kirby.hybrid import internal_holdout_split

engine = import_module('kirby.find_best_hybrid')
TASK = check.TASK
CHECK = 'check_ginkgo_synthetic'
KEY = 'search_f3'


def _saved_scores(cache, namespace, inputs, views, labels, groups, *, both):
    """Use the normal names, shapes, sample hashes and metadata on disk."""
    for i, (tr, _) in enumerate(check._inner_splits(labels, groups, inputs)[:2]):
        train = {k: x[tr] for k, x in views.items()}
        it, iv = internal_holdout_split(len(tr), labels[tr], groups[tr], dataset_name=namespace)
        digest = engine._fold_input_hash(train, labels[tr], it, iv)
        with engine._cache_root_override(cache):
            for name in ('gp', 'rf', 'lightgbm', 'dnn'):
                path = engine._fold_score_cache_path(namespace, 'alloc', i, name, digest)
                meta = clean_read.allocation_meta('spearman', name, i, digest)
                scores = {k: dict.fromkeys(train, .3) for k in meta['metrics']}
                if name == 'gp' and (both or i == 1):
                    scores['spearman'] = dict.fromkeys(train, np.nan)
                assert engine._save_cache_with_meta(path, meta, dict(
                    default_scores=dict.fromkeys(train, 0.), metric_scores=scores))
            imp_hash = engine._fold_input_hash({k: x[it] for k, x in train.items()}, labels[tr][it])
            path = engine._fold_score_cache_path(namespace, 'importance', i, 'deeplift', imp_hash)
            meta = dict(kind='fold_importance', method='deeplift', fold_idx=i, input_hash=imp_hash)
            assert engine._save_cache_with_meta(path, meta, {k: np.arange(12., 0., -1.) for k in train})


def _example(tmp_path, monkeypatch, *, direct, gp='constant', alternative='finite'):
    from sklearn.gaussian_process import GaussianProcessRegressor

    root = tmp_path.resolve() / 'run'
    current = ledger.PapersLedger(root)
    settings = ledger.default_settings(root / 'cache', None)
    settings['open'][retry.STEP] = True
    settings['experiments_search'] = 'pruned'
    settings[search_start.TASKS] = [TASK]
    current.init(plan.build_rows(datasets=[TASK]), settings, pointer=False)
    write_views(settings, TASK)
    with current.locked():
        reps = current.stage_of(current.row(TASK), 'reps')
        reps['units']['reps']['status'] = 'ok'
        current.close_stage_if_done(TASK, reps)
        units = current.stage_of(current.row(TASK), retry.STEP)['units']
        units[KEY].update(status='failed', attempts=2, error='failed', job='arc:50:node:1', seconds=15, rc=1)

    rng = np.random.default_rng(772)
    groups = np.repeat(np.arange(30), 4)
    labels = rng.normal(size=len(groups))
    views = {k: rng.normal(size=(len(labels), 12)) for k in noise_helpers.DATASET_REPS[TASK]['general']}
    data = dict(reps=views, labels=labels, groups=groups, task_type='regression')
    tr, held = engine.nested_cv_outer_folds(views, labels, groups, 5, 42, 'regression')[3]
    with patch.dict(os.environ, ledger.settings_env(settings, 'pruned'), KIRBY_PAPERS_RUN=str(root)):
        inputs = search_inputs.record(TASK, data, tr, held, fold=3, n=5, seed=42, suffix=None)
        db, path = search_inputs._paths(settings, TASK, 'pruned', 3)
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(inputs))
        _saved_scores(db.parent.parent, db.stem, inputs, {k: x[tr] for k, x in views.items()},
                      labels[tr], groups[tr], both=direct)
    original = root / 'logs' / f'{TASK}__search_pruned__{KEY}.log'
    original.parent.mkdir(exist_ok=True)
    spec = 'gp/performance_weighted/deeplift/b=10/ev=' + ('gp' if direct else 'dnn')
    traces = ('Traceback (most recent call last):\nValueError: create_hybrid: not one of the '
              '2 representations could be scored\n') * 2 if direct else ''
    reason = 'All folds failed' if direct else f'No finite score for {spec}'
    original.write_text(traces + f'!! fold-0 eval FAILED [{spec}]: ValueError: {reason}\n')
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda _: (data, list(views)))
    monkeypatch.setattr(check.representation_cache, 'check_complete', lambda *a: None)

    def predict(self, x, **kw):
        if gp == 'exception':
            raise ValueError('fit failed')
        return np.ones(len(x)) if gp == 'constant' else np.arange(len(x))

    calls = []
    def final(model, x, metric):
        calls.append(len(x))
        # Four representation counts on two pruning folds for each evaluator.
        constant = {'finite': 1, 'second': 8, 'overlap': 9, 'none': float('inf')}
        return np.ones(len(x)) if len(calls) <= constant[alternative] else np.arange(len(x))

    monkeypatch.setattr(GaussianProcessRegressor, 'predict', predict)
    monkeypatch.setattr(engine, '_predict_for_metric', final)
    log = root / 'logs' / CHECK / 'check.log'
    log.parent.mkdir()
    before = current.path.read_bytes(), original.read_bytes()
    with log.open('w') as out, redirect_stdout(out):
        status = check.check_tasks(root, [TASK])
    assert (current.path.read_bytes(), original.read_bytes()) == before
    assert not db.exists()
    return current, log, status


@pytest.mark.parametrize('direct,alternative', [
    (True, 'finite'), (True, 'second'), (True, 'overlap'), (False, 'finite')])
def test_resume_only_the_reviewed_fold(tmp_path, monkeypatch, direct, alternative, matching_worker):
    current, log, status = _example(tmp_path, monkeypatch, direct=direct, alternative=alternative)
    text = log.read_text()
    assert status == 0 and diag.ALLOCATIONS in text, text
    assert text.count(diag.REFUSED) == (8 if direct else 0)
    assert text.count(diag.ALTERNATIVE) == (2 if alternative in ('second', 'overlap') else int(direct))
    summary, complete = diag.read(text.splitlines(), required=(TASK,), state=current.state)
    assert complete
    allocation = [line for line in summary if 'could not divide the feature budget' in line]
    if direct:
        assert len(allocation) == 1 and '4 configurations | 8 inner fold checks' in allocation[0]
        separate = [line for line in summary if ' | internal evaluator ' in line]
        assert len(separate) == (2 if alternative == 'overlap' else 1)
        if alternative == 'overlap':
            assert '8 fits' in separate[0] and '1 fit' in separate[1]
            assert separate[0].endswith('evaluator rf') and separate[1].endswith('evaluator lightgbm')
    else:
        assert not allocation
    before = current.path.read_bytes()
    preview = retry.review(current.root, CHECK)
    assert preview and before == current.path.read_bytes(), text
    retry.review(current.root, CHECK, preview)
    current.load()
    step = current.stage_of(current.row(TASK), retry.STEP)
    work = step['units'][KEY]
    assert work['status'] == 'failed' and work['attempts'] == 2
    assert work[diag.REVIEW].startswith(diag.ALLOCATION_VERSION)
    assert retry.approved(work) and not retry.hold(current.root, current.settings(), TASK, retry.STEP, KEY, work)
    assert not ledger.L_mod.Ledger.unit_runnable(current, work)
    assert [k for k, v in step['units'].items() if diag.REVIEW in v] == [KEY]
    work['job'] = 'arc:51:node:2'
    assert retry.hold(current.root, current.settings(), TASK, retry.STEP, KEY, work)


@pytest.mark.parametrize('gp,alternative', [('exception', 'finite'), ('varying', 'finite'), ('constant', 'none')])
def test_no_retry_for_unexplained_fit_or_no_complete_alternative(tmp_path, monkeypatch, gp, alternative):
    current, log, status = _example(tmp_path, monkeypatch, direct=True, gp=gp, alternative=alternative)
    assert status == 1 and diag.ALLOCATIONS not in log.read_text()
    assert not retry.review(current.root, CHECK)


def test_partial_or_wrong_evidence_cannot_release_a_retry(tmp_path, monkeypatch):
    current, log, status = _example(tmp_path, monkeypatch, direct=True)
    text = log.read_text()
    assert status == 0 and retry.review(current.root, CHECK), text
    before = current.path.read_bytes()
    for old, new in [('constant predictions | ', 'failed fit | '),
                     ('0 other failures', '1 other failure'),
                     ('"distinct_predictions": 1', '"distinct_predictions": 2'),
                     (diag.ALTERNATIVE + 'rf', diag.ALTERNATIVE + 'gp'),
                     (diag.REFUSED + '2 | ', diag.REFUSED + '3 | '),
                     ('  Inner fold 1 | ', '  Inner fold 0 | '),
                     (diag.GP_CHECKS, 'Other | '),
                     (' | same views | Spearman ', ' | missing | Spearman ')]:
        assert old in text
        log.write_text(text.replace(old, new, 1))
        assert not retry.review(current.root, CHECK), old
        assert current.path.read_bytes() == before
    log.write_text(text.replace(diag.ALLOCATION_VERSION, diag.CONSTANT_VERSION))
    with pytest.raises(ValueError, match='kind of failure'):
        retry.review(current.root, CHECK)
