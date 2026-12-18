"""Synthetic exclusion searches only. No data loaders, fits or queue calls."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments.papers import ledger, plan, pretraining_ready as ready, worker
from test_papers_pretraining_ready import current, prepared  # noqa: F401


@pytest.mark.parametrize('task', [ds for ds in plan.PRETRAINING_DATASETS if ds != 'logd'])
def test_other_pretraining_tasks_accept_their_own_searches(tmp_path, task):
    from experiments.decided_grid import decided_models
    from experiments.papers import full_search_audit

    settings = ledger.default_settings(tmp_path / 'cache', None)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    write_scores(tmp_path, task, plan.REPS_EXCLUDED_SEARCH, 4, complete_general=True)
    log = tmp_path / 'synthetic.log'
    models = sorted(decided_models(task))
    log.write_text(f"{task} fold 4: searches stored in 1s; models {models}; failed []\n")
    worker.verify_search(tmp_path, task, ready.STEP, 'search_f4', log)
    _, names = ready.inspect_fold(settings, task, 4)
    assert set(names) == set(full_search_audit._representations(task)).difference(plan.REPS_EXCLUDED_REPS)


def test_logd_worker_accepts_all_three_grids(tmp_path):
    settings = ledger.default_settings(tmp_path / 'cache', None)
    (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    path = write_scores(tmp_path, 'logd', plan.REPS_EXCLUDED_SEARCH, 0, complete_general=True)
    log = tmp_path / 'synthetic.log'
    log.write_text("logd fold 0: searches stored in 1s; models ['dnn', 'svm']; failed []\n")
    with closing(sqlite3.connect(path)) as db:
        counts = {(tier, model): n for tier, model, n in db.execute(
            'SELECT tier, model, count(*) FROM results GROUP BY tier, model')}
    # The DNN evaluator already appears in the explicit list. Matching the
    # SVM adds an evaluator. Similarity retains both model names.
    assert counts == {
        ('general', 'dnn'): 1440, ('general', 'svm'): 1920,
        ('general_distance', 'knn'): 360,
        ('general__obj-similarity', 'dnn'): 1440,
        ('general__obj-similarity', 'svm'): 1920,
    }
    before = path.read_bytes()
    worker.verify_search(tmp_path, 'logd', ready.STEP, 'search_f0', log)
    assert path.read_bytes() == before


@pytest.mark.parametrize('tier, title', [
    ('general_distance', 'kNN'), ('general__obj-similarity', 'similarity')])
@pytest.mark.parametrize('change, reason', [
    ("rep_pool='different views'", 'missing configurations'),
    ("step_size='7'", 'missing configurations'),
    ("internal_evaluator='unexpected'", 'unexpected or duplicate configuration'),
    ('score_mean=0.5', 'invalid scores'),
    ('blueprint=NULL', 'blueprint'),
])
def test_one_bad_configuration_holds_pretraining(current, tier, title, change, reason):
    run, path = current
    row = run.row('logd')
    assert ready.hold(run, row, 'hidden_features', 0) is None
    with closing(sqlite3.connect(path)) as db:
        # Every budget still has other valid scores for the same model.
        assert db.execute(f'UPDATE results SET {change} WHERE rowid=('
                          'SELECT rowid FROM results WHERE tier=? LIMIT 1)', (tier,)).rowcount == 1
        db.commit()
    why = ready.hold(run, row, 'hidden_features', 0)
    assert title in why and reason in why
    step = run.stage_of(row, plan.PRETRAINING_STEP)
    assert not run.runnable_units(row, step, only_unit='hidden_features__f0')
    assert step['units']['hidden_features__f0']['attempts'] == 0
