"""Synthetic exclusion searches only. No data loaders, fits or queue calls."""
from contextlib import closing
import json
from pathlib import Path
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_pretraining_choice, write_scores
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


@pytest.mark.parametrize('field', ['internal_evaluator', 'rep_count'])
def test_exact_tie_on_other_evaluator_or_count_cannot_replace_the_saved_winner(current, monkeypatch, field):
    from experiments.noise.noise_helpers import DATASET_REPS

    run, path = current
    # Three candidate views give both a request for two and a request for all.
    monkeypatch.setitem(DATASET_REPS, 'logd', dict(general=['a', 'b', 'c', *plan.REPS_EXCLUDED_REPS]))
    path.rename(path.with_suffix('.original'))
    assert write_scores(run.root, 'logd', plan.REPS_EXCLUDED_SEARCH, 0, complete_general=True) == path
    choices, names, digest = ready.inspect_fold(run.settings(), 'logd', 0, with_digest=True)
    winner = next(c for c in choices if c[4:] == ('rf', 2))
    other = next(c for c in choices if c[:4] == winner[:4] and
                 (c[4] != 'rf' and c[5] == 2 if field == 'internal_evaluator' else c[4:] == ('rf', None)))
    args = run, 'logd', 'hidden_features', 0
    result = write_pretraining_choice(run.root, winner, names)
    result['search_inputs_sha256'] = digest
    ready.verify_result(*args, result)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute(f"UPDATE results SET score_mean=.5, fold_scores_json=? "
                          f"WHERE model='dnn' AND tier='general' AND {field}=?",
                          (json.dumps([.5] * 5), 'rf' if field == 'internal_evaluator' else '2')).rowcount
        db.commit()
    current_choices, _ = ready.inspect_fold(run.settings(), 'logd', 0)
    assert winner not in current_choices and other in current_choices
    with pytest.raises(ValueError, match='differ'):
        ready.verify_result(*args, result)
    replacement = write_pretraining_choice(run.root, other, names)
    ready.verify_result(*args, dict(replacement, search_inputs_sha256=digest))


def test_selected_width_can_be_below_the_budget_but_must_match_the_saved_choice(current):
    run, _ = current
    choices, names, digest = ready.inspect_fold(run.settings(), 'logd', 0, with_digest=True)
    winner = next(c for c in choices if c[1] > 1)
    budget = winner[1]
    args = run, 'logd', 'hidden_features', 0
    result = write_pretraining_choice(run.root, winner, names, width=budget - 1)
    result['search_inputs_sha256'] = digest
    ready.verify_result(*args, result)
    for width in (0, True, budget, budget + 1):
        with pytest.raises(ValueError, match='differ'):
            ready.verify_result(*args, dict(result, n_features=width))
    too_many = write_pretraining_choice(run.root, winner, names, width=budget + 1)
    with pytest.raises(ValueError, match='differ'):
        ready.verify_result(*args, dict(too_many, search_inputs_sha256=digest))


def test_winner_requires_the_checked_selection_file_and_one_bounded_metadata_string(current, monkeypatch):
    from zipfile import ZipFile
    import numpy as np
    from experiments.papers import pretraining_inputs

    run, _ = current
    choices, names, digest = ready.inspect_fold(run.settings(), 'logd', 0, with_digest=True)
    result = write_pretraining_choice(run.root, next(iter(choices)), names)
    result['search_inputs_sha256'] = digest
    args = run, 'logd', 'hidden_features', 0
    path = Path(result['feature_choice'])
    # Reading the winner must not deserialize the entire selection or any pickle.
    monkeypatch.setattr(np, 'load', lambda *a, **kw: pytest.fail('unexpected array read'))
    ready.verify_result(*args, result)
    for field, value in [('feature_choice_sha256', '0' * 64), ('network_id', '../other')]:
        with pytest.raises(ValueError):
            ready.verify_result(*args, dict(result, **{field: value}))
    original = path.rename(path.with_suffix('.other'))
    for claimed in (original, path):
        with pytest.raises(ValueError, match='stored feature choice'):
            ready.verify_result(*args, dict(result, feature_choice=str(claimed)))
    path.symlink_to(original)
    with pytest.raises(ValueError, match='stored feature choice'):
        ready.verify_result(*args, result)
    path.unlink()
    with ZipFile(original) as archive:
        valid = archive.read('meta.npy')
    # The unmodified header alone is also incomplete without its index entries.
    for payload in (None, b'bad array', bytes(2 ** 20 + 1), valid[:-1], valid):
        with ZipFile(path, 'w') as archive:
            if payload is not None:
                archive.writestr('meta.npy', payload)
        with pytest.raises(ValueError):
            ready.verify_result(*args, dict(result, feature_choice_sha256=pretraining_inputs.digest(path)))


@pytest.mark.parametrize('change, reason', [
    ("greedy_tolerance='0.25'", 'missing configurations'),
    ("candidate_ranking='other'", 'missing configurations'),
    ("step_size='7'", 'missing configurations'),
    ("aug_threshold='0.1'", 'missing configurations'),
    ("ranking_metric='wrong'", 'invalid scores'),
    ('score_std=1.', 'invalid scores'),
    ('score_mean=score_mean+0.0000000001', 'invalid scores'),
])
def test_changed_general_settings_or_scores_hold_an_already_checked_fold(current, change, reason):
    run, path = current
    settings = run.settings()
    ready.inspect_fold(settings, 'logd', 0)
    with closing(sqlite3.connect(path)) as db:
        # Even a uniform change leaves all budgets and models present.
        assert db.execute(f"UPDATE results SET {change} WHERE tier='general'").rowcount
        db.commit()
    before = path.read_bytes()
    with pytest.raises(ValueError, match=f'general search.*{reason}'):
        ready.inspect_fold(settings, 'logd', 0)
    row = run.row('logd')
    step = run.stage_of(row, plan.PRETRAINING_STEP)
    assert not run.runnable_units(row, step, only_unit='hidden_features__f0')
    assert step['units']['hidden_features__f0']['attempts'] == 0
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
