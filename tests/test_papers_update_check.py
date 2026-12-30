"""Check proposed worker eligibility without approving a retry or running a fit."""
import hashlib
import shutil

import pytest

from experiments.papers import antibody_diagnostic as diagnostic, worker_queue
from slurm_scripts import papers_update_check as update
from test_papers_retry_failed_searches import (CHECK, KEY, TASK, _file, _step,
                                               constant_example, example, matching_worker)


def snapshot(current):
    return {p.relative_to(current.root): (p.stat().st_mtime_ns, hashlib.sha256(p.read_bytes()).hexdigest())
            for p in current.root.rglob('*') if p.is_file() and not p.is_symlink()}


def jobs(current, *, state='PD', reason='Priority'):
    return [dict(cluster='arc', id='117', state=state, reason=reason,
                 mem_mb=64 * 1024, name=worker_queue.prefix(current.root) + '43200')]


def test_only_reviewed_folds_can_add_work(example, monkeypatch, capsys):
    constant_example(example)
    before = snapshot(example)
    monkeypatch.setattr(update.queue, 'my_jobs', lambda **kw: jobs(example))
    update.main(['--run', str(example.root), '--check', CHECK])
    text = capsys.readouterr().out
    assert 'AbCoV KD | 1 matched | 1 ready after review | outer folds 1' in text
    assert 'Estimate with proposed code | 0 ready' in text
    assert 'Estimate after reviewed retries | 1 ready | waiting ARC jobs 1 | 0 beyond waiting jobs' in text
    assert 'Installation check | No active' in text
    assert '--apply' not in text
    assert snapshot(example) == before


@pytest.mark.parametrize('reason', ['JobHeldUser', 'JobHeldAdmin'])
def test_held_job_cannot_cover_retry(example, monkeypatch, capsys, reason):
    monkeypatch.setattr(update.queue, 'my_jobs', lambda **kw: jobs(example, reason=reason))
    update.report(example.root, [CHECK])
    assert 'Estimate after reviewed retries | 1 ready | waiting ARC jobs 0 | 1 beyond waiting jobs' in capsys.readouterr().out


def test_arriving_worker_prevents_update_after_checks(example, monkeypatch, capsys):
    before = snapshot(example)
    queue = iter([jobs(example), jobs(example, state='R')])
    monkeypatch.setattr(update.queue, 'my_jobs', lambda **kw: next(queue))
    with pytest.raises(ValueError, match='active or unconfirmed'):
        update.report(example.root, [CHECK])
    text = capsys.readouterr().out
    assert 'distinct failed folds matched 1' in text and 'Installation check | No active' not in text
    assert snapshot(example) == before


def test_supplied_checks_cannot_overlap(example):
    with pytest.raises(ValueError, match='once'):
        update._proposals(example, [CHECK, CHECK])
    other = 'check_ginkgo_second'
    path = _file(example.root)
    (path.parent.parent / other).mkdir()
    shutil.copyfile(path, path.parent.parent / other / 'check.log')
    with pytest.raises(ValueError, match='Two reports'):
        update._proposals(example, [CHECK, other])


def test_attempts_preserved_on_preview(example):
    before = snapshot(example)
    proposed = update._after(example, example.settings(), set(), update._proposals(example, [CHECK]))
    work = _step(proposed)['units'][KEY]
    assert diagnostic.REVIEW in work
    assert diagnostic.REVIEW not in _step(example)['units'][KEY]
    assert {k: v for k, v in work.items() if k != diagnostic.REVIEW} == _step(example)['units'][KEY]
    assert snapshot(example) == before


def test_read_errors_before_proposing_retries(example, monkeypatch):
    monkeypatch.setattr(update.queue, 'my_jobs', lambda **kw: [])
    def invalid(*args):
        raise ValueError('changed sample order')
    monkeypatch.setattr(update.audit, '_verify_unit', invalid)
    with pytest.raises(ValueError, match='changed sample order'):
        update.report(example.root, [CHECK])


def test_a_more_recent_attempt_during_review(example, monkeypatch):
    monkeypatch.setattr(update.queue, 'my_jobs', lambda **kw: [])
    actual = update._reviewed_work
    def another_attempt(*args):
        matched = actual(*args)
        with example.locked():
            _step(example)['units'][KEY]['attempts'] += 1
        return matched
    monkeypatch.setattr(update, '_reviewed_work', another_attempt)
    with pytest.raises(ValueError, match='reviewed attempt|changed during'):
        update.report(example.root, [CHECK])


@pytest.mark.parametrize('title', ['', 'AbCoV KD', 'Ginkgo AC-SINS'])
def test_newer_check_only_supersedes_the_task_it_checked(example, title):
    import os
    old = _file(example.root)
    recent = old.parent.parent / 'check_ginkgo_newer' / 'check.log'
    recent.parent.mkdir()
    recent.write_text(diagnostic.BEGIN + title + '\n' if title else '')
    os.utime(old, (1700000000, 1700000000))
    if title == 'Ginkgo AC-SINS':
        assert set(update._proposals(example, [CHECK])) == {(TASK, KEY)}
    else:
        with pytest.raises(ValueError, match='latest antibody report'):
            update._proposals(example, [CHECK])


def test_an_older_preview_cannot_bypass_new_evidence(example):
    import os
    before = example.path.read_bytes()
    token = update.retry.review(example.root, CHECK)
    path = _file(example.root)
    newer = path.parent.parent / 'check_ginkgo_newer' / 'check.log'
    newer.parent.mkdir()
    newer.write_text(diagnostic.BEGIN + diagnostic.TASKS[TASK] + '\n')
    os.utime(path, (1700000000, 1700000000))
    with pytest.raises(ValueError, match='latest antibody report'):
        update.retry.review(example.root, CHECK, token)
    assert example.path.read_bytes() == before


def test_repeated_check_argument_cannot_reuse_a_partial_preview(example, capsys, matching_worker):
    path = _file(example.root)
    extra = 'check_ginkgo_second'
    other = path.parent.parent / extra / 'check.log'
    other.parent.mkdir()
    other.write_text(diagnostic.BEGIN + 'Ginkgo AC-SINS\n' + diagnostic.FINISH + '\n')
    before = snapshot(example)
    one = update.retry.review(example.root, CHECK)
    both = update.retry.review(example.root, [extra, CHECK])
    assert one and both and one != both
    with pytest.raises(ValueError, match='Review the current'):
        update.retry.review(example.root, [CHECK, extra], one)
    other.write_text(other.read_text() + '\n')
    with pytest.raises(ValueError, match='Review the current'):
        update.retry.review(example.root, [CHECK, extra], both)
    current = update.retry.review(example.root, [CHECK, extra])
    assert current and current != both
    assert example.path.read_bytes() and example.path.stat().st_mtime_ns == before[example.path.relative_to(example.root)][0]
    capsys.readouterr()
    command = ['--run', str(example.root), '--check', extra, '--check', CHECK]
    update.retry.main(command)
    assert '--apply ' + current in capsys.readouterr().out
    update.retry.main([*command, '--apply', current])
    example.load()
    assert [KEY] == example.runnable_units(example.row(TASK), _step(example))
    assert _step(example)['units'][KEY]['attempts'] == 2
    assert update.retry.review(example.root, [CHECK, extra], current) is None


def test_waiting_jobs_are_counted_once_per_proposal(tmp_path, monkeypatch, capsys):
    from test_papers_search_start import _make, _done
    from experiments.papers import search_start

    current = _make(tmp_path, ('herg_ki',))
    _done(current, ['herg_ki'])
    search_start.start(current.root, ['search_pruned'], apply=True)
    current.load()
    settings = current.settings()
    before = snapshot(current)
    saved = current.state
    from copy import deepcopy
    original = deepcopy(saved)
    first = []
    def check_first(proposed, jobs, timeouts, waiting, prefix, *, combined=False):
        first.append((len(proposed.stage_of(proposed.row('herg_ki'), 'search_pruned')['units']), combined))
    monkeypatch.setattr(update.tonight, '_first', check_first)
    waiting = ({str(i): 172800 for i in range(6)}, {})
    update._outlook(current, settings, set(), {}, [], waiting)
    text = capsys.readouterr().out
    assert 'Ready after review | Pruned, original 5' in text
    assert 'Ready with capped and uncapped Pruned | Pruned, capped 5 | Pruned, original 5 | Pruned, uncapped 5' in text
    assert '15 ready | waiting ARC jobs 6 | 9 beyond waiting jobs' in text
    assert first == [(5, False), (15, True)]
    assert current.state == original and settings == current.settings()
    assert snapshot(current) == before


def test_outlook_keeps_reviewed_failures_in_memory(example, monkeypatch, capsys):
    before = snapshot(example)
    monkeypatch.setattr(update.queue, 'my_jobs', lambda **kw: jobs(example))
    update.main(['--run', str(example.root), '--check', CHECK, '--outlook'])
    text = capsys.readouterr().out
    assert 'Ready with proposed code | none' in text
    assert 'Ready after review | Pruned, original 1' in text
    assert diagnostic.REVIEW not in _step(example)['units'][KEY]
    assert snapshot(example) == before


def test_distance_work_and_complete_papers_use_different_prerequisites(tmp_path, capsys):
    """Compare the two independent experiments with an actual change to a temporary plan."""
    from experiments.papers import enable_augmentation, paper_start, plan, search_start
    from test_papers_search_start import _make, _done

    run = _make(tmp_path, plan.PAPER2_DATASETS)
    _done(run, ['herg_ki'])
    search_start.start(run.root, ['search_pruned'], apply=True)
    run.load()
    before = snapshot(run)
    settings = run.settings()
    independent = {'paper2': ('c04',), 'paper3': ('s01',)}
    for paper in independent:
        with pytest.raises(ValueError, match='needs capped and uncapped Pruned searches'):
            paper_start.start(run.root, paper=paper, apply=True)
        assert snapshot(run) == before
    projected = update._after(run, settings, set(), {})
    distance, issues, added = update.tonight._early_plan(projected, set(), independent)
    assert added == ['C04', 'S01'] and not issues
    assert snapshot(run) == before
    capsys.readouterr()
    waiting = ({str(i): 172800 for i in range(6)}, {})
    update._outlook(run, settings, set(), {}, [], waiting)
    report = capsys.readouterr().out
    assert snapshot(run) == before
    for paper, choices in independent.items():
        paper_start.start(run.root, paper=paper, only=choices, apply=True)
        run.load()
        assert not run.settings()['open'][paper]
        with pytest.raises(ValueError, match='needs capped and uncapped Pruned searches'):
            paper_start.start(run.root, paper=paper, apply=True)
    assert run.settings() == distance.settings(False)
    for augmented in (False, True):
        if augmented:
            methods = ('capped', 'uncapped')
            token = enable_augmentation.change(run.root, methods)
            enable_augmentation.change(run.root, methods, token)
            run.load()
        options = 'capped and uncapped Pruned' if augmented else 'current searches'
        actual = update.queue.papers_available(run.root, view_snapshot=True)
        ready = list(update.queue.papers_candidates(actual, actual.settings(), []))
        assert {(row['dataset'], key) for row, step, key in ready if step['name'] in independent} == {
            ('herg_ki', 'c04'), ('herg_ki', 's01')}
        assert (f'Adding only C04 and S01 with {options} | {len(ready)} ready | '
                f'waiting ARC jobs 6 | {len(ready) - 6} beyond waiting jobs') in report
    for paper in independent:
        paper_start.start(run.root, paper=paper, apply=True)
        run.load()
        assert run.settings()['open'][paper]
    assert run.settings()['experiments_search'] == 'pruned'
    assert not run.settings().get('use_full_winners')
