"""Interleave isolated Papers requests with an empty simulated Slurm queue."""
from datetime import datetime
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slurm_scripts import queue_ledgers as queue
from experiments.papers import ledger, plan, resources


@pytest.fixture
def request_check(tmp_path, monkeypatch):
    def probe(*, clusters, **kwargs):
        return [dict(cluster=clusters[0], partition='short', wall='00:59:00',
                     start=datetime(2026, 12, 18, 10))]

    monkeypatch.setattr(queue, 'probe', probe)
    root = tmp_path / 'smoke'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    monkeypatch.delenv('KW_RUNNER_CMD', raising=False)
    settings = ledger.default_settings(root / 'cache', None)
    settings['worker_smoke'] = True
    ledger._smoke_caches(settings, root, ['caco2'], plan.SEARCHES)
    ledger.PapersLedger(root).init(plan.build_rows(['caco2']), settings, pointer=False)
    monkeypatch.setattr(resources, 'missing_cuda_views', lambda settings, task: ('grover',))

    def check(cluster, *, submit=True):
        args = ['smoke', '--run', str(root), '--dataset', 'caco2', '--step', 'reps',
                '--unit', 'reps', '--timeout', '600']
        if cluster == 'htc':
            args.append('--gpu')
        if submit:
            args.append('--submit')
        queue.main(args)

    return check


@pytest.mark.parametrize('first,second', [('arc', 'htc'), ('htc', 'arc')])
@pytest.mark.parametrize('overlap', ['final check', 'submission'])
def test_isolated_checks_cannot_submit_together(request_check, monkeypatch, first, second, overlap):
    listings, submissions = [], []

    def attempt_second():
        # The first request has no visible job ID yet.
        with pytest.raises(SystemExit, match='Another submission'):
            request_check(second)

    def scheduler(cmd, **kwargs):
        cluster = next(arg.split('=', 1)[1] for arg in cmd if arg.startswith('--clusters='))
        if cmd[0] == 'squeue':
            listings.append(cluster)
            if len(listings) == 4 and overlap == 'final check':
                attempt_second()
            return 0, ''
        assert cmd[0] == 'sbatch'
        if '--test-only' in cmd:
            return 0, 'Job 1 to start at 2026-12-18T10:00:00'
        assert '--parsable' in cmd
        submissions.append(cluster)
        if len(submissions) == 1 and overlap == 'submission':
            attempt_second()
        return 0, f'123;{cluster}'

    monkeypatch.setattr(queue, 'run', scheduler)
    request_check(first)
    assert listings == ['arc', 'htc'] * 3
    assert submissions == [first]


def test_isolated_preview_is_read_only_and_unknown_receipt_releases_lock(
        request_check, tmp_path, monkeypatch):
    root = tmp_path / 'smoke'
    saved = {p: p.read_bytes() for p in (root / 'ledger.json', root / 'RUN_SETTINGS.json')}
    def scheduler(cmd, **kwargs):
        if cmd[0] == 'squeue':
            return 0, ''
        assert cmd[0] == 'sbatch'
        if '--test-only' in cmd:
            assert not (root / 'view_claims.lock').exists()
            return 0, 'Job 1 to start at 2026-12-18T10:00:00'
        assert '--parsable' in cmd
        return 0, ''

    monkeypatch.setattr(queue, 'run', scheduler)
    request_check('arc', submit=False)
    assert not (root / 'view_claims.lock').exists()
    with pytest.raises(SystemExit, match='Unconfirmed submission'):
        request_check('arc')
    assert saved == {p: p.read_bytes() for p in saved}
    with resources.view_reservations(root, submitting=True) as acquired:
        assert acquired
