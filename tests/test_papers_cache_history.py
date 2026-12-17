"""Historical evidence must not open arrays, scan the server or change the run."""
import json
import os
from pathlib import Path

import pytest

from experiments.papers import cache_history as history
from experiments.papers import ledger


def test_cache_history_reports_partial_rebuilds_without_loading_arrays(tmp_path, capsys, monkeypatch):
    root = tmp_path / 'run'
    folder = root / 'cache/rep_cache/caco2'
    folder.mkdir(parents=True)
    logs = tmp_path / 'logs/papers_workers'
    logs.mkdir(parents=True)
    (root / 'logs').mkdir()
    monkeypatch.setattr(ledger, 'REPO', tmp_path)
    monkeypatch.setattr(history.views, 'required_views', lambda name: ['old', 'new', 'absent'])
    (root / 'logs/caco2__reps__reps.log').write_text(
        '=== caco2: 2 representations, 1 cached, 1 to build\n  cached: old\n  to build: new\n')
    (logs / 'kp_101.out').write_text(f'papers job 101 cluster arc node x\ncommit abc01234  run {root}\n')
    (logs / 'kp_caco2_203.out').write_text(
        f'papers job 203 cluster htc node y\ncommit 123abcd run {root}\n')
    stages = [
        dict(name='reps', units={'reps': dict(status='ok', job='arc:101')}),
        dict(name='search_full', units=dict(
            f0=dict(status='ok', job='htc:203'), f1=dict(status='ok', job='htc:101'),
            f2=dict(status='pending'), f3=dict(status='ok', job='local:123')))]
    state = dict(kind='papers', rows=dict(
        caco2=dict(kind='dataset', stages=stages), unregistered=dict(kind='dataset')))
    (root / 'ledger.json').write_text(json.dumps(state))
    (root / ledger.SETTINGS_NAME).write_text(json.dumps({'cache_dir': str(root / 'cache')}))
    (folder / '_identity.json').write_text(json.dumps({
        'sha1': '0' * 40, 'n_rows': 3, 'stamped_by': 'the run that built the arrays'}))
    for name in ('new', 'old'):
        (folder / f'{name}.npy').write_bytes(b'do not open this')
    for time, name in enumerate(('old.npy', '_identity.json', 'new.npy'), 1):
        stamp = 1_700_000_000 + time * 60
        os.utime(folder / name, (stamp, stamp))
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    orig = Path.open

    def guarded(self, *args, **kwargs):
        assert self.suffix != '.npy'
        return orig(self, *args, **kwargs)

    with monkeypatch.context() as ctx:
        ctx.setattr(Path, 'open', guarded)
        for name in ('glob', 'rglob', 'iterdir'):
            ctx.setattr(Path, name, lambda *a: pytest.fail('unexpected directory search'))
        with pytest.raises(SystemExit) as result:
            ledger.main(['--run', str(root), 'audit', '--cache-history'])
    assert result.value.code == 0
    text = capsys.readouterr().out
    assert 'caco2 | reps worker abc01234 | 1/2 views already cached' in text
    assert 'older than folder record old | missing or unreadable absent' in text
    assert 'search_full | completed units by worker revision | 123abcd 1 unit, unknown 2 units' in text
    assert 'unregistered' not in text
    assert before == {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}


@pytest.mark.parametrize('reason', ['different_run', 'wrong_job', 'wrong_cluster', 'linked', 'too_far'])
def test_revision_needs_matching_job_and_run_in_the_header(tmp_path, reason):
    root = tmp_path / 'source'
    job = '43' if reason == 'wrong_job' else '42'
    run = tmp_path / 'other' if reason == 'different_run' else root
    cluster = 'htc' if reason == 'wrong_cluster' else 'arc'
    log = tmp_path / 'kp_42.out'
    if reason == 'linked':
        log.symlink_to(tmp_path / 'earlier.out')
    log.write_text((' \n' * 9000 if reason == 'too_far' else '') +
                   f'papers job {job} cluster {cluster} node n\ncommit 12345678 run {run}\n')
    assert history._revision(tmp_path, root, 'caco2', 'arc:42', {}) == 'unknown'


def test_missing_build_record_and_recent_log_format(tmp_path):
    (tmp_path / 'logs').mkdir()
    (tmp_path / 'logs/caco2__reps__reps.log').write_text(
        '=== caco2: 15 representations, 15 cached, 0 built on load, 0 to build\n')
    assert history._initial(tmp_path, 'caco2') == '15/15 views already cached, 0 requested for build'
    (tmp_path / 'earlier.npy').write_bytes(b'?')
    assert history._folder(tmp_path, ['earlier']) == ('unverified sample order', 1)
