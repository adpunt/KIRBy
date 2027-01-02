"""Exercise the combined Paper 2 opening with the saved December settings."""
from contextlib import redirect_stdout
import json

import pytest

from experiments.orchestrate import ledger as jobs
from experiments.papers import ledger, plan, search_start, worker
from slurm_scripts import papers_december as arc, papers_first_experiments as first
from test_papers_checked_experiments import checked  # noqa: F401
from test_papers_c01_tasks import prepare_l3, save_l3
from test_papers_paper2_arc import preview  # noqa: F401
from test_papers_paper2_start import december as current  # noqa: F401
from test_papers_search_start import _done as inputs_ready
from test_papers_december import extend


@pytest.fixture
def december(current):
    settings = current.settings()
    settings[search_start.TASKS] = sorted(plan.PAPER2_DATASETS)
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    return current


def test_both_examples_match_after_the_extra_searches_and_pauses(checked, preview, monkeypatch, capsys):
    """Use the C04 evidence from before augmentation, and C01 from afterwards."""
    live = checked.live
    root = live.root
    (root / 'cache' / 'rep_cache').mkdir(exist_ok=True, parents=True)
    extend(root)
    paused = ['ginkgo_acsins', 'ginkgo_hic', 'ginkgo_titer', 'ginkgo_colloidal']
    search_start.start(root, pause_task=paused, apply=True)
    live.load()
    prepare_l3(live)
    absent = {'flab_binding_koenig', 'flab_expression_koenig', 'flab_expression_adams'}
    inputs_ready(live, set(plan.PAPER2_DATASETS) - absent - {'cdr_flexibility_l3'})
    c01 = first.checks.prepare(root, task='cdr_flexibility_l3')
    file = save_l3(c01)
    earlier = ledger.PapersLedger.read_result

    def read(self, path, name, step, key):
        if self.root == c01:
            assert path == file and (name, step, key) == ('cdr_flexibility_l3', 'paper2', 'c01')
            return json.loads(path.read_text())
        return earlier(self, path, name, step, key)

    monkeypatch.setattr(ledger.PapersLedger, 'read_result', read)
    before = live.settings()
    record = live.path.read_bytes()
    monkeypatch.setattr(arc, 'RUN', root)
    monkeypatch.setattr(arc, '_paper2_session', lambda: 13400)
    monkeypatch.setattr(arc, 'revision', lambda: arc.CROP_CHECK)
    monkeypatch.setattr(arc, 'queue_counts', lambda head: (
        'Now | 64G | 355 calculations | 377 waiting ARC jobs | 355 matched | 0 uncovered | '
        '340 without measured times'))
    monkeypatch.setattr(first.papers_install, 'protect_worker', lambda repo: None)

    def run(args, *, log):
        assert args[2].endswith('papers_first_experiments.py')
        with redirect_stdout(log):
            first.main(args[3:])

    monkeypatch.setattr(arc, 'run', run)
    capsys.readouterr()
    arc.main(['open-paper2', '--wait'])
    output = capsys.readouterr().out
    assert 'C01 | open in the December ledger | 13 tasks without a DNN | 12 ready' in output
    assert 'C04 | open in the December ledger | regression | 23 ready' in output
    after = live.settings()
    assert after['early_experiments']['paper2'] == ['c04']
    assert len(after['early_experiments']['c01_tasks']) == 13
    assert before == {k: v for k, v in after.items() if k != 'early_experiments'}
    assert set(after['paused_search_tasks']) == set(paused)
    assert live.path.read_bytes() == record
    ready = []
    for name in plan.PAPER2_DATASETS:
        item = live.row(name)
        ready.extend((name, key) for key in live.runnable_units(item, live.stage_of(item, 'paper2')))
    assert sum(key == 'c01' for _, key in ready) == 12
    assert sum(key == 'c04' for _, key in ready) == 23
    assert len(ready) == 35
    lines = preview.progress(root)
    assert len(lines) == 6 and lines[0].startswith('Paper 2 partly open | 35 eligible')
    assert lines[1].startswith('C01 open on 13 tasks without a DNN | 12 eligible')
    assert lines[2].startswith('C04 open for regression | 23 eligible')
    assert lines[3].startswith('C02 closed') and lines[4].startswith('C33 closed')
    assert ('herg_ki', 'c04') in ready and ('herg_ki', 'c01') not in ready

    monkeypatch.setattr(jobs, 'job_alive', lambda *args: True)
    claimed = set()
    paper2_claims = set()
    live.worker_device = 'cpu'
    for number in range(1, len(live.state['rows']) + 1):
        job = f'arc:{number}:arc-c1:{number}'
        name = live.claim(job, 'arc-c1', mem_gb=64)
        assert name
        item = live.row(name)
        step, keys = live.work_stage(item, mem_gb=64)
        key = keys[0]
        assert (name, step['name'], key) not in claimed
        claimed.add((name, step['name'], key))
        assert live.start_unit(name, step['name'], key, job, 'arc-c1')
        if step['name'] == 'paper2':
            assert (name, key) in ready
            args, _, _ = worker.prepared_command(name, item, 'paper2', key, live.root)
            assert key in args
            paper2_claims.add(key)
        if paper2_claims == {'c01', 'c04'}:
            break
    assert paper2_claims == {'c01', 'c04'}
