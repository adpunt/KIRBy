"""Exercise LSST from a closed isolated plan through its saved score."""
import json
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import audit, ledger, model_sweep as sweep, plan, worker


def options():
    return {'fits': [dict(model='random_forest', view='raw', fit_limit_seconds=90,
                          configuration=dict(n_estimators=2, random_state=0))]}


def test_lsst_plan():
    task = options()
    settings = {'model_sweep': {'lsst': task}}
    original, = sweep.units('lsst', settings)
    task['fits'][0]['configuration']['n_estimators'] += 1
    assert original not in sweep.units('lsst', settings)
    task['fits'][0]['view'] = 'unsupported'
    with pytest.raises(ValueError):
        sweep.units('lsst', settings)


@pytest.mark.skipif(not os.environ.get('KIRBY_BENCHMARKS_DIR'), reason='Needs LSST archive')
def test_archive_worker(tmp_path, monkeypatch, capsys):
    source, target = tmp_path / 'source', tmp_path / 'check'
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'CURRENT_PAPERS')
    monkeypatch.setattr(worker.L_mod, 'refresh_live_jobs', lambda **kw: False)
    monkeypatch.setattr(worker.exp_worker, 'remaining_wall_s', lambda: None)
    for key in ('KW_RUNNER_CMD', 'KIRBY_PAPERS_GPU', 'KIRBY_VIEW_REQUEST', 'SLURM_JOB_ID'):
        monkeypatch.delenv(key, raising=False)
    st = ledger.default_settings(source / 'cache', None)
    st.update(model_sweep={'lsst': options()})
    st['open']['model_sweep'] = False
    ledger.PapersLedger(source).init(dict(plan.sweep_rows(st)), st, pointer=False)
    before = {p:p.read_bytes() for p in source.rglob('*') if p.is_file()}
    normal, = sweep.units('lsst', st)
    check = ledger.make_sweep_smoke(source, target, 'lsst', normal)
    name, key = sweep.check_smoke(check, check.settings())
    assert key != normal and name == 'sweep:lsst'
    assert audit.run(target, verify=True) == 0
    worker.main(['--run', str(target), '--dataset', name, '--stage', sweep.STEP, '--unit', key,
                 '--max-units', '1', '--no-sync', '--unit-timeout', '120'])
    check.load()
    assert check.stage_of(check.row(name), sweep.STEP)['units'][key]['status'] == 'ok'
    assert audit.run(target, verify=True) == 0
    capsys.readouterr()
    ledger.main(['--run', str(target), 'sweep-report', 'lsst'])
    report = json.loads(capsys.readouterr().out)
    assert report['review_id'] is None and 0 <= report['heldout_score'] <= 1
    assert {p:p.read_bytes() for p in source.rglob('*') if p.is_file()} == before
    assert not ledger.CURRENT_PAPERS_FILE.exists()
    print(target,report)
