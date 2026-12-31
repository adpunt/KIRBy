"""Read the earlier Crop checks without taking another fit or opening archive test samples."""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parents[1] / 'PAPERS_LEDGER_REVIEW' / 'crop_arc'


@pytest.fixture
def prior(tmp_path, monkeypatch):
    spec = spec_from_file_location('crop_diagnostic', HERE / 'check.py')
    reader = module_from_spec(spec)
    spec.loader.exec_module(reader)
    expected = reader.MAC
    addition = {'name': 'recovery', 'width': 2}
    combined = {}
    for part, label in [('training', 'training'), ('heldout', 'validation')]:
        addition[part] = {'starting': expected[label + ' raw'], 'added': expected[label + ' addition']}
        combined[part] = expected[label + ' combined']
    meta = dict(train_shape=[5761, 46, 3], test_shape=[1439, 46, 3], repeats_in_training=0, correct=810,
                evidence_sha256={k: v for k, v in expected.items() if ' ' not in k},
                view=dict(augmentation=addition, input_sha256=combined),
                runtime={'files': {'experiments.papers.crop_fit': {'sha256': reader.sha(Path(__file__))}}})
    training = object()

    def read(path, data):
        assert data is training
        assert path == tmp_path / 'model_sweep' / 'ucr_crop' / (reader.RECOVERY + '.json')
        return {'split': 'archive_train_unique_sequence'}, meta, 810 / 1439

    modules = SimpleNamespace(crop_data=SimpleNamespace(load_training=lambda: training),
                              crop_evidence=SimpleNamespace(_read_result=read),
                              crop_fit=SimpleNamespace(__file__=__file__))
    monkeypatch.setitem(sys.modules, 'experiments', SimpleNamespace(papers=modules))
    monkeypatch.setitem(sys.modules, 'experiments.papers', modules)
    return reader, meta


def test_identify_changed_inputs_and_predictions(prior, tmp_path, capsys):
    reader, meta = prior
    assert reader.compare_recovery(tmp_path) == []
    meta['view']['augmentation']['heldout']['added'] = 'a' * 64
    meta['evidence_sha256']['probabilities'] = 'b' * 64
    meta['evidence_sha256']['y_pred'] = 'c' * 64
    meta['correct'] = 807
    assert reader.compare_recovery(tmp_path) == ['validation addition', 'probabilities', 'y_pred']
    assert '807/1439 correct | Mac 810/1439' in capsys.readouterr().out


def test_do_not_infer_equal_predictions_from_equal_totals(prior, tmp_path):
    reader, meta = prior
    meta['evidence_sha256']['y_pred'] = 'd' * 64
    assert reader.compare_recovery(tmp_path) == ['y_pred']


def test_refuse_incomplete_or_inconsistent_checks(prior, tmp_path):
    reader, meta = prior
    meta['correct'] = 807
    with pytest.raises(ValueError, match='same count'):
        reader.compare_recovery(tmp_path)
    meta['evidence_sha256'].pop('y_pred')
    with pytest.raises(ValueError, match='Missing recovery evidence'):
        reader.compare_recovery(tmp_path)
    meta['repeats_in_training'] = 1
    with pytest.raises(ValueError, match='recovery split'):
        reader.compare_recovery(tmp_path)


@pytest.mark.parametrize('old_result', ['available', 'missing'])
def test_prior_comparison_cannot_repeat_completed_fit(tmp_path, old_result):
    # Only the isolated readback and receipt handling run here.
    script = (HERE / 'run.sh').read_text().split('cat memory.log\n', 1)[1]
    (tmp_path / 'passed').write_text('saved 200-tree check\n')
    before = """
set -eo pipefail
work=$PWD
base=$PWD
proof=$PWD
python3() {
    [[ "$3" == --recovery ]] || { echo "Unexpected fit" >> attempted; return 2; }
    [[ "$state" == available ]] || return 1
    echo 'Crop recovery | compared previous saved fit'
}
"""
    result = subprocess.run(['bash', '-c', before + 'state=' + old_result + '\n' + script],
                            cwd=tmp_path, check=True, capture_output=True, text=True)
    assert 'Previous check. No fit started.' in result.stdout
    assert (tmp_path / 'recovery').exists() == (old_result == 'available')
    assert not (tmp_path / 'attempted').exists()


@pytest.fixture
def preview(monkeypatch):
    import json

    monkeypatch.syspath_prepend(str(HERE.parents[1]))
    from PAPERS_LEDGER_REVIEW.crop_arc import first
    sweep = SimpleNamespace(STEP='model_sweep', SMOKE='model_sweep_smoke', PREFIX='sweep:')
    intake = SimpleNamespace(_read=lambda file: json.loads(file.read_text()))
    pkg = SimpleNamespace(model_sweep=sweep, sweep_intake=intake)
    monkeypatch.setitem(sys.modules, 'experiments.papers', pkg)
    return first


def test_only_checked_request_in_first_preview(preview, tmp_path):
    import json

    data = HERE / 'requests.json'
    before = data.read_bytes()
    full = json.loads(before)['ucr_crop']
    first = preview.single_request(data)
    assert list(first['views']) == ['v0'] and first['views']['v0']['name'] == 'raw'
    name, = first['full_defaults']
    assert list(first['cases']) == [name]
    assert first['cases'][name] == {**full['cases'][name], 'additions': {'v0': None}}
    assert first['cases'][name]['settings']['n_estimators'] == 200
    assert first['cases'][name]['fit_limit_seconds'] == 10800
    assert first['cases'][name]['partition'] == dict(fold=0, n_folds=5, split_seed=42)
    assert len(full['views']) * len(full['cases']) == 660
    assert data.read_bytes() == before
    altered = tmp_path / 'requests.json'
    altered.write_bytes(before.replace(b'10800', b'120', 1))
    with pytest.raises(ValueError, match='Different'):
        preview.single_request(altered)


def test_preview_reports_actual_fit_counts_without_counting_other_work(preview, tmp_path, capsys):
    import json

    settings = tmp_path / 'RUN_SETTINGS.json'
    plan = tmp_path / 'ledger.json'
    cfg = dict(open=dict(model_sweep=False), model_sweep={})
    doc = dict(kind='papers', rows={'other': dict(kind='dataset')})
    settings.write_text(json.dumps(cfg))
    plan.write_text(json.dumps(doc))
    preview.live_counts(tmp_path)
    assert 'ucr_crop | 0 planned' in capsys.readouterr().out
    cfg['model_sweep']['ucr_crop'] = {}
    settings.write_text(json.dumps(cfg))
    with pytest.raises(ValueError, match='planned tasks differ'):
        preview.live_counts(tmp_path)
    work = dict(a=dict(status='pending'), b=dict(status='running'), c=dict(status='ok'),
                d=dict(status='failed', rc=1), e=dict(status='failed', rc=124),
                f=dict(status='failed', rc=124, fit_limit_reached=10800), g=dict(status='skipped'))
    doc['rows']['sweep:ucr_crop'] = dict(kind='model_sweep', dataset='ucr_crop',
                                         stages=[dict(name='model_sweep', units=work)])
    plan.write_text(json.dumps(doc))
    preview.live_counts(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    assert lines == ['December ledger | initial sweeps closed',
                     'ucr_crop | 7 planned | 1 pending | 1 recorded running | 1 recorded complete | '
                     '2 failed | 1 timed out | 1 skipped']
    assert json.loads(plan.read_text()) == doc and json.loads(settings.read_text()) == cfg


def test_moving_sweep_cannot_report_a_stale_count(preview, monkeypatch, capsys):
    settings = dict(open=dict(model_sweep=False), model_sweep={})
    changed = dict(open=dict(model_sweep=True), model_sweep={})
    doc = dict(kind='papers', rows={})
    reads = iter([settings, doc, changed, doc])
    monkeypatch.setattr(preview, 'read_json', lambda _: next(reads))
    with pytest.raises(ValueError, match='changed'):
        preview.live_counts(HERE)
    assert not capsys.readouterr().out


@pytest.mark.parametrize('status', [0, 1])
def test_crop_preview_never_falls_through_to_a_fit(tmp_path, status):
    block = (HERE / 'run.sh').read_text().split('cat memory.log\n', 1)[1]
    stub = """
set -eo pipefail
work=$PWD
mode=preview
prior=previous
git() { echo '# simulated preview'; }
python3() {
    echo "$*" >> calls
    [[ "$2" == first.py && "$3" == previous ]] || return 9
    return "$status"
}
"""
    result = subprocess.run(['bash', '-c', stub + 'status=' + str(status) + '\n' + block],
                            cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == status
    assert (tmp_path / 'calls').read_text().splitlines() == ['-BuP first.py previous']
    assert not (tmp_path / 'passed').exists()


@pytest.fixture
def ordinary(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE.parents[1]))
    from PAPERS_LEDGER_REVIEW.crop_arc import ordinary as app

    monkeypatch.setenv('SLURM_JOB_ID', '12345')
    monkeypatch.setattr(app.ledger, 'CURRENT_PAPERS_FILE', None)
    monkeypatch.setattr(app.worker, 'main', lambda *_: pytest.fail('Unexpected worker'))
    return app


def test_private_worker_uses_the_measured_memory_and_exact_first_fit(ordinary, monkeypatch, tmp_path):
    import os

    memory = 16.0
    monkeypatch.setenv('KIRBY_JOB_MEMORY_GB', '99')
    root = tmp_path / 'ordinary'
    root.mkdir()
    calls = []

    def one(args):
        calls.append(args)
        assert os.environ['KIRBY_JOB_MEMORY_GB'] == '16.0'
        print('papers worker arc:12345:node:91 on node  run private  mem 16.0 GB  next dataset with work')

    monkeypatch.setattr(ordinary.worker, 'main', one)
    with pytest.raises(ValueError, match='private ledger'):
        ordinary.run_fit(tmp_path, tmp_path, '12345', memory)
    ordinary.run_fit(tmp_path, root, '12345', memory)
    with pytest.raises(ValueError, match='private ledger'):
        ordinary.run_fit(tmp_path, root, '12345', memory)
    assert calls == [['--run', str(root), '--dataset', 'sweep:ucr_crop', '--unit', ordinary.check.UNIT,
                      '--stage', 'model_sweep', '--max-units', '1', '--no-sync',
                      '--mem-gb', '16.0', '--unit-timeout', '240']]


@pytest.mark.parametrize('interrupted', [True, False])
def test_repeat_checks_the_first_job_even_after_interrupted_readback(ordinary, monkeypatch, tmp_path, interrupted):
    source = tmp_path / 'prior'
    (source / 'single').mkdir(parents=True)
    fits = []
    verified = []
    spec = {'fit_limit_seconds': 10800}
    monkeypatch.setattr(ordinary.check, 'prepare', lambda work: spec)
    monkeypatch.setattr(ordinary.check, 'compare', lambda path: None)
    monkeypatch.setattr(ordinary.first, 'evidence', lambda *_: ({}, []))
    monkeypatch.setattr(ordinary.ledger, 'read_settings', lambda *_: {})
    monkeypatch.setattr(ordinary.sweep, 'units', lambda *_: {ordinary.check.UNIT: spec})
    monkeypatch.setattr(ordinary, 'prepare', lambda work, _: work / 'ordinary')
    monkeypatch.setattr(ordinary, 'run_fit', lambda *args: fits.append(args))

    def verify(work, request, job, memory, saved):
        assert saved == source and request == spec
        verified.append((work, job, memory))
        if interrupted and len(verified) == 1:
            raise ValueError('Interrupted check')
        return dict(correct=1046, seconds=25.84)

    monkeypatch.setattr(ordinary, 'verify', verify)
    if interrupted:
        with pytest.raises(ValueError, match='Interrupted check'):
            ordinary.check_once(source, tmp_path, 16.0)
        assert not (tmp_path / 'passed.json').exists()
    else:
        ordinary.check_once(source, tmp_path, 16.0)
    monkeypatch.setenv('SLURM_JOB_ID', '23456')
    ordinary.check_once(source, tmp_path, 64.0)
    assert len(fits) == 1
    assert verified == [(fits[0][0], '12345', 16.0)] * 2
    assert (tmp_path / 'passed.json').is_file()


@pytest.mark.parametrize('name', ['../fit.prior', 'other', '/fit.prior'])
def test_reject_ordinary_fit_outside_private_folder(ordinary, tmp_path, name):
    import json

    (tmp_path / 'started.json').write_text(json.dumps(dict(folder=name, job='1', memory=16.0)))
    with pytest.raises(ValueError, match='directory'):
        ordinary.check_once(tmp_path / 'source', tmp_path, 16.0)
