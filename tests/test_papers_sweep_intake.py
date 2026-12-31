"""Keep the first per-series request separate from the live run and from test labels."""
import json
import numpy as np
import pytest

from test_papers_crop_inventory import DIRECT, direct
from test_papers_sweep_smoke import snapshot
from experiments.papers import crop_data, crop_inventory, crop_models, ledger
from experiments.papers import model_sweep as sweep, sweep_intake as intake, sweep_preview


@pytest.fixture
def files(tmp_path, monkeypatch):
    request = direct()
    for case in request['cases'].values():
        case.update(split=crop_data.TRAIN_SPLIT, fit_limit_seconds=10800)
    case = request['cases']['default']
    monkeypatch.setattr(crop_models, 'full', lambda kind: {case['model']: case['settings']})
    source = tmp_path / 'request.json'
    source.write_text(json.dumps({DIRECT: request}))
    prepared = tmp_path / 'prepared'
    crop_inventory.prepare(source, prepared)
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    monkeypatch.setattr(crop_data, 'load', lambda: pytest.fail('Opened Crop_TEST.txt'))
    x = np.random.default_rng(14).normal(size=(120, 46, 1))
    y = np.arange(len(x)) % 24
    names = np.array([f'Crop_TRAIN.txt:{i + 1}' for i in range(len(x))])
    data = crop_data.Crop(x.astype('float32'), x, y, y + 1, names, y >= 0,
                          np.arange(len(x)), crop_data.TRAIN_DIGEST)
    monkeypatch.setattr(crop_data, 'load_training', lambda: data)
    return prepared, tmp_path / 'private'


def test_private_fit_list_reads_back_with_cpu_hold_and_no_live_change(files, capsys):
    source, root = files
    before = snapshot(source)
    expected = intake.prepare(source, root, verify_training=True)
    current = ledger.PapersLedger(root)
    current.load()
    settings = current.settings()
    assert not ledger.CURRENT_PAPERS_FILE.exists()
    assert not any(settings['open'].values())
    assert set(current.state['rows']) == {sweep.PREFIX + DIRECT}
    fits = sweep.units(DIRECT, settings)
    independent = sweep_preview._expected([expected])
    assert independent == {(DIRECT, k): sweep._json(v) for k, v in fits.items()}
    assert len(fits) == 9 and {fit['fit_limit_seconds'] for fit in fits.values()} == {10800}
    part, = json.loads((root / 'partitions.json').read_bytes())
    assert part['training'] + part['validation'] == 120
    assert '9 proposed fits' in capsys.readouterr().out
    assert snapshot(source) == before
    saved = snapshot(root)
    with pytest.raises(FileExistsError):
        intake.prepare(source, root)
    assert snapshot(root) == saved


@pytest.mark.parametrize('which', ['keys', 'inventory', 'settings', 'fit_limit_seconds', 'split', 'model'])
def test_changed_fit_list_rejected_before_creating_private_source(files, which):
    source, root = files
    file = source / f'crop_{which}.json'
    if which in ('keys', 'inventory', 'settings'):
        file.write_text('{}')
    else:
        file = source / 'crop_requests.json'
        record = json.loads(file.read_text())
        if which == 'model':
            record[DIRECT]['full_defaults'] = []
        else:
            record[DIRECT]['cases']['default'][which] = 120 if which == 'fit_limit_seconds' else 'unique_sequence'
        file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match='Check'):
        intake.prepare(source, root)
    assert not root.exists()


def test_invalid_membership_stops_before_initialisation(files, monkeypatch):
    source, root = files
    monkeypatch.setattr(crop_data, 'indices', lambda *_: (np.arange(100), np.arange(90, 110)))
    with pytest.raises(ValueError, match='membership'):
        intake.prepare(source, root, verify_training=True)
    assert not root.exists()
