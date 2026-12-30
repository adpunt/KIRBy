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
