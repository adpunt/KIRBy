"""Papers intermediate predictions, using only synthetic chains and mock models."""
import os
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kirby.representations import protein, structural
from test_papers_antibody_failures import _atom, _predictor, inference, run


def _tokens(root, sequence):
    return root / 'cache/prostt5_3di' / f'checked_v2_{protein._seq_hash(sequence)}.3di'


def _marker(path):
    return path.with_suffix(path.suffix + '.sha256')


@pytest.mark.parametrize('move_record', [False, True])
def test_swapped_tokens_of_equal_length_cannot_be_reused(run, inference, move_record):
    model, tokenizer = inference
    tokenizer.decode.side_effect = ['a c', 'd e']
    predict = protein._predict_3di_with_prostt5
    assert predict(['AC', 'DE']) == ['ac', 'de']
    first, second = _tokens(run, 'AC'), _tokens(run, 'DE')
    first.write_bytes(second.read_bytes())
    if move_record:
        _marker(first).write_bytes(_marker(second).read_bytes())
    with pytest.raises(ValueError, match='ProstT5'):
        predict(['AC'])
    assert model.generate.call_count == 2


def test_3di_key_collision_checks_full_sequence(run, inference, monkeypatch):
    monkeypatch.setattr(protein, '_seq_hash', lambda seq: 'same')
    predict = protein._predict_3di_with_prostt5
    assert predict([' aC ', 'AC']) == ['ac', 'ac']
    with pytest.raises(ValueError, match='ProstT5'):
        predict(['DE'])
    with pytest.raises(ValueError, match='ProstT5'):
        predict(['AC', 'DE'])
    inference[0].generate.assert_called_once()


@pytest.mark.parametrize('change', ['truncate', 'swap', 'swap_record', 'missing_record'])
def test_structure_bytes_checked_even_with_both_chains_present(run, monkeypatch, change):
    pair = _atom('H') + _atom('L')
    extra = _atom('L').replace('L   1', 'L   2')
    outputs = iter([pair + extra, (pair + extra).replace('0.000', '1.000')])
    predictor = _predictor(monkeypatch, lambda path: Path(path).write_text(next(outputs)))
    first = structural.predict_structure('AC', 'DE')
    second = structural.predict_structure('AC', 'FG')
    if change == 'truncate':
        first.write_text(pair)
    elif change == 'missing_record':
        _marker(first).unlink()
    else:
        first.write_bytes(second.read_bytes())
        if change == 'swap_record':
            _marker(first).write_bytes(_marker(second).read_bytes())
    with pytest.raises(ValueError, match='ABodyBuilder2'):
        structural.predict_structure('AC', 'DE')
    assert structural.predict_structure('AC', 'FG') == second
    assert predictor.return_value.predict.call_count == 2


def test_same_structure_key_cannot_change_the_chain_order(run, monkeypatch):
    monkeypatch.setattr(structural, '_seq_hash', lambda *args: 'same')
    _predictor(monkeypatch, lambda path: Path(path).write_text(_atom('H') + _atom('L')))
    structural.predict_structure('AC', 'DE')
    with pytest.raises(ValueError, match='ABodyBuilder2'):
        structural.predict_structure('DE', 'AC')
    with pytest.raises(ValueError, match='NanoBodyBuilder2'):
        structural.predict_structure('AC')


def test_sasa_and_confidence_read_the_same_verified_bytes(run, monkeypatch):
    pair = _atom('H') + _atom('L')
    _predictor(monkeypatch, lambda path: Path(path).write_text(pair))

    def sasa(source, heavy, light):
        assert structural._structure_source(source).read() == pair
        Path(str(source)).write_text(pair.replace('0.000', '1.000'))
        return [1.] * 15

    def confidence(source, heavy):
        assert structural._structure_source(source).read() == pair
        return [2.] * 5

    monkeypatch.setattr(structural, 'compute_sasa_features', sasa)
    monkeypatch.setattr(structural, 'compute_confidence_features', confidence)
    monkeypatch.setattr(structural, 'compute_paratope_features', lambda *args: [3.] * 8)
    values = structural.compute_structural_features(['AC'], ['DE'])
    assert values[0].tolist() == [1.] * 15 + [2.] * 5 + [3.] * 8
    with pytest.raises(ValueError, match='ABodyBuilder2'):
        structural.compute_structural_features(['AC'], ['DE'])


def test_prior_private_predictions_stay_untouched(run, inference, monkeypatch):
    earlier = protein._prostt5_cache_dir() / f"checked_{protein._seq_hash('AC')}.3di"
    old = structural._structure_cache_dir() / f"checked_{structural._seq_hash('AC')}.pdb"
    earlier.write_text('de')
    old.write_text(_atom('H'))
    _predictor(monkeypatch, lambda path: Path(path).write_text(_atom('H')))
    assert protein._predict_3di_with_prostt5(['AC']) == ['ac']
    assert structural.predict_structure('AC') != old
    assert earlier.read_text() == 'de' and old.read_text() == _atom('H')


def test_interrupted_rename_leaves_no_usable_tokens(run, inference, monkeypatch):
    target = _tokens(run, 'AC')
    replace = os.replace

    def interrupt(src, dst):
        if Path(dst) == target:
            raise TimeoutError('interrupted')
        replace(src, dst)

    predict = protein._predict_3di_with_prostt5
    with monkeypatch.context() as patch:
        patch.setattr(os, 'replace', interrupt)
        with pytest.raises(TimeoutError, match='interrupted'):
            predict(['AC'])
    assert not target.exists() and _marker(target).is_file()
    inference[1].decode.return_value = 'd e'
    assert predict(['AC']) == ['de']
    assert predict(['AC']) == ['de']
    assert inference[0].generate.call_count == 2


def test_competing_writer_preserves_the_winning_record(run):
    target = protein._prostt5_cache_dir() / 'checked_v2_same.3di'
    identity = ('ProstT5', 'AC')

    def finish_later(path):
        path.write_text('ac')
        protein._publish_prediction(target, lambda p: p.write_text('de'), inputs=identity)

    protein._publish_prediction(target, finish_later, inputs=identity)
    assert protein._read_prediction(target, identity) == b'de'


def test_linked_prediction_record_cannot_be_overwritten_or_read(run, inference):
    target = _tokens(run, 'AC')
    target.parent.mkdir(parents=True)
    earlier = run.parent / 'earlier'
    earlier.write_text('preserve')
    _marker(target).symlink_to(earlier)
    predict = protein._predict_3di_with_prostt5
    with pytest.raises(ValueError, match='Linked prediction record'):
        predict(['AC'])
    assert not target.exists()
    target.write_text('ac')
    with pytest.raises(ValueError, match='linked'):
        predict(['AC'])
    assert earlier.read_text() == 'preserve'
