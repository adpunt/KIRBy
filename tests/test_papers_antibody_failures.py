"""Synthetic antibody predictions. No weights, downloads or dataset loaders."""
from contextlib import nullcontext
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from kirby.representations import antibody, protein, structural


@pytest.fixture
def run(tmp_path, monkeypatch):
    root = tmp_path / 'run'
    root.mkdir()
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    monkeypatch.setenv('KIRBY_DATA_DIR', str(tmp_path / 'shared_data'))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'shared_cache'))
    monkeypatch.setattr(structural, '_PREDICTOR_CACHE', {})
    monkeypatch.setattr(structural, '_PREDICTION_FAILURES', [])
    return root


@pytest.fixture
def inference(run, monkeypatch):
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False), no_grad=nullcontext))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        T5Tokenizer=Mock(), T5ForConditionalGeneration=Mock()))
    tokenizer = Mock()
    tokenizer.return_value.to.return_value = {}
    tokenizer.decode.return_value = 'a c'
    model = Mock()
    model.generate.return_value = [[1, 2]]
    monkeypatch.setattr(protein, '_PROSTT5_MODEL', model)
    monkeypatch.setattr(protein, '_PROSTT5_TOKENIZER', tokenizer)
    return model, tokenizer


@pytest.mark.parametrize('method', [
    antibody.embed_esm3, antibody.embed_esm3_cdr,
    antibody.embed_saprot, antibody.embed_saprot_cdr,
])
def test_inference_error_on_nonempty_chain_propagates_only_in_papers(method, inference, monkeypatch):
    monkeypatch.setattr(antibody, 'get_cdr_residue_indices', lambda seq: [0])
    factory = Mock()
    esm = factory.from_pretrained.return_value.to.return_value.eval.return_value
    esm.encode.side_effect = RuntimeError('encoder failure')
    monkeypatch.setitem(sys.modules, 'esm.models.esm3', SimpleNamespace(ESM3=factory))
    monkeypatch.setitem(sys.modules, 'esm.sdk.api', SimpleNamespace(ESMProtein=Mock(), LogitsConfig=Mock()))
    monkeypatch.setattr(protein, '_SAPROT_MODEL', Mock(side_effect=RuntimeError('encoder failure')))
    monkeypatch.setattr(protein, '_SAPROT_TOKENIZER', inference[1])
    with pytest.raises(RuntimeError, match='encoder failure'):
        method(['AC'], [''])
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert not method(['AC'], ['']).any()


@pytest.mark.parametrize('method, label', [
    (antibody.embed_esmc, 'ESM-C'), (antibody.embed_esmc_cdr, 'ESM-C-CDR')])
def test_esmc_reports_each_completed_sequence_group_in_papers_only(
        method, label, inference, monkeypatch, capsys):
    from unittest.mock import MagicMock

    factory = Mock()
    model = factory.from_pretrained.return_value.float.return_value.to.return_value
    tensor = MagicMock()
    model.logits.return_value.embeddings = tensor
    mean = tensor.__getitem__.return_value.mean.return_value
    mean.squeeze.return_value.cpu.return_value.numpy.return_value = np.ones(2)
    monkeypatch.setitem(sys.modules, 'esm.models.esmc', SimpleNamespace(ESMC=factory))
    monkeypatch.setitem(sys.modules, 'esm.sdk.api', SimpleNamespace(ESMProtein=Mock(), LogitsConfig=Mock()))
    monkeypatch.setattr(antibody, 'get_cdr_residue_indices', lambda seq: [0])
    monkeypatch.setattr(antibody, '_cdr_pool', lambda *args: np.ones((1, 2)))
    sequences = ['AC'] * 21
    values = method(sequences, sequences)
    assert values.shape == (21, 4)
    assert model.logits.call_count == 42
    assert [s.strip() for s in capsys.readouterr().out.splitlines()] == [
        f'{label}-{part} progress: {n}/21'
        for part in ('heavy', 'light') for n in (0, 20, 21)]
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    np.testing.assert_array_equal(values, method(sequences, sequences))
    assert not capsys.readouterr().out


def test_valid_zeros_and_empty_chains(run):
    zeros = np.zeros(3)
    assert antibody._checked_embedding(zeros, 'AC', 'ESM3') is zeros
    assert antibody._checked_embedding(zeros, '', 'SaProt') is zeros
    with pytest.raises(ValueError, match='ESM3'):
        antibody._checked_embedding(np.array([np.nan]), 'AC', 'ESM3')


@pytest.mark.parametrize('decoded', [None, 'a', 'a#', ''])
def test_prostt5_failure_is_never_published(run, inference, decoded):
    model, tokenizer = inference
    if decoded is None:
        model.generate.side_effect = RuntimeError('no prediction')
    else:
        tokenizer.decode.return_value = decoded
    with pytest.raises((RuntimeError, ValueError), match='no prediction|Incomplete ProstT5'):
        protein._predict_3di_with_prostt5(['AC'])
    assert not list((run / 'cache/prostt5_3di').iterdir())


def test_prostt5_reads_only_checked_private_predictions(run, inference):
    model, _ = inference
    old = run.parent / 'shared_cache/prostt5_3di' / f"{protein._seq_hash('AC')}.3di"
    old.parent.mkdir(parents=True)
    old.write_text('##')
    predict = protein._predict_3di_with_prostt5
    assert predict(['AC', '', 'AC']) == ['ac', '', 'ac']
    assert predict(['AC']) == ['ac']
    model.generate.assert_called_once()
    assert old.read_text() == '##'
    [private] = (run / 'cache/prostt5_3di').glob('*.3di')
    private.write_text('a#')
    with pytest.raises(ValueError, match='Incomplete ProstT5'):
        predict(['AC'])


@pytest.mark.parametrize('valid', [True, False])
def test_prostt5_checks_predictions_saved_after_the_initial_scan(run, inference, valid, capsys):
    model, _ = inference
    folder = run / 'cache/prostt5_3di'
    others = [f'D{letter}' for letter in 'ACDEFGHIKLMNPQRSTVY']

    def save_while_first_prediction_runs(**kwargs):
        for seq in others:
            path = folder / f'checked_v2_{protein._seq_hash(seq)}.3di'
            inputs = ('ProstT5', seq if valid else 'GG')
            protein._publish_prediction(path, lambda p: p.write_text('de'), inputs=inputs)
        return [[1, 2]]

    model.generate.side_effect = save_while_first_prediction_runs
    sequences = ['AC', *others, 'ac', others[-1]]
    if valid:
        values = protein._predict_3di_with_prostt5(sequences)
        assert values == ['ac', *(['de'] * len(others)), 'ac', 'de']
        assert 'ProstT5 progress: 20/20 (19 reused since start)' in capsys.readouterr().out
    else:
        with pytest.raises(ValueError, match='changed inputs'):
            protein._predict_3di_with_prostt5(sequences)
    model.generate.assert_called_once()


@pytest.mark.parametrize('interrupted', [False, True])
def test_simultaneous_builds_share_missing_predictions(run, inference, interrupted):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event, Lock

    model, tokenizer = inference
    tokenizer.side_effect = lambda text, **kw: SimpleNamespace(to=lambda device: {'text': text})
    tokenizer.decode.side_effect = lambda output, **kw: output
    started, second, lock = Event(), Event(), Lock()
    calls = []

    def generate(text, **kwargs):
        value = text.split(' ', 1)[1].replace(' ', '').lower()
        with lock:
            calls.append(value)
            first = len(calls) == 1
            (started if first else second).set()
        assert second.wait(5), 'Work on a different prediction was blocked.'
        if first and interrupted:
            raise RuntimeError('interrupted')
        return [value]

    model.generate.side_effect = generate
    predict = protein._predict_3di_with_prostt5
    with ThreadPoolExecutor(max_workers=2) as workers:
        a = workers.submit(predict, ['ac', 'DE', '', 'AC'])
        assert started.wait(5)
        b = workers.submit(predict, [' AC', 'DE', 'de'])
        if interrupted:
            with pytest.raises(RuntimeError, match='interrupted'):
                a.result(10)
        else:
            assert a.result(10) == ['ac', 'de', '', 'ac']
        assert b.result(10) == ['ac', 'de', 'de']
    assert predict(['DE', 'ac']) == ['de', 'ac']
    assert calls == (['ac', 'de', 'ac'] if interrupted else ['ac', 'de'])
    assert len(list((run / 'cache/prostt5_3di').glob('*.3di'))) == 2


@pytest.mark.parametrize('linked', ['folder', 'file'])
def test_prostt5_lock_must_stay_private(run, inference, linked):
    folder = run / 'cache/prostt5_locks'
    folder.parent.mkdir(exist_ok=True)
    if linked == 'folder':
        folder.symlink_to(run.parent, target_is_directory=True)
    else:
        folder.mkdir()
        (folder / (protein._seq_hash('AC') + '.lock')).symlink_to(run.parent / 'shared')
    with pytest.raises(ValueError, match='Linked'):
        protein._predict_3di_with_prostt5(['AC'])
    inference[0].generate.assert_not_called()
    assert not (run.parent / 'shared').exists()


def test_outside_papers_uses_ordinary_prediction_cache(run, inference, monkeypatch):
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert protein._predict_3di_with_prostt5(['AC', 'ac']) == ['ac', 'ac']
    assert protein._predict_3di_with_prostt5(['AC']) == ['ac']
    inference[0].generate.assert_called_once()
    assert not (run / 'cache').exists()


def _predictor(monkeypatch, save):
    builder = Mock()
    builder.return_value.predict.return_value.save.side_effect = save
    monkeypatch.setitem(sys.modules, 'ImmuneBuilder', SimpleNamespace(
        ABodyBuilder2=builder, NanoBodyBuilder2=builder))
    return builder


def _atom(chain):
    return f'ATOM      1  CA  ALA {chain}   1       0.000   0.000   0.000  1.00  0.00           C\n'


def test_structure_published_after_success_only(run, monkeypatch):
    earlier = run.parent / 'shared_data/structures' / f"{structural._seq_hash('AC', 'DE')}.pdb"
    earlier.parent.mkdir(parents=True)
    earlier.write_text('earlier')
    folder = run / 'cache/structures'

    def interrupted(path):
        Path(path).write_text(_atom('H'))
        assert not list(folder.glob('checked_*.pdb'))
        raise RuntimeError('save interrupted')

    builder = _predictor(monkeypatch, interrupted)
    with pytest.raises(RuntimeError, match='save interrupted'):
        structural.predict_structure('AC', 'DE')
    assert not list(folder.iterdir())
    save = builder.return_value.predict.return_value.save
    save.side_effect = lambda path: Path(path).write_text(_atom('H'))
    with pytest.raises(ValueError, match='Missing CA'):
        structural.predict_structure('AC', 'DE')
    assert not list(folder.iterdir())
    save.side_effect = lambda path: Path(path).write_text(_atom('H') + _atom('L'))
    result = structural.predict_structure('AC', 'DE')
    assert result.parent == folder
    assert result.read_text() == _atom('H') + _atom('L')
    assert structural.predict_structure('AC', 'DE') == result
    assert save.call_count == 3
    assert earlier.read_text() == 'earlier'
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert structural.predict_structure('AC', 'DE') == earlier


def test_truncated_pdb_is_never_published(run, monkeypatch):
    _predictor(monkeypatch, lambda path: Path(path).write_text(_atom('H')[:30]))
    with pytest.raises(ValueError):
        structural.predict_structure('AC')
    assert not list((run / 'cache/structures').iterdir())


def test_concurrent_prediction_keeps_first_complete_file(run):
    target = run / 'prediction.3di'

    def finish_later(pending):
        pending.write_text('ac')
        protein._publish_prediction(target, lambda p: p.write_text('de'))

    protein._publish_prediction(target, finish_later)
    assert target.read_text() == 'de'
    assert set(run.iterdir()) == {target, run / '.publish.lock'}


@pytest.mark.parametrize('subdir', ['cache', 'cache/structures', 'cache/prostt5_3di'])
def test_refuse_linked_prediction_directory(run, subdir):
    earlier = run.parent / 'earlier'
    earlier.mkdir()
    link = run / subdir
    link.parent.mkdir(exist_ok=True)
    link.symlink_to(earlier, target_is_directory=True)
    with pytest.raises(ValueError, match='Linked'):
        if subdir.endswith('3di'):
            protein._prostt5_cache_dir()
        else:
            structural._structure_cache_dir()
    assert not list(earlier.iterdir())


def test_missing_predictor_keeps_old_fallback_outside_papers(run, monkeypatch):
    monkeypatch.setitem(sys.modules, 'ImmuneBuilder', None)
    monkeypatch.setattr(structural, 'compute_paratope_features', lambda *args: np.ones(8))
    with pytest.raises(ImportError):
        structural.compute_structural_features(['AC'])
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    features = structural.compute_structural_features(['AC'])
    assert not features[0, :20].any()
    assert features[0, 20:].all()


@pytest.mark.parametrize('failure', ['predict_structure', 'compute_sasa_features',
                                     'compute_confidence_features', 'compute_paratope_features'])
def test_missing_structure_or_failed_component_is_not_a_zero(run, monkeypatch, failure):
    _predictor(monkeypatch, Mock())
    monkeypatch.setattr(structural, 'predict_structure', lambda *args: run / 'synthetic.pdb')
    for name, width in [('compute_sasa_features', 15), ('compute_confidence_features', 5),
                        ('compute_paratope_features', 8)]:
        monkeypatch.setattr(structural, name, Mock(return_value=np.zeros(width)))
    assert not structural.compute_structural_features(['AC']).any()
    missing = Mock(return_value=None) if failure == 'predict_structure' else Mock(
        side_effect=RuntimeError('component failed'))
    monkeypatch.setattr(structural, failure, missing)
    with pytest.raises(RuntimeError, match='failed'):
        structural.compute_structural_features(['AC'])
