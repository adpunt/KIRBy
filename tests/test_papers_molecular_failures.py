"""Synthetic SELFormer conversions without downloads or molecular data."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from kirby.representations import molecular


@pytest.fixture
def encoder(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setenv('TOKENIZERS_PARALLELISM', 'false')
    encode = Mock()
    monkeypatch.setitem(sys.modules, 'selfies', SimpleNamespace(encoder=encode))
    monkeypatch.setitem(sys.modules, 'transformers', SimpleNamespace(
        AutoModel=Mock(), AutoTokenizer=Mock()))
    monkeypatch.setattr(molecular, '_SELFORMER_MODEL', None)
    monkeypatch.setattr(molecular, '_SELFORMER_TOKENIZER', None)
    return encode


@pytest.mark.parametrize('failure', [None, '', ' ', 0, RuntimeError('encoder failed')])
def test_failed_conversion_stops_before_model_load(encoder, failure):
    encoder.side_effect = ['[C]', failure, '[N]']
    with pytest.raises(ValueError, match='SELFormer.*molecule index 1') as error:
        molecular.create_selformer(['C', 'invalid', 'N'], device='cpu')
    if isinstance(failure, Exception):
        assert error.value.__cause__ is failure
    sys.modules['transformers'].AutoTokenizer.from_pretrained.assert_not_called()
    sys.modules['transformers'].AutoModel.from_pretrained.assert_not_called()


def test_failed_conversion_cannot_publish_a_molecular_cache(encoder, monkeypatch):
    import find_best_hybrid_molecular as builder

    encoder.return_value = None
    path = Mock()
    path.exists.return_value = False
    monkeypatch.setattr(builder, '_rep_cache_path', lambda *args: path)
    save = Mock()
    monkeypatch.setattr(builder.np, 'save', save)
    with pytest.raises(ValueError, match='No representations'):
        builder.get_representations(['invalid'], 'selformer')
    save.assert_not_called()


def test_valid_zero_embeddings_and_legacy_failed_positions(encoder, monkeypatch):
    import torch

    tokenizer = Mock(return_value={'attention_mask': torch.ones(3, 1)})
    model = Mock(return_value=SimpleNamespace(
        last_hidden_state=torch.tensor([[[0., 0.]], [[2., 3.]], [[4., 5.]]])))
    monkeypatch.setattr(molecular, '_SELFORMER_TOKENIZER', tokenizer)
    monkeypatch.setattr(molecular, '_SELFORMER_MODEL', model)
    encoder.side_effect = ['[C]', '[O]', '[N]']
    result = molecular.create_selformer(['C', 'O', 'N'], device='cpu')
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, [[0, 0], [2, 3], [4, 5]])
    assert tokenizer.call_args.args[0] == ['[C]', '[O]', '[N]']

    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    model.return_value.last_hidden_state[0] = 1
    encoder.side_effect = [None, '[O]', RuntimeError('encoder failed')]
    result = molecular.create_selformer(['invalid', 'O', 'invalid'], device='cpu')
    np.testing.assert_array_equal(result, [[0, 0], [2, 3], [0, 0]])
    assert tokenizer.call_args.args[0] == ['', '[O]', '']
