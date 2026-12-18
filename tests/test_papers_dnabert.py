"""Check Papers DNABERT-2 loading and pooling without loading any weights."""
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from kirby.representations import nucleotide, sequence


class BertModel:
    __module__ = 'transformers_modules.synthetic.bert_layers'

    def __init__(self, config):
        self.config = config
        self.to = Mock(return_value=self)
        self.eval = Mock(return_value=self)
        self.parameters = {'embeddings.word_embeddings.weight': (4096, 768)}
        for index in range(12):
            prefix = f'encoder.layer.{index}.'
            self.parameters[prefix + 'attention.self.Wqkv.weight'] = (2304, 768)
            self.parameters[prefix + 'mlp.gated_layers.weight'] = (6144, 768)
            self.parameters[prefix + 'mlp.wo.weight'] = (768, 3072)
            self.parameters[prefix + 'mlp.layernorm.weight'] = (768,)

    def named_parameters(self):
        return ((key, SimpleNamespace(shape=shape)) for key, shape in self.parameters.items())

    def __call__(self, **inputs):
        return self.outputs


@pytest.fixture
def encoder(monkeypatch):
    import torch

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'synthetic')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config = SimpleNamespace(num_hidden_layers=12, num_attention_heads=12)
    model = BertModel(config)
    states = torch.tensor([[1., 3., 50.], [0., 0., 0.]])
    model.outputs = (states.unsqueeze(-1).expand(-1, -1, 768), torch.ones(2, 768))
    info = dict(missing_keys=['pooler.dense.bias', 'pooler.dense.weight'],
                unexpected_keys=['cls.predictions.decoder.weight'],
                mismatched_keys=[], error_msgs=[])
    tokenizer = Mock(return_value=dict(input_ids=torch.tensor([[1, 2, 0], [3, 4, 5]]),
                                       attention_mask=torch.tensor([[1, 1, 0], [1, 1, 1]])))
    hf = SimpleNamespace(AutoModel=Mock(), AutoTokenizer=Mock(), BertModel=Mock(), BertConfig=Mock())
    hf.BertConfig.from_pretrained.return_value = config
    hf.AutoModel.from_pretrained.return_value = model, info
    hf.AutoTokenizer.from_pretrained.return_value = tokenizer
    monkeypatch.setitem(sys.modules, 'transformers', hf)
    sequence._papers_dnabert2.cache_clear()
    yield SimpleNamespace(model=model, info=info, hf=hf, tokenizer=tokenizer)
    sequence._papers_dnabert2.cache_clear()


def test_papers_preserves_padding_mask_and_bypasses_legacy_cache(encoder, monkeypatch):
    import torch

    legacy = Mock(return_value=SimpleNamespace(last_hidden_state=torch.ones(2, 3, 768)))
    monkeypatch.setattr(sequence, '_DNABERT2_MODEL', legacy)
    monkeypatch.setattr(sequence, '_DNABERT2_TOKENIZER', encoder.tokenizer)
    build = nucleotide.NUCLEOTIDE_REPS['dnabert2']
    for _ in range(2):
        values = build(['AC', 'GTG'])
        assert values.shape == (2, 768) and values.dtype == np.float32
        np.testing.assert_array_equal(values[0], np.full(768, 2.))
        np.testing.assert_array_equal(values[1], np.zeros(768))
    name = 'zhihan1996/DNABERT-2-117M'
    encoder.hf.BertConfig.from_pretrained.assert_called_once_with(name)
    encoder.hf.AutoModel.from_pretrained.assert_called_once_with(
        name, config=encoder.model.config, trust_remote_code=True, output_loading_info=True)
    encoder.hf.AutoTokenizer.from_pretrained.assert_called_once_with(name, trust_remote_code=True)
    encoder.model.to.assert_called_once_with('cpu')
    encoder.model.eval.assert_called_once_with()
    legacy.assert_not_called()
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    np.testing.assert_array_equal(build(['AC', 'GTG']), np.ones((2, 768)))
    legacy.assert_called_once()


@pytest.mark.parametrize('field,value', [
    ('missing_keys', ['bert.encoder.layer.0.attention.self.Wqkv.weight']),
    ('missing_keys', ['embeddings.word_embeddings.weight']),
    ('unexpected_keys', ['encoder.layer.11.attention.self.key.weight']),
    ('mismatched_keys', [('mlp.wo.weight', (1, 1), (768, 3072))]),
    ('error_msgs', ['unreadable parameters']),
    ('missing_keys', None),
])
def test_papers_requires_a_complete_load_before_caching(encoder, field, value):
    encoder.info[field] = value
    with pytest.raises(ValueError, match='DNABERT-2'):
        sequence.create_dnabert2(['AC', 'GTG'])
    encoder.model.to.assert_not_called()
    encoder.hf.AutoTokenizer.from_pretrained.assert_not_called()
    encoder.info[field] = []
    sequence.create_dnabert2(['AC', 'GTG'])
    assert encoder.hf.AutoModel.from_pretrained.call_count == 2


def test_papers_never_retries_as_standard_bert(encoder):
    encoder.hf.AutoModel.from_pretrained.side_effect = ValueError('incompatible configuration')
    with pytest.raises(ValueError, match='incompatible configuration'):
        sequence.create_dnabert2(['AC'])
    encoder.hf.BertModel.from_pretrained.assert_not_called()


@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('failure', [False, True])
def test_only_cpu_calls_bypass_the_cuda_kernel(encoder, monkeypatch, device, failure):
    kernel = object()
    module = SimpleNamespace(flash_attn_qkvpacked_func=kernel)
    monkeypatch.setitem(sys.modules, BertModel.__module__, module)
    def forward(self, **kwargs):
        assert module.flash_attn_qkvpacked_func is (None if device == 'cpu' else kernel)
        if failure:
            raise RuntimeError('forward failed')
        return self.outputs
    monkeypatch.setattr(BertModel, '__call__', forward)
    tokens = SimpleNamespace(device=SimpleNamespace(type=device))
    if failure:
        with pytest.raises(RuntimeError, match='forward failed'):
            sequence._papers_dnabert2_forward(encoder.model, tokens, None)
    else:
        assert sequence._papers_dnabert2_forward(encoder.model, tokens, None) is encoder.model.outputs
    assert module.flash_attn_qkvpacked_func is kernel


def test_papers_rejects_standard_bert_even_with_clean_load_info(encoder, monkeypatch):
    monkeypatch.setattr(BertModel, '__module__', 'transformers.models.bert.modeling_bert')
    with pytest.raises(ValueError, match='DNABERT-2 encoder'):
        sequence.create_dnabert2(['AC'])


@pytest.mark.parametrize('parameter', [
    'embeddings.word_embeddings.weight',
    'encoder.layer.0.attention.self.Wqkv.weight',
    'encoder.layer.6.mlp.gated_layers.weight',
    'encoder.layer.11.mlp.wo.weight',
])
def test_papers_checks_encoder_shapes_even_with_clean_load_info(encoder, parameter):
    encoder.model.parameters[parameter] = (768, 768)
    with pytest.raises(ValueError, match=parameter):
        sequence.create_dnabert2(['AC'])


@pytest.mark.parametrize('invalid', ['pooler', 'logits', 'integer', 'nan', 'inf'])
def test_papers_rejects_invalid_encoder_output(encoder, invalid):
    import torch

    replacement = {
        'pooler': torch.ones(2, 768),
        'logits': torch.ones(2, 3, 4096),
        'integer': torch.ones(2, 3, 768, dtype=torch.int64),
        'nan': torch.full((2, 3, 768), float('nan')),
        'inf': torch.full((2, 3, 768), float('inf')),
    }
    encoder.model.outputs = (replacement[invalid], None)
    with pytest.raises(ValueError, match='DNABERT-2'):
        sequence.create_dnabert2(['AC', 'GTG'])


def test_papers_does_not_link_earlier_dnabert2_weights(tmp_path, monkeypatch):
    from experiments import _shared as shared
    from experiments.papers import representation_cache as views

    old = tmp_path / 'original'
    local = tmp_path / 'new'
    task = 'nt_H3K4me3'
    folder = old / 'rep_cache' / task
    folder.mkdir(parents=True)
    sequences = ['AGCT', 'TGCA']
    original = folder / 'dnabert2.npy'
    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    shared._write_rep_identity_now(folder, sequences)
    np.save(original, np.ones((2, 768)))
    old_bytes = original.read_bytes()
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    target = views.link_verified(local, old, [task]) / task / original.name
    assert not target.exists()
    with pytest.raises(ValueError, match='view inputs'):
        shared._load_rep_array(original, sequences)
    shared._publish_papers_view(target, np.zeros((2, 768)), sequences)
    assert not target.is_symlink()
    assert views.check_arrays(target.parent, ['dnabert2'])[0] == 2
    assert not shared._load_rep_array(target, sequences).any()
    target.with_suffix('.inputs.sha256').write_bytes(b'0' * 64)
    with pytest.raises(ValueError, match='view inputs'):
        views.check_arrays(target.parent, ['dnabert2'])
    with pytest.raises(ValueError, match='view inputs'):
        shared._load_rep_array(target, sequences)
    assert original.read_bytes() == old_bytes
