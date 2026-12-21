"""Synthetic Hub snapshots without loading weights, contacting the Hub or fitting models."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import pretraining_hub_models as hub, pretraining_smited
from kirby.representations import molecular


MAIN = 'a' * 40
OTHER = 'b' * 40


@pytest.fixture
def cache(tmp_path, monkeypatch):
    monkeypatch.setattr(hub, '_cache', lambda name: tmp_path)

    def make(name='chembert', commit=MAIN):
        repo = tmp_path / ('models--' + hub.HUB_REPOS[name].replace('/', '--'))
        (repo / 'refs').mkdir(parents=True, exist_ok=True)
        (repo / 'refs/main').write_text(MAIN)
        folder = repo / 'snapshots' / commit
        folder.mkdir(parents=True)
        if name == 'smited':
            files = ['smi-ted-Light_40.pt', 'bert_vocab_curated.txt']
        else:
            files = ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json']
            if name == 'molformer':
                files.extend(['model.safetensors', *hub._MOLFORMER_CODE])
            else:
                files.append('pytorch_model.bin')
        for filename in files:
            (folder / filename).write_text(filename)
        return folder

    return make


@pytest.mark.parametrize('name', ['chembert', 'chemberta', 'selformer'])
def test_complete_revision_and_optional_tokenizer_files(cache, name, monkeypatch):
    folder = cache(name)
    # A separate download of safetensors must never override the main branch.
    other = cache(name, OTHER)
    (other / 'model.safetensors').write_text('other')
    (folder / 'training_args.bin').write_text('not a checkpoint')
    for filename in ('vocab.json', 'merges.txt', 'added_tokens.json'):
        (folder / filename).write_text(filename)
    repo = folder.parents[1]
    (repo / 'blobs').mkdir()
    (folder / 'pytorch_model.bin').rename(repo / 'blobs/weights')
    (folder / 'pytorch_model.bin').symlink_to('../../blobs/weights')
    original = Path.open

    def read(path, *args, **kwargs):
        if path.name in ('pytorch_model.bin', 'weights', 'model.safetensors'):
            pytest.fail('Resolution opened a weight file')
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', read)
    found = hub.files(name)
    assert hub.snapshot(found) == folder
    assert hub.revision(found) == MAIN
    assert found['checkpoint'] == folder / 'pytorch_model.bin'
    assert set(found.values()) == set(folder.iterdir()) - {folder / 'training_args.bin'}
    (repo / 'refs/main').write_text(OTHER)
    assert hub.revision(found) == MAIN
    assert hub.files(name)['checkpoint'] == other / 'model.safetensors'
    with pytest.raises(ValueError, match='one encoder snapshot'):
        hub.snapshot(dict(found, config=other / 'config.json'))


@pytest.mark.parametrize('missing', ['config.json', 'tokenizer.json', 'pytorch_model.bin'])
def test_never_fills_in_a_missing_file_from_another_snapshot(cache, missing):
    folder = cache()
    cache(commit=OTHER)
    (folder / missing).unlink()
    with pytest.raises(ValueError, match='Missing'):
        hub.files('chembert')


def test_damaged_or_redirected_snapshot(cache):
    folder = cache()
    repo = folder.parents[1]
    other = cache(commit=OTHER)
    (folder / 'tokenizer.json').unlink()
    (folder / 'tokenizer.json').symlink_to(other / 'tokenizer.json')
    with pytest.raises(ValueError, match='link'):
        hub.files('chembert')
    (repo / 'refs/main').write_text('../snapshots/' + MAIN)
    with pytest.raises(ValueError, match='revision'):
        hub.files('chembert')
    (repo / 'refs/main').unlink()
    with pytest.raises(ValueError, match='revision'):
        hub.files('chembert')


def test_molformer_uses_pinned_snapshot_and_loaded_module_contents(cache, monkeypatch, tmp_path):
    cache('molformer')
    with pytest.raises(ValueError, match='snapshot'):
        hub.files('molformer')
    folder = cache('molformer', hub.MOLFORMER_REVISION)
    found = hub.files('molformer')
    assert hub.snapshot(found) == folder
    assert set(found.values()) == set(folder.iterdir())

    def loaded(module):
        # Transformers imports a copy of each custom module.
        path = tmp_path / (module + '.py')
        path.write_bytes((folder / path.name).read_bytes())
        monkeypatch.setitem(sys.modules, module, SimpleNamespace(__file__=str(path)))
        return type('Custom', (), {'__module__': module, 'name_or_path': str(folder)})()

    model = loaded('modeling_molformer')
    model.config = loaded('configuration_molformer')
    monkeypatch.setattr(molecular, '_MOLFORMER_MODEL', model)
    monkeypatch.setattr(molecular, '_MOLFORMER_TOKENIZER', loaded('tokenization_molformer_fast'))
    hub.check_loaded('molformer', found)
    (tmp_path / 'modeling_molformer.py').write_text('other version')
    with pytest.raises(ImportError, match='MoLFormer source'):
        hub.check_loaded('molformer', found)
    (folder / 'tokenization_molformer.py').unlink()
    with pytest.raises(ValueError, match='Missing'):
        hub.files('molformer')


def test_loaded_model_config_and_tokenizer_must_agree(cache, monkeypatch):
    folder = cache()
    found = hub.files('chembert')
    model = SimpleNamespace(config=SimpleNamespace(_commit_hash=MAIN), name_or_path=str(folder))
    tokenizer = SimpleNamespace(init_kwargs={}, name_or_path=hub.HUB_REPOS['chembert'])
    monkeypatch.setattr(molecular, '_CHEMBERT_MODEL', model)
    monkeypatch.setattr(molecular, '_CHEMBERT_TOKENIZER', tokenizer)
    hub.check_loaded('chembert', found)
    model.config._commit_hash = OTHER
    with pytest.raises(ValueError, match='revision'):
        hub.check_loaded('chembert', found)
    model.config._commit_hash = MAIN
    tokenizer.init_kwargs['_commit_hash'] = OTHER
    with pytest.raises(ValueError, match='revision'):
        hub.check_loaded('chembert', found)
    tokenizer.init_kwargs.clear()
    tokenizer.name_or_path = str(folder.parent / OTHER)
    with pytest.raises(ValueError, match='snapshot'):
        hub.check_loaded('chembert', found)


@pytest.mark.parametrize('kind', ['hub', 'local'])
def test_resolved_ibm_loader_controls_both_inputs(tmp_path, cache, monkeypatch, kind):
    root = tmp_path / 'materials/models/smi_ted'
    local = root / 'inference/smi_ted_light'
    local.mkdir(parents=True)
    for filename in ('smi_ted_light.pt', 'bert_vocab_curated.txt'):
        (local / filename).write_text('local file')
    remote = cache('smited')
    source = (root / 'smi_ted_light' if kind == 'hub' else local) / 'load.py'
    source.parent.mkdir(exist_ok=True)
    source.write_text("raise RuntimeError('unexpected import')")
    monkeypatch.setattr(pretraining_smited, '_location', lambda: (root, source))
    with pytest.raises(ValueError, match='Unverified SMI-TED loader'):
        hub.files('smited')
    monkeypatch.setitem(hub._SMITED_LOADERS, hashlib.sha256(source.read_bytes()).hexdigest(), kind)
    found = hub.files('smited')
    assert hub.smited_loader(found) == kind
    assert found['loader'] == source
    assert hub.revision(found) == (MAIN if kind == 'hub' else None)
    assert found['checkpoint'] == (remote / 'smi-ted-Light_40.pt' if kind == 'hub'
                                   else local / 'smi_ted_light.pt')
    assert found['tokenizer'] == found['checkpoint'].parent / 'bert_vocab_curated.txt'
    module = SimpleNamespace(__file__=str(source), Smi_ted=type('Smi_ted', (), {}))
    monkeypatch.setitem(sys.modules, 'smi_ted_light.load', module)
    monkeypatch.setattr(molecular, '_SMITED_MODEL', module.Smi_ted())
    hub.check_loaded('smited', found)
    module.__file__ = str(tmp_path / 'other/load.py')
    with pytest.raises(ImportError, match='SMI-TED'):
        hub.check_loaded('smited', found)
    found['tokenizer'].unlink()
    with pytest.raises(ValueError, match='Missing smited tokenizer'):
        hub.files('smited')
