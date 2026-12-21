"""Resolve the local encoder inputs for resumable pretraining feature builds."""
import hashlib
import os
from pathlib import Path
import re
import sys


HUB_REPOS = {
    'chembert': 'jonghyunlee/ChemBERT_ChEMBL_pretrained',
    'chemberta': 'DeepChem/ChemBERTa-77M-MTR',
    'selformer': 'HUBioDataLab/SELFormer',
    'molformer': 'ibm/MoLFormer-XL-both-10pct',
    'smited': 'ibm/materials.smi-ted',
}
# The revision in molecular.create_molformer, even if refs/main is different.
MOLFORMER_REVISION = '7b12d946c181a37f6012b9dc3b002275de070314'
_MOLFORMER_CODE = ('configuration_molformer.py', 'modeling_molformer.py',
                   'tokenization_molformer.py', 'tokenization_molformer_fast.py')
# IBM materials 81a9d27 ships both. Only the inference loader uses the file
# arguments supplied by KIRBy. The other requests a different filename.
_SMITED_LOADERS = {
    '6351231a48d2424c07131951dbacd47099ea8f4ba851c2aa6ed2d36721d9cf8e': 'hub',
    'ae8c7f3263ad4a56aa7e7f1365b8180102863bc3f2781457c9b26dd91904398d': 'local',
}


def _cache(name):
    from huggingface_hub.constants import HF_HUB_CACHE

    if name != 'smited':
        # Transformers also accepts older cache overrides. Use the already
        # imported library's choice when available, without importing it here.
        configured = getattr(sys.modules.get('transformers.utils.hub'), 'TRANSFORMERS_CACHE', None)
        if configured:
            return Path(configured)
        for key in ('TRANSFORMERS_CACHE', 'PYTORCH_TRANSFORMERS_CACHE', 'PYTORCH_PRETRAINED_BERT_CACHE'):
            if os.environ.get(key):
                return Path(os.environ[key])
    return Path(HF_HUB_CACHE)


def _snapshot(name):
    repo = _cache(name).absolute() / ('models--' + HUB_REPOS[name].replace('/', '--'))
    commit = MOLFORMER_REVISION
    if name != 'molformer':
        ref = repo / 'refs/main'
        if ref.is_symlink() or not ref.is_file() or ref.stat().st_size > 64:
            raise ValueError(f'Missing or invalid cached revision at {ref}')
        commit = ref.read_text().strip()
        if not re.fullmatch('[0-9a-f]{40}', commit):
            raise ValueError(f'Invalid cached revision at {ref}')
    folder = repo / 'snapshots' / commit
    if folder.parent.is_symlink() or folder.is_symlink() or not folder.is_dir():
        raise ValueError(f'Missing or invalid cached snapshot at {folder}')
    return folder


def snapshot(files):
    """Keep the snapshot paths, even when individual files link to blobs."""
    folder = files['checkpoint'].parent
    if 'loader' in files and files['checkpoint'].name == 'smi_ted_light.pt':
        return None
    if (folder.parent.name != 'snapshots' or not re.fullmatch('[0-9a-f]{40}', folder.name)
            or any(path.parent != folder for role, path in files.items() if role != 'loader')):
        raise ValueError('Expected one encoder snapshot for all inputs')
    return folder


def revision(files):
    folder = snapshot(files)
    return folder.name if folder else None


def smited_loader(files):
    """Identify the IBM loader without importing code or requesting any files."""
    source = files['loader']
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    if digest not in _SMITED_LOADERS:
        raise ValueError(f'Unverified SMI-TED loader {source} with SHA256 {digest}')
    return _SMITED_LOADERS[digest]


def _smited():
    from experiments.papers import pretraining_smited

    root, source = pretraining_smited._location()
    if source.name != 'load.py' or source.parent.name != 'smi_ted_light':
        raise ValueError(f'Unexpected SMI-TED source at {source}')
    result = {'loader': source}
    if smited_loader(result) == 'hub':
        folder = _snapshot('smited')
        result['checkpoint'] = folder / 'smi-ted-Light_40.pt'
    else:
        folder = root / 'inference/smi_ted_light'
        result['checkpoint'] = folder / 'smi_ted_light.pt'
    result['tokenizer'] = folder / 'bert_vocab_curated.txt'
    return result


def _transformer(name):
    folder = _snapshot(name)
    result = {'config': folder / 'config.json'}
    # All four encoders have single-file checkpoints. Never fall back to a
    # different revision to complete a partially downloaded snapshot.
    for filename in ('model.safetensors.index.json', 'pytorch_model.bin.index.json', 'adapter_config.json'):
        if (folder / filename).exists():
            raise ValueError(f'Unverified encoder inputs at {folder / filename}')
    weights = folder / 'model.safetensors'
    result['checkpoint'] = weights if weights.exists() or weights.is_symlink() else folder / 'pytorch_model.bin'
    for filename in ('tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json',
                     'added_tokens.json', 'merges.txt', 'vocab.json', 'vocab.txt'):
        path = folder / filename
        if path.exists() or path.is_symlink():
            result['tokenizer/' + filename] = path
    if not ('tokenizer/tokenizer.json' in result or 'tokenizer/vocab.txt' in result
            or {'tokenizer/vocab.json', 'tokenizer/merges.txt'} <= result.keys()):
        raise ValueError(f'Missing tokenizer at {folder}')
    if name == 'molformer':
        result['tokenizer/tokenizer_config.json'] = folder / 'tokenizer_config.json'
        result.update({'source/' + filename: folder / filename for filename in _MOLFORMER_CODE})
    return result


def files(name):
    """List only the inputs for this loader. Hashing belongs to the worker."""
    if name not in HUB_REPOS:
        raise ValueError(f'Unknown Hub encoder {name}')
    result = _smited() if name == 'smited' else _transformer(name)
    folder = snapshot(result)
    for role, path in result.items():
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f'Missing {name} {role} at {path}')
        if (folder and path.is_symlink()
                and path.resolve().parent != (folder.parents[1] / 'blobs').resolve()):
            raise ValueError(f'Unexpected {name} file link at {path}')
    return result


def check_loaded(name, files):
    """Verify reported commits and custom Python code after a build."""
    from kirby.representations import molecular

    model = getattr(molecular, '_' + name.upper() + '_MODEL')
    if name == 'smited':
        module = sys.modules.get('smi_ted_light.load')
        if module is None and model is None:
            return
        if (Path(getattr(module, '__file__', '') or '').resolve() != files['loader']
                or (model is not None and type(model) is not getattr(module, 'Smi_ted', None))):
            raise ImportError('Unexpected loaded SMI-TED encoder')
        return
    tokenizer = getattr(molecular, '_' + name.upper() + '_TOKENIZER')
    if model is None and tokenizer is None:
        return
    if model is None or tokenizer is None:
        raise ValueError(f'Incomplete loaded {name} encoder')
    folder = snapshot(files)
    for obj in (model, model.config, tokenizer):
        kwargs = getattr(obj, 'init_kwargs', {})
        for commit in (getattr(obj, '_commit_hash', None), kwargs.get('_commit_hash')):
            if commit is not None and commit != folder.name:
                raise ValueError(f'Different {name} revision loaded')
        origin = getattr(obj, 'name_or_path', None)
        if origin and origin != HUB_REPOS[name] and Path(origin).resolve() != folder.resolve():
            raise ValueError(f'Different {name} snapshot loaded')
        if name == 'molformer':
            # Transformers copies custom modules to its own import directory.
            module = sys.modules.get(type(obj).__module__)
            source = Path(getattr(module, '__file__', '') or '')
            expected = files.get('source/' + source.name)
            if not expected or not source.is_file() or source.read_bytes() != expected.read_bytes():
                raise ImportError(f'Unexpected loaded MoLFormer source at {source}')
