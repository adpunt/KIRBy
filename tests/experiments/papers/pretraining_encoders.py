"""Bind pretraining feature files to the weights and vocabulary that produced them.

The ledger verifies the worker's recorded digests without loading a model.
Only the compute worker reads encoder files. It resolves only the selected views.
"""
from hashlib import sha256
import importlib.metadata
import json
import re

from experiments.papers import pretraining_hub_models as hub
from experiments.papers import pretraining_local_models as local
from experiments.papers.pretraining_inputs import checked_digest


LEARNED = frozenset(hub.HUB_REPOS) | {'grover', 'mhg_gnn', 'graphmvp', 'mol2vec'}
_LOADED = {}


def _objects(name):
    from kirby.representations import molecular

    fields = ['MODEL']
    if name in hub.HUB_REPOS and name != 'smited':
        fields.append('TOKENIZER')
    if name == 'grover':
        fields.append('ARGS')
    return tuple(getattr(molecular, f'_{name.upper()}_{field}') for field in fields)


def _stamps(files):
    result = {}
    for role, path in files.items():
        st = path.stat()
        # Empty package initializers are valid Python sources.
        if (not st.st_size and path.name != '__init__.py') or not path.is_file():
            raise ValueError(f'Missing encoder file at {path}')
        result[role] = (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
    return result


def _fingerprint(name, files):
    versions = {}
    for package in {'grover': ('torch',), 'mhg_gnn': ('torch-geometric',),
                    'graphmvp': ('torch-geometric', 'ogb'),
                    'mol2vec': ('mol2vec', 'gensim')}.get(name, ('tokenizers', 'huggingface-hub')):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = 'absent'
    record = dict(view=name, versions=versions,
                  files={key: checked_digest(path) for key, path in files.items()})
    if name in hub.HUB_REPOS:
        record['revision'] = hub.revision(files)
    if name == 'smited':
        from experiments.papers import pretraining_smited
        record['batching'] = pretraining_smited.version()
    return sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()


class Encoder:
    """Remember one exact set of inputs across all parts of a representation."""

    def __init__(self, name):
        self.name = name
        self.resolve = hub if name in hub.HUB_REPOS else local
        self.files = self.resolve.files(name)
        self.stamps = _stamps(self.files)
        self.digest = _fingerprint(name, self.files)
        self.check_files()
        self._bound = None
        self.check_objects()

    def check_files(self):
        if self.files != self.resolve.files(self.name) or _stamps(self.files) != self.stamps:
            raise ValueError(f'{self.name} encoder files changed during the pretraining build')

    def check_objects(self):
        """A previous import may have put an unrelated encoder in the module."""
        objects = _objects(self.name)
        if self._bound is not None and any(
                a is not b for a, b in zip(self._bound, objects, strict=True)):
            raise ValueError(f'Replaced {self.name} encoder during pretraining')
        if all(item is None for item in objects):
            return
        known = _LOADED.get(self.name)
        if not known or known[0] != self.digest or any(
                a is not b for a, b in zip(known[1], objects, strict=True)):
            raise ValueError(f'Unverified {self.name} model already loaded in this worker')
        self._bound = objects

    def built(self):
        """Only admit a newly initialized model after checking its source and files."""
        if self._bound is not None:
            self.check_objects()
            return
        objects = _objects(self.name)
        if any(obj is None for obj in objects):
            raise ValueError(f'Incomplete {self.name} model after encoding')
        previous = _LOADED.get(self.name)
        if previous and any(a is b for a, b in zip(previous[1], objects, strict=True)):
            self.check_objects()
            return
        self.check_files()
        self.resolve.check_loaded(self.name, self.files)
        _LOADED[self.name] = (self.digest, objects)
        self._bound = objects


def prepare(names):
    return {name: Encoder(name) for name in sorted(set(names) & LEARNED)}


def check_record(data, choice):
    """Check the set actually selected. A candidate view may contribute no features."""
    from experiments.papers.pretraining_ready import _choice_metadata

    # The archive digest was checked by the caller. On a login node the
    # stored counts suffice, without loading the arrays or any encoder.
    counts = _choice_metadata(choice)['n_features_per_rep']
    selected = {name for name, n in counts.items() if n} & LEARNED
    record = data.get('encoder_sha256', {})
    if (not isinstance(record, dict) or set(record) != selected
            or any(not isinstance(v, str) or not re.fullmatch('[a-f0-9]{64}', v)
                   for v in record.values())):
        raise ValueError('Missing or invalid pretraining encoder identities')
