"""Check reaction views without model downloads, dataset loads or scheduler calls."""
import sys
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from experiments import _shared
from experiments.papers import check_reaction, representation_cache as views, resources
from kirby.representations import reaction


TASK = 'buchwald_hartwig'
SAMPLES = list(check_reaction.CONTROLS)


def test_papers_cgr_preserves_fingerprints_without_starting_v8(tmp_path):
    """Run the first import in a fresh interpreter. No model or dataset is needed."""
    from importlib.util import find_spec
    import os
    from pathlib import Path

    if find_spec('chython') is None:
        pytest.skip('Optional Chython dependency unavailable')
    # Fixed atom maps for the 3 controls separate graph conversion from RXNMapper.
    # The original Chython 1.68 path with V8 active gave this exact fingerprint digest.
    script = """
import hashlib
import numpy as np
from py_mini_racer import py_mini_racer
from kirby.representations import reaction

original = py_mini_racer.MiniRacer
def unexpected_v8(*args, **kwargs):
    raise AssertionError('V8 startup attempted')
py_mini_racer._build_ext_handle = unexpected_v8
mapped = (
    '[CH3:1][CH2:2][OH:3]>>[CH3:1][CH:2]=[O:3]',
    '[CH3:1][CH:2]=[O:3]>>[CH3:1][CH2:2][OH:3]',
    '[CH3:1][CH2:2][Cl:3].[OH2:4]>>[CH3:1][CH2:2][OH:4]',
)
bits = np.stack([reaction._cgr_morgan_single(s) for s in mapped])
assert py_mini_racer.MiniRacer is original
assert bits.shape == (3, 2048)
assert hashlib.sha256(bits.tobytes()).hexdigest() == 'ca47a8eade82c101d979be8db24215f6dfbb509d2a830ef7e08e9c1fbd9249a6'
"""
    env = dict(os.environ, KIRBY_PAPERS_RUN=str(tmp_path),
               PYTHONPATH=str(Path(reaction.__file__).resolve().parents[2]))
    subprocess.run([sys.executable, '-Bc', script], env=env, cwd=tmp_path,
                   check=True, timeout=60)


@pytest.fixture
def build(tmp_path, monkeypatch):
    root = tmp_path / 'papers'
    root.mkdir()
    (root / 'RUN_SETTINGS.json').write_text('{}')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(root / 'cache'))
    monkeypatch.setattr(reaction, '_patch_cgr_len', lambda: None)
    return root / 'cache/rep_cache' / TASK / 'cgr_morgan.npy'


@pytest.mark.parametrize('result', [
    [], [{'mapped_rxn': 'x'}], [{'mapped_rxn': '  '}] * 3,
    [{'mapped_rxn': None}] * 3, [{'mapped_rxn': 'x'}, {}, {}], RuntimeError('mapping failed'),
    [{'mapped_rxn': s} for s in SAMPLES], [{'mapped_rxn': '[C:1]>>[C:2]'}] * 3,
])
def test_mapper_cannot_drop_or_substitute_a_reaction(build, monkeypatch, result):
    def convert(batch):
        if isinstance(result, Exception):
            raise result
        return result
    mapper = SimpleNamespace(get_attention_guided_atom_maps=convert)
    monkeypatch.setitem(sys.modules, 'rxnmapper', SimpleNamespace(RXNMapper=lambda: mapper))
    with pytest.raises(ValueError, match='RXNMapper failed on reactions 1 through 3'):
        _shared._cache_rep(TASK, 'cgr_morgan', lambda: reaction.create_cgr_morgan(SAMPLES), SAMPLES)
    assert not build.exists()
    assert not build.with_suffix('.build.json').exists()


def test_mapping_requires_one_shared_atom_and_allows_unmapped_reagents(build, monkeypatch):
    mapped = 'Cl[CH2:2][CH3:1].[OH2:3]>>[CH3:1][CH2:2][OH:3]'
    mapper = SimpleNamespace(get_attention_guided_atom_maps=lambda batch: [
        {'mapped_rxn': mapped} for _ in batch])
    monkeypatch.setitem(sys.modules, 'rxnmapper', SimpleNamespace(RXNMapper=lambda: mapper))
    assert reaction._map_reactions(SAMPLES) == [mapped] * len(SAMPLES)


def test_missing_graph_package_precedes_mapping(build, monkeypatch):
    def missing():
        raise ImportError('chython')
    monkeypatch.setattr(reaction, '_patch_cgr_len', missing)
    monkeypatch.setattr(reaction, '_map_reactions', lambda _: pytest.fail('unnecessary mapping'))
    with pytest.raises(ImportError, match='chython'):
        reaction.create_cgr_morgan(SAMPLES)


@pytest.mark.parametrize('reason', ['parse', 'empty', 'zero'])
def test_failed_graph_cannot_become_a_saved_fingerprint(build, monkeypatch, reason):
    monkeypatch.setattr(reaction, '_map_reactions', lambda samples: samples)
    original = reaction._cgr_morgan_single

    def parse(value):
        if reason == 'parse':
            raise ValueError('bad reaction')
        return SimpleNamespace(compose=lambda: SimpleNamespace(_atoms={}))

    def generate(value, radius, bits):
        if value != SAMPLES[1]:
            return np.ones(bits, dtype=np.uint8)
        if reason == 'zero':
            return np.zeros(bits, dtype=np.uint8)
        return original(value, radius, bits)

    monkeypatch.setitem(sys.modules, 'chython', SimpleNamespace(smiles=parse))
    monkeypatch.setattr(reaction, '_cgr_morgan_single', generate)
    with pytest.raises(ValueError, match='CGR Morgan failed for reaction 2'):
        _shared._cache_rep(TASK, 'cgr_morgan', lambda: reaction.create_cgr_morgan(SAMPLES), SAMPLES)
    assert not build.exists()
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert not reaction.create_cgr_morgan(SAMPLES)[1].any()


@pytest.mark.parametrize('issue', ['binary', 'empty', 'size'])
def test_check_fingerprints_on_build_and_read(build, issue):
    good = np.ones((len(SAMPLES), 2048), dtype=np.float32)
    good[:, 1:] = 0
    bad = good.copy()
    if issue == 'binary':
        bad[0, 0] = 0.5
    elif issue == 'empty':
        bad[1] = 0
    else:
        bad = bad[:, :-1]
    with pytest.raises(ValueError, match='CGR Morgan'):
        _shared._publish_papers_view(build, bad, SAMPLES)
    assert not build.exists()
    _shared._publish_papers_view(build, good, SAMPLES)
    np.testing.assert_array_equal(_shared._load_rep_array(build, SAMPLES), good)
    np.save(build, bad)
    with pytest.raises(ValueError, match='CGR Morgan'):
        _shared._load_rep_array(build, SAMPLES)
    # Empty vectors in unrelated views are not evidence of failed mapping.
    other = build.with_name('other.npy')
    _shared._publish_papers_view(other, np.zeros_like(good), SAMPLES)
    assert not _shared._load_rep_array(other, SAMPLES).any()


def test_nonempty_fingerprints_alone_cannot_prove_atom_mapping(build, tmp_path, monkeypatch):
    original = tmp_path / 'original'
    folder = original / 'rep_cache' / TASK
    folder.mkdir(parents=True)
    with monkeypatch.context() as patch:
        patch.delenv('KIRBY_PAPERS_RUN')
        _shared._write_rep_identity_now(folder, SAMPLES)
    earlier = folder / 'cgr_morgan.npy'
    values = np.ones((len(SAMPLES), 2048), dtype=np.float32)
    np.save(earlier, values)
    before = earlier.read_bytes()
    views.link_verified(build.parents[2], original, [TASK])
    assert not build.exists()
    with pytest.raises(ValueError, match='view inputs'):
        _shared._load_rep_array(earlier, SAMPLES)
    _shared._publish_papers_view(build, values, SAMPLES)
    assert views.check_arrays(build.parent, ['cgr_morgan'])[0] == len(SAMPLES)
    build.with_suffix('.inputs.sha256').write_bytes(b'a' * 64)
    with pytest.raises(ValueError, match='view inputs'):
        views.check_arrays(build.parent, ['cgr_morgan'])
    with pytest.raises(ValueError, match='view inputs'):
        _shared._load_rep_array(build, SAMPLES)
    assert earlier.read_bytes() == before


@pytest.mark.parametrize('issue', ['size', 'missing', 'nonfinite'])
def test_rxnfp_uses_finite_worker_output_on_publish_and_read(build, issue):
    path = build.with_name('rxnfp.npy')
    values = np.ones((len(SAMPLES), 256), dtype=np.float32)
    bad = values.copy()
    if issue == 'size':
        bad = bad[:, :-1]
    elif issue == 'missing':
        bad = bad[:-1]
    else:
        bad[-1, -1] = np.nan
    with pytest.raises(ValueError, match='RXNFP|sample count'):
        _shared._publish_papers_view(path, bad, SAMPLES)
    assert not path.exists()
    _shared._publish_papers_view(path, values, SAMPLES)
    np.testing.assert_array_equal(_shared._load_rep_array(path, SAMPLES), values)
    np.save(path, bad)
    with pytest.raises(ValueError, match='RXNFP|sample count'):
        _shared._load_rep_array(path, SAMPLES)


@pytest.mark.parametrize('task', [TASK, 'bh_doyle_plates'])
def test_graph_control_before_claim_and_gpu_only_for_a_missing_view(tmp_path, monkeypatch, task):
    from experiments.papers import ledger, plan
    from slurm_scripts import papers_views, queue_ledgers

    root = tmp_path.resolve() / 'papers'
    settings = ledger.default_settings(root / 'cache', None)
    folder = root / 'cache/rep_cache' / task
    folder.mkdir(parents=True)
    for search in plan.SEARCHES:
        ledger._search_reps(settings, search, create=True)
    current = ledger.PapersLedger(root)
    current.init(plan.build_rows([task]), settings, pointer=False)
    key = views.first_build_request(root, settings, task)
    assert set(check_reaction.VIEWS).issubset(resources.missing_cuda_views(settings, task))
    monkeypatch.delenv('KIRBY_PAPERS_GPU', raising=False)
    monkeypatch.setattr(queue_ledgers, 'run', lambda *a, **k: pytest.fail('Unexpected scheduler call'))

    requests = []

    def expired(command, check, timeout):
        assert command[1].endswith('check_reaction.py') and command[2:5] == ['--run', str(root), '--views']
        requests.append(command[5:])
        assert check and timeout == 600
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(check_reaction.subprocess, 'run', expired)
    args = papers_views.worker_args(root, task)
    with pytest.raises(ValueError, match='Reaction controls'):
        papers_views.check_on_allocation(args, queue_ledgers, key)
    assert requests == [['cgr_morgan', 'rxnfp']]
    current.load()
    step = current.stage_of(current.row(task), 'reps')
    assert step['units']['reps']['attempts'] == 0 and not current.row(task).get('claim')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    _shared._publish_papers_view(folder / 'cgr_morgan.npy',
                                 np.ones((len(SAMPLES), 2048), dtype=np.float32), SAMPLES)
    assert 'cgr_morgan' not in resources.missing_cuda_views(settings, task)
    with pytest.raises(ValueError, match='Reaction controls'):
        papers_views.check_on_allocation(args, queue_ledgers, key)
    assert requests[-1] == ['rxnfp']
    _shared._publish_papers_view(folder / 'rxnfp.npy',
                                 np.ones((len(SAMPLES), 256), dtype=np.float32), SAMPLES)
    assert 'rxnfp' not in resources.missing_cuda_views(settings, task)
    papers_views.check_on_allocation(args, queue_ledgers, key)
    assert len(requests) == 2
