"""Small input checks. No QM9 download or model fits."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('selfies')
pytest.importorskip('rdkit')

from experiments.papers import check_qm9_source as source


def _methane():
    # Coordinates deliberately name a hydrogen first, unlike Chem.AddHs.
    pos = [[1, 1, 1], [0, 0, 0], [-1, -1, 1], [-1, 1, -1], [1, -1, -1]]
    edges = [(1, j) for j in (0, 2, 3, 4)]
    d = SimpleNamespace(idx=0, name='gdb_1', z=np.array([1, 6, 1, 1, 1]),
                        pos=np.array(pos, dtype=float), y=np.array([[1., 2., 0., 0., 2.7211386]]),
                        edge_index=np.array(edges + [(j, i) for i, j in edges]).T)
    lines = ['5', 'gdb 1 0 0 0 1 2 0 0 0.1']
    lines.extend(f'{a} {x} {y} {z} 0' for a, (x, y, z) in zip('HCHHH', pos))
    return d, lines + ['0', 'C C', 'ignored']


def test_source_matches_hydrogens_and_the_three_targets():
    d, lines = _methane()
    mol = source._source(d, lines)
    assert mol.GetNumAtoms() == 5
    assert list(mol.GetConformer().GetAtomPosition(0)) == [0, 0, 0]
    text, first = source._verified_text(mol)
    assert first == -1
    assert source.conversion._identity(text) == source.conversion._identity('C')


@pytest.mark.parametrize('target', [0, 1, 4])
def test_changed_property_fails(target):
    d, lines = _methane()
    d.y[0, target] += 0.1
    with pytest.raises(ValueError, match='HOMO'):
        source._source(d, lines)


@pytest.mark.parametrize('field,reason', [
    ('name', 'identifier'), ('z', 'Atom order'), ('pos', 'coordinates'),
    ('edge_index', 'connectivity'), ('smiles', 'atom or bond counts'),
])
def test_mismatched_molecule_fails(field, reason):
    d, lines = _methane()
    if field == 'name':
        d.name = 'gdb_2'
    elif field == 'smiles':
        lines[-2] = 'N C'
    elif field == 'edge_index':
        d.edge_index[:, 0] = [2, 0]
        d.edge_index[:, 4] = [0, 2]
    else:
        getattr(d, field)[0] += 1
    with pytest.raises(ValueError, match=reason):
        source._source(d, lines)


def test_selfies_must_preserve_stereochemistry(monkeypatch):
    mol = source.Chem.MolFromSmiles('C[C@H](O)F')
    monkeypatch.setattr(source.sf, 'decoder', lambda _: 'C[C@@H](O)F')
    with pytest.raises(ValueError, match='verified SELFIES'):
        source._verified_text(mol)


def test_archive_must_match_the_published_file(tmp_path):
    archive = tmp_path / 'source.tar.bz2'
    archive.write_bytes(b'wrong source')
    with pytest.raises(ValueError, match='Figshare'):
        source._records(archive, [])


def test_reference_retains_verified_stereochemistry_and_all_sampled_identifiers():
    from experiments.papers import qm9_structures as ref

    _, records = ref.reference()
    assert len(records) == len({name for name, _, _ in records}) == 5000
    unique = {}
    for _, text, key in records:
        unique.setdefault(key, text)
    assert len(unique) == 4992 and set(unique) == ref.exclusion_keys()
    ref.check_retained(list(unique.values()))
    chosen = [(text, key) for name, text, key in records if name in ('gdb_20631', 'gdb_39761')]
    assert len(chosen) == 2
    assert source.conversion.verified(*zip(*chosen))


@pytest.mark.parametrize('change', ['label', 'coordinate', 'edge', 'atom', 'order'])
def test_corrected_loader_binds_the_same_sample_and_three_targets(change, monkeypatch):
    from experiments.papers import qm9_structures as ref

    d, _ = _methane()
    d.smiles = 'unreadable'
    target = ref.sample_digest([d])
    monkeypatch.setattr(ref, 'reference', lambda: (target, [('gdb_1', 'C', 'key')]))
    assert ref.corrected([d]) == ['C']
    if change == 'label':
        d.y[0, 1] += 1
    elif change == 'coordinate':
        d.pos[2, 0] += 1
    elif change == 'atom':
        d.z[1] += 1
    elif change == 'edge':
        d.edge_index[0, 0] += 1
    else:
        d.name = 'gdb_2'
    with pytest.raises(ValueError, match='differ'):
        ref.corrected([d])


@pytest.mark.parametrize('task,column', [('qm9', 4), ('qm9_mu', 0), ('qm9_alpha', 1)])
def test_papers_uses_corrected_structures_before_deduplication(task, column, monkeypatch):
    from experiments import _shared
    from experiments.papers import qm9_structures as ref
    import find_best_hybrid_molecular as loader
    from kirby.datasets import qm9

    samples = [object(), object(), object()]
    texts = ['C[C@H](O)F', 'C[C@@H](O)F', 'C[C@H](O)F']
    expected = texts[:2]
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'check')
    monkeypatch.setattr(loader, '_LAST_REPLICATE_GROUPS', [0, 0, 1])
    monkeypatch.setattr(ref, 'ORDER', (2, _shared._rep_identity(expected)['sha1']))
    monkeypatch.setattr(ref, 'corrected', lambda records: texts if records is samples else None)

    def load(n_samples, property_idx, random_seed):
        assert (n_samples, property_idx, random_seed) == (5000, column, 42)
        return dict(data_list=samples, property_name=task, smiles=['C'] * 3, labels=[1., 3., 5.])

    monkeypatch.setattr(qm9, 'load_qm9_with_3d', load)
    actual, labels, kind = loader.load_dataset(task)
    assert kind == 'regression' and actual == expected and labels.tolist() == [1., 3.]


def test_source_report_leaves_the_run_unchanged(tmp_path, monkeypatch, capsys):
    from experiments import _shared
    from experiments.papers import ledger

    d, lines = _methane()
    d.smiles = 'C'
    folder = tmp_path / 'rep_cache' / 'qm9'
    folder.mkdir(parents=True)
    _shared._write_rep_identity_now(folder, [d.smiles])
    record = folder / '_identity.json'
    original = record.read_bytes()
    monkeypatch.setattr(ledger, 'read_settings', lambda _: {'cache_dir': str(tmp_path)})
    monkeypatch.setattr(source, '_sample', lambda _: [d])
    monkeypatch.setattr(source, '_records', lambda *args: {d.name: lines})
    source.check(tmp_path, None)
    report = capsys.readouterr().out
    assert report.count('0 molecules with stereochemistry') == 2
    assert report.count('1 verified conversions') == 2
    assert record.read_bytes() == original and list(folder.iterdir()) == [record]
