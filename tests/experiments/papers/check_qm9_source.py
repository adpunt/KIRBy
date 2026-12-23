"""Compare the saved QM9 inputs with the original QM9 XYZ records, without fitting models.

Use the published dsgdb9nsd.xyz.tar.bz2 from https://doi.org/10.6084/m9.figshare.978904_D12.
Read only the sampled records. No extraction, downloads, settings changes or view writes.
"""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import os
from pathlib import Path
import random
import sys
import tarfile
from unittest.mock import patch

import numpy as np
from rdkit import Chem, rdBase
import selfies as sf

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import check_qm9_selfies as conversion

# Figshare file 3195389, also checked against the published MD5.
ARCHIVE_SHA256 = '3a63848ac80691bdb8d41834b575afad345b9300d7a2db0c38adb7f6eaa8360c'


def _sample(cache):
    from experiments.papers.pretraining_task_smiles import _qm9_saved_only
    from kirby.datasets import qm9
    from kirby.registry import QM9_SAMPLE_SIZE

    env = dict(KIRBY_PAPERS_RUN=str(cache.parent), KIRBY_CACHE_DIR=str(cache),
               KIRBY_DATA_DIR=str(cache))
    state = random.getstate()
    try:
        with patch.dict(os.environ, env), patch.object(qm9, '_open_qm9', _qm9_saved_only), \
                redirect_stdout(io.StringIO()):
            samples = qm9.load_qm9_with_3d(n_samples=QM9_SAMPLE_SIZE, property_idx=4,
                                            random_seed=42)['data_list']
    finally:
        random.setstate(state)
    if (len(samples) != QM9_SAMPLE_SIZE or len({d.name for d in samples}) != len(samples)
            or any(d.name != f'gdb_{int(d.idx)+1}' for d in samples)):
        raise ValueError('Check the sampled QM9 identifiers before comparing structures')
    return samples


def _records(archive, samples):
    needed = {f'dsgdb9nsd_{int(d.idx)+1:06d}.xyz': d.name for d in samples}
    result = {}
    with archive.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
        if digest.hexdigest() != ARCHIVE_SHA256:
            raise ValueError('Expected the original QM9 archive from Figshare file 3195389')
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode='r|bz2') as entries:
            for member in entries:
                if member.name not in needed:
                    continue
                name = needed[member.name]
                if not member.isfile() or name in result:
                    raise ValueError(f'Unexpected QM9 record for {name}')
                result[name] = entries.extractfile(member).read().decode('ascii').splitlines()
    if len(result) != len(samples):
        raise ValueError('Missing sampled QM9 records in the source archive')
    return result


def _graph(elements, edges):
    # Compare atom identity and adjacency, including the actual hydrogen atoms.
    # The bond orders and charges under investigation must not define this match.
    graph = Chem.RWMol()
    for z in elements:
        atom = Chem.Atom(z)
        atom.SetNoImplicit(True)
        graph.AddAtom(atom)
    for i, j in edges:
        graph.AddBond(i, j, Chem.BondType.SINGLE)
    return graph.GetMol()


def _number(s):
    return float(s.replace('*^', 'e'))


def _source(d, lines):
    # See Table 2 of Ramakrishnan et al. (2014). The first SMILES is from GDB.
    info = lines[1].split()
    n = int(lines[0])
    if len(lines) != n + 5 or info[0] != 'gdb' or f'gdb_{info[1]}' != d.name:
        raise ValueError('Source identifier or atom count differs')
    atoms = [line.split() for line in lines[2:n+2]]
    z = [Chem.GetPeriodicTable().GetAtomicNumber(a[0]) for a in atoms]
    xyz = np.array([list(map(_number, a[1:4])) for a in atoms])
    # The SDF stores four decimals in angstroms. PyG stores those values as float32.
    if (z != d.z.tolist() or tuple(d.pos.shape) != xyz.shape or
            not np.allclose(xyz, d.pos.tolist(), rtol=0, atol=0.000051)):
        raise ValueError('Atom order or coordinates differ')
    # PyG converts the gap from Hartree to eV. Dipole moment and alpha keep their units.
    labels = [_number(info[5]), _number(info[6]), _number(info[9]) * 27.211386]
    if not np.allclose(labels, d.y[0, [0, 1, 4]].tolist(), rtol=0, atol=1e-5):
        raise ValueError('Dipole moment, polarizability or HOMO–LUMO gap differs')

    mol = Chem.MolFromSmiles(lines[-2].split()[0])
    if not mol:
        raise ValueError('Unreadable original GDB SMILES')
    mol = Chem.AddHs(mol)
    edges = {(i, j) for i, j in d.edge_index.T.tolist()}
    if (len(edges) != 2 * mol.GetNumBonds() or mol.GetNumAtoms() != n
            or any((j, i) not in edges or i == j for i, j in edges)):
        raise ValueError('Source atom or bond counts differ')
    source = _graph(z, ((i, j) for i, j in sorted(edges) if i < j))
    original = _graph([a.GetAtomicNum() for a in mol.GetAtoms()],
                      [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in mol.GetBonds()])
    order = source.GetSubstructMatch(original)
    if len(order) != n:
        raise ValueError('Source atom connectivity differs')
    # Reorder the coordinates, never the labels. The two records may number atoms differently.
    conf = Chem.Conformer(n)
    for i, j in enumerate(order):
        conf.SetAtomPosition(i, xyz[j])
    mol.AddConformer(conf)
    Chem.AssignStereochemistryFrom3D(mol)
    return mol


def _verified_text(mol):
    # In a fused ring, changing the first atom can avoid a stereo change in SELFIES.
    # Require both the input and the decoded text to identify the same molecule.
    original = Chem.MolToSmiles(mol, isomericSmiles=True)
    expected = conversion._identity(original)
    for first in range(-1, mol.GetNumAtoms()):
        text = (original if first == -1 else
                Chem.MolToSmiles(mol, rootedAtAtom=first, canonical=False, isomericSmiles=True))
        if conversion._identity(text) != expected:
            continue
        try:
            code = sf.encoder(text, strict=True)
            decoded = sf.decoder(code)
        except (sf.EncoderError, sf.DecoderError):
            continue
        if decoded and Chem.MolFromSmiles(decoded) and conversion._identity(decoded) == expected:
            return text, first
    raise ValueError('No verified SELFIES conversion of the source structure')


def _composition(mol):
    return sorted(atom.GetAtomicNum() for atom in Chem.AddHs(mol).GetAtoms())


def export_reference(cache, archive, destination):
    """Reproduce the Papers input file from the published sample, without fitting."""
    from experiments._shared import _rep_identity
    from experiments.papers import qm9_structures
    from kirby.representations.molecular import deduplicate_by_inchikey

    if sf.get_semantic_constraints() != sf.get_preset_constraints('default'):
        raise ValueError('Use the original SELFIES constraints')
    samples = _sample(cache)
    records = _records(archive, samples)
    lines = [qm9_structures.sample_digest(samples)]
    texts, unique = [], {}
    for d in samples:
        try:
            mol = _source(d, records[d.name])
            text, _ = _verified_text(mol)
            if _composition(Chem.MolFromSmiles(text)) != sorted(d.z.tolist()):
                raise ValueError('Atom counts differ from the published record')
            key = conversion._identity(text)[1]
            lines.append(f'{d.name}\t{text}\t{key}')
            texts.append(text)
            unique.setdefault(key, text)
        except (ValueError, RuntimeError, IndexError) as exc:
            raise ValueError(f'Check {d.name}. {exc}') from exc
    retained, _ = deduplicate_by_inchikey(texts, np.arange(len(texts)))
    if retained != list(unique.values()):
        raise ValueError('QM9 InChIKeys and the loader disagree on duplicates')
    raw = ('\n'.join(lines) + '\n').encode('ascii')
    with destination.open('xb') as out:
        out.write(gzip.compress(raw, mtime=0))
    print(f'{len(texts)} checked structures | {len(retained)} distinct molecules')
    print(f'RDKit {rdBase.rdkitVersion} | SELFIES {sf.__version__}')
    print('Source SHA256 |', hashlib.sha256(raw).hexdigest())
    print('Ordered SMILES |', _rep_identity(retained))


def check(root, archive):
    from experiments._shared import _rep_identity
    from experiments.papers import ledger, representation_cache as views
    from kirby.representations.molecular import deduplicate_by_inchikey

    cache = Path(ledger.read_settings(root)['cache_dir'])
    if sf.get_semantic_constraints() != sf.get_preset_constraints('default'):
        raise ValueError('Use the original SELFIES constraints')
    samples = _sample(cache)
    indices = np.arange(len(samples))
    saved, retained = deduplicate_by_inchikey([d.smiles for d in samples], indices)
    # This diagnostic compares the original PyG SMILES, including a previous
    # build that is deliberately ineligible for the corrected Papers loader.
    from experiments.papers import qm9_structures
    folder = cache / 'rep_cache' / 'qm9'
    if (folder / '_identity.json').exists():
        old = _rep_identity(saved)
        if views._stored_order(folder) not in ((old['n_rows'], old['sha1']), qm9_structures.ORDER):
            raise ValueError('The QM9 sample order differs from the original and corrected samples')
    unreadable = mismatched = 0
    for i, text in zip(retained, saved):
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            unreadable += 1
        elif _composition(mol) != sorted(samples[i].z.tolist()):
            mismatched += 1
    print(f'RDKit {rdBase.rdkitVersion} | SELFIES {sf.__version__}')
    print(f'Saved QM9 | {len(saved)} molecules | {unreadable} unreadable | '
          f'{mismatched} with different atom counts among the readable molecules', flush=True)
    records = _records(archive, samples)
    options = {'GDB with coordinate stereochemistry': [], 'GDB without stereochemistry': []}
    stereo_counts = dict.fromkeys(options, 0)
    alternatives = {name: [] for name in options}
    for d in samples:
        try:
            mol = _source(d, records[d.name])
            for name, texts in options.items():
                if name == 'GDB without stereochemistry':
                    Chem.RemoveStereochemistry(mol)
                text, first = _verified_text(mol)
                parsed = Chem.MolFromSmiles(text)
                if _composition(parsed) != sorted(d.z.tolist()):
                    raise ValueError('The candidate SMILES changes the atom counts')
                canonical = Chem.MolToSmiles(parsed, isomericSmiles=True)
                stereo_counts[name] += any(c in canonical for c in ('@', '/', '\\'))
                texts.append(text)
                if first != -1:
                    alternatives[name].append(d.name)
        except (ValueError, RuntimeError, IndexError) as exc:
            raise ValueError(f'Check {d.name}. {exc}') from exc
    print(f'{len(samples)} molecules match the original identifiers, coordinates, '
          'atom connectivity and all 3 labels')
    for name, texts in options.items():
        _, keep = deduplicate_by_inchikey(texts, indices)
        print(f'{name} | {stereo_counts[name]} molecules with stereochemistry | '
              f'{len(texts)} verified conversions | {len(keep)} distinct InChIKeys | '
              f'{len(set(keep) - set(retained))} newly retained | '
              f'{len(set(retained) - set(keep))} newly identified duplicates')
        if alternatives[name]:
            print('Equivalent SMILES needed for SELFIES |', ', '.join(alternatives[name]))
    print('Comparison only. No settings, views or ledger entries changed.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--run', type=Path)
    source.add_argument('--export-reference', type=Path, help='Write a new reference file from --cache')
    parser.add_argument('--cache', type=Path)
    parser.add_argument('--archive', type=Path, required=True)
    args = parser.parse_args()
    try:
        with rdBase.BlockLogs():
            if args.export_reference:
                if not args.cache:
                    parser.error('Supply the saved QM9 cache with --cache')
                export_reference(args.cache, args.archive, args.export_reference)
            else:
                check(args.run, args.archive)
    except (OSError, ValueError, RuntimeError, KeyError, ImportError, tarfile.TarError) as exc:
        sys.exit(str(exc))


if __name__ == '__main__':
    main()
