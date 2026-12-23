"""Check QM9 SELFIES failures against the original molecules and saved SELFormer vectors."""
import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _identity(smiles):
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None or not mol.GetNumAtoms():
        raise ValueError('Unreadable QM9 molecule')
    key = Chem.MolToInchiKey(mol)
    if not key:
        raise ValueError('Missing QM9 InChIKey')
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True), key


def ordinary(smiles):
    """Identify every failed conversion before loading any model."""
    import selfies as sf

    if sf.get_semantic_constraints() != sf.get_preset_constraints('default'):
        raise ValueError('Expected the original SELFIES constraints before checking QM9')
    encoded, failed = [], []
    for i, text in enumerate(smiles):
        try:
            code = sf.encoder(text, strict=True)
        except sf.EncoderError:
            failed.append(i)
            code = None
        else:
            if not isinstance(code, str) or not code.strip():
                raise ValueError(f'Empty SELFIES at QM9 molecule index {i}')
        encoded.append(code)
    return encoded, failed


def _check_originals(smiles, failed):
    """A change in SELFIES constraints cannot repair the input to the other views."""
    from rdkit import Chem

    unreadable = [i for i, text in enumerate(smiles) if not Chem.MolFromSmiles(text)]
    if unreadable:
        print(f'RDKit rejected {len(unreadable)} original SMILES | '
              f'{len(set(unreadable).intersection(failed))} also failed SELFIES | '
              f'first molecule index {unreadable[0]}')
    if unreadable or failed:
        raise ValueError('Check the original QM9 structures with check_qm9_source.py. '
                         'Rebuilding SELFormer alone cannot verify the other QM9 views.')


def recover(smiles, failed, *, original_smiles):
    """Compare the decoded molecule with the original before accepting a conversion."""
    import selfies as sf

    if type(original_smiles) is not bool:
        raise ValueError('Specify which QM9 conversion to check')
    previous = sf.get_semantic_constraints()
    if previous != sf.get_preset_constraints('default'):
        raise ValueError('Expected the original SELFIES constraints before checking QM9')
    limits = dict(previous)
    limits['C+1'] = 4
    if original_smiles:
        limits['N'] = 5
    result = {}
    # SELFIES keeps the bond limits for the whole process. Only failed
    # molecules are passed to the encoder while these limits are active.
    try:
        sf.set_semantic_constraints(limits)
        for i in failed:
            try:
                identity = _identity(smiles[i])
                try:
                    code = sf.encoder(smiles[i], strict=True)
                except sf.EncoderError:
                    if original_smiles:
                        raise
                    code = sf.encoder(identity[0], strict=True)
                if not code or _identity(sf.decoder(code)) != identity:
                    raise ValueError('The decoded molecule differs from the original')
                result[i] = code
            except Exception as exc:
                raise ValueError(f'Cannot verify QM9 molecule index {i}. {exc}') from exc
    finally:
        sf.set_semantic_constraints(previous)
    return result


def build(smiles, *, original_smiles):
    """Keep every sample in its original position and check conversions before fitting."""
    import numpy as np
    from kirby.representations.molecular import _embed_selformer

    if type(original_smiles) is not bool:
        raise ValueError('Choose the QM9 SELFIES conversion before rebuilding SELFormer')
    encoded, failed = ordinary(smiles)
    if failed:
        recovered = recover(smiles, failed, original_smiles=original_smiles)
        for i in failed:
            encoded[i] = recovered[i]
    if not encoded or any(not code for code in encoded):
        raise ValueError('Incomplete QM9 SELFIES conversions')
    print(f'QM9 | {len(encoded)} molecules | {len(failed)} verified alternative conversions', flush=True)
    values = _embed_selformer(encoded, [], batch_size=32, device=None)
    if values.shape != (len(encoded), 768) or not np.isfinite(values).all():
        raise ValueError('Incomplete QM9 SELFormer embeddings')
    return values


def check(root):
    import numpy as np
    import selfies as sf
    from rdkit import rdBase
    from experiments._shared import _rep_identity
    from experiments.papers import ledger, pretraining_task_smiles, representation_cache as views

    cache = Path(ledger.read_settings(root)['cache_dir'])
    folder = cache / 'rep_cache' / 'qm9'
    path = folder / 'selformer.npy'
    with rdBase.BlockLogs():
        smiles = pretraining_task_smiles.load('qm9', cache)
        identity = _rep_identity(smiles)
        views.build_order(folder, identity)
        print(f'QM9 | {len(smiles)} molecules | ordered SMILES {identity["sha1"]}')
        encoded, failed = ordinary(smiles)
        print(f'SELFIES {sf.__version__} | {len(encoded)-len(failed)} accepted | {len(failed)} failed')
        if failed:
            print('Failed molecule indices |', ', '.join(map(str, failed)))
        if path.is_file() or path.is_symlink():
            if path.is_symlink():
                # Inspect the original array only for the failure report. The
                # training loader rejects this link, even when the order matches.
                views.check_original_link(path)
                before = views._stamp(path)
                values = np.load(path, allow_pickle=False)
                views.check_vector(path, values, len(smiles))
                views.check_original_link(path)
                if before != views._stamp(path):
                    raise ValueError('Saved SELFormer file changed during the check')
            else:
                values = views.load_view(path, identity)
            zeros = np.flatnonzero(~values.any(axis=1)).tolist()
            coincide = len(set(zeros).intersection(failed))
            print(f'Saved SELFormer | {len(zeros)} zero vectors | {coincide} at failed indices')
        _check_originals(smiles, failed)
    print('No settings, views or ledger entries changed.')
    return identity, failed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    try:
        check(parser.parse_args(argv).run)
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        if 'libcufft.so' in str(exc) and 'failed to map segment' in str(exc):
            sys.exit(f'{exc}\nPyTorch could not load the CUDA library. '
                     'Run the check on an allocated ARC CPU after sourcing setup.sh. '
                     'The QM9 check needs no GPU.')
        sys.exit(str(exc))


if __name__ == '__main__':
    main()
