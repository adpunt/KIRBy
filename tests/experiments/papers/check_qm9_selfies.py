"""Verify all corrected QM9 molecules before building views."""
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


def verified(smiles, keys=None):
    """Reject any stereochemical or structural change before loading SELFormer."""
    import selfies as sf

    encoded, failed = ordinary(smiles)
    if not encoded or failed:
        raise ValueError(f'Incomplete QM9 SELFIES conversions. Failed molecule indices {failed}')
    if keys is not None and len(keys) != len(smiles):
        raise ValueError('Incomplete QM9 InChIKeys')
    for i, (smile, code) in enumerate(zip(smiles, encoded)):
        try:
            original = _identity(smile)
            if keys is not None and original[1] != keys[i]:
                raise ValueError('The full InChIKey differs from the published structure')
            if _identity(sf.decoder(code)) != original:
                raise ValueError('The decoded molecule differs from the original')
        except (ValueError, RuntimeError, sf.DecoderError) as exc:
            raise ValueError(f'Cannot verify QM9 molecule index {i}. {exc}') from exc
    return encoded


def build(smiles):
    """Never substitute a zero vector for an unconverted molecule."""
    import numpy as np
    from kirby.representations.molecular import _embed_selformer
    from experiments.papers import qm9_structures

    qm9_structures.check_retained(smiles)
    encoded = verified(smiles)
    print(f'QM9 | {len(encoded)} verified SELFIES conversions', flush=True)
    values = _embed_selformer(encoded, [], batch_size=32, device=None)
    if (values.shape != (len(encoded), 768) or not np.isfinite(values).all()
            or not values.any(axis=1).all()):
        raise ValueError('Incomplete QM9 SELFormer embeddings')
    return values


def check(root):
    """Compare the source with the installed PyG and RDKit before releasing any build."""
    import numpy as np
    import selfies as sf
    from rdkit import rdBase
    from experiments._shared import _rep_identity
    from experiments.papers import check_qm9_source, ledger, qm9_structures
    from kirby.representations.molecular import deduplicate_by_inchikey

    cache = Path(ledger.read_settings(root)['cache_dir'])
    with rdBase.BlockLogs():
        samples = check_qm9_source._sample(cache)
        indices = np.arange(len(samples))
        saved, old_keep = deduplicate_by_inchikey([d.smiles for d in samples], indices)
        _, failed = ordinary(saved)
        corrected = qm9_structures.corrected(samples)
        _, records = qm9_structures.reference()
        encoded = verified(corrected, [key for _, _, key in records])
        smiles, keep = deduplicate_by_inchikey(corrected, indices)
        order = qm9_structures.check_retained(smiles)
        failed_ids = set(old_keep[failed])
        restored = len(failed_ids.intersection(keep))
        shared = [samples[i].name for i in sorted(failed_ids.difference(keep))]
        print(f'RDKit {rdBase.rdkitVersion} | SELFIES {sf.__version__}')
        print(f'QM9 | {len(encoded)} verified conversions | {len(smiles)} distinct molecules | '
              f'{len(encoded)-len(smiles)} repeated InChIKeys | {restored} previously failed records retained')
        if shared:
            print('Corrected records sharing an earlier InChIKey |', ', '.join(shared))
        result = dict(source=qm9_structures.SOURCE_SHA256, previous=_rep_identity(saved),
                      current=order, failed=failed, restored=restored, shared=shared, rdkit=rdBase.rdkitVersion,
                      selfies=sf.__version__)
    print('No settings, views or ledger entries changed.')
    return result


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
