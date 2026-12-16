"""Run mmpdb 2.1 with either RDKit spelling of _smilesAtomOutputOrder."""


def atom_order(mol):
    raw = mol.GetProp('_smilesAtomOutputOrder').strip()
    if not raw.startswith('[') or not raw.endswith(']'):
        raise ValueError(f'Invalid RDKit atom order {raw!r}')
    body = raw[1:-1].strip().removesuffix(',')
    order = [int(i) for i in body.split(',')] if body else []
    if sorted(order) != list(range(mol.GetNumAtoms())):
        raise ValueError(f'Invalid RDKit atom order {raw!r}')
    return order


if __name__ == '__main__':
    from mmpdblib import commandline, fragment_algorithm

    # Only the fragment subprocess sees the compatibility change.
    fragment_algorithm.get_atom_order_in_smiles = atom_order
    commandline.main()
