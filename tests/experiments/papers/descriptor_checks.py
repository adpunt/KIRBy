"""Check legacy molecular descriptors before accepting a Papers view build."""


# Widths of the unmodified builders used by get_representations. Each of
# these used to return a zero vector on at least one calculation error.
WIDTHS = {
    'ecfp4': 2048, 'avalon': 2048, 'atom_pair': 2048, 'top_torsion': 2048,
    'maccs': 167, 'coulomb_matrix': 50, 'usr': 12, 'usrcat': 60,
    'pharmacophore3d': 49,
}


def descriptor_issue(name, values, smiles):
    """Return a reason to rebuild. A genuine zero is a valid result."""
    if name not in WIDTHS and name != 'graph_kernel':
        return None
    import numpy as np

    if name in WIDTHS and values.shape[1] != WIDTHS[name]:
        return f'{name} has {values.shape[1]} features, expected {WIDTHS[name]}'
    if not np.isfinite(values).all():
        return f'{name} has nonfinite values'

    if name == 'graph_kernel':
        # The former builder could skip an invalid graph, shift the later
        # histograms and leave trailing zeros. The vocabulary is shared, so
        # checking the final molecule on its own cannot establish alignment.
        if not values[-1].any():
            from kirby.representations.molecular import create_graph_kernel
            if not np.array_equal(values, create_graph_kernel(smiles)):
                return 'graph_kernel differs from the current ordered histograms'
        return None

    suspect = np.flatnonzero(~values.any(axis=1))
    if suspect.size:
        from kirby.representations import molecular
        calculate = getattr(molecular, 'create_' + name)
        current = calculate([smiles[index] for index in suspect])
        if current.shape != (len(suspect), WIDTHS[name]):
            raise ValueError(f'Cannot verify {name} with the current builder')
        changed = np.flatnonzero(current.any(axis=1))
        if changed.size:
            return f'{name} differs at molecule index {suspect[changed[0]]}'
    return None
