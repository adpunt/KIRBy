"""Small, artificial training folds for the independent MoleculeACE comparison."""


def benchmark_source():
    molecules = [prefix + "C1" + "C" * n + "1" for n in range(2, 7) for prefix in ("", "F")]
    return "smiles,y [pEC50/pKi],cliff_mol\n" + "".join(
        f"{smiles},{i % 2},{i % 2}\n" for i, smiles in enumerate(molecules))


def example_cutoffs(mad):
    """Expected fixed and MAD cutoffs. The other examples use a common placeholder."""
    return dict(absolute_1=1., absolute_2=2., absolute_2_half_cliffs_dropped=2.,
                kramer_noise_floor=.54, mad_1x=mad, mad_2x=2 * mad, mad_3x=3 * mad)
