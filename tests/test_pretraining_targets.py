#!/usr/bin/env python3
"""Prediction targets built from structure: the two kinds, and the open settings.

What one test checks is named in its own docstring. The things this file exists
for: one sample per input SMILES in the input's order, with a SMILES RDKit
cannot parse keeping its sample instead of shifting the ones after it; the
functional-group block being 0/1 only and as wide as the installed RDKit has
`fr_` names; and each of the two settings the owner has not given a value
raising an error that names the setting rather than falling back to a value
nobody chose.

Every count this file compares against is read from the installed RDKit inside
the test. Nothing here hard-codes 208, 207, 200 or 85.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from rdkit import Chem                                    # noqa: E402
from rdkit.Chem import Descriptors                        # noqa: E402

from kirby.pretraining_targets import (                   # noqa: E402
    DESCRIPTOR_LIST_CHOICES,
    STANDARDIZE_CHOICES,
    descriptor_names,
    descriptor_targets,
    functional_group_names,
    functional_group_targets,
)
from kirby.representations.molecular import (             # noqa: E402
    DEFAULT_DESCRIPTOR_LIST,
)

# Real molecules, written out so each test says which molecule it means.
ACETIC_ACID = 'CC(=O)O'
BENZENE = 'c1ccccc1'
ASPIRIN = 'CC(=O)Oc1ccccc1C(=O)O'
CAFFEINE = 'Cn1c(=O)c2c(ncn2C)n(C)c1=O'
TOLUENE = 'Cc1ccccc1'
NONSENSE = 'this is not a molecule'

FIVE_MOLECULES = [ACETIC_ACID, BENZENE, ASPIRIN, CAFFEINE, TOLUENE]

# A dioxouranium: RDKit parses it, and 12 of this RDKit's descriptors come back
# non-finite for it (measured 2026-12-15). It is here so the per-descriptor
# failure record has something to record.
URANYL = 'O=[U]=O'

# A short list used where the test is about the handling and not about which
# descriptor list is the target.
THREE_DESCRIPTORS = ['MolWt', 'NumHDonors', 'RingCount']


def rdkit_fr_names():
    """Every `fr_` name in the installed RDKit, read here rather than assumed."""
    return [name for name, _ in Descriptors.descList if name.startswith('fr_')]


# ------------------------------------------------- samples, order, parsing

def test_one_sample_per_smiles_in_the_input_order():
    """Five molecules give five samples, and sample i is molecule i.

    Order is checked by rebuilding the block for each molecule on its own and
    comparing it with that molecule's sample out of the five.
    """
    block = descriptor_targets(FIVE_MOLECULES,
                               descriptor_list=THREE_DESCRIPTORS,
                               standardize='none')
    assert block['values'].shape == (len(FIVE_MOLECULES),
                                     len(THREE_DESCRIPTORS))
    assert block['names'] == THREE_DESCRIPTORS

    for i, smiles in enumerate(FIVE_MOLECULES):
        alone = descriptor_targets([smiles],
                                   descriptor_list=THREE_DESCRIPTORS,
                                   standardize='none')
        assert np.array_equal(block['values'][i], alone['values'][0]), smiles

    # The five are distinct molecules, so no two samples are identical and the
    # order check above cannot pass by every sample being the same.
    assert len({tuple(row) for row in block['values'].tolist()}) == 5


def test_an_unparseable_smiles_keeps_its_sample_and_is_flagged():
    """The nonsense SMILES sits third; the two molecules after it do not shift."""
    with_bad = [ACETIC_ACID, BENZENE, NONSENSE, ASPIRIN, CAFFEINE]
    block = descriptor_targets(with_bad, descriptor_list=THREE_DESCRIPTORS,
                               standardize='none')

    assert block['values'].shape[0] == len(with_bad)
    assert block['unparsed'].tolist() == [False, False, True, False, False]
    # The whole sample of the unparsed molecule is marked not computed, and
    # holds 0.0.
    assert block['not_computed'][2].all()
    assert np.array_equal(block['values'][2],
                          np.zeros(len(THREE_DESCRIPTORS), dtype=np.float32))
    # Nothing else is marked.
    assert not block['not_computed'][[0, 1, 3, 4]].any()

    # Aspirin and caffeine are still in their own places, not pulled forward.
    clean = descriptor_targets([ASPIRIN, CAFFEINE],
                               descriptor_list=THREE_DESCRIPTORS,
                               standardize='none')
    assert np.array_equal(block['values'][3], clean['values'][0])
    assert np.array_equal(block['values'][4], clean['values'][1])

    # The same molecule in the functional-group block.
    groups = functional_group_targets(with_bad)
    assert groups['values'].shape[0] == len(with_bad)
    assert groups['unparsed'].tolist() == [False, False, True, False, False]
    assert not groups['values'][2].any()


def test_a_non_finite_descriptor_is_recorded_and_does_not_kill_the_build():
    """O=[U]=O: some descriptors come back non-finite, the rest still arrive.

    The count of non-finite descriptors is read from this RDKit inside the test
    rather than asserted as a constant, because it is a function of the
    installed version.
    """
    names = descriptor_names('rdkit_desclist_minus_ipc')
    block = descriptor_targets([ACETIC_ACID, URANYL, BENZENE],
                               descriptor_list=names, standardize='none')

    assert not block['unparsed'].any(), 'RDKit parses O=[U]=O here'
    n_failed_for_uranyl = int(block['not_computed'][1].sum())
    assert n_failed_for_uranyl > 0, (
        'this RDKit computes every descriptor for O=[U]=O, so this test no '
        'longer exercises the per-descriptor failure record')
    # The failure is recorded for that one molecule and those features only.
    assert not block['not_computed'][0].any()
    assert not block['not_computed'][2].any()
    # Every entry that was not computed holds 0.0, and the rest are finite.
    assert np.array_equal(block['values'][1][block['not_computed'][1]],
                          np.zeros(n_failed_for_uranyl, dtype=np.float32))
    assert np.isfinite(block['values']).all()


# ------------------------------------------------- the functional groups

def test_the_functional_group_block_is_zero_or_one_only_and_as_wide_as_rdkit():
    """Every entry is exactly 0.0 or 1.0, and the width is this RDKit's `fr_` count."""
    expected_names = rdkit_fr_names()
    groups = functional_group_targets(FIVE_MOLECULES + [URANYL, NONSENSE])

    assert groups['names'] == expected_names
    assert functional_group_names() == expected_names
    assert groups['values'].shape == (len(FIVE_MOLECULES) + 2,
                                      len(expected_names))
    assert set(np.unique(groups['values']).tolist()) <= {0.0, 1.0}
    # Measured in this environment on 2026-12-15, RDKit 2022.09.5: 85 names.
    # Asserted against the installed RDKit, not against 85.
    assert len(expected_names) == len(
        [n for n, _ in Descriptors.descList if n.startswith('fr_')])


def test_a_carboxylic_acid_has_one_in_the_carboxylic_acid_place():
    """Acetic acid is 1 at RDKit's carboxylic-acid group, benzene is 0 there.

    The group's name is found by calling this RDKit's own counter on acetic acid
    rather than assuming what it is called.
    """
    counters = dict(Descriptors.descList)
    acid = Chem.MolFromSmiles(ACETIC_ACID)
    assert acid is not None

    # Which `fr_` names this RDKit's own counters fire on for acetic acid.
    fire_on_acetic_acid = [n for n in rdkit_fr_names() if counters[n](acid) > 0]
    assert 'fr_COO' in fire_on_acetic_acid, (
        f'this RDKit does not call the carboxylic-acid group fr_COO; the names '
        f'that fire on acetic acid are {fire_on_acetic_acid}')

    groups = functional_group_targets([ACETIC_ACID, BENZENE])
    place = groups['names'].index('fr_COO')
    assert groups['values'][0, place] == 1.0
    assert groups['values'][1, place] == 0.0

    # Benzene fires on the aromatic-ring group and acetic acid does not, so the
    # 0 above is not a block of zeros.
    benzene_place = groups['names'].index('fr_benzene')
    assert groups['values'][1, benzene_place] == 1.0
    assert groups['values'][0, benzene_place] == 0.0


def test_presence_is_the_count_thresholded_at_non_zero():
    """A molecule with two carboxylic acids still holds 1.0, not 2.0."""
    counters = dict(Descriptors.descList)
    succinic_acid = 'OC(=O)CCC(=O)O'
    mol = Chem.MolFromSmiles(succinic_acid)
    assert counters['fr_COO'](mol) == 2, (
        'this RDKit does not count two carboxylic acids in succinic acid, so '
        'this test no longer exercises the threshold')

    groups = functional_group_targets([succinic_acid])
    place = groups['names'].index('fr_COO')
    assert groups['values'][0, place] == 1.0


# ------------------------------------------------- the two open settings

def test_the_descriptor_list_setting_raises_naming_itself():
    """No value for which descriptor list is the target: the error names it."""
    with pytest.raises(TypeError, match='descriptor_list'):
        descriptor_targets(FIVE_MOLECULES, standardize='none')

    with pytest.raises(ValueError) as caught:
        descriptor_targets(FIVE_MOLECULES, descriptor_list=None,
                           standardize='none')
    message = str(caught.value)
    assert 'descriptor_list' in message
    for choice in DESCRIPTOR_LIST_CHOICES:
        assert choice in message

    with pytest.raises(ValueError) as caught_name:
        descriptor_names(None)
    assert 'descriptor_list' in str(caught_name.value)


def test_the_standardize_setting_raises_naming_itself():
    """No value for whether the target is standardized: the error names it."""
    with pytest.raises(TypeError, match='standardize'):
        descriptor_targets(FIVE_MOLECULES, descriptor_list=THREE_DESCRIPTORS)

    with pytest.raises(ValueError) as caught:
        descriptor_targets(FIVE_MOLECULES, descriptor_list=THREE_DESCRIPTORS,
                           standardize=None)
    message = str(caught.value)
    assert 'standardize' in message
    for choice in STANDARDIZE_CHOICES:
        assert choice in message


def test_a_training_part_is_required_when_the_mean_is_fitted_on_one():
    """standardize='training_part_only' with no training part raises."""
    with pytest.raises(ValueError, match='training_part'):
        descriptor_targets(FIVE_MOLECULES, descriptor_list=THREE_DESCRIPTORS,
                           standardize='training_part_only')


# ------------------------------------------------- what standardizing does

def test_fitting_on_a_training_part_differs_from_fitting_on_every_molecule():
    """On molecules whose held-out part is nothing like the training part.

    The three training molecules are small and the two held-out molecules are
    much heavier, so MolWt's mean and spread over all five are not MolWt's mean
    and spread over the three.
    """
    molecules = [ACETIC_ACID, BENZENE, TOLUENE,          # the training part
                 'CCCCCCCCCCCCCCCCCCCC',                # held out, heavy
                 'c1ccc2c(c1)ccc1ccccc12']              # held out, heavy
    training_part = np.array([True, True, True, False, False])

    whole = descriptor_targets(molecules, descriptor_list=['MolWt'],
                               standardize='every_molecule')
    part = descriptor_targets(molecules, descriptor_list=['MolWt'],
                              standardize='training_part_only',
                              training_part=training_part)
    raw = descriptor_targets(molecules, descriptor_list=['MolWt'],
                             standardize='none')

    assert not np.allclose(whole['values'], part['values'])
    assert not np.allclose(raw['values'], whole['values'])

    # The mean and the spread each come from a different set of molecules.
    assert whole['mean'][0] != pytest.approx(part['mean'][0])
    assert whole['spread'][0] != pytest.approx(part['spread'][0])

    # The training part's mean is the mean of those three molecules' MolWt.
    training_values = raw['values'][training_part, 0].astype(np.float64)
    assert part['mean'][0] == pytest.approx(training_values.mean(), rel=1e-6)
    assert part['spread'][0] == pytest.approx(training_values.std(), rel=1e-6)

    # Fitting on every molecule uses the held-out molecules' values, which is
    # exactly the shape of the defect create_pdv already had taken out of it.
    all_values = raw['values'][:, 0].astype(np.float64)
    assert whole['mean'][0] == pytest.approx(all_values.mean(), rel=1e-6)

    # standardize='none' leaves the raw descriptor value in place.
    assert raw['mean'] is None and raw['spread'] is None
    assert raw['values'][0, 0] == pytest.approx(
        Descriptors.MolWt(Chem.MolFromSmiles(ACETIC_ACID)), rel=1e-5)


def test_a_feature_constant_over_the_training_part_divides_by_one():
    """RingCount is 0 for all three training molecules and 1 for the held-out one."""
    molecules = [ACETIC_ACID, 'CCO', 'CCC', BENZENE]
    training_part = np.array([True, True, True, False])
    part = descriptor_targets(molecules, descriptor_list=['RingCount'],
                              standardize='training_part_only',
                              training_part=training_part)
    assert part['mean'][0] == pytest.approx(0.0)
    assert part['spread'][0] == pytest.approx(1.0)
    # Benzene keeps its own value of 1 ring rather than being inflated by a
    # spread of zero.
    assert part['values'][3, 0] == pytest.approx(1.0)


# ------------------------------------------------- which list is the target

def test_the_descriptor_list_choice_changes_the_width():
    """The two candidates are different widths, both read from this RDKit.

    Measured in this environment on 2026-12-15, RDKit 2022.09.5: 207 features
    for the descList candidate and 200 for the repository's own list. Asserted
    against the installed RDKit and the repository's list, not against 207 and
    200.
    """
    all_names = [name for name, _ in Descriptors.descList]
    expected_desclist_width = len([n for n in all_names if n != 'Ipc'])
    expected_repo_width = len(DEFAULT_DESCRIPTOR_LIST)
    assert expected_desclist_width != expected_repo_width, (
        'the two candidates have the same width under this RDKit, so this test '
        'no longer separates them')

    two = [ACETIC_ACID, ASPIRIN]
    from_desclist = descriptor_targets(two,
                                       descriptor_list='rdkit_desclist_minus_ipc',
                                       standardize='none')
    from_repo = descriptor_targets(two, descriptor_list='repository_pdv_list',
                                   standardize='none')

    assert from_desclist['values'].shape == (2, expected_desclist_width)
    assert from_repo['values'].shape == (2, expected_repo_width)
    assert len(from_desclist['names']) == expected_desclist_width
    assert len(from_repo['names']) == expected_repo_width

    # The one named candidate drops Ipc and the other keeps it, so the two are
    # not the same procedure at a different count.
    assert 'Ipc' not in from_desclist['names']
    assert ('Ipc' in from_repo['names']) == ('Ipc' in DEFAULT_DESCRIPTOR_LIST)

    # Both candidates carry every `fr_` name this RDKit has, so the kind-1
    # target overlaps the kind-2 target in that many features.
    for names in (from_desclist['names'], from_repo['names']):
        assert set(rdkit_fr_names()) <= set(names)

    # A name no function computes raises instead of being dropped quietly.
    with pytest.raises(ValueError, match='descList'):
        descriptor_names(['MolWt', 'NotADescriptorInThisRDKit'])


def test_the_names_come_back_beside_the_values():
    """One name per feature, so a saved file can say which target each one is."""
    block = descriptor_targets([ASPIRIN],
                               descriptor_list='repository_pdv_list',
                               standardize='none')
    assert len(block['names']) == block['values'].shape[1]
    assert block['names'] == list(DEFAULT_DESCRIPTOR_LIST)
    assert block['descriptor_list'] == 'repository_pdv_list'
    assert block['standardize'] == 'none'

    groups = functional_group_targets([ASPIRIN])
    assert len(groups['names']) == groups['values'].shape[1]
