"""Prediction targets computed from structure, for self-supervised pretraining.

Two kinds, both built with RDKit from a SMILES string and neither needing a
measured label:

  1. a block of RDKit descriptor values, `descriptor_targets` below. This is
     sub-scenario 2 of PRETRAINING_ON_HYBRID_INPUT_2026-12-09.md section 5.2,
     "200 RDKit descriptors -- ChemBERTa's objective".
  2. a 0/1 value per RDKit functional group saying whether the molecule has any
     of that group, `functional_group_targets` below. This is sub-scenario 3 of
     the same table, "which of 85 RDKit functional groups are present --
     GROVER's objective".

Neither was built before (checked 2026-12-15: `pretrain_chembl_dnn.py:142` fits
one `nn.MSELoss()` on `pActivity` and `pretraining_label` accepts no other
value; `create_pdv` in `src/kirby/representations/molecular.py:1015` builds a
descriptor block as a model INPUT, not as a target, and has no standardization
setting and no per-descriptor failure record). So this module is new work.

THE COUNTS ARE A FUNCTION OF THE INSTALLED RDKIT, NOT A PUBLISHED CONSTANT
-------------------------------------------------------------------------
Every count in this module is read from `rdkit.Chem.Descriptors.descList` at
call time and changes with the installed RDKit version. Measured in this
environment on 2026-12-15, RDKit 2022.09.5: `descList` holds 208 entries, 207
after dropping the one named `Ipc`, and 85 of the 208 have names beginning
`fr_`. `DEFAULT_DESCRIPTOR_LIST` in
`src/kirby/representations/molecular.py:325` is a hand-written list of 200
names, all 200 of which exist in this RDKit's `descList`. Nothing here hard-codes
208, 207, 200 or 85. A number printed by a caller is the number this RDKit gave
and belongs beside the RDKit version in whatever file the caller saves.

TWO SETTINGS ARE OPEN AND NEITHER HAS A DEFAULT HERE
----------------------------------------------------
Both are required keyword arguments, and each raises a ValueError naming the
setting when its value arrives as None (which is how it arrives from a settings
file whose keys are null, the way `pretraining_label` arrives today).

  `descriptor_list` -- which descriptor list is the target for kind 1. Candidate
      values: `'rdkit_desclist_minus_ipc'`, every name in this RDKit's
      `descList` except `Ipc`, which is the procedure ChemBERTa's own
      `compute_norms.py:22-24` runs; and `'repository_pdv_list'`, the
      repository's own hand-written `DEFAULT_DESCRIPTOR_LIST`. An explicit list
      of names is also accepted. The two named candidates are not the same
      procedure with a different count: `Ipc` is IN the repository's list and
      OUT of the other.

  `standardize` -- whether the descriptor target is standardized, and over which
      molecules the mean and spread are computed. Candidate values: `'none'`,
      `'every_molecule'` and `'training_part_only'`. All three are implemented
      below.

VOCABULARY
----------
Features, molecules, samples. A molecule RDKit cannot parse is "unparsed", and
a descriptor that raised or came back non-finite is "not computed".
"""
import math

import numpy as np

# Named so a caller reading a settings file can see which values these two open
# settings accept. Each tuple is the full set this module implements.
DESCRIPTOR_LIST_CHOICES = ('rdkit_desclist_minus_ipc', 'repository_pdv_list')
STANDARDIZE_CHOICES = ('none', 'every_molecule', 'training_part_only')

# The one name ChemBERTa's own target drops, so the drop is written once.
DROPPED_FROM_RDKIT_DESCLIST = ('Ipc',)

# Every functional group's name begins with this, which is how the 85 are found.
FUNCTIONAL_GROUP_PREFIX = 'fr_'

# The value an unparsed molecule's feature holds, and the value a descriptor
# that raised or came back non-finite holds. 0.0 is what `create_pdv` already
# puts in both places (`src/kirby/representations/molecular.py:1063` for an
# unparsed molecule, `:1066` for a non-finite value), so a target block and an
# input block built in this repository agree on it.
NOT_COMPUTED_VALUE = 0.0


def _require(name, value, what_is_open):
    """Raise naming the open setting when its value did not arrive.

    A settings file whose keys are null hands None through, and None must not be
    read as "use a default": the owner has written no value for either setting
    this module takes.
    """
    if value is None:
        raise ValueError(
            f"'{name}' has no value. {what_is_open} The owner has written no "
            f"value for it, so there is no default: pass '{name}' explicitly.")
    return value


def _desc_functions():
    """RDKit's descriptor name to function map, in `descList` order."""
    from rdkit.Chem import Descriptors
    return list(Descriptors.descList)


def descriptor_names(descriptor_list):
    """The descriptor names the kind-1 target holds, in the order it holds them.

    `descriptor_list` is the open setting and has no default. It takes either a
    list of RDKit descriptor names, or one of the two named candidates:

      'rdkit_desclist_minus_ipc'
          Every name in the installed RDKit's `Chem.Descriptors.descList`
          except `Ipc`, in `descList`'s own order. This is the procedure
          ChemBERTa's `compute_norms.py:22-24` runs, read and recorded in
          PRETRAINING_ON_HYBRID_INPUT_2026-12-09.md section 6.1. Measured here
          on 2026-12-15 under RDKit 2022.09.5: 207 names.
      'repository_pdv_list'
          `DEFAULT_DESCRIPTOR_LIST` from
          `src/kirby/representations/molecular.py:325`, in the order that file
          writes it, which is the order `create_pdv` builds its features in.
          Measured here on 2026-12-15: 200 names, `Ipc` among them.

    A name not in the installed RDKit's `descList` raises, naming every missing
    name, rather than being dropped quietly.
    """
    _require(
        'descriptor_list', descriptor_list,
        'It says which descriptor list is the kind-1 target; the two named '
        f'candidates are {DESCRIPTOR_LIST_CHOICES} and an explicit list of '
        'RDKit descriptor names is also accepted.')

    available = [name for name, _ in _desc_functions()]

    if isinstance(descriptor_list, str):
        if descriptor_list not in DESCRIPTOR_LIST_CHOICES:
            raise ValueError(
                f"'descriptor_list' must be one of {DESCRIPTOR_LIST_CHOICES}, "
                f'or a list of RDKit descriptor names, got '
                f'{descriptor_list!r}.')
        if descriptor_list == 'rdkit_desclist_minus_ipc':
            return [n for n in available
                    if n not in DROPPED_FROM_RDKIT_DESCLIST]
        from kirby.representations.molecular import DEFAULT_DESCRIPTOR_LIST
        names = list(DEFAULT_DESCRIPTOR_LIST)
    else:
        names = [str(n) for n in descriptor_list]
        if not names:
            raise ValueError(
                "'descriptor_list' is an empty list, so the target would hold "
                'no features at all.')

    missing = [n for n in names if n not in set(available)]
    if missing:
        raise ValueError(
            f'{len(missing)} of the {len(names)} names are not in the '
            f'installed RDKit\'s descList, so no function computes them: '
            f'{missing}. The count in descList is a function of the RDKit '
            f'version, here {len(available)} names.')
    return names


def functional_group_names():
    """The 85 functional-group names the kind-2 target holds, in its own order.

    THE ORDER, in full: every name in the installed RDKit's
    `Chem.Descriptors.descList` beginning `fr_`, kept in `descList`'s own order.
    Measured in this environment on 2026-12-15 under RDKit 2022.09.5: 85 names,
    sitting at positions 123 to 207 of the 208, and that order is also
    alphabetical here. The count is a function of the RDKit version and is read
    at call time.

    Whether this order is the same order GROVER's own `task_labels.py:17-33`
    writes the same 85 names in is NOT checked here; GROVER's source was not
    opened in this session. A checkpoint trained against this target therefore
    has to carry these names beside its weights, which is what
    `functional_group_targets` returns them for.
    """
    return [name for name, _ in _desc_functions()
            if name.startswith(FUNCTIONAL_GROUP_PREFIX)]


def _compute_block(smiles_list, names):
    """Compute `names` for every SMILES; record what failed, per molecule.

    Returns (values, unparsed, not_computed). One sample per input SMILES, in
    the input's order. A molecule RDKit cannot parse keeps its sample, filled
    with NOT_COMPUTED_VALUE, and is True in `unparsed` and True across the whole
    sample in `not_computed`. A descriptor that raises, or comes back non-finite
    or non-numeric, holds NOT_COMPUTED_VALUE in that one entry and is True in
    `not_computed` there.

    Each descriptor is called one at a time inside its own try/except, which is
    why `MolecularDescriptorCalculator` is not used here: that class computes
    the whole list in one call, so one descriptor raising would lose the other
    206 for that molecule, and this module has to record the failure per
    molecule AND per descriptor.
    """
    from rdkit import Chem

    functions = dict(_desc_functions())
    smiles = list(smiles_list)
    n_molecules = len(smiles)
    n_features = len(names)

    values = np.full((n_molecules, n_features), NOT_COMPUTED_VALUE,
                     dtype=np.float32)
    unparsed = np.zeros(n_molecules, dtype=bool)
    not_computed = np.zeros((n_molecules, n_features), dtype=bool)

    for i, smi in enumerate(smiles):
        mol = None
        if smi is not None:
            try:
                mol = Chem.MolFromSmiles(smi)
            except Exception:
                mol = None
        if mol is None:
            unparsed[i] = True
            not_computed[i, :] = True
            continue
        for j, name in enumerate(names):
            try:
                raw = functions[name](mol)
                value = float(raw)
            except Exception:
                not_computed[i, j] = True
                continue
            if not math.isfinite(value):
                not_computed[i, j] = True
                continue
            values[i, j] = np.float32(value)

    return values, unparsed, not_computed


def _standardize(values, not_computed, *, standardize, training_part):
    """Standardize the descriptor features; return the values, mean and spread.

    'none' returns the raw values and no mean or spread.

    'every_molecule' takes each feature's mean and population spread over every
    molecule handed in, held-out molecules included.
    'training_part_only' takes them over the molecules `training_part` marks.

    A feature whose spread is 0 over the molecules it was fitted on divides by
    1.0 instead, which is the rule `create_pdv`'s docstring records QM9 using
    (`src/kirby/representations/molecular.py:1021-1022`, "`x_std == 0 -> 1.0`").

    Entries marked in `not_computed` are left out of the mean and the spread,
    because they hold NOT_COMPUTED_VALUE rather than a measured descriptor
    value; after scaling they are put back to NOT_COMPUTED_VALUE. A feature with
    no computed entry at all among the molecules it is fitted on gets mean 0.0
    and spread 1.0.
    """
    if standardize == 'none':
        return values.astype(np.float32), None, None

    n_molecules, n_features = values.shape
    if standardize == 'every_molecule':
        # STANDARDIZING OVER EVERY MOLECULE IS THE SHAPE OF A DEFECT THIS
        # REPOSITORY ALREADY FIXED ONCE. `create_pdv` used to end with
        # `StandardScaler().fit_transform(X)` over every molecule handed in;
        # the docstring recording what that cost is at
        # src/kirby/representations/molecular.py:1015, and the comment left
        # where the line was taken out is at
        # src/kirby/representations/molecular.py:1069. Measured there on all
        # 1,415 hERG molecules under the runner's 5-fold Murcko-scaffold
        # GroupKFold: held-out disagreement with the QM9 rule up to 36.6.
        # ChemBERTa's own `compute_norms.py:26` fits over the whole input file
        # before the train and eval split at `train/utils.py:218-222`, so this
        # choice is here because it is what the published side ran, not because
        # it is sound. Which of the two values runs is the owner's to write.
        fitted_on = np.ones(n_molecules, dtype=bool)
    else:
        if training_part is None:
            raise ValueError(
                "standardize='training_part_only' needs 'training_part', a "
                'boolean index with one True or False per molecule saying '
                'which molecules the mean and spread are computed over. '
                'Without it there is nothing to fit on.')
        fitted_on = np.asarray(training_part, dtype=bool).reshape(-1)
        if fitted_on.shape != (n_molecules,):
            raise ValueError(
                f"'training_part' must carry one True or False per molecule, "
                f'so shape ({n_molecules},), got {fitted_on.shape}')
        if not fitted_on.any():
            raise ValueError(
                "'training_part' marks no molecule, so the mean and spread "
                'would be fitted on nothing.')

    computed = (~not_computed) & fitted_on.reshape(-1, 1)
    counts = computed.sum(axis=0)

    usable = np.where(computed, values.astype(np.float64), 0.0)
    totals = usable.sum(axis=0)
    safe_counts = np.where(counts > 0, counts, 1)
    mean = np.where(counts > 0, totals / safe_counts, 0.0)

    deviation = np.where(computed, values.astype(np.float64) - mean, 0.0)
    variance = (deviation * deviation).sum(axis=0) / safe_counts
    spread = np.sqrt(np.where(counts > 0, variance, 0.0))
    # A feature constant over the molecules it was fitted on divides by 1.0.
    spread = np.where(spread > 0.0, spread, 1.0)

    scaled = (values.astype(np.float64) - mean) / spread
    scaled[not_computed] = NOT_COMPUTED_VALUE
    return (scaled.astype(np.float32),
            mean.astype(np.float64),
            spread.astype(np.float64))


def descriptor_targets(smiles_list, *, descriptor_list, standardize,
                       training_part=None):
    """Kind 1: a block of RDKit descriptor values, one sample per SMILES.

    Args:
        smiles_list: the SMILES strings. One sample comes back per entry, in
            this order.
        descriptor_list: which descriptor list is the target. Open setting, no
            default. A list of RDKit descriptor names, or one of
            `DESCRIPTOR_LIST_CHOICES`; see `descriptor_names`.
        standardize: whether the target is standardized and over which
            molecules the mean and spread are computed. Open setting, no
            default. One of `STANDARDIZE_CHOICES`.
        training_part: required when standardize='training_part_only' and
            ignored otherwise. A boolean index with one True or False per
            molecule, True for the molecules the mean and spread are computed
            over.

    Returns a dict, so a saved file can say which target each feature is:
        'values'       float32, molecules by features, in the input's order.
        'names'        the descriptor name of each feature, same order and
                       length as the features.
        'unparsed'     bool, one per molecule, True where RDKit could not parse
                       that SMILES.
        'not_computed' bool, molecules by features, True where that descriptor
                       raised for that molecule or came back non-finite. The
                       whole sample is True for an unparsed molecule.
        'mean'         per-feature mean the scaling used, or None under
                       standardize='none'.
        'spread'       per-feature spread the scaling used, or None under
                       standardize='none'. A feature constant over the
                       molecules it was fitted on carries 1.0 here.
        'descriptor_list' / 'standardize'  the values the two open settings were
                       called with, so a checkpoint can record them.

    WHAT AN UNPARSED MOLECULE'S SAMPLE HOLDS: every feature is
    NOT_COMPUTED_VALUE (0.0) before scaling and NOT_COMPUTED_VALUE after it, and
    the molecule is True in 'unparsed' and True across its whole sample in
    'not_computed'. Its sample is NOT dropped, so the samples stay aligned with
    the input SMILES and with any other block built from the same list. It takes
    no part in the mean or the spread. A caller that wants it out of the loss
    reads 'unparsed'.
    """
    _require(
        'standardize', standardize,
        'It says whether the descriptor target is standardized and, if it is, '
        'whether the mean and spread are computed over every molecule or over '
        f'a training part only; the choices are {STANDARDIZE_CHOICES}.')
    if standardize not in STANDARDIZE_CHOICES:
        raise ValueError(
            f"'standardize' must be one of {STANDARDIZE_CHOICES}, got "
            f'{standardize!r}.')

    names = descriptor_names(descriptor_list)
    values, unparsed, not_computed = _compute_block(smiles_list, names)
    scaled, mean, spread = _standardize(
        values, not_computed, standardize=standardize,
        training_part=training_part)

    return {
        'values': scaled,
        'names': names,
        'unparsed': unparsed,
        'not_computed': not_computed,
        'mean': mean,
        'spread': spread,
        'descriptor_list': (descriptor_list if isinstance(descriptor_list, str)
                            else list(names)),
        'standardize': standardize,
    }


def functional_group_targets(smiles_list):
    """Kind 2: 0/1 per RDKit functional group, one sample per SMILES.

    PRESENCE IS A THRESHOLDED COUNT: RDKit's counter for each group is called
    and every non-zero count becomes 1.0, so the target says whether the
    molecule has any of that group and not how many. That is what GROVER's
    `task_labels.py:53` does, recorded in
    PRETRAINING_ON_HYBRID_INPUT_2026-12-09.md section 6.2.

    This kind takes neither open setting. There is no descriptor list to choose,
    because the groups are every `fr_` name in the installed RDKit, and nothing
    is standardized, because every value is already 0 or 1.

    Args:
        smiles_list: the SMILES strings. One sample comes back per entry, in
            this order.

    Returns a dict:
        'values'       float32, molecules by groups, every entry exactly 0.0 or
                       1.0.
        'names'        the group name of each feature, in `functional_group_names`'s
                       documented order.
        'unparsed'     bool, one per molecule, True where RDKit could not parse
                       that SMILES.
        'not_computed' bool, molecules by groups, True where that group's
                       counter raised for that molecule or came back
                       non-finite. The whole sample is True for an unparsed
                       molecule.

    WHAT AN UNPARSED MOLECULE'S SAMPLE HOLDS: every group 0.0, which reads as
    "no group present". It is indistinguishable from a real molecule carrying no
    group unless 'unparsed' is read, which is why 'unparsed' comes back.
    """
    names = functional_group_names()
    counts, unparsed, not_computed = _compute_block(smiles_list, names)
    # The thresholded count: any non-zero count becomes 1.0.
    present = (counts != 0.0).astype(np.float32)
    # An unparsed molecule and a group whose counter failed hold 0.0, not 1.0.
    present[not_computed] = 0.0
    return {
        'values': present,
        'names': names,
        'unparsed': unparsed,
        'not_computed': not_computed,
    }
