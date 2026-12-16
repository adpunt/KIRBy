"""Hide entries of a fixed-width numeric feature matrix, for self-supervised pretraining.

Nothing else in `src/kirby/` hides entries of a feature matrix (checked
2026-12-15: the three `mask_ratio` hits are MethylGPT's own masking over a probe
token sequence in `representations/forward_compat_omics.py`, `binary_mask_` in
`scaling.py` only marks 0/1 features so FeatureScaler passes them through, the
`corrupt` hits in `noise_spec.py` are on the label side, and
`finetuning/cgr_smiles_pretrain.py:341` is a HuggingFace collator over SMILES
tokens). So this module is new work.

WHERE THE SCHEME COMES FROM
---------------------------
PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md, section "How a hidden feature
looks to the network", records the owner's decision of 2026-12-09, reaffirmed
2026-12-15 with "my version":

    A hidden feature's slot holds 0, plus a second 0/1 input per feature saying
    whether that feature was hidden. Input width is twice the budget in features.
    MoLFormer's split -- a tenth left untouched, a tenth given a random value --
    is **not** used.

So this module implements exactly that and nothing else. The published three-way
split (most hidden slots zeroed, a tenth given another sample's value, a tenth
left untouched) is not implemented here, and no function in this module takes an
argument that would switch it on.

The network's input is the hidden feature values first and then the flags, in
the same feature order, built by `network_input` below.

WHAT IS STILL OPEN
------------------
Three settings have no value written by the owner, so each one is a keyword
argument with no default, and every function here raises a ValueError naming the
setting when the value arrives as None (which is how it arrives from a settings
file whose keys are null):

  1. `fraction_hidden` -- the fraction of features hidden per sample. The three
     values that will be run are 0.15, 0.30 and 0.60
     (PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md, "The fraction of
     features hidden"). None of the three is a default here.
  2. `loss_over` -- whether the loss is computed over the hidden entries only or
     over every entry. The owner has written no value.
  3. `binary_feature_handling` -- whether 0/1 features and real-valued features
     get the same loss term or different ones. The owner has written no value.
     Both computations are provided below; neither is chosen.

VOCABULARY
----------
Features, samples, molecules. A sample's hidden features are "hidden", never
masked or corrupted, in anything a person reads.
"""
import numpy as np

# The 0/1 features are identified by the repository's existing rule, so there is
# only one such rule: `binary_feature_mask` at src/kirby/scaling.py:27-36 (a
# feature is 0/1 when every one of its non-missing values is 0 or 1). It is
# imported rather than re-written here.
from kirby.scaling import binary_feature_mask

# Named so a caller reading a settings file can see which values the three open
# settings accept. Each tuple is the full set this module implements.
LOSS_OVER_CHOICES = ('hidden_entries_only', 'every_entry')
BINARY_FEATURE_HANDLING_CHOICES = ('one_term_for_every_feature', 'separate_terms')

# The three fractions that will be run, recorded for a caller that wants to
# sweep them. Nothing in this module defaults to any of them.
FRACTIONS_TO_RUN = (0.15, 0.30, 0.60)


def _require(name, value, what_is_open):
    """Raise naming the open setting when its value did not arrive.

    A settings file whose keys are null hands None through, and None must not be
    read as "use a default": the owner has written no value for any of the three
    settings this module takes.
    """
    if value is None:
        raise ValueError(
            f"'{name}' has no value. {what_is_open} The owner has written no "
            f"value for it, so there is no default: pass '{name}' explicitly.")
    return value


def hidden_count_per_sample(n_features, *, fraction_hidden):
    """How many features one sample hides, as the documented rounding rule.

    THE ROUNDING RULE, in full: the count is fraction_hidden times the number of
    features, rounded half up -- floor(fraction_hidden * n_features + 0.5). Not
    numpy's round, which rounds a half to the nearest even count and would hide
    2 features of 20 at a fraction of 0.125 but 2 of 20 again at 0.175. Half up
    is used so the count rises monotonically with the fraction.

    Worked: 100 features at 0.15 hides 15, at 0.30 hides 30, at 0.60 hides 60.
    10 features at 0.15 hides 2 (1.5 rounds up). 3 features at 0.15 hides 0
    (0.45 rounds down). A fraction of 0 hides 0 features and a fraction of 1
    hides every feature.

    No minimum of one hidden feature is imposed. A narrow matrix at a small
    fraction therefore hides nothing for every sample, and under
    loss_over='hidden_entries_only' that leaves the loss with no entry to score.
    A minimum would be a value the owner has not written, so it is not invented
    here; `hide_features` raises in that case instead.

    `fraction_hidden` is one of the three open settings and has no default.
    """
    _require('fraction_hidden', fraction_hidden,
             'It is the fraction of features hidden per sample; the values that '
             'will be run are 0.15, 0.30 and 0.60.')
    fraction = float(fraction_hidden)
    if not np.isfinite(fraction) or fraction < 0.0 or fraction > 1.0:
        raise ValueError(
            f"'fraction_hidden' must be between 0 and 1 inclusive, got "
            f"{fraction_hidden!r}.")
    n_features = int(n_features)
    if n_features < 0:
        raise ValueError(f'n_features must not be negative, got {n_features}.')
    count = int(np.floor(fraction * n_features + 0.5))
    # Guard the two ends against floating point: a fraction of 1 hides every
    # feature and a fraction of 0 hides none, exactly.
    return min(max(count, 0), n_features)


def hide_features(X, rng, *, fraction_hidden):
    """Hide a fraction of each sample's features; return the matrix, flags, index.

    THE SCHEME (owner's decision of 2026-12-09, reaffirmed 2026-12-15 with "my
    version", recorded in PRETRAINING_IMPLEMENTATION_HANDOFF_2026-12-15.md
    "How a hidden feature looks to the network"): a hidden feature's slot holds
    0.0, and a second block carries one 0/1 value per feature saying whether that
    feature was hidden for that sample, 1 meaning hidden. The published
    three-way split is not implemented.

    Hiding is per sample: each sample hides its own features, drawn without
    replacement, so two samples hide different features. The count hidden is the
    same for every sample and is `hidden_count_per_sample`'s rounding rule.

    Args:
        X: a 2-D float array of samples by features. Not modified.
        rng: a seeded random generator passed in by the caller, either
            numpy.random.Generator or numpy.random.RandomState. No global random
            function is called anywhere in this module, so a run is reproducible
            from the generator the caller seeded.
        fraction_hidden: the fraction of features hidden per sample. One of the
            three open settings, so it has no default; the values that will be
            run are 0.15, 0.30 and 0.60.

    Returns:
        X_hidden: a float32 copy of X with every hidden entry set to 0.0.
        hidden_flags: a float32 array the same shape, 1.0 where that sample's
            feature was hidden and 0.0 elsewhere. This is the second block of the
            network's input.
        hidden_index: a boolean array the same shape, True where hidden. It is
            what the loss below reads to find the hidden entries.
    """
    _require('fraction_hidden', fraction_hidden,
             'It is the fraction of features hidden per sample; the values that '
             'will be run are 0.15, 0.30 and 0.60.')
    A = np.asarray(X)
    if A.ndim != 2:
        raise ValueError(f'expected a 2-D matrix of samples by features, got '
                         f'shape {A.shape}')
    if A.dtype.kind not in 'fiub':
        raise ValueError(f'expected a numeric matrix, got dtype {A.dtype}')
    if rng is None:
        raise ValueError(
            'hide_features needs a seeded random generator passed in; it calls '
            'no global random function.')

    n_samples, n_features = A.shape
    k = hidden_count_per_sample(n_features, fraction_hidden=fraction_hidden)

    if n_features > 0 and k == 0 and float(fraction_hidden) > 0.0:
        raise ValueError(
            f'a fraction of {fraction_hidden} over {n_features} features rounds '
            f'to 0 features hidden per sample, so no entry would be hidden at '
            f'all. The rounding rule is floor(fraction * n_features + 0.5) and '
            f'no minimum of one hidden feature is imposed, because the owner has '
            f'written no such value. Raise the fraction or widen the matrix.')

    X_hidden = np.array(A, dtype=np.float32, copy=True)
    hidden_index = np.zeros((n_samples, n_features), dtype=bool)

    if k > 0 and n_samples > 0:
        if k == n_features:
            hidden_index[:, :] = True
        else:
            # One uniform draw per entry, then the k smallest per sample. The
            # ranks of n independent uniforms are a uniform random permutation
            # of the features, so the k smallest are a uniform random subset of
            # size k drawn without replacement -- the same draw as
            # permutation(n_features)[:k] per sample, done in one vectorised
            # step because the pretraining corpus runs to millions of molecules.
            # `uniform` is the one drawing call both numpy.random.Generator and
            # numpy.random.RandomState expose under the same name.
            draws = np.asarray(rng.uniform(size=(n_samples, n_features)))
            order = np.argpartition(draws, k - 1, axis=1)[:, :k]
            np.put_along_axis(hidden_index, order, True, axis=1)

    # The decided scheme: a hidden entry's slot holds 0.0.
    X_hidden[hidden_index] = 0.0
    # The decided scheme: 1 means hidden.
    hidden_flags = hidden_index.astype(np.float32)
    return X_hidden, hidden_flags, hidden_index


def network_input(X_hidden, hidden_flags):
    """The network's input: the feature values first, then the flags.

    Decided with the scheme above -- "Input width is twice the budget in
    features" -- so this returns a matrix exactly twice as wide as the feature
    matrix, the hidden feature values in the first half and the 0/1 flags in the
    second, both in the same feature order.
    """
    values = np.asarray(X_hidden)
    flags = np.asarray(hidden_flags)
    if values.shape != flags.shape:
        raise ValueError(
            f'the feature values and the flags must be the same shape, got '
            f'{values.shape} and {flags.shape}')
    return np.hstack([values, flags]).astype(np.float32)


def hidden_feature_loss(predictions, X_original, hidden_index, *,
                        loss_over, binary_feature_handling,
                        binary_mask=None):
    """The pretraining loss, under each of the two open settings.

    `predictions` is the network's reconstruction of the feature matrix, so it is
    the same width as `X_original` -- one predicted value per feature per sample,
    not twice that. `hidden_index` is the boolean array `hide_features`
    returned.

    Two settings are open and have no default. Both computations are written out
    below and neither is chosen:

    loss_over='hidden_entries_only'
        Only the entries this sample hid are scored. Every other entry is
        ignored, including entries the network got wrong.
    loss_over='every_entry'
        Every entry of the matrix is scored, hidden or not.

    binary_feature_handling='one_term_for_every_feature'
        One number: the mean squared error over the scored entries, 0/1 features
        and real-valued features alike.
    binary_feature_handling='separate_terms'
        Two numbers, returned separately and NOT added together: the 0/1
        features' scored entries by binary cross-entropy, reading the network's
        output in those slots as a logit, and the real-valued features' scored
        entries by mean squared error. They are not summed because the weight
        between the two terms is a further value the owner has not written; the
        training code adds them once she has. Reading those outputs as logits is
        what a cross-entropy term requires and is not itself a decision the owner
        has written down.

    Which features are 0/1 is decided by the repository's existing rule,
    `binary_feature_mask` at src/kirby/scaling.py:27-36, imported at the top of
    this module rather than written a second time. Pass `binary_mask` to use the
    mask already fitted on the pretraining features; left out, the rule is
    applied to `X_original`.

    Returns a dict of torch scalars, so it backpropagates:
        {'all_features': ...} for one_term_for_every_feature
        {'binary_features': ..., 'real_valued_features': ...} for separate_terms
    A term with no entry to score is a zero scalar, and the dict then also
    carries 'binary_features_n' / 'real_valued_features_n' / 'all_features_n',
    the number of entries each term scored, so a caller can see an empty term.
    """
    import torch  # imported here so the hiding function runs without torch

    _require('loss_over', loss_over,
             'It says whether the loss is computed over the hidden entries only '
             f"or over every entry; the choices are {LOSS_OVER_CHOICES}.")
    _require('binary_feature_handling', binary_feature_handling,
             'It says whether 0/1 features and real-valued features get the same '
             'loss term or different ones; the choices are '
             f'{BINARY_FEATURE_HANDLING_CHOICES}.')
    if loss_over not in LOSS_OVER_CHOICES:
        raise ValueError(
            f"'loss_over' must be one of {LOSS_OVER_CHOICES}, got "
            f"{loss_over!r}.")
    if binary_feature_handling not in BINARY_FEATURE_HANDLING_CHOICES:
        raise ValueError(
            f"'binary_feature_handling' must be one of "
            f"{BINARY_FEATURE_HANDLING_CHOICES}, got "
            f"{binary_feature_handling!r}.")

    pred = torch.as_tensor(predictions, dtype=torch.float32)
    target = torch.as_tensor(np.asarray(X_original), dtype=torch.float32)
    hidden = torch.as_tensor(np.asarray(hidden_index), dtype=torch.bool)
    if pred.shape != target.shape or pred.shape != hidden.shape:
        raise ValueError(
            f'the predictions, the original matrix and the hidden index must be '
            f'the same shape, got {tuple(pred.shape)}, {tuple(target.shape)} '
            f'and {tuple(hidden.shape)}. The predictions are one value per '
            f'feature per sample, not twice that.')

    # Which entries are scored, under the first open setting.
    if loss_over == 'hidden_entries_only':
        scored = hidden
    else:
        scored = torch.ones_like(hidden)

    def _mean_squared_error(selected):
        n = int(selected.sum().item())
        if n == 0:
            return pred.sum() * 0.0, 0
        diff = (pred - target)[selected]
        return (diff * diff).mean(), n

    if binary_feature_handling == 'one_term_for_every_feature':
        value, n = _mean_squared_error(scored)
        return {'all_features': value, 'all_features_n': n}

    # separate_terms: the 0/1 features are identified by the repository's
    # existing rule, src/kirby/scaling.py:27-36.
    if binary_mask is None:
        mask = binary_feature_mask(np.asarray(X_original))
    else:
        mask = np.asarray(binary_mask, dtype=bool)
        if mask.shape != (target.shape[1],):
            raise ValueError(
                f"'binary_mask' must carry one True/False per feature, so "
                f'shape ({int(target.shape[1])},), got {mask.shape}')
    is_binary = torch.as_tensor(mask, dtype=torch.bool).reshape(1, -1).expand_as(scored)

    binary_scored = scored & is_binary
    real_scored = scored & (~is_binary)

    n_binary = int(binary_scored.sum().item())
    if n_binary == 0:
        binary_term = pred.sum() * 0.0
    else:
        # Binary cross-entropy on the 0/1 features' scored entries, reading the
        # network's output in those slots as a logit.
        binary_term = torch.nn.functional.binary_cross_entropy_with_logits(
            pred[binary_scored], target[binary_scored])

    real_term, n_real = _mean_squared_error(real_scored)

    return {
        'binary_features': binary_term,
        'binary_features_n': n_binary,
        'real_valued_features': real_term,
        'real_valued_features_n': n_real,
    }
