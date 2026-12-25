"""Verify scores for the same held-out HER2 samples by number of mutations."""
from hashlib import sha256
import math
import re

from experiments.papers import paper2

FIELD = 'her2_held_out'
SCORES = {'untreated': 'score_D', 'treated': 'score_Dprime', 'clean': 'score_clean'}


def held_out(mutations, held):
    """Bind counts to the original indices, including their prediction order."""
    import numpy as np
    idx = np.asarray(held)
    if (idx.ndim != 1 or not len(idx) or idx.dtype.kind not in 'iu'
            or np.ma.is_masked(held) or np.any(idx < 0) or np.any(idx >= len(mutations))
            or len(np.unique(idx)) != len(idx)):
        raise ValueError('Invalid held-out HER2 samples')
    if np.ma.is_masked(mutations):
        raise ValueError('Masked HER2 mutation counts')
    changes = np.asarray(mutations)[idx]
    sizes = paper2.mutation_sizes(changes, len(idx))
    pairs = np.stack([idx.astype('<i8'), changes.astype('<i8')], axis=1).astype('<i8', copy=False)
    return dict(sizes=sizes, n_val=len(idx), sample_mutations_sha256=sha256(pairs.tobytes()).hexdigest())


def fold_groups(mutations, folds):
    if mutations is None:
        return None
    return {str(k): held_out(mutations, test) for k, _, test in folds}


def check_fold(info, n_val):
    """Require saved group sizes to agree with the separate test fold size."""
    sizes = info.get('sizes') if isinstance(info, dict) else None
    if (not isinstance(sizes, dict) or not sizes or type(info.get('n_val')) is not int
            or type(n_val) is not int or n_val != info['n_val']
            or any(type(n) is not int or n <= 0 for n in sizes.values())
            or any(not isinstance(key, str) or not re.fullmatch('0|[1-9][0-9]*', key)
                   for key in sizes)
            or sum(sizes.values()) != n_val
            or not isinstance(info.get('sample_mutations_sha256'), str)
            or not re.fullmatch('[a-f0-9]{64}', info['sample_mutations_sha256'])):
        raise ValueError('Invalid HER2 mutation groups for held-out samples')
    return sizes


def noise_groups(dataset, experiment, summary, folds):
    """Require an independent count for each held-out fold that was scored."""
    if dataset not in paper2.TZ or experiment not in ('n43', 'n44'):
        return None
    by_fold = summary.get(FIELD)
    if not isinstance(by_fold, dict) or set(by_fold) != {str(k) for k in folds}:
        raise ValueError('Missing HER2 mutation groups for the requested folds')
    saved = summary.get('folds')
    if not isinstance(saved, dict) or set(saved) != set(by_fold):
        raise ValueError('Missing HER2 training and test sample counts')
    for k, info in by_fold.items():
        check_fold(info, saved[k].get('n_val') if isinstance(saved[k], dict) else None)
    return by_fold


def check_noise_record(record, by_fold, *, writing=False):
    """Check the original predictions, treatment and clean fit against one fold."""
    if by_fold is None:
        return
    k = record.get('fold')
    expected = by_fold.get(str(k))
    if (type(k) is not int or not expected or type(record.get('n_val')) is not int
            or record['n_val'] != expected['n_val']):
        raise ValueError(f'Unexpected HER2 test samples on fold {k}')
    stamp = expected['sample_mutations_sha256']
    if writing:
        record.setdefault('sample_mutations_sha256', stamp)
    if record.get('sample_mutations_sha256') != stamp:
        raise ValueError(f'Changed or missing HER2 samples or mutation counts on fold {k}')
    scores = record.get('by_mutation_count')
    if not isinstance(scores, dict) or scores.keys() != SCORES.keys():
        raise ValueError(f'Missing HER2 scores by mutation count on fold {k}')
    for role, field in SCORES.items():
        value = record.get(field)
        if field not in record:
            raise ValueError(f'Missing HER2 {role} score on fold {k}')
        unavailable = value is None or (type(value) is float and math.isnan(value))
        if role == 'treated' and unavailable and record.get('all_Dprime') is None:
            if scores[role] is not None:
                raise ValueError(f'Unexpected HER2 scores for an unused treatment on fold {k}')
            continue
        if (role == 'treated' and record.get('dprime_not_run')
                or not unavailable and (type(value) not in (int, float) or not 0 <= value <= 1)):
            raise ValueError(f'Inconsistent HER2 {role} score on fold {k}')
        paper2.check_mutation_scores(scores[role], expected['n_val'], expected=expected['sizes'])
        if unavailable and any(item['heldout_score'] is not None for item in scores[role].values()):
            raise ValueError(f'Missing overall HER2 {role} score on fold {k}')
