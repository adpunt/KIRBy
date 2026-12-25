"""Save and check N45 flag lists in fold order, independently of detector scores."""
from __future__ import annotations

import numpy as np

from experiments.noise.noise_identity import key_digest


REASON_NONE_MOVED = 'no training label moved'
REASON_EVERY_LABEL = ('every training label moved under this kind, so no '
                      'molecule is untouched to tell apart')
REASON_LEVEL_0 = 'level 0: no training label moved, so there is nothing to find'


def boolean_mask(values, n):
    """Only a flagging method's Boolean answer is a flag list."""
    mask = np.asarray(values)
    if mask.dtype != np.bool_ or mask.shape != (n,):
        raise ValueError(f'n45 expected {n} Boolean flags')
    return mask


def pack(mask):
    """One bit per molecule in the saved index order, most significant bit first."""
    return np.packbits(boolean_mask(mask, len(mask))).tobytes().hex()


def unpack(text, n):
    """Require exactly n bits followed by zero padding in the final byte."""
    if not isinstance(text, str) or len(text) != 2 * ((n + 7) // 8):
        raise ValueError('n45 missing or incomplete flag list')
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(text), dtype=np.uint8))
    if len(bits) < n or bits[n:].any():
        raise ValueError('n45 invalid flag list')
    return bits[:n].astype(bool)


def record(flags, damaged=None):
    """Measure the actual intersection. Labels as delivered have no injected target."""
    flags = boolean_mask(flags, len(flags))
    n, flagged = len(flags), int(flags.sum())
    result = dict(flags_hex=pack(flags), n_flagged=flagged)
    if damaged is None:
        return result
    damaged = boolean_mask(damaged, n)
    moved = int(damaged.sum())
    if not 0 < moved < n:
        raise ValueError('n45 flag grading needs both damaged and unchanged labels')
    hits = int(np.count_nonzero(flags & damaged))
    result.update(detection_n_training=n, detection_n_corrupted=moved,
                  n_damaged_flagged=hits, flag_precision=hits / flagged if flagged else None,
                  flag_recall=hits / moved, chance_flag_precision=moved / n,
                  chance_flag_recall=flagged / n)
    if not flagged:
        result['flag_precision_reason'] = 'the method flagged no molecule'
    return result


def check_records(records, expected, n, damaged=None):
    """Recalculate every saved number from the actual flags and the injected labels."""
    if not isinstance(records, dict) or set(records) != set(expected):
        raise ValueError('n45 missing or unexpected flagging settings')
    for name, saved in records.items():
        if not isinstance(saved, dict):
            raise ValueError(f'n45 missing flag results for {name}')
        measured = record(unpack(saved.get('flags_hex'), n), damaged)
        if saved != measured or any(type(saved[k]) is not type(v) for k, v in measured.items()):
            raise ValueError(f'n45 inconsistent flag results for {name}')


def training_id(indices):
    """Compute once per fold from the saved train_indices, preserving their order."""
    return key_digest(np.asarray(indices, dtype=np.int64).tolist())


def result_id(value, condition, key, training_id):
    """Keep each list with the same training order, injection and configuration."""
    flags = sorted((k, item['flags_hex']) for k, item in value['flag_detection'].items())
    return key_digest([condition, key, training_id, value.get('flag_target_hex'), flags])


def check_settings(source, models, task_type, *, injected):
    """Require the same learners and settings as the writer, even when every list is empty."""
    from experiments.noise.learner_exchange import TWO_LEARNER_DETECTOR, flag_settings

    if not models or len(set(models)) != len(models):
        raise ValueError('n45 invalid models for detector grading')
    if injected and (source['flag'] != [TWO_LEARNER_DETECTOR]
                     or type(source['detection_defined']) is not bool):
        raise ValueError('n45 missing or unexpected flagging method')
    expected = {m: flag_settings(m, models, task_type == 'classification') for m in models}
    if injected and not source['detection_defined']:
        expected = {m: ((), REASON_EVERY_LABEL) for m in models}
    reasons = {m: why for m, (_, why) in expected.items() if why}
    if (source['flag_settings'] != {m: list(keys) for m, (keys, _) in expected.items()}
            or injected and source['flag_not_applicable'] != reasons):
        raise ValueError('n45 incomplete flagging settings')
    return reasons


def checked_indices(meta, total, *, held_out=False):
    """Keep flags bound to one complete partition of the original samples."""
    train = meta['train_indices']
    test = meta['held_out_indices'] if held_out else []
    if (type(total) is not int or min(meta['n_train'], meta['n_val']) < 1
            or meta['n_train'] + meta['n_val'] != total
            or len(train) != meta['n_train'] or held_out and len(test) != meta['n_val']
            or any(type(i) is not int or not 0 <= i < total for i in train + test)
            or len(set(train + test)) != len(train) + len(test)):
        raise ValueError('n45 inconsistent detector sample order')
    return train, test


def check_injected(value, condition, key, training_id, n_train, detectors):
    """Use the fold order and the N45 detector list without running either learner."""
    _, level, _, model, _ = key
    method, = detectors['flag']
    settings = detectors['flag_settings'][model]
    reason = detectors['flag_not_applicable'].get(model) if level else REASON_LEVEL_0
    if any(k.split('|', 1)[0] == f'detector={method}' for k in value.get('errors', {})):
        raise ValueError(f'n45 failed exchange for {method}')
    if reason is None:
        if not settings:
            raise ValueError(f'n45 no settings for {method}')
        damaged = unpack(value.get('flag_target_hex'), n_train)
        moved = int(damaged.sum())
        if not moved:
            reason = REASON_NONE_MOVED
        elif moved == n_train:
            reason = REASON_EVERY_LABEL
        for grade in value['detection'].values():
            if (grade.get('detection_n_training') != n_train
                    or grade.get('detection_n_corrupted') != moved):
                raise ValueError('n45 flags and rankings have different targets')
    else:
        damaged = None
        if 'flag_target_hex' in value:
            raise ValueError('n45 unexpected target for unavailable flags')
    for field in ('detection', 'not_graded'):
        found = {k: v for k, v in value[field].items()
                 if k.split('|', 1)[0].split('@', 1)[0] == method}
        if found != ({method: reason} if reason and field == 'not_graded' else {}):
            raise ValueError(f'n45 inconsistent {field} for {method}')
    check_records(value['flag_detection'], () if reason else settings, n_train, damaged)
    if value.get('flag_result_id') != result_id(value, condition, key, training_id):
        raise ValueError('n45 flags changed or belong to a different fit')


def held_out_id(meta):
    """Bind the lists from N44 to the same fold, configurations and held-out order."""
    flags = [(space, sorted((name, v['flags_hex']) for name, v in records.items()))
             for space, records in sorted(meta['held_out_flags'].items())]
    return key_digest([meta['train_indices'], meta['held_out_indices'], flags,
                       sorted(meta['flags_not_run'].items())])


def check_held_out(meta, train_idx, val_idx, settings):
    """Verify the saved identities, Boolean lists and counts, without grading a ranking."""
    if (meta['train_indices'] != list(train_idx) or meta['held_out_indices'] != list(val_idx)
            or set(meta['held_out_flags']) != set(meta['not_scored'])
            or set(meta['flags_not_run']) - set(meta['held_out_flags'])
            or meta.get('flag_result_id') != held_out_id(meta)):
        raise ValueError('n45 missing or changed held-out flags')
    for space, records in meta['held_out_flags'].items():
        model = space.rsplit('@', 1)[-1]
        if space in meta['flags_not_run'] and (records or not meta['flags_not_run'][space]):
            raise ValueError(f'n45 inconsistent held-out flagging reason for {space}')
        check_records(records, settings[model], len(val_idx))
