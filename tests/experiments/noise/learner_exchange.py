"""N32 and N44 settings shared with the N45 reader without importing the estimators."""

ITLM_ALPHAS = (0.8, 0.9, 0.95)
TWO_LEARNER_DETECTOR = 'two_learner_small_loss'
REASON_NO_SECOND = 'the exchange needs a second learner'
REASON_FLAG_CLASSIFICATION = 'N44 uses the two learners only for regression'


def flag_settings(model, factories, is_clf):
    """Match N44's partner in factory order and every existing share kept by N32."""
    if is_clf:
        return (), REASON_FLAG_CLASSIFICATION
    if factories and model not in factories:
        raise ValueError(f'n45 missing learner {model}')
    other = next((name for name in factories if name != model), None)
    if other is None:
        return (), REASON_NO_SECOND
    return tuple(f'{TWO_LEARNER_DETECTOR}@other={other}|share_kept={float(share):g}'
                 for share in ITLM_ALPHAS), None
