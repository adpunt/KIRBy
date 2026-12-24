"""Which Paper 2 experiments need a completed main hybrid search."""


def original_only(settings, task, key):
    """C21 compares augmentation against the winner without added features."""
    if key == 'c21':
        from experiments.papers import augmentation
        try:
            return augmentation.request(settings, task)['hybrid'] == 'pruned_winner'
        except ValueError:
            pass
    return False


def needs_search(settings, task, key):
    """Single views and importance weights are fitted directly on each training split."""
    if key in ('c01', 'c04'):
        return False
    if key == 'c21':
        from experiments.papers import augmentation

        try:
            return augmentation.request(settings, task)['hybrid'] != 'fixed'
        except ValueError:
            # The experiment stays closed until its own choices are complete.
            return True
    return True
