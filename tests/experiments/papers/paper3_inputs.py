"""Which Paper 3 calculations need the main searches for prediction tasks."""


def needs_search(settings, task, key):
    """Keep new calculations waiting until their search requirements are known."""
    from experiments.papers import plan

    if key == 's01' and task in plan.PAPER3_DATASETS:
        # S01 scores each representation on held-out molecules. No hybrid is fitted.
        return False
    if key == 'opig_moleculeace_cliff_check' and task in (key, f'opig:{key}'):
        return False
    if settings.get('paper3_smoke') and key in plan.MOLECULEACE_CHECKS and task in (key, f'cross:{key}'):
        # These checks have their own structures and dependencies in the isolated run.
        return False
    return True
