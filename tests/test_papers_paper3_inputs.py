"""Check that the Paper 3 experiments wait for the searches they use."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import additional_search, paper3_inputs, plan


def test_independent_similarity_calculation_only():
    settings = {'experiments_search': 'pruned'}
    for task in plan.PAPER3_DATASETS:
        keys = dict(plan.paper_units(3, task))
        assert 's01' in keys
        for key in keys:
            assert paper3_inputs.needs_search(settings, task, key) == (key != 's01')
        assert additional_search.mode('paper3', 's01', task) is None
        assert not additional_search.uses_importance('paper3', 's01')
        assert paper3_inputs.needs_search(settings, task, 'unknown')
        assert paper3_inputs.needs_search(settings, task, 'n44_variant_cleanups__gaussian')
    assert paper3_inputs.needs_search(settings, 'unknown', 's01')


def test_only_the_independent_benchmark_uses_no_main_searches():
    for key, tasks in plan.COMPARISONS.items():
        assert paper3_inputs.needs_search({}, key, key) == bool(tasks)
    for key in plan.MOLECULEACE_CHECKS:
        assert not paper3_inputs.needs_search({'paper3_smoke': True}, key, key)
        assert paper3_inputs.needs_search({}, key, key)
