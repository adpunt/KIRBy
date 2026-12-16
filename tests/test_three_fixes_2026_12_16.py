"""Three fixes of 2026-12-16: the cross-model answer, herg_ic50's augmentation
representations, and the DNN on two ChEMBL targets.

Each fix gets its own class below.

1. `get_best_for_downstream` asked for a model the stored search never scored
   used to answer with the best row of another model, under the asked-for
   model's name. It raises now. Checked on hand-built SearchResults: 20
   synthetic rows, no data and no stored search opened.

2. `load_noise_data` resolved a dataset's general representation list through
   REP_LIST_FROM and its augmentation representations through the raw dataset
   name, so herg_ic50 took herg_ki's 10 general representations and no
   augmentation representations at all. `load_data` is replaced here with one
   that returns a zero array per name asked for, so no dataset is read; the
   check is which names are asked for.

3. chembl_qsar_fxa and chembl_qsar_mpro now carry the DNN. The committed
   tests/experiments/decided_grid.json is read through decided_grid, and
   build_decided_grid.build() is re-run where its two inputs are present, so
   the entry is checked where a regeneration would overwrite it.

LIGHTGBM IS NOT REACHED BY ANYTHING HERE, AND NOT BECAUSE IT DOES NOT MATTER TO
THE CODE: it crashes this machine's Python. No model is fitted in this file at
all. The model names below ('lightgbm', 'rf', 'dnn', 'svm') are dictionary keys
and list members, never an estimator.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
for p in (REPO / 'src', REPO / 'tests', REPO / 'tests' / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from kirby.find_best_hybrid import SearchResult                    # noqa: E402
from experiments._shared import get_best_for_downstream            # noqa: E402
from experiments import decided_grid                               # noqa: E402


def _row(score, budget=100, model='rf'):
    """One stored configuration, as a search files it."""
    return {'score_mean': score, 'budget': budget, 'blueprint': f'bp-{model}-{budget}'}


def _search(best_by_model=None, best_by_model_budget=None, best_by_budget=None,
            metric_name='rmse', dataset_name='herg_ki'):
    """A SearchResult carrying only the stored-best dictionaries this reads."""
    return SearchResult(
        best_by_model=dict(best_by_model or {}),
        best_by_dimension={},
        performance_matrix={},
        baselines={},
        all_results=[],
        metric_name=metric_name,
        lower_is_better=True,
        best_by_budget=dict(best_by_budget or {}),
        best_by_model_budget=dict(best_by_model_budget or {}),
        dataset_name=dataset_name,
    )


# ===========================================================================
# 1. get_best_for_downstream
# ===========================================================================
class TestNoCrossModelAnswer:

    def test_absent_model_raises_and_names_dataset_model_and_models_held(self):
        # rmse, so lower is better: svm's 0.41 is the best row in the search.
        search = _search(
            dataset_name='chembl_qsar_mpro',
            best_by_model={'svm': _row(0.41, model='svm'),
                           'rf': _row(0.52, model='rf')},
            best_by_model_budget={'svm': {100: _row(0.41, model='svm')},
                                  'rf': {100: _row(0.52, model='rf')}})
        with pytest.raises(ValueError) as exc:
            get_best_for_downstream(search, 'dnn')
        message = str(exc.value)
        assert 'chembl_qsar_mpro' in message
        assert "'dnn'" in message
        assert 'rf' in message and 'svm' in message

    def test_absent_model_raises_when_a_budget_is_asked_for(self):
        # best_by_budget is model-agnostic: it used to answer this call with
        # whichever model owned the best row at budget 100.
        search = _search(
            best_by_model={'rf': _row(0.52, model='rf')},
            best_by_model_budget={'rf': {100: _row(0.52, model='rf')}},
            best_by_budget={100: _row(0.41, model='svm')})
        with pytest.raises(ValueError) as exc:
            get_best_for_downstream(search, 'dnn', budget=100)
        assert "'dnn'" in str(exc.value)

    def test_present_model_with_no_finite_score_raises(self):
        search = _search(
            best_by_model={'dnn': _row(float('nan'), model='dnn'),
                           'rf': _row(0.52, model='rf')},
            best_by_model_budget={'dnn': {100: _row(None, model='dnn')},
                                  'rf': {100: _row(0.52, model='rf')}})
        with pytest.raises(ValueError) as exc:
            get_best_for_downstream(search, 'dnn')
        assert 'finite' in str(exc.value)

    def test_asked_for_model_still_answers_from_its_own_rows(self):
        search = _search(
            best_by_model={'dnn': _row(0.63, model='dnn'),
                           'rf': _row(0.52, model='rf')},
            best_by_model_budget={'dnn': {100: _row(0.63, budget=100, model='dnn'),
                                          250: _row(0.58, budget=250, model='dnn')},
                                  'rf': {100: _row(0.52, model='rf')}})
        # Exact (model, budget) match.
        assert get_best_for_downstream(search, 'dnn', budget=250)['blueprint'] \
            == 'bp-dnn-250'
        # Best across this model's budgets, lower rmse first, and never rf's
        # 0.52 even though 0.52 < 0.58.
        assert get_best_for_downstream(search, 'dnn')['blueprint'] == 'bp-dnn-250'

    def test_model_budget_absent_falls_back_to_that_models_own_entry(self):
        search = _search(best_by_model={'dnn': _row(0.63, model='dnn'),
                                        'rf': _row(0.52, model='rf')})
        assert get_best_for_downstream(search, 'dnn')['blueprint'] == 'bp-dnn-100'

    def test_search_holding_no_model_at_all_returns_none(self):
        # Nothing to mislabel, and callers read None as "no hybrid here".
        assert get_best_for_downstream(_search(), 'dnn') is None


# ===========================================================================
# 2. herg_ic50's augmentation representations
# ===========================================================================
class TestAugmentationFollowsRepListFrom:

    @staticmethod
    def _fake_load_data(asked):
        """A load_data that records the names asked for and returns zeros."""
        def load_data(dataset_name, rep_preset=None, rep_names=None):
            asked.append(list(rep_names or []))
            return {'reps': {r: np.zeros((6, 3)) for r in (rep_names or [])},
                    'labels': np.zeros(6), 'groups': np.arange(6),
                    'task_type': 'regression'}
        return load_data

    def test_herg_ic50_takes_herg_kis_augmentation_representations(self, monkeypatch):
        from experiments.noise import noise_helpers as NH
        asked = []
        monkeypatch.setattr(NH, 'load_data', self._fake_load_data(asked))

        data, rep_names = NH.load_noise_data('herg_ic50')

        herg_ki = NH.DATASET_REPS['herg_ki']
        assert rep_names == herg_ki['general']
        assert data['augmentations'] is not None, (
            'herg_ic50 searched with no augmentation representations')
        assert list(data['augmentations']) == herg_ki['augmentation']
        # Two calls: the general list, then the augmentation list.
        assert asked == [herg_ki['general'], herg_ki['augmentation']]

    def test_herg_ki_itself_is_unchanged(self, monkeypatch):
        from experiments.noise import noise_helpers as NH
        asked = []
        monkeypatch.setattr(NH, 'load_data', self._fake_load_data(asked))

        data, rep_names = NH.load_noise_data('herg_ki')

        herg_ki = NH.DATASET_REPS['herg_ki']
        assert rep_names == herg_ki['general']
        assert list(data['augmentations']) == herg_ki['augmentation']

    def test_a_dataset_with_no_augmentation_entry_still_gets_none(self, monkeypatch):
        from experiments.noise import noise_helpers as NH
        asked = []
        monkeypatch.setattr(NH, 'load_data', self._fake_load_data(asked))
        name = next(n for n, e in NH.DATASET_REPS.items()
                    if isinstance(e, dict) and e.get('general')
                    and not e.get('augmentation')
                    and n not in NH.REP_LIST_FROM)

        data, _ = NH.load_noise_data(name)

        assert data['augmentations'] is None


# ===========================================================================
# 3. The DNN on chembl_qsar_fxa and chembl_qsar_mpro
# ===========================================================================
class TestChemblQsarTargetsCarryTheDnn:

    JSON = REPO / 'tests' / 'experiments' / 'decided_grid.json'
    BUILDER = REPO / 'tests' / 'experiments' / 'build_decided_grid.py'

    @pytest.mark.parametrize('dataset', ['chembl_qsar_fxa', 'chembl_qsar_mpro',
                                         'chembl_qsar_d2'])
    def test_committed_grid_holds_the_dnn(self, dataset):
        # The general search only. decided_grid._knn_only_distance narrows every
        # distance search to knn alone (Adelaide, 2026-11-04), so no dataset's
        # distance search reads a network from this file.
        assert 'dnn' in decided_grid.decided_models(dataset, 'general')
        assert decided_grid.decided_models(dataset, 'general_distance') == ['knn']

    def test_the_other_decided_model_of_each_target_is_still_there(self):
        assert set(decided_grid.decided_models('chembl_qsar_fxa', 'general')) \
            == {'svm', 'lightgbm', 'dnn'}
        assert set(decided_grid.decided_models('chembl_qsar_mpro', 'general')) \
            == {'lightgbm', 'rf', 'dnn'}

    def test_the_generator_is_the_place_it_is_written(self):
        """A regeneration must not take it out again.

        build_decided_grid.py writes decided_grid.json, and its header says the
        JSON is not edited by hand, so the entry has to be in the generator.
        """
        source = self.BUILDER.read_text()
        assert 'CHEMBL_QSAR_MODELS' in source
        block = source.split('CHEMBL_QSAR_MODELS', 1)[1].split('}', 1)[0]
        assert "'fxa': ['svm', 'lightgbm', 'dnn']" in block
        assert "'mpro': ['lightgbm', 'rf', 'dnn']" in block

    def test_regenerating_keeps_the_dnn(self):
        """Run the generator where both its inputs are on this machine."""
        cuts = REPO / 'scratchpad' / 'precompute_cuts'
        if not (cuts / 'DECISIONS.md').exists() or not (cuts / 'stored_sets.json').exists():
            pytest.skip('DECISIONS.md / stored_sets.json are not in this checkout')
        sys.path.insert(0, str(REPO / 'tests' / 'experiments'))
        import build_decided_grid

        table = build_decided_grid.build()

        for target, expected in (('fxa', {'svm', 'lightgbm', 'dnn'}),
                                 ('mpro', {'lightgbm', 'rf', 'dnn'})):
            models = table[f'chembl_qsar_{target}']['general']['models']
            assert set(models) == expected
            dist = table[f'chembl_qsar_{target}']['general_distance']['models']
            assert 'dnn' in dist
        # And the file on disk already says the same, so nothing is pending.
        on_disk = json.loads(self.JSON.read_text())['datasets']
        assert set(on_disk['chembl_qsar_fxa']['general']['models']) \
            == set(table['chembl_qsar_fxa']['general']['models'])
