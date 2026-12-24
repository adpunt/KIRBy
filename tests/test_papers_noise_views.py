"""Small fold and restart checks for the Paper 3 noise calculations."""
import json

import numpy as np
import pytest

from experiments.noise import noise_views as nv
from experiments.papers import training_views as tv


class Features:
    def __init__(self, values):
        self.values = np.array(values)

    def vocabulary(self, train):
        return sorted(set(self.values[train]))

    def view(self, train, sample_indices=None):
        values = self.values if sample_indices is None else self.values[sample_indices]
        return np.asarray(values[:, None] == self.vocabulary(train), dtype='float32')


def test_fold_specific_sources_are_refit_after_averaging(monkeypatch):
    from experiments.noise.noise_helpers import molecule_mean_data
    from kirby.representations import molecular

    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'test')
    seen = []

    def table(values):
        seen.append(values)
        return Features(values)
    monkeypatch.setattr(molecular, 'graph_kernel_table', table)
    raw = np.full((4, 3), -1.)
    data = dict(reps={'graph_kernel': raw}, groups=np.arange(4), labels=np.arange(4.),
                task_type='regression', smiles=['A', 'B', 'A', 'C'])
    means = molecule_mean_data(data, replicate_groups=[0, 1, 0, 2])
    a, b = list(nv.fitted_folds(means, [(0, [0, 1], [2]), (1, [1, 2], [0])]))
    assert seen == [['A', 'B', 'C']]
    assert nv.feature_lists(a[3]['reps']) == {'graph_kernel': ['A', 'B']}
    assert nv.feature_lists(b[3]['reps']) == {'graph_kernel': ['B', 'C']}
    np.testing.assert_array_equal(a[3]['reps']['graph_kernel'][2], [0, 0])
    np.testing.assert_array_equal(b[3]['reps']['graph_kernel'][0], [0, 0])
    inner = tv.training_subset(a[3]['reps'], np.array([0, 1]))['graph_kernel']
    train, held = inner.kirby_training_split([1], [0])
    np.testing.assert_array_equal(train, [[1.]])
    np.testing.assert_array_equal(held, [[0.]])
    np.testing.assert_array_equal(data['reps']['graph_kernel'], raw)
    assert np.all(means['reps']['graph_kernel'] == -1)


def test_entropy_fitted_before_selection_and_data_unchanged(monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'test')
    inputs = tv.TrainingView('esm2_entropy_top20', Features(['A', 'B', 'B']), 'test', (3, 2))
    data = dict(reps={'esm2_entropy_top20': inputs})
    _, _, _, fitted = next(nv.fitted_folds(data, [(0, [1, 2], [0])]))
    np.testing.assert_array_equal(fitted['reps']['esm2_entropy_top20'], [[0], [1], [1]])
    assert nv.feature_lists(fitted['reps']) == {}
    assert data['reps']['esm2_entropy_top20'] is inputs
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert next(nv.fitted_folds(data, [(0, [1, 2], [0])]))[-1] is data


def test_diagnostic_uses_own_training_indices(monkeypatch):
    from kirby.utils.noisy_labels import core
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'test')
    graph = tv.TrainingView('graph_kernel', Features(['A', 'A', 'B', 'C']), 'test', (4, 3))
    x = nv.diagnostic_inputs(dict(reps={'graph_kernel': graph}))
    y = np.arange(4.)
    predict = []

    class Model:
        def fit(self, X, *_args, **kwargs):
            assert X.sum() == 2
        def predict(self, X):
            predict.append(X.sum())
            return np.ones(len(X))

    monkeypatch.setattr(core, 'make_model', lambda *_: Model())
    got = core.oof_predict(x, y, np.array([1, 1, 2, 2]), n_splits=2)
    np.testing.assert_array_equal(got, np.ones(4))
    assert sorted(x.widths) == [1, 2]
    assert predict == [0., 0.]


def test_feature_agreement_follows_names_across_changes():
    from experiments.noise import n47_noise_measurements as n47
    from experiments.noise import n16_importance_under_noise as n16
    names = {'0': {'graph_kernel': ['A', 'B']}, '1': {'graph_kernel': ['B', 'C']}}
    records = [dict(model='dnn', slot='hybrid', fold=i, level=0., draw=0,
                    features=[['graph_kernel', [0]]]) for i in (0, 1)]

    def result():
        return n47.feature_stability_summary(records, {'graph_kernel': 3},
                                             'gaussian', names)['dnn']['hybrid']
    assert result()['fold_jaccard_level0']['mean'] == 0.
    records[0]['features'][0][1] = [1]
    assert result()['fold_jaccard_level0']['mean'] == 1.
    assert result()['nogueira_absent'] == nv.DIFFERENT_FEATURES
    assert n16._stability([{1}, {0}], [{'fold': 0}, {'fold': 1}], 'graph_kernel',
                          3, names) == nv.DIFFERENT_FEATURES
    names['1'] = names['0']
    assert result()['nogueira_phi_level0'] == pytest.approx(-1.)
    records[0]['features'][0][1] = [0]
    assert result()['nogueira_phi_level0'] == pytest.approx(1.)


def test_old_noise_scores_are_rejected_before_an_append(monkeypatch, tmp_path):
    from experiments.noise import noise_identity
    from experiments.papers import additional_search
    monkeypatch.setenv('KIRBY_PAPERS_RUN', 'test')
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '0')
    ids = {'herg_ki': 'search'}
    monkeypatch.setenv(additional_search.REDUCED,
                       json.dumps(dict(datasets=list(ids), records=ids)))
    marker = noise_identity.worker_inputs()
    assert marker['noise_training_views']['graph_kernel'] == tv.RULES['graph_kernel']
    path = tmp_path / 'scores.jsonl'
    noise_identity.bind_scores(path, ids)
    noise_identity.check_ids(path, ids, inputs=marker)
    marker.pop('noise_training_views')
    with pytest.raises(ValueError, match='Stale'):
        noise_identity.check_ids(path, ids, inputs=marker)
