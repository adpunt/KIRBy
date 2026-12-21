"""Synthetic results from two different reduced searches, without a fit or data loader."""
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'src'), str(HERE.parent / 'src/noise_inject')]
from experiments.cliffs import cliff_sets, cliffs_helpers, hybrid_metric_scores as metrics
from experiments.papers import paper3_results, plan
from experiments.reduction_record import standard_grid


def dispatch(monkeypatch, root, ids):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(root))
    monkeypatch.delenv('KIRBY_PAPERS_EXTRA_SEARCH', raising=False)
    monkeypatch.setenv('KIRBY_REDUCED_SEARCH', json.dumps(dict(datasets=list(ids), records=ids)))


def test_metric_resume_refuses_different_or_missing_ids(tmp_path, monkeypatch):
    path = tmp_path / 'scores.jsonl'
    ids = {task: 'current' for task in plan.CHECKPOINT}
    dispatch(monkeypatch, tmp_path, ids)
    row = dict(dataset='logd', fold=0, hybrid='test', coefficient='cosine')
    metrics.append_rows(path, [row])
    assert metrics.read_done(path) == {metrics._row_key(row)}
    assert json.loads(path.read_text())['reduced_search_ids'] == ids
    dispatch(monkeypatch, tmp_path, dict(ids, qm9='changed'))
    before = path.read_bytes()
    with pytest.raises(ValueError, match='reduced search IDs'):
        metrics.append_rows(path, [row])
    assert path.read_bytes() == before
    path.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='reduced search IDs'):
        metrics.read_done(path)
    monkeypatch.delenv('KIRBY_PAPERS_RUN')
    assert metrics.read_done(path) == {metrics._row_key(row)}


def test_metric_validation_checks_counts_and_every_line(tmp_path, monkeypatch):
    from experiments.cliffs import settings as cliff
    from experiments.decided_grid import decided_models
    monkeypatch.setattr(cliff, 'read', lambda *a: {})
    monkeypatch.setattr(cliff, 'coefficients_for', lambda *a: ['cosine'])
    ids = {task: 'current' for task in plan.CHECKPOINT}
    dispatch(monkeypatch, tmp_path, ids)
    settings = dict(paper3_smoke=True, paper3=dict(metric_repetitions=1))
    path = tmp_path / 'scores.jsonl'
    for name in ids:
        models = [m for m in decided_models(name) if m != 'knn']
        hybrids = ['hybrid_bits', 'hybrid__distance1', 'hybrid__' + models[0],
                   *('hybrid_counts__' + m for m in models)]
        counts = tmp_path / f'{name}__counts.json'
        singles = ['ecfp4', *('base__' + model for model in models)]
        counts.write_text(json.dumps({'0': dict(hybrids=len(hybrids), single=len(singles)),
                                      'reduced_search_ids': ids}))
        common = dict(dataset=name, fold=0, hybrid='test', coefficient='cosine', n_features=5,
                      feature_kind='continuous', n_training_molecules=20, n_molecules=25,
                      comparison_inputs='a' * 64, metrics_that_raised=None)
        rows = [dict(common, noise_condition=None, noise_level=None, repetition=None, knn_rho=.1,
                     knn_neg_rmse=-.5, modi=.4, patterson=.5, cliff_auroc=.1, violation_neg=-1,
                     bedroc=.3, diag_ecfp_agreement=.2, n_cliffs=2)]
        rows.extend(dict(common, noise_condition=c, noise_level=1., repetition=0, comparison_inputs='a' * 64,
                         corrupted_molecules=5, noise_detect_defined=True, noise_detect_auroc=.8,
                         noise_recovery_defined=True, noise_recovery=.6) for c in ('gaussian', 'outliers'))
        metrics.append_rows(path, [dict(row, hybrid=h, provenance_single=h in singles, provenance_space=h,
                                        gap_comparison='>=', provenance_budget_features=25,
                                        provenance_downstream_model='knn' if h == 'hybrid__distance1' else None)
                                   for h in hybrids + singles for row in rows])

    def verify():
        paper3_results.validate_result(path, 'cross:hybrid_metric_scores', 'hybrid_metric_scores',
                                       None, settings, reduced_search_ids=ids)

    verify()
    saved = counts.read_text()
    counts.write_text(saved.replace('current', 'earlier'))
    with pytest.raises(ValueError, match='reduced search IDs'):
        verify()
    counts.write_text(saved)
    path.write_text(path.read_text().replace('current', 'earlier', 1))
    with pytest.raises(ValueError, match='reduced search IDs'):
        verify()


@pytest.mark.parametrize('key', ['error_by_cliff_status', 'cliff_aware_cleanup', 'definition_agreement'])
def test_summary_and_rows_must_agree_before_resume_or_replacement(tmp_path, key):
    from test_papers_cliff_settings_reuse import _choices
    choices = _choices()
    selected = tmp_path / 'choices.json'
    selected.write_text(json.dumps(choices))
    folder = tmp_path / key
    folder.mkdir()
    path = folder / 'toy.json'
    rows = folder / 'toy__rows.jsonl'
    ids = {'toy': 'current'}
    fp = dict(reduced_search_ids=ids)
    meta = dict(dataset='toy', gap_comparison='>=', definition_scopes_run=['per_fold'],
                n_rows=1, n_pair_comparisons=0, settings=dict(stored=choices))
    result = dict(meta=meta, input_fingerprint=fp)
    path.write_text(json.dumps(result))
    (folder / 'toy__pair_agreement.jsonl').write_text('')
    row = dict(dataset='toy', fold=0, definition_scope='per_fold')
    rows.write_text(json.dumps(dict(row, **fp)) + '\n')

    def verify():
        paper3_results.validate_result(path, 'toy', key, result,
                                       dict(paper3_smoke=True, paper3=dict(cliff_settings=str(selected))),
                                       reduced_search_ids=ids)

    verify()
    selected.write_text(json.dumps(dict(choices, pair_shares=[0.01])))
    with pytest.raises(ValueError, match='pair_shares'):
        verify()
    selected.write_text(json.dumps(choices))
    rows.write_text(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='reduced search IDs'):
        verify()
    with pytest.raises(ValueError, match='reduced search IDs'):
        cliffs_helpers._already_done(tmp_path, key, 'toy', fp, True)
    assert json.loads(rows.read_text()) == row
    result['input_fingerprint'] = {'reduced_search_ids': {'toy': 'earlier'}}
    path.write_text(json.dumps(result))
    with pytest.raises(ValueError, match='reduced search IDs'):
        cliffs_helpers._already_done(tmp_path, key, 'toy', fp, False)
    with pytest.raises(ValueError, match='reduced search IDs'):
        verify()


def test_cliff_arrays_are_bound_to_the_search_that_produced_them(tmp_path, monkeypatch):
    dispatch(monkeypatch, tmp_path, {'toy': 'first'})
    folder = tmp_path / 'cliff_sets'
    folder.mkdir()
    masks = cliff_sets.pack_masks({(0, 'per_fold'): {'x': [True, False]}})
    pairs = cliff_sets.pack_pairs({(0, 'per_fold'): {'x': (np.array([[0, 1]]), 1)}})
    np.savez(cliff_sets.mask_file(tmp_path, 'toy'), **masks)
    np.savez(cliff_sets.pair_file(tmp_path, 'toy'), **pairs)
    for load in (cliff_sets.load_masks, cliff_sets.load_pairs):
        assert '0|per_fold|x' in load(tmp_path, 'toy')
    dispatch(monkeypatch, tmp_path, {'toy': 'second'})
    for load in (cliff_sets.load_masks, cliff_sets.load_pairs):
        with pytest.raises(ValueError, match='reduced search IDs'):
            load(tmp_path, 'toy')


def test_metric_budget_restriction_keeps_the_standard_reduction_inputs(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.delenv('KIRBY_SEARCH_BUDGETS', raising=False)
    standard = standard_grid('logd')
    monkeypatch.setenv('KIRBY_SEARCH_BUDGETS', '10,25,50,100,250,500,1000')
    assert 2000 in standard['budgets'] and standard_grid('logd') == standard
