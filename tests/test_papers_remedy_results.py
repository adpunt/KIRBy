"""Exercise shared-vector comparisons with synthetic fits and real result files."""
from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments import _checkpoint, _shared
from experiments.complexity import complexity_helpers
from experiments.papers import additional_search, paper2, remedy_results
from kirby.representations import molecular

engine = import_module('kirby.find_best_hybrid')


@pytest.fixture
def writer(monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(sys, 'path', sys.path.copy())
        patch.setenv('TOKENIZERS_PARALLELISM', 'false')
        module = import_module('experiments.opig_shared_vectors_remedy')
    return module


def _settings(ds, method):
    return {'paper2': {'partner_features': {ds: method}}}


def _case(writer, monkeypatch, path, ds='caco2', *, single=False, method='selected'):
    """Use the script's output, full fold count, models, views and named partners."""
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', ds)
    settings = _settings(ds, method)
    _, env, _ = paper2.command('python', path, ds, paper2.REMEDY, settings, {})
    monkeypatch.setenv(remedy_results.VARIABLE, env[remedy_results.VARIABLE])
    monkeypatch.setattr(additional_search, 'metadata', lambda name: {'reduced_search_id': 'synthetic'})
    monkeypatch.setattr(_shared, 'get_config', lambda x: {'n_splits': 5})
    monkeypatch.setattr(_shared, 'get_domain_metric', lambda x: ('rmse', None, True))
    index = np.arange(20)
    names = complexity_helpers.DATASET_REPS[ds]['general']
    target = 'top_torsion' if ds == 'logd' else 'graph_kernel'
    views = {name: (index + 1)[:, None].copy() for name in names}
    views[target] = np.column_stack([index // 2 + 1, np.ones_like(index)])

    def graph_table(smiles):
        assert len(smiles) == len(index)
        return SimpleNamespace(view=lambda tr: views[target].copy(),
                               vocabulary=lambda tr: [int(tr[0]), len(tr)])

    monkeypatch.setattr(molecular, 'graph_kernel_table', graph_table)
    data = dict(labels=index.astype(float), groups=index.copy(), domain='molecular',
                reps=views, smiles=['C' * (i + 1) for i in index], task_type='regression')
    monkeypatch.setattr(writer.census, 'cached_reps', lambda task: set(views))
    monkeypatch.setattr(_shared, 'load_data', lambda *a, **kw: data)
    checks = {name: dict(checked=True, matches=True, rows_checked=20, largest_difference=0.,
                         rows_that_differ=0) for name in names}
    monkeypatch.setattr(writer, 'cache_check', lambda *args, **kw: checks)
    folds = [(index[index % 5 != k], index[index % 5 == k]) for k in range(5)]
    monkeypatch.setattr(engine, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(engine, 'get_model', lambda *a, **kw: object())
    monkeypatch.setattr(_shared, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    called = []

    def selection(reps, *a, **kw):
        called.append((kw['fold_i'], kw['cache_namespace']))
        base = dict(selected=[dict(rep=name, score=.5) for name in (target, 'ecfp4')])
        choices = [dict(blueprint=SimpleNamespace(reps=[rep]), score_mean=.4,
                        budget=10, label=rep, aug_condition='none', allocation_method='equal',
                        importance_method='variance', rep_count=1, internal_evaluator='match')
                   for rep in (target, 'ecfp4')]
        return {m: dict(base_detail=base, hybrids=choices[:1] if single else choices,
                        hybrids_skipped_identical_features=[dict(label='same')] if single else [])
                for m in kw['models']}

    def build(train, held, labels, bp, **kw):
        name = bp.reps[0]
        return train[name][:, :1], held[name][:, :1], {name: {'selected_indices': [0]}}

    monkeypatch.setattr(_shared, 'fold_standard_selection', selection)
    monkeypatch.setattr(_shared, 'build_fold_hybrid', build)
    monkeypatch.setattr(engine, '_outer_fit_score', lambda *a, **kw: (.45, {}))
    out = path / 'opig_shared_vectors_remedy.json'
    monkeypatch.setattr(sys, 'argv', ['remedy', '--datasets', ds, '--output-dir', str(path),
                                     '--compare', 'A', 'C'])

    def run():
        writer.main()
        result = json.loads(out.read_text())
        paper2.validate(result, ds, paper2.REMEDY, settings)
        return result

    return SimpleNamespace(data=data, checks=checks, calls=called, run=run, out=out, folds=folds)


@pytest.mark.parametrize('ds', ['herg_ki', 'caco2', 'logd'])
def test_paired_fits_and_recovery(writer, monkeypatch, tmp_path, ds):
    case = _case(writer, monkeypatch, tmp_path, ds)
    result = case.run()
    assert len(result['rows']) == 16
    assert len(case.calls) == 10 and len(set(case.calls)) == 10
    assert case.run() == result and len(case.calls) == 10
    partial = Path(_checkpoint.sidecar_for(str(case.out)))
    lines = partial.read_text().splitlines()
    damaged = json.loads(lines[-1])
    record = _checkpoint.decode(damaged['payload'])
    record['models']['svm']['slots']['hybrid2']['heldout_score'] = None
    damaged['payload'] = _checkpoint.encode(record)
    with partial.open('a') as f:
        print(json.dumps(damaged), file=f)
    assert case.run() == result and case.calls[-1] == case.calls[9]
    assert len(case.calls) == 11
    case.folds[2][0][:] = case.folds[2][0][::-1]
    case.run()
    assert len(case.calls) == 13
    assert all(k == 2 and ns not in dict(case.calls[:10]).values() for k, ns in case.calls[-2:])
    case.data['reps']['ecfp4'][0, 0] = 300
    case.run()
    assert len(case.calls) == 23


def test_change_to_training_graph_features_repeats_only_that_fold(writer, monkeypatch, tmp_path):
    case = _case(writer, monkeypatch, tmp_path)
    case.run()
    previous = set(case.calls)
    original = molecular.graph_kernel_table

    def changed_table(smiles):
        table = original(smiles)
        vocab = table.vocabulary
        table.vocabulary = lambda tr: vocab(tr) + ([101] if 2 not in tr else [])
        return table

    monkeypatch.setattr(molecular, 'graph_kernel_table', changed_table)
    new = case.run()
    assert len(case.calls) == 12
    assert all(k == 2 and (k, ns) not in previous for k, ns in case.calls[-2:])
    assert case.run() == new and len(case.calls) == 12


def test_reject_partial_scores_wrong_pair_and_saved_summary(writer, monkeypatch, tmp_path):
    result = _case(writer, monkeypatch, tmp_path).run()
    for damage in (
            lambda d, f, m: d['per_dataset'][0].pop('molecular_keys_method'),
            lambda d, f, m: f.update(input_id='0' * 64),
            lambda d, f, m: m['slots']['hybrid2'].update(partner_indices_sha256='0' * 64),
            lambda d, f, m: d['per_dataset'][0]['choice']['partner_sets'].reverse(),
            lambda d, f, m: d['per_dataset'][0]['choice'].pop('still_tied_with_each_whole_set'),
            lambda d, f, m: d['per_dataset'][0]['choice'].pop('target_molecules_sharing_a_row'),
            lambda d, f, m: d['per_dataset'][0]['choice']['still_tied_with_each_whole_set'].update(
                {'ecfp4+smited': 2}),
            lambda d, f, m: d['per_dataset'][0]['cache_check']['smited'].update(matches=False),
            lambda d, f, m: d['rows'][0]['slot_fold_scores'].pop(),
            lambda d, f, m: d['per_fold'].pop(),
            lambda d, f, m: d['per_fold'].__setitem__(-1, deepcopy(d['per_fold'][0])),
            lambda d, f, m: f['models'].pop('svm'),
            lambda d, f, m: m['target_alone'].update(heldout_score=None),
            lambda d, f, m: m['slots']['base1'].update(error='fit failed'),
            lambda d, f, m: m['slots']['base2'].update(heldout_score=-1),
            lambda d, f, m: m['slots'].pop('hybrid2'),
            lambda d, f, m: m['slots']['hybrid1'].update(training_rows_score=float('nan')),
            lambda d, f, m: m['slots']['hybrid1']['ties']['built_hybrid'].update(n_tied_rows=-1),
            lambda d, f, m: m['slots']['hybrid1'].update(n_features=0)):
        broken = deepcopy(result)
        fold = broken['per_fold'][2]
        damage(broken, fold, fold['models']['dnn'])
        with pytest.raises(ValueError, match='partner comparison'):
            paper2.validate(broken, 'caco2', paper2.REMEDY, _settings('caco2', 'selected'))


def test_census_and_partner_comparison_agree_on_signed_zero(writer, monkeypatch, tmp_path):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    matrix = np.array([[0., 1.], [-0., 1.], [1., 2.]])
    check = writer.tie_stats(matrix)
    assert check['n_tied_rows'] == 2 and check['n_tied_groups'] == 1
    assert np.signbit(matrix[1, 0])


def test_one_distinct_hybrid_needs_evidence(writer, monkeypatch, tmp_path):
    result = _case(writer, monkeypatch, tmp_path, single=True).run()
    assert len(result['rows']) == 12
    result['per_fold'][1]['models']['svm']['hybrids_skipped_identical_features'] = []
    with pytest.raises(ValueError, match='selected views'):
        remedy_results.validate(result, 'caco2', 5, method='selected')


def test_failed_fit_never_saved(writer, monkeypatch, tmp_path):
    case = _case(writer, monkeypatch, tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(engine, '_outer_fit_score', lambda *a, **kw: (float('nan'), {}))
        with pytest.raises(ValueError, match='no finite score'):
            case.run()
    assert not case.out.exists()
    case.run()
    assert len(case.calls) == 11


def test_missing_view_or_unverified_partner_stops_before_fitting(writer, monkeypatch, tmp_path):
    case = _case(writer, monkeypatch, tmp_path)
    case.checks['smited'] = dict(checked=False, error='missing SMI-TED weights')
    with pytest.raises(RuntimeError, match='missing SMI-TED weights'):
        case.run()
    case.data['reps'].pop('grover')
    with pytest.raises(ValueError, match='grover'):
        case.run()
    assert not case.calls


@pytest.mark.parametrize('name', ['smited', 'mordred'])
def test_builders_use_the_same_sample_and_reject_nonfinite_views(writer, monkeypatch, name):
    calls = []
    values = np.arange(321, dtype=np.float32)[:, None]
    data = dict(smiles=list(map(str, range(len(values)))), reps={name: values})

    def build(smiles):
        calls.append(smiles)
        return values[list(map(int, smiles))]

    monkeypatch.setattr(molecular, 'create_' + name, build)
    check = writer.cache_check(data, [name], 150, compared=[name])[name]
    assert check['checked'] and check['matches'] and check['rows_checked'] == 150
    expected = range(321) if name == 'smited' else np.linspace(0, 320, 150).astype(int)
    assert calls == [list(map(str, expected))]
    values[0, 0] = np.nan
    assert not writer.cache_check(data, [name], 150, compared=[name])[name]['matches']
    assert not writer.cache_check(data, [name], 150)[name]['checked']


@pytest.mark.parametrize('method', ['all', 'selected'])
def test_retaining_original_measures_all_molecules_and_scores_only_test_fold(writer, monkeypatch, tmp_path, method):
    case = _case(writer, monkeypatch, tmp_path, method=method)
    result = case.run()
    measured = result['retaining_original']
    assert len(measured) == (4 if method == 'all' else 8)
    for pair in measured:
        assert len(pair['folds']) == 5
        for entry in pair['folds']:
            assert entry['held_out'] == 4 and entry['all_molecules'] == 20
            assert entry['original_features'] == 2
            assert entry['originally_identical'] == 20
            assert entry['still_identical'] == (20 if pair['source'] == 'hybrid1' else 0)
            assert entry['total_features'] == {'all': 4, 'hybrid1': 2, 'hybrid2': 3}[pair['source']]
    with pytest.raises(ValueError, match='partner features'):
        remedy_results.validate(result, 'caco2', 5, method='all' if method == 'selected' else 'selected')
    model = result['per_fold'][0]['models']['svm']
    fit = next(iter(model['retaining_original'].values()))
    fit['original_features'] -= 1
    result['retaining_original'] = remedy_results.paired_results(result['per_fold'])
    with pytest.raises(ValueError, match='partner comparison'):
        remedy_results.validate(result, 'caco2', 5, method=method)


def test_no_unrequested_partner_choice(tmp_path):
    for value in (None, '', 'default'):
        settings = _settings('caco2', value)
        assert 'partner features' in paper2.hold(settings, dict(dataset='caco2'), {}, paper2.REMEDY)
        with pytest.raises(ValueError, match='partner features'):
            paper2.command('python', tmp_path, 'caco2', paper2.REMEDY, settings, {})
