"""Synthetic fold, identity and restart checks for Paper 2 transfer."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments import opig_blueprint_transfer as exp
from experiments.papers import blueprint_pairs, ledger, transfer
from experiments.papers.search_inputs import digest
from kirby.find_best_hybrid import Blueprint


def settings(root, *pairs):
    return dict(open={'paper2': True}, paper2={'transfer_pairs': list(pairs)},
                n_outer_folds=5, cache_dir=str(root / 'cache'))


def test_only_explicit_directions_are_planned(tmp_path):
    assert not transfer.units({})
    assert not transfer.units({'paper2': {'transfer_pairs': None}})
    pairs = blueprint_pairs.read_pairs(blueprint_pairs.PAIR_FILE)
    choices = [list(pair) for pair in pairs]
    result = transfer.units(settings(tmp_path, *choices))
    assert len(result) == 105
    assert list(map(transfer.dependencies, result)) == pairs
    backwards = settings(tmp_path, ['logd', 'qm9'])
    unit, = transfer.units(backwards)
    assert transfer.dependencies(unit) == ('logd', 'qm9')
    assert 'Select the direction' in transfer.hold(tmp_path, settings(tmp_path), unit)
    assert transfer.command('python', tmp_path, unit)[-1] == unit
    for wrong in (['logd', '../caco2'], ['logd', 'ginkgo_hic'], ['logd', 'logd'], 'logd'):
        with pytest.raises(ValueError):
            transfer.units(settings(tmp_path, wrong))
    with pytest.raises(ValueError, match='Duplicate'):
        transfer.units(settings(tmp_path, choices[0], choices[0]))
    with pytest.raises(ValueError):
        transfer.result_file(tmp_path, 'opig_blueprint_transfer__logd__../herg_ki')


def test_missing_settings_and_equal_samples_stay_visible(tmp_path, monkeypatch):
    from experiments.papers import representation_cache

    other = settings(tmp_path, ['qm9_u0', 'logd'])
    assert 'own search' in transfer.hold(tmp_path, other, transfer.units(other)[0])
    cfg = settings(tmp_path, ['logd', 'herg_ki'])
    unit, = transfer.units(cfg)
    counts = {'logd': (15, 'a'), 'herg_ki': (15, 'b')}
    monkeypatch.setattr(representation_cache, '_requested_order', lambda folder: counts[folder.name])
    assert 'larger source' in transfer.hold(tmp_path, cfg, unit)
    counts['logd'] = counts['herg_ki']
    assert 'same samples' in transfer.hold(tmp_path, cfg, unit)
    counts['logd'] = 20, 'a'
    assert transfer.hold(tmp_path, cfg, unit) is None
    data = transfer._pair(tmp_path, cfg, unit)
    path = transfer.result_file(tmp_path, unit).with_suffix('.overlap.json')
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(order=data['order'], count=2)))
    assert '2 distinct target samples' in transfer.hold(tmp_path, cfg, unit)


def test_samples_respect_stereochemistry_and_both_antibody_sequences():
    chemicals = dict(domain='molecular', labels=np.arange(4),
                     smiles=['CCO', 'OCC', 'N[C@@H](C)C(=O)O', 'N[C@H](C)C(=O)O'])
    _, (a, b, c, d) = exp._papers_samples(chemicals)
    assert a == b and c != d
    antibodies = dict(domain='antibody', labels=np.arange(3),
                      heavy_seqs=['AAA', 'AAA', 'AAA'], light_seqs=['MQ', 'MG', 'MQ'])
    _, (a, b, c) = exp._papers_samples(antibodies)
    assert a == c and a != b
    antibodies['light_seqs'].pop()
    with pytest.raises(ValueError, match='Incomplete'):
        exp._papers_samples(antibodies)


def test_replay_uses_graph_labels_even_at_equal_width():
    from scipy.sparse import csr_matrix
    from kirby.representations.molecular import _GraphKernelTable
    from experiments.papers.training_views import TrainingView

    source = _GraphKernelTable(csr_matrix([[1, 1, 1]]), ('a', 'b', 'c'))
    target = _GraphKernelTable(csr_matrix([[2, 3, 4], [5, 6, 7]]), ('b', 'a', 'd'))
    def view(table):
        return TrainingView('graph_kernel', table, 'test', (len(table), 3))
    data = dict(reps={'graph_kernel': view(source).fit_split([0])}, labels=[1.])
    result = exp._papers_exact_views(data, {'graph_kernel': view(target).fit_split([0])},
                                     {'graph_kernel': 3})
    assert result['graph_kernel'].tolist() == [[3, 2, 0], [6, 5, 0]]
    with pytest.raises(ValueError, match='widths differ'):
        exp._papers_exact_views(data, {'other': np.ones((2, 4))}, {'other': 2})


def _simulate(root, monkeypatch):
    """Exercise real ranking, splitting, scaling, feature replay and metric code."""
    source, target = 'logd', 'herg_ki'
    cfg = settings(root, [source, target])
    unit, = transfer.units(cfg)
    request = dict(cache=str(root / 'cache_pruned'), folds=list(range(5)),
                   records={source: 'logd_record', target: 'herg_record'})
    contract = dict(source=source, target=target, views=['a', 'b'], unit=unit,
                    task_type='regression', metric='rmse', models=['svm', 'dnn'],
                    order={}, inputs={}, reduced_search_ids=dict(request['records']))
    tasks = {}
    for task, n in [(source, 15), (target, 10)]:
        y = np.arange(n, dtype=float)
        reps = {'a': np.stack((y ** 2, y), axis=1), 'b': np.stack((y, y + 2), axis=1)}
        groups = np.arange(n)
        folds = exp.nested_cv_outer_folds(reps, y, groups, 5, 42, 'regression')
        contract['inputs'][task] = dict(
            labels_sha256=digest(y), groups_sha256=digest(groups),
            folds=[dict(train_sha256=digest(train), heldout_sha256=digest(test), training_views={})
                   for train, test in folds])
        contract['order'][task] = [n, task]
        tasks[task] = dict(samples=[f'{task}{i}' for i in range(n)], dataset_name=task,
                           labels=y, groups=groups, domain='molecular', task_type='regression', reps=reps)
    calls = []
    def search(reps, y, groups, **kw):
        train = kw['train_idx']
        calls.append((kw['dataset_name'], kw['fold_i'], len(train)))
        assert kw['require_complete_search'] and kw['models'] == contract['models']
        assert list(reps) == contract['views']
        if kw['dataset_name'] == source:
            assert len(train) == len(y)
        else:
            assert digest(train) == contract['inputs'][target]['folds'][kw['fold_i']]['train_sha256']
        scores = {k: dict(svm=.3, dnn=.4) for k in reps}
        results = []
        for model in kw['models']:
            for budget in (10, 25, 50):
                bp = Blueprint(list(reps), 'performance_weighted', 'lightgbm_gain', budget,
                               metric='rmse', lower_is_better=True, augmentation_strategy='none')
                results.append(dict(blueprint=bp, budget=budget, model=model, score_mean=budget / 100))
        return {'none': SimpleNamespace(metric_name='rmse', lower_is_better=True, all_results=results,
                                        baselines=scores)}

    def build(train, test, labels, bp, **kwargs):
        assert len(labels) == len(kwargs['groups']) == len(train['a'])
        idx = np.array([0 if bp.budget < 50 else 1])
        return None, None, {'a': dict(selected_indices=idx)}

    class Model:
        def fit(self, x, y):
            assert len(y) == len(x) == 8

        def predict(self, x):
            return x[:, 0]

    monkeypatch.setattr(ledger, 'read_settings', lambda root: cfg)
    monkeypatch.setattr(transfer, '_inputs', lambda *args: (contract, request))
    monkeypatch.setattr(transfer, 'hold', lambda *args: None)
    monkeypatch.setattr(exp, 'papers_inputs', lambda root, contract, task: tasks[task])
    monkeypatch.setattr(exp, 'get_model_factories', lambda models, **kw: dict.fromkeys(models, Model))
    monkeypatch.setattr(exp, 'build_fold_hybrid', build)
    monkeypatch.setattr(exp, 'fold_searches', search)
    env = dict(KIRBY_PAPERS_RUN=str(root), KIRBY_SEARCH_SPACE='full', KIRBY_SEARCH_AUG='none',
               KIRBY_DATA_DIR=request['cache'], KIRBY_CACHE_DIR=request['cache'],
               KIRBY_SEARCH_PRUNING='none', KIRBY_TUNE='0', KIRBY_RESULT_DB='1',
               KIRBY_REDUCED_SEARCH=json.dumps(request))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return cfg, unit, tasks, contract, calls


def test_disallows_shared_samples_before_either_search(tmp_path, monkeypatch):
    cfg, unit, tasks, contract, calls = _simulate(tmp_path, monkeypatch)
    tasks['logd']['samples'][0] = tasks['herg_ki']['samples'][1]
    with pytest.raises(ValueError, match='distinct target samples'):
        transfer.main(['--run', str(tmp_path), '--unit', unit])
    assert not calls
    assert not transfer.result_file(tmp_path, unit).exists()


def test_complete_result_and_resume_after_interruption(tmp_path, monkeypatch):
    cfg, unit, tasks, contract, calls = _simulate(tmp_path, monkeypatch)
    path = transfer.result_file(tmp_path, unit)
    command = ['--run', str(tmp_path), '--unit', unit]
    saved = exp.papers_fold
    def interrupt(*args):
        if args[3] == 2:
            raise TimeoutError()
        return saved(*args)
    monkeypatch.setattr(exp, 'papers_fold', interrupt)
    with pytest.raises(TimeoutError):
        transfer.main(command)
    assert len(calls) == 3 and not path.exists()
    partial = path.with_suffix('.partial.json')
    previous = json.loads(partial.read_text())
    assert len(previous['folds']) == 2
    contract['reduced_search_ids']['herg_ki'] = 'other'
    with pytest.raises(ValueError, match='Changed'):
        transfer.main(command)
    contract['reduced_search_ids']['herg_ki'] = 'herg_record'
    monkeypatch.setattr(exp, 'papers_fold', saved)
    assert transfer.main(command) == 0
    assert calls == [('logd', 0, 15)] + [('herg_ki', i, 8) for i in range(5)]
    assert transfer.main(command) == 0 and len(calls) == 6
    result = json.loads(path.read_text())
    transfer.validate(result, tmp_path, cfg, unit)
    assert result['folds'][:2] == previous['folds']
    assert result['source_hybrids']['svm'][1]['blueprint']['budget'] == 50
    assert len(result['mean_scores']['svm']) == 8
    for corrupt in (lambda x: x['folds'].pop(),
                    lambda x: x['mean_scores']['dnn'].update(native_1=-1.),
                    lambda x: x['folds'][0]['models']['svm']['held_out'].pop('exact_2'),
                    lambda x: x['folds'][0]['models']['dnn']['held_out']['native_1'].update(score=1e6),
                    lambda x: x['labels'].reverse(),
                    lambda x: x['source_hybrids']['svm'][0]['features'][0][1].append(999),
                    lambda x: x['samples']['logd'].__setitem__(0, x['samples']['herg_ki'][0])):
        changed = json.loads(path.read_text())
        corrupt(changed)
        changed.pop('sha256')
        changed['sha256'] = transfer._digest(changed)
        with pytest.raises(ValueError):
            transfer.validate(changed, tmp_path, cfg, unit)
