"""Synthetic B10 scores, reaction components and search selections. No chemistry or model fits."""
from argparse import Namespace
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import reaction_comparison as cgr


def _settings(root, task):
    return dict(n_outer_folds=5, cache_dir=str(root / 'cache'), experiments_search='pruned',
                paper2=dict(cgr_screen=str(root / 'b10_views'),
                            cgr_representations={task: [cgr.MORGAN]}))


def _screen(root, task):
    from experiments.complexity.complexity_helpers import DATASET_REPS
    from experiments.decided_grid import decided_models

    screen = root / 'b10_views'
    (screen / task).mkdir(parents=True)
    original = list(DATASET_REPS[task]['general'])
    views = original + list(cgr.EXTRA)
    table = [f'## {task}', f'### {task}: linear CKA', '| | ' + ' | '.join(views) + ' |', '|---|']
    table.extend(f'| {v} |' + ' 0.50 |' * len(views) for v in views)
    (screen / 'summary.md').write_text('\n'.join(table))
    y = np.arange(20, dtype=np.float32)
    folds = [(np.flatnonzero(y % 5 != i), np.flatnonzero(y % 5 == i)) for i in range(5)]
    for model in decided_models(task, 'general'):
        for view in views:
            for plus in ((False,) if view == cgr.COUNTS else (False, True)):
                width = (30 if view == cgr.COUNTS else 3) + 30 * plus
                scores = [dict(fold=k, n_train=16, n_test=4, n_features=width, rmse=2.)
                          for k in range(5)]
                result = dict(dataset=task, view=view, model=model, plus_bond_changes=plus,
                              result_status='ok', metric='rmse', lower_is_better=True,
                              n_reactions=len(y), n_features_per_fold=[width] * 5,
                              folds=scores, mean=2., sd_over_folds=0.)
                path = cgr._file(screen, task, view, model, plus)
                path.write_text(json.dumps(result))
                np.save(path.with_suffix('.oof.npy'), y.astype(float) + 2.)
    return original, y, folds


def test_no_choice_or_only_a_summary_never_starts_a_comparison(tmp_path):
    task = cgr.TASKS[0]
    settings = _settings(tmp_path, task)
    assert 'cgr_screen' in cgr.hold(dict(n_outer_folds=5), task)
    assert 'cgr_representations' in cgr.hold(settings, cgr.TASKS[1])
    options = settings['paper2']['cgr_representations']
    options[task] += ['chemprop_cgr']
    assert 'inner split' in cgr.hold(settings, task)
    env = {cgr.VARIABLE: 'old'}
    cgr.command('python3', tmp_path, task, settings, env, 'result', verify_only=True)
    assert cgr.VARIABLE not in env
    with pytest.raises(ValueError, match='inner split'):
        cgr.command('python3', tmp_path, task, settings, env, 'result')
    options[task] = [cgr.MORGAN, 'cgr_torsion']
    directory = tmp_path / 'b10_views'
    directory.mkdir()
    (directory / 'summary.md').write_text(f'## {task}\n')
    assert 'Waiting for the reaction screen result' in cgr.hold(settings, task)


def test_b10_pairing_and_bond_count_width(tmp_path):
    task = cgr.TASKS[1]
    settings = _settings(tmp_path, task)
    settings['paper2']['cgr_representations'][task].append('cgr_atompair')
    _, y, folds = _screen(tmp_path, task)
    assert cgr.hold(settings, task) is None
    spec = cgr.request(settings, task)
    assert len(spec['groups']['without_cgr']) == 9 and len(spec['groups']['with_cgr']) == 11
    record = cgr.verified_screen(spec, y, folds)
    assert len(record['cgr_morgan_mean_cka']) == 16
    directory = tmp_path / 'b10_views'
    assert len(list((directory / task).glob('*.json'))) == 62
    file = cgr._file(directory, task, cgr.MORGAN, spec['models'][0], True)
    prediction = file.with_suffix('.oof.npy')
    np.save(prediction, y[::-1])
    with pytest.raises(ValueError, match='predictions differ'):
        cgr.verified_screen(spec, y, folds)
    saved = json.loads(file.read_text())
    saved['n_features_per_fold'][0] -= 1
    saved['folds'][0]['n_features'] -= 1
    file.write_text(json.dumps(saved))
    assert 'Incomplete' in cgr.hold(settings, task)


def test_two_new_searches_per_fold_and_only_complete_scores_can_resume(tmp_path, monkeypatch):
    from experiments import _checkpoint, _shared, opig_cgr_comparison as script
    from experiments.papers import additional_search, ledger, paper2, representation_cache

    task = cgr.TASKS[0]
    settings = _settings(tmp_path, task)
    original, y, folds = _screen(tmp_path, task)
    output = paper2.result_file(tmp_path, task, cgr.KEY)
    env = {'KIRBY_PAPERS_RUN': str(tmp_path), 'KIRBY_PAPERS_CLEAN_READ': '1',
           'KIRBY_CACHE_DIR': settings['cache_dir'],
           additional_search.REDUCED: json.dumps(dict(records={task: 'reduced-test'}))}
    assert cgr.KEY in paper2.scripts_for(task, 'reaction', settings)
    assert cgr.KEY not in paper2.scripts_for(cgr.TASKS[1], 'reaction', settings)
    assert additional_search.mode('paper2', cgr.KEY, task) == additional_search.REDUCED
    cmd, env, folder = paper2.command('python3', tmp_path, task, cgr.KEY, settings, env)
    assert cmd[-2:] == ['--output', str(output)] and folder == output.parent
    assert 'KIRBY_PAPERS_CLEAN_READ' not in env
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(ledger, 'read_settings', lambda root: settings)
    monkeypatch.setattr(representation_cache, 'check_complete', lambda *a: None)
    data = dict(dataset_name=task, labels=y, groups=np.arange(len(y)), task_type='regression',
                domain='reaction', reps={v: np.tile(y[:, None], (1, 3)) for v in original},
                rxn_smiles=[str(i) for i in range(len(y))],
                components=[dict(ligand=str(i)) for i in range(len(y))])
    monkeypatch.setattr(_shared, 'load_data', lambda *a, **kw: data)
    monkeypatch.setattr(script, 'nested_cv_outer_folds', lambda *a: folds)
    monkeypatch.setattr(script, 'get_model_factories',
                        lambda models, *a, **kw: {m: object for m in models})
    monkeypatch.setattr(script, 'fold_hybrid_scoring_kwargs', lambda *a, **kw: {})
    monkeypatch.setattr(script, '_fit_score', lambda *a: dict(rmse=1., r2=0., spearman=0.))
    seen = []

    def select(reps, labels, groups, *, train_idx, fold_i, cache_namespace, models, **kw):
        seen.append((fold_i, cache_namespace))
        assert np.array_equal(train_idx, folds[fold_i][0])
        onehot = reps['onehot_components']
        assert onehot.shape == (20, 16) and not onehot[folds[fold_i][1]].any()
        base = [dict(rep=v, score=1.) for v in list(reps)[:2]]
        view = next(iter(reps))
        hybrids = [dict(label=str(i), score_mean=1., budget=1, aug_condition='none',
                        blueprint=(view, i), feature_signature=((view, (i,)),)) for i in (0, 1)]
        return {m: dict(base_detail=dict(selected=base), hybrids=hybrids) for m in models}

    def build(train, held, y_train, bp, **kwargs):
        v, i = bp
        return train[v][:, [i]], held[v][:, [i]], {v: dict(selected_indices=np.asarray([i]))}

    monkeypatch.setattr(script, 'fold_standard_selection', select)
    monkeypatch.setattr(script, 'build_fold_hybrid', build)
    args = Namespace(datasets=task, n_folds=5, skip_hybrid=False, skip_correlation=False,
                     force_rerun=False, pruning_mode=None, output=str(output))
    script._papers_comparison(args)
    assert len(seen) == len(set(seen)) == 10
    script._papers_comparison(args)
    assert len(seen) == 10
    saved = Path(_checkpoint.sidecar_for(output))
    records = [json.loads(line) for line in saved.read_text().splitlines()]
    records[-1]['payload']['models'] = {}
    saved.write_text(''.join(json.dumps(r) + '\n' for r in records))
    script._papers_comparison(args)
    assert len(seen) == 11 and seen[-1] == seen[-2]
    obj = json.loads(output.read_text())
    paper2.validate(obj, task, cgr.KEY, settings)
    assert obj['reduced_search_id'] == 'reduced-test'
    group = obj['groups']['with_cgr']
    model = obj['request']['models'][0]
    one = group['per_fold'][0]['models'][model]['hybrids'][0]
    assert one['cgr_selected_alone'][cgr.MORGAN]['rmse'] == 1.
    one['cgr_selected_alone'].clear()
    with pytest.raises(ValueError, match='fold 0'):
        cgr.validate(obj, task, settings)
    path = cgr._file(tmp_path / 'b10_views', task, cgr.MORGAN, model, False)
    np.save(path.with_suffix('.oof.npy'), y[::-1])
    with pytest.raises(ValueError, match='different reaction comparison'):
        paper2.validate(json.loads(output.read_text()), task, cgr.KEY, settings)
