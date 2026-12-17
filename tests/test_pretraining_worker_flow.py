"""Exercise the pretraining unit, its stored inputs and its result without fitting a model."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / 'src'), str(HERE), str(HERE / 'experiments')]
import kirby.find_best_hybrid as fbh
from kirby import pretraining_targets as targets
from kirby.hybrid import apply_feature_selection
from experiments import decided_grid
from experiments.noise import noise_helpers
from experiments.papers import plan, pretraining, pretraining_features, pretraining_inputs as inputs, saved_search


def _settings(tmp_path, objective, monkeypatch):
    corpus = inputs.CORPUS[objective]
    molecule_file = tmp_path / f'{corpus}.smi'
    molecule_file.write_text(''.join(f'synthetic{i}\n' for i in range(12)))
    exclusion = tmp_path / 'exclude'
    from test_pretraining_inputs import synthetic_exclusions
    synthetic_exclusions(exclusion)
    record = dict(corpus=corpus, molecules_in_fixed_list=12, molecules_in_downloaded_file=13,
                  molecules_removed_by_exclusion=1, molecules_rdkit_could_not_read=0,
                  exclusion_list=str(exclusion), exclusion_sha256=inputs.digest(exclusion),
                  molecules_sha256=inputs.digest(molecule_file), source='synthetic',
                  excluded_tasks=list(plan.PRETRAINING_DATASETS), inchikeys_in_exclusion_list=1)
    if objective == 'chembl_activity':
        labels = Path(str(molecule_file) + '.pActivity')
        labels.write_text(''.join(f'{i}\n' for i in range(12)))
        record['activity_sha256'] = inputs.digest(labels)
    Path(str(molecule_file) + '.build.json').write_text(json.dumps(record))
    return dict(model='dnn', fractions_hidden=inputs.FRACTIONS, hidden_sizes=inputs.SIZES,
                molecule_lists={corpus: str(molecule_file)}, standardize_features=True,
                losses={objective: 'binary_cross_entropy' if objective == 'rdkit_functional_groups'
                        else 'mean_squared_error'},
                further_training=dict(batch_size=8, learning_rate=.01, patience=2))


@pytest.mark.parametrize('objective', sorted(pretraining.OBJECTIVES))
def test_pretraining_unit_restart(tmp_path, monkeypatch, objective):
    dataset = 'chembl_qsar_d2'
    pt = _settings(tmp_path, objective, monkeypatch)
    monkeypatch.setenv('KIRBY_CACHE_DIR', str(tmp_path / 'cache'))
    monkeypatch.setenv('KIRBY_NO_COLD_SEARCH', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    monkeypatch.setenv('KIRBY_SEARCH_PRUNING', 'none')
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', ','.join(plan.REPS_EXCLUDED_REPS))
    monkeypatch.setattr(plan, 'dataset_info', lambda ds: ('molecular', 'regression', 10))
    monkeypatch.setattr(decided_grid, 'decided_models', lambda *args: ['dnn'])
    monkeypatch.setitem(sys.modules, 'find_best_hybrid_molecular', SimpleNamespace(FACTORY_REPS=set()))
    data = dict(dataset_name=dataset, domain='molecular', task_type='regression',
                labels=np.arange(10.), groups=np.arange(10),
                reps={'synthetic': np.arange(110, dtype='f4').reshape(10, 11)})
    monkeypatch.setattr(noise_helpers, 'load_noise_data', lambda ds: (data, ['synthetic']))
    monkeypatch.setattr(fbh, 'get_model', lambda *a, **kw: object())
    monkeypatch.setattr(fbh, 'nested_cv_outer_folds',
                        lambda *a: [(np.arange(8), np.array([8, 9]))])
    bp = SimpleNamespace(reps=['synthetic'], budget=10, objective='predictive',
                         to_dict=lambda: dict(reps=['synthetic'], budget=10))
    def search(*args, **kw):
        np.testing.assert_array_equal(kw['train_idx'], np.arange(8))
        assert kw['downstream_model'] == 'dnn' and kw['fold_i'] == 0
        return SimpleNamespace(lower_is_better=True), dict(best_config={'blueprint': bp},
                                                           score_mean=.5, aug_condition='none')
    def select(reps, blueprint, **kw):
        assert blueprint is bp and len(kw['labels']) == 8
        info = dict(synthetic={'selected_indices': np.arange(10, 0, -1)})
        return apply_feature_selection(reps, info), info
    monkeypatch.setattr(saved_search, 'get_fold_best_search', search)
    monkeypatch.setattr(fbh, 'apply_blueprint', select)
    monkeypatch.setattr(pretraining_features, '_builder_hash', lambda: 'synthetic')
    monkeypatch.setattr(pretraining_features, '_build',
                        lambda names, name: np.arange(len(names)*11, dtype='f4').reshape(-1, 11))
    monkeypatch.setattr(targets, '_desc_functions',
                        lambda: [(name, None) for name in ('fr_a', 'fr_b', 'other', 'Ipc')])
    def compute(rows, names):
        shape = len(rows), len(names)
        return np.arange(np.prod(shape), dtype='f4').reshape(shape), np.zeros(len(rows), bool), np.zeros(shape, bool)
    monkeypatch.setattr(targets, '_compute_block', compute)
    calls = []
    expected_width = dict(hidden_features=10, chembl_activity=1, rdkit_descriptors=3,
                          rdkit_functional_groups=2)[objective]
    def fake_train(net, kind, matrix, target, train, held, *, fraction_hidden, **kw):
        if fraction_hidden:
            calls.append(fraction_hidden)
            assert isinstance(matrix, np.memmap) and matrix.shape == (12, 10)
            assert (net[0].in_features, net[-1].out_features) == (20, expected_width)
            assert len(train) == 11 and len(held) == 1
            if objective.startswith('rdkit_'):
                assert isinstance(target, np.memmap) and target.shape == (12, expected_width)
            elif objective == 'hidden_features':
                assert target is matrix and kind == objective
            else:
                assert target.shape == (12,)
        else:
            assert (net[0].in_features, net[-1].out_features) == (20, 1) and len(matrix) == 8
        # Check the real loss, output width and gradients. No optimizer step.
        import torch
        loss, n = pretraining.batch_loss(net, kind, matrix, target, train,
                                         fraction_hidden, np.random.default_rng(17))
        assert n > 0 and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        return dict(state_dict=net.state_dict(), best_holdout_loss=float(loss.item()), epochs_run=1,
                    seconds=.1, history=[dict(epoch=1, train_loss=float(loss.item()),
                                             holdout_loss=float(loss.item()))])
    monkeypatch.setattr(pretraining, 'train_network', fake_train)
    args = pretraining.build_parser().parse_args(
        [dataset, '--fold', '0', '--n-folds', '5', '--objective', objective,
         *inputs.arguments(pt, objective), '--output', str(tmp_path)])
    output = tmp_path / f'{dataset}__{objective}__f0.json'
    def run():
        pretraining.run(args)
        result = json.loads(output.read_text())
        inputs.validate_result(result, pt, dataset, objective, 0, 5, result_path=output)
        assert result['result_schema'] == pretraining.RESULT_SCHEMA
        assert result['target']['kind'] == pretraining.OBJECTIVES[objective]
        assert result['target']['width'] == result['output_width'] == expected_width
        assert result['n_features'] == 10 and result['metric'] == 'rmse'
        for outcome in result['per_fraction'].values():
            trained = outcome['trained_further']
            assert np.isfinite(trained['heldout_score'])
            assert len(trained['carried_parameters']) == (8 if expected_width == 1 else 6)
            assert len(trained['parameters_left_as_initialised']) == (0 if expected_width == 1 else 2)
        assert set(result['per_fraction']) == {f'{f:g}' for f in inputs.FRACTIONS}
        return result
    first = run()
    files = [Path(first['feature_choice'])]
    files.extend(Path(r['checkpoint']) for r in first['per_fraction'].values())
    # AppleDouble metadata on an external drive has the same suffix as the array.
    files.extend(p for p in (tmp_path / 'inputs').rglob('*')
                 if p.suffix in ('.npz', '.f32') and not p.name.startswith('._'))
    assert len(files) == 5 + int(objective.startswith('rdkit_'))
    saved = {p: (p.stat().st_mtime_ns, inputs.digest(p)) for p in files}
    def unexpected(*args, **kwargs):
        pytest.fail('Rebuilt already verified inputs')
    monkeypatch.setattr(pretraining_features, '_build', unexpected)
    monkeypatch.setattr(targets, '_compute_block', unexpected)
    second = run()
    assert calls == inputs.FRACTIONS
    assert second['pretraining_features_sha256'] == first['pretraining_features_sha256']
    assert {p: (p.stat().st_mtime_ns, inputs.digest(p)) for p in files} == saved
    def invalid(d, name=dataset, fold=0):
        with pytest.raises(ValueError):
            inputs.validate_result(d, pt, name, objective, fold, 5, result_path=output)
    invalid(second, name='qm9')
    invalid(second, fold=2)
    for change in (dict(metric='mae'), dict(search='pruned'), dict(search_space='fast'),
                   dict(search_pruning='calibrated'), dict(representations_left_out=''),
                   dict(blueprint_reps=['graph_kernel']), dict(result_schema='old'),
                   dict(seed=5), dict(n_features=0), dict(n_heldout=0), dict(target={}),
                   dict(per_fraction={**second['per_fraction'], '0.25': {}})):
        invalid(dict(second, **change))
    if objective == 'rdkit_descriptors':
        invalid(dict(second, chemberta_limitation=''))
    changed = copy.deepcopy(second)
    a, b = changed['per_fraction']['0.15'], changed['per_fraction']['0.3']
    a.update(checkpoint=b['checkpoint'], checkpoint_sha256=b['checkpoint_sha256'])
    invalid(changed)
    for change in (dict(heldout_score=float('nan')), dict(heldout_score=42.),
                   dict(carried_parameters=[]), dict(epochs_run=0)):
        changed = copy.deepcopy(second)
        changed['per_fraction']['0.6']['trained_further'].update(change)
        invalid(changed)
    files[1].write_bytes(b'broken')
    invalid(second)
