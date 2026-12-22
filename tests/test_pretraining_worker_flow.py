"""Exercise pretraining, restart and matched task fits on synthetic inputs."""
import copy
import hashlib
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
from experiments.papers import (plan, pretraining, pretraining_artifacts as artifacts,
                                pretraining_features, pretraining_inputs as inputs, saved_search)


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


def _synthetic_fold(tmp_path, monkeypatch, objective, compare, *, budget=10):
    dataset = 'chembl_qsar_d2'
    pt = _settings(tmp_path, objective, monkeypatch)
    if compare:
        assert set(inputs.FINE_TUNING_RATES) == {0.001, 0.0001}
        assert inputs.FINE_TUNING_BATCH_SIZE == 256
        pt['further_training'] = dict(learning_rates=list(inputs.FINE_TUNING_RATES),
                                      batch_size=inputs.FINE_TUNING_BATCH_SIZE, patience=20,
                                      frozen_layers=0, compare_from_scratch=True)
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
    bp = SimpleNamespace(reps=['synthetic'], budget=budget, objective='predictive',
                         to_dict=lambda: dict(reps=['synthetic'], budget=budget))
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
    return dataset, data, pt


def test_only_hidden_binary_and_continuous_entries_contribute_to_one_mse(monkeypatch):
    import torch

    features = np.array([[0., 2., 9.], [1., 7., 1.]], dtype='f4')
    hidden = np.array([[True, True, False], [True, False, False]])
    predicted = torch.tensor([[1., 4., 40.], [-2., 80., 90.]], requires_grad=True)
    # The three hidden entries have squared errors of 1, 4 and 9.
    monkeypatch.setattr(pretraining, 'batch_input', lambda *args: (features, features, hidden))
    loss, count = pretraining.batch_loss(lambda _: predicted, 'hidden_features',
                                        features, None, np.arange(2), 0.30, None)
    assert count == 3 and loss.item() == pytest.approx(14 / 3)
    loss.backward()
    np.testing.assert_allclose(predicted.grad.numpy()[~hidden], 0.)
    np.testing.assert_allclose(predicted.grad.numpy()[hidden], [2/3, 4/3, -2])


@pytest.mark.parametrize('constant', [False, True])
def test_validation_labels_cannot_change_the_task_scale(constant):
    groups = np.repeat(np.arange(10), 2)
    labels = np.ones(20, dtype='f4') if constant else np.arange(20, dtype='f4')
    scaled, train, validation, record = pretraining.task_labels(labels, groups)
    assert set(groups[train]).isdisjoint(groups[validation])
    assert record['mean'] == float(labels[train].mean())
    assert record['standard_deviation'] == float(labels[train].std())
    assert record['scale'] == (1.0 if constant else float(labels[train].std()))
    labels[validation] += 10000
    changed, _, _, other = pretraining.task_labels(labels, groups)
    assert record == other
    np.testing.assert_array_equal(scaled[train], changed[train])
    np.testing.assert_allclose(changed[validation] * record['scale'] + record['mean'],
                               labels[validation], rtol=1e-6)


@pytest.mark.parametrize('objective', sorted(pretraining.OBJECTIVES))
def test_task_fits_with_real_adam_and_approved_settings(tmp_path, monkeypatch, objective):
    """Run the same two learning rates through the real training and prediction code."""
    from experiments.papers.pretraining_ready import _score_lines
    dataset, data, pt = _synthetic_fold(tmp_path, monkeypatch, objective, True)
    # Repeated scaffolds make an accidental sample-wise split visible.
    groups = data['groups'] = np.array([13, 26, 41, 52, 13, 26, 41, 52, 85, 85])
    pt['further_training'] = inputs.defaults()['further_training']
    pt['losses'] = inputs.defaults()['losses']
    args = pretraining.build_parser().parse_args(
        [dataset, '--fold', '0', '--n-folds', '5', '--objective', objective,
         *inputs.arguments(pt, objective), '--output', str(tmp_path)])
    calls = []
    train_network = pretraining.train_network

    def record_fit(*args, **kwargs):
        calls.append((kwargs['fraction_hidden'], kwargs.get('learning_rate')))
        if not kwargs['fraction_hidden']:
            train, holdout = args[4:6]
            assert sorted([*train, *holdout]) == list(range(8))
            assert set(groups[train]).isdisjoint(groups[holdout])
            assert set(groups[8:]).isdisjoint(groups[np.r_[train, holdout]])
        return train_network(*args, **kwargs)

    monkeypatch.setattr(pretraining, 'train_network', record_fit)
    pretraining.run(args)
    output = tmp_path / f'{dataset}__{objective}__f0.json'
    result = json.loads(output.read_text())
    inputs.validate_result(result, pt, dataset, objective, 0, 5, result_path=output)
    report = '\n'.join(_score_lines(result))
    assert ('Before fine-tuning' in report) == (objective == 'chembl_activity')
    assert ('77,000,000 PubChem molecules' in report) == (objective == 'rdkit_descriptors')
    if objective == 'rdkit_descriptors':
        assert '12 ChEMBL and ZINC15 molecules' in report
    assert report.count('from scratch') == 2
    assert [f for f, _ in calls if f] == inputs.FRACTIONS
    assert {rate for f, rate in calls if not f} == {0.001, 0.0001}
    for rate in inputs.FINE_TUNING_RATES:
        assert calls.count((0., rate)) == 4
        key = f'{rate:g}'
        scratch = result['from_scratch_by_learning_rate'][key]
        for entry in result['per_fraction'].values():
            fit = entry['trained_further_by_learning_rate'][key]
            for score in (fit, scratch):
                assert len(score['history']) == score['epochs_run']
                assert min(row['holdout_loss'] for row in score['history']) == score['best_holdout_loss']
            assert f"{entry['fraction_hidden']:.0%} hidden {fit['heldout_score']} {result['metric']}" in report
            assert fit['early_stopping_split_sha256'] == scratch['early_stopping_split_sha256']
            assert fit['initial_weights_sha256'] != scratch['initial_weights_sha256']


@pytest.mark.parametrize('phase,invalid', [('training', float('nan')), ('holdout', float('inf'))])
def test_pretraining_stops_at_bad_batch_before_publishing_weights(tmp_path, monkeypatch, phase, invalid):
    import torch

    objective = 'chembl_activity'
    dataset, _, pt = _synthetic_fold(tmp_path, monkeypatch, objective, True)
    args = pretraining.build_parser().parse_args(
        [dataset, '--fold', '0', '--n-folds', '5', '--objective', objective,
         *inputs.arguments(pt, objective), '--output', str(tmp_path)])
    batches, scheduled = [], []

    def batch_loss(*args):
        # One training batch and one holdout batch per epoch in this fold.
        failed = len(batches) == (2 if phase == 'training' else 3)
        loss = torch.tensor(invalid if failed else 1., requires_grad=True)
        batches.append(loss)
        return loss, 1

    monkeypatch.setattr(pretraining, 'batch_loss', batch_loss)
    monkeypatch.setattr(torch.optim.lr_scheduler.ReduceLROnPlateau, 'step',
                        lambda self, loss: scheduled.append(loss))
    with pytest.raises(ValueError, match=f'fraction 0.15 nonfinite {phase} loss at epoch 2, batch 1'):
        pretraining.run(args)
    assert scheduled == [1.]
    assert batches[0].grad is not None and batches[-1].grad is None
    assert not list(tmp_path.rglob('fraction_*.pt'))
    assert not (tmp_path / f'{dataset}__{objective}__f0.json').exists()


@pytest.mark.parametrize('objective', sorted(pretraining.OBJECTIVES))
@pytest.mark.parametrize('compare', [False, True], ids=['standalone', 'both_rates'])
def test_pretraining_unit_restart(tmp_path, monkeypatch, objective, compare):
    # Both rates run on a shorter selection. No added features to fill the budget.
    budget = 25 if compare else 10
    dataset, data, pt = _synthetic_fold(tmp_path, monkeypatch, objective, compare, budget=budget)
    if compare:
        # Same name and shape, no proof of how the old features were built.
        old_list = [f'synthetic{i}' for i in range(12)]
        digest = pretraining_features._molecule_hash(old_list)
        earlier = tmp_path / 'cache' / 'reps' / digest[:16] / 'synthetic.npy'
        earlier.parent.mkdir(parents=True)
        np.save(earlier, np.full((12, 11), -1, dtype='f4'))
        previous_input = earlier.read_bytes()
    settings = pt['further_training']
    rates = settings['learning_rates'] if compare else [settings['learning_rate']]
    calls, further_calls, scratch_calls = [], [], []
    def weights(net):
        return {name: tensor.detach().contiguous().numpy().tobytes()
                for name, tensor in net.state_dict().items()}
    fresh = weights(pretraining.build_network(20, 1, inputs.SIZES))
    task_inputs = []
    heldout_inputs = []
    predict = pretraining.predict_in_batches
    def check_predict(net, matrix):
        assert matrix.shape == (2, 10)
        if not heldout_inputs:
            heldout_inputs.append(matrix.copy())
        np.testing.assert_array_equal(matrix, heldout_inputs[0])
        return predict(net, matrix)
    monkeypatch.setattr(pretraining, 'predict_in_batches', check_predict)
    labels = data['labels'][:8].astype('f4')
    def prediction_bias(rate, scratch):
        return rate * 1000 * (-1 if scratch else 1)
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
            assert kw['check_losses'] is compare
            assert net.training and all(p.grad is None or not p.grad.count_nonzero() for p in net.parameters())
            assert all(p.requires_grad for p in net.parameters())
            assert kw['patience'] == settings['patience'] and kw['batch_size'] == settings['batch_size']
            assert kind == pretraining.MEAN_SQUARED_ERROR
            scaled = (labels - labels[train].mean()) / labels[train].std()
            np.testing.assert_allclose(target, scaled)
            if not task_inputs:
                task_inputs.append((matrix.copy(), target.copy(), train.copy(), held.copy()))
            for actual, reference in zip((matrix, target, train, held), task_inputs[0]):
                np.testing.assert_array_equal(actual, reference)
            state = weights(net)
            scratch = state == fresh
            recorded = scratch_calls if scratch else further_calls
            recorded.append((kw['learning_rate'], state, train.tolist(), held.tolist()))
        # Check the real loss, output width and gradients. No optimizer step.
        import torch
        loss, n = pretraining.batch_loss(net, kind, matrix, target, train,
                                         fraction_hidden, np.random.default_rng(17))
        assert n > 0 and torch.isfinite(loss)
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        # Distinguish checkpoints and make an accidental continuation of the first fit visible.
        with torch.no_grad():
            if fraction_hidden:
                net[0].bias.fill_(fraction_hidden)
            else:
                net[0].bias.add_(1.)
                net[-1].weight.zero_()
                net[-1].bias.fill_(prediction_bias(kw['learning_rate'], scratch))
        # A constant validation loss reaches patience after the first improvement.
        epochs = 1 + (pretraining.EARLY_STOP_PATIENCE if fraction_hidden else settings['patience'])
        return dict(state_dict=net.state_dict(), best_holdout_loss=float(loss.item()), epochs_run=epochs,
                    seconds=.1, history=[dict(epoch=i, train_loss=float(loss.item()),
                                             holdout_loss=float(loss.item())) for i in range(1, epochs + 1)])
    monkeypatch.setattr(pretraining, 'train_network', fake_train)
    args = pretraining.build_parser().parse_args(
        [dataset, '--fold', '0', '--n-folds', '5', '--objective', objective,
         *inputs.arguments(pt, objective), '--output', str(tmp_path)])
    output = tmp_path / f'{dataset}__{objective}__f0.json'
    def check_fit(trained, call, *, scratch):
        rate, state, tr, ho = call
        assert trained['scored'] is True
        # Independent predictions distinguish both rates and both starting points.
        prediction = prediction_bias(rate, scratch) * labels[tr].std() + labels[tr].mean()
        expected = np.sqrt(np.mean((data['labels'][8:] - prediction)**2))
        assert trained['heldout_score'] == pytest.approx(expected)
        assert ('history' in trained) is compare
        if compare:
            assert trained['learning_rate'] == rate and trained['frozen_layers'] == 0
            assert trained['initial_weights_sha256'] == hashlib.sha256(b''.join(state.values())).hexdigest()
            assert trained['early_stopping_split_sha256'] == artifacts.fingerprint(
                dict(train=tr, holdout=ho))
    def run():
        import torch
        further_calls.clear()
        scratch_calls.clear()
        pretraining.run(args)
        result = json.loads(output.read_text())
        inputs.validate_result(result, pt, dataset, objective, 0, 5, result_path=output)
        assert result['result_schema'] == inputs.result_schema(args.training_options)
        assert result['training_options']['further_training'] == settings
        tr, ho = task_inputs[0][2:]
        assert result['task_label_scale'] == dict(
            fit_on='training_labels_only', n_training=len(tr), n_validation=len(ho),
            mean=float(labels[tr].mean()), standard_deviation=float(labels[tr].std()),
            scale=float(labels[tr].std()), early_stopping_split_sha256=artifacts.fingerprint(
                dict(train=tr.tolist(), holdout=ho.tolist())))
        assert result['target']['kind'] == pretraining.OBJECTIVES[objective]
        assert result['target']['width'] == result['output_width'] == expected_width
        assert result['n_features'] == 10 and result['metric'] == 'rmse'
        assert result['blueprint_budget'] == budget
        assert set(result['per_fraction']) == {f'{f:g}' for f in inputs.FRACTIONS}
        assert len(further_calls) == len(inputs.FRACTIONS) * len(rates)
        if compare:
            scratch = result['from_scratch_by_learning_rate']
            assert set(scratch) == {f'{rate:g}' for rate in rates}
            assert len(scratch_calls) == len(rates)
            assert {call[0] for call in scratch_calls} == set(rates)
            for call in scratch_calls:
                trained = scratch[f'{call[0]:g}']
                assert trained['carried_parameters'] == []
                assert trained['parameters_left_as_initialised'] == list(fresh)
                check_fit(trained, call, scratch=True)
        else:
            assert 'from_scratch_by_learning_rate' not in result and not scratch_calls
        for i, fraction in enumerate(inputs.FRACTIONS):
            outcome = result['per_fraction'][f'{fraction:g}']
            assert 'from_scratch_by_learning_rate' not in outcome
            assert outcome['no_further_training']['scored'] is (objective == 'chembl_activity')
            if compare:
                assert 'trained_further' not in outcome
                scores = outcome['trained_further_by_learning_rate']
                assert set(scores) == {f'{r:g}' for r in rates}
            else:
                assert 'trained_further_by_learning_rate' not in outcome
                scores = {f'{rates[0]:g}': outcome['trained_further']}
            calls_for_fraction = further_calls[i*len(rates):(i+1)*len(rates)]
            assert {call[0] for call in calls_for_fraction} == set(rates)
            initial, train, held = calls_for_fraction[0][1:]
            assert sorted(train + held) == list(range(8)) and train and held
            checkpoint = torch.load(outcome['checkpoint'], map_location='cpu', weights_only=True)
            assert checkpoint['fraction_hidden'] == fraction
            for call in calls_for_fraction:
                rate, state, tr, ho = call
                assert (state, tr, ho) == (initial, train, held)
                trained = scores[f'{rate:g}']
                check_fit(trained, call, scratch=False)
                assert len(trained['carried_parameters']) == (8 if expected_width == 1 else 6)
                assert len(trained['parameters_left_as_initialised']) == (0 if expected_width == 1 else 2)
                for name in trained['carried_parameters']:
                    assert state[name] == checkpoint['state_dict'][name].numpy().tobytes()
                for name in trained['parameters_left_as_initialised']:
                    assert state[name] == fresh[name]
        return result
    first = run()
    first_calls = list(further_calls)
    first_scratch = list(scratch_calls)
    files = [Path(first['feature_choice'])]
    files.extend(Path(r['checkpoint']) for r in first['per_fraction'].values())
    # AppleDouble metadata on an external drive has the same suffix as the array.
    files.extend(p for p in (tmp_path / 'inputs').rglob('*')
                 if p.suffix in ('.npz', '.f32') and not p.name.startswith('._'))
    assert len(files) == 5 + int(objective.startswith('rdkit_'))
    saved = {p: (p.stat().st_mtime_ns, inputs.digest(p)) for p in files}
    if compare:
        previous = dict(first, result_schema=inputs.PREVIOUS_FINE_TUNING_SCHEMA)
        with pytest.raises(ValueError, match='result_schema'):
            inputs.validate_result(previous, pt, dataset, objective, 0, 5, result_path=output)
        changed = dict(first, task_label_scale=dict(first['task_label_scale'],
                                                    early_stopping_split_sha256='0' * 64))
        with pytest.raises(ValueError, match='different splits'):
            inputs.validate_result(changed, pt, dataset, objective, 0, 5, result_path=output)
    unscaled = dict(first)
    unscaled.pop('task_label_scale')
    with pytest.raises(ValueError, match='training labels only'):
        inputs.validate_result(unscaled, pt, dataset, objective, 0, 5, result_path=output)
    old_bytes = json.dumps(previous if compare and objective == 'hidden_features' else unscaled).encode()
    output.write_bytes(old_bytes)
    def unexpected(*args, **kwargs):
        pytest.fail('Rebuilt already verified inputs')
    monkeypatch.setattr(pretraining_features, '_build', unexpected)
    monkeypatch.setattr(targets, '_compute_block', unexpected)
    second = run()
    if compare:
        assert earlier.read_bytes() == previous_input
    archive = output.with_suffix(f'.json.{hashlib.sha256(old_bytes).hexdigest()}.previous')
    assert archive.read_bytes() == old_bytes
    assert calls == inputs.FRACTIONS
    assert further_calls == first_calls
    assert scratch_calls == first_scratch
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
                   dict(seed=5), dict(n_features=0), dict(blueprint_budget=9), dict(n_heldout=0), dict(target={}),
                   dict(per_fraction={**second['per_fraction'], '0.25': {}})):
        invalid(dict(second, **change))
    if objective == 'rdkit_descriptors':
        invalid(dict(second, chemberta_limitation=''))
    changed = copy.deepcopy(second)
    a, b = changed['per_fraction']['0.15'], changed['per_fraction']['0.3']
    a.update(checkpoint=b['checkpoint'], checkpoint_sha256=b['checkpoint_sha256'])
    invalid(changed)
    if compare:
        for field, value in [('learning_rates', [rates[0]]), ('batch_size', 8), ('patience', 3),
                             ('frozen_layers', 1), ('compare_from_scratch', False)]:
            changed = copy.deepcopy(second)
            changed['training_options']['further_training'][field] = value
            invalid(changed)
        for rate in rates:
            key = f'{rate:g}'
            changed = copy.deepcopy(second)
            changed['from_scratch_by_learning_rate'].pop(key)
            invalid(changed)
            for field, value in [('carried_parameters', list(fresh)), ('parameters_left_as_initialised', []),
                                 ('heldout_score', float('nan'))]:
                changed = copy.deepcopy(second)
                changed['from_scratch_by_learning_rate'][key][field] = value
                invalid(changed)
            changed = copy.deepcopy(second)
            entry = changed['per_fraction']['0.6']
            entry['trained_further'] = entry['trained_further_by_learning_rate'].pop(key)
            invalid(changed)
            entry.pop('trained_further')
            invalid(changed)
            for field, value in [('learning_rate', 0.01), ('frozen_layers', 1), ('initial_weights_sha256', '0'*64),
                                 ('early_stopping_split_sha256', '0'*64)]:
                changed = copy.deepcopy(second)
                changed['per_fraction']['0.6']['trained_further_by_learning_rate'][key][field] = value
                invalid(changed)
                changed = copy.deepcopy(second)
                changed['from_scratch_by_learning_rate'][key][field] = value
                invalid(changed)
    for change in (dict(heldout_score=float('nan')), dict(heldout_score=42.),
                   dict(carried_parameters=[]), dict(epochs_run=0)):
        changed = copy.deepcopy(second)
        entry = changed['per_fraction']['0.6']
        if compare:
            entry['trained_further_by_learning_rate'][f'{rates[-1]:g}'].update(change)
        else:
            entry['trained_further'].update(change)
        invalid(changed)
    files[1].write_bytes(b'broken')
    invalid(second)
