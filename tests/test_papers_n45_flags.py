"""Artificial N45 folds with N44's flagging method and no fitted models."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.noise import n45_detector_grading as n45, n45_flags, noise_identity


CONDITION = 'shift_only_p10'
TRAIN = np.array([4, 0, 9, 7, 1, 2, 6, 5, 3, 8])
HELD = np.array([11, 10, 12])
DAMAGED = np.isin(np.arange(len(TRAIN)), [0, 2, 3, 9])
FLAGGED = np.isin(np.arange(len(TRAIN)), [0, 3, 8])


def names(partner):
    return [f'two_learner_small_loss@other={partner}|share_kept={share:g}'
            for share in n45.n32.ITLM_ALPHAS]


@pytest.fixture
def artificial(monkeypatch, tmp_path):
    labels = np.arange(len(TRAIN) + len(HELD), dtype=float)
    data = dict(labels=labels, reps={'x': labels[:, None]}, groups=np.arange(len(labels)),
                replicate_groups=np.arange(len(labels)), task_type='regression')
    factories = {'first': object(), 'second': object()}
    state = SimpleNamespace(calls=[], fail=False, factories=factories,
                            args=(data, {}, tmp_path, 'artificial'))

    def exchange(x, y, groups, first, second, share):
        state.calls.append((first, second, share))
        if state.fail and share == n45.n32.ITLM_ALPHAS[0]:
            state.fail = False
            raise RuntimeError('interrupted exchange')
        if len(y) == len(TRAIN):
            np.testing.assert_array_equal(groups, TRAIN)
            np.testing.assert_array_equal(x[:, 0], TRAIN)
            flags = (FLAGGED, np.zeros_like(DAMAGED), np.ones_like(DAMAGED))
            mask = flags[list(n45.n32.ITLM_ALPHAS).index(share)]
        else:
            np.testing.assert_array_equal(y, np.r_[TRAIN, HELD])
            mask = np.isin(y, [0, 11, 12])
        return ~mask, {}, np.arange(len(y), dtype=float)

    def inputs(*args, train_idx, val_idx, **kwargs):
        return {'base_1': (labels[train_idx, None], labels[val_idx, None])}, {}, {}

    def ids(*args):
        return {'artificial': 'a' * 64}

    monkeypatch.delenv('KIRBY_PAPERS_RUN', raising=False)
    monkeypatch.setattr(noise_identity, 'expected_ids', ids)
    monkeypatch.setattr(n45, 'expected_ids', ids)
    monkeypatch.setattr(n45, 'get_domain_metric', lambda *a: ('rmse', None, True))
    monkeypatch.setattr(n45, 'input_fingerprint', lambda *a: {'n_samples': len(labels)})
    monkeypatch.setattr(n45, 'noise_outer_folds', lambda *a: ([(0, TRAIN, HELD)], 1))
    monkeypatch.setattr(n45.noise_views, 'fitted_folds', lambda *a: [(0, TRAIN, HELD, data)])
    monkeypatch.setattr(n45, 'decided_models', lambda *a: list(factories))
    monkeypatch.setattr(n45, 'get_model_factories', lambda *a, **kw: factories)
    monkeypatch.setattr(n45.nc, 'fit_takes_sample_weight', lambda *a: True)
    monkeypatch.setattr(n45, 'pass_configurations', lambda *a: (
        dict.fromkeys(factories, {'base': ['x']}), data['reps']))
    monkeypatch.setattr(n45, 'fold_model_inputs', inputs)
    monkeypatch.setattr(n45.n07, 'fold_similarity_spaces', lambda *a, **kw: ({}, {}, {}))
    monkeypatch.setattr(n45.n07, 'sweep_settings', lambda *a: [])
    monkeypatch.setattr(n45, 'MODEL_INPUTS', ('base_1',))
    monkeypatch.setattr(n45, 'decided_levels', lambda *a: (1.,))
    monkeypatch.setattr(n45, 'draws_for', lambda *a: (0,))
    monkeypatch.setattr(n45, 'noise_groups_for', lambda *a: (None, None))
    monkeypatch.setattr(n45, 'inject_condition', lambda *a, **kw: (labels[TRAIN] + DAMAGED, DAMAGED, {}))
    monkeypatch.setattr(n45, 'SCORE_DETECTORS', ())
    monkeypatch.setattr(n45, 'NEIGHBOUR_DETECTORS', ())
    monkeypatch.setattr(n45.n32, 'two_learner_exchange', exchange)
    monkeypatch.setattr(n45, 'oracle_rows', lambda *a, **kw: {'realised_precision': {}})
    monkeypatch.setattr(n45, 'ceiling_record', lambda *a: {'label_sd': 1.})
    state.run = lambda: n45._run_one_condition(*state.args, noise_condition=CONDITION)
    return state


def test_actual_flags_and_intersections_survive_saving(artificial, monkeypatch):
    def no_ranking(*args, **kwargs):
        pytest.fail('a flag list was used as a ranking')

    monkeypatch.setattr(n45, 'grade_scores', no_ranking)
    monkeypatch.setattr(n45.n44, 'flags_from', no_ranking)
    result = artificial.run()
    a, b = artificial.factories.values()
    assert artificial.calls == [(x, y, share) for x, y in ((a, b), (b, a))
                                for share in n45.n32.ITLM_ALPHAS]
    assert result['detectors']['flag'] == ['two_learner_small_loss']
    assert result['detectors']['flag_settings'] == {'first': names('second'), 'second': names('first')}
    assert result['folds']['0']['train_indices'] == TRAIN.tolist()
    path = Path(result['checkpoint']['units'])
    saved = json.loads(path.read_text().splitlines()[0])['value']
    np.testing.assert_array_equal(n45_flags.unpack(saved['flag_target_hex'], len(TRAIN)), DAMAGED)
    assert not saved['detection'] and not saved['not_graded']
    flags = saved['flag_detection']
    partial, empty, full = names('second')
    assert set(flags) == {partial, empty, full}
    assert flags[partial] == dict(
        flags_hex='9080', n_flagged=3, detection_n_training=10, detection_n_corrupted=4,
        n_damaged_flagged=2, flag_precision=2 / 3, flag_recall=0.5,
        chance_flag_precision=0.4, chance_flag_recall=0.3)
    assert TRAIN[n45_flags.unpack(flags[partial]['flags_hex'], len(TRAIN))].tolist() == [4, 7, 3]
    assert flags[empty]['n_flagged'] == flags[empty]['n_damaged_flagged'] == 0
    assert flags[empty]['flag_precision'] is None and flags[empty]['flag_precision_reason']
    assert flags[empty]['flag_recall'] == flags[empty]['chance_flag_recall'] == 0
    assert flags[full]['flag_recall'] == 1 and flags[full]['flag_precision'] == 0.4
    summary = result['summary']
    assert not summary['detection'] and not summary['detector_median_auroc']
    measures = summary['flag_detection']['1']['first:base_1']
    assert measures[partial]['flag_precision']['mean'] == 2 / 3
    assert measures[empty]['flag_precision']['n_folds'] == 0
    assert measures[empty]['flag_recall']['mean'] == 0
    artificial.calls.clear()
    assert artificial.run()['units_resumed'] == 2
    assert not artificial.calls


@pytest.mark.parametrize('damage', ['empty', 'training', 'method', 'precision', 'removed', 'count'])
def test_papers_verifier_reads_actual_flags_and_their_training_order(artificial, damage):
    from experiments.noise import detector_grades
    result = artificial.run()
    result['input_fingerprint'] = n45.input_fingerprint(*artificial.args[:2])
    path = Path(result['checkpoint']['units'])
    summary = path.with_name(f'artificial__{CONDITION}.json')
    assert detector_grades.grade_path(summary, result) == path
    assert detector_grades.saved_grades(summary, result) == set()
    item = json.loads(path.read_text().splitlines()[0])
    flags = item['value']['flag_detection']
    if damage == 'training':
        result['folds']['0']['train_indices'].reverse()
    elif damage == 'empty':
        flags.clear()
    elif damage == 'removed':
        del result['detectors']['flag']
    elif damage == 'method':
        del flags[result['detectors']['flag_settings']['first'].pop()]
    elif damage == 'precision':
        flags[names('second')[0]]['flag_precision'] = 0.
    else:
        flags[names('second')[1]]['n_damaged_flagged'] += 1
    with path.open('a') as stream:
        stream.write(json.dumps(item) + '\n')
    with pytest.raises(ValueError, match='(n45|detector|flag)'):
        detector_grades.saved_grades(summary, result)


def test_interrupted_exchange_retries_only_incomplete_fit(artificial):
    artificial.fail = True
    with pytest.raises(ValueError, match='missing or failed detector grade'):
        artificial.run()
    artificial.calls.clear()
    result = artificial.run()
    assert result['units_resumed'] == result['units_computed_this_run'] == 1
    assert artificial.calls == [(*artificial.factories.values(), share)
                                for share in n45.n32.ITLM_ALPHAS]


def test_rankings_and_method_flags_stay_separate(artificial, monkeypatch):
    monkeypatch.setattr(n45, 'SCORE_DETECTORS', ('random',))
    monkeypatch.setattr(n45.n44, 'detector_scores', lambda *a: np.arange(len(TRAIN), dtype=float))
    result = artificial.run()
    saved = json.loads(Path(result['checkpoint']['units']).read_text().splitlines()[0])['value']
    assert set(saved['detection']) == {'random'}
    assert set(saved['flag_detection']) == set(names('second'))
    assert set(saved['detection']['random']['precision_at_flag_share']) == {
        f'{share:g}' for share in n45.FLAG_SHARES}
    assert set(result['summary']['detector_median_auroc']) == {'random'}
    assert artificial.run()['units_resumed'] == 2


@pytest.mark.parametrize('damage', ['empty', 'missing_setting', 'mask', 'target', 'count',
                                    'precision', 'recall', 'chance', 'identity', 'ranking',
                                    'wrong_target', 'failed', 'padding'])
def test_inconsistent_saved_flags_cannot_complete_a_fit(artificial, damage):
    path = Path(artificial.run()['checkpoint']['units'])
    saved = json.loads(path.read_text().splitlines()[-1])
    value = saved['value']
    flags = value['flag_detection']
    key = names('first')[0]
    value['detection']['random'] = dict(detection_n_training=10, detection_n_corrupted=4)
    if damage == 'empty':
        flags.clear()
    elif damage == 'missing_setting':
        del flags[key]
    elif damage == 'mask':
        # Change two identities, preserving the number flagged and the overlap.
        flags[key]['flags_hex'] = '8840'
    elif damage == 'padding':
        flags[key]['flags_hex'] = '9081'
    elif damage == 'target':
        del value['flag_target_hex']
    elif damage == 'count':
        flags[key]['n_damaged_flagged'] = 1
    elif damage == 'identity':
        del value['flag_result_id']
    elif damage == 'ranking':
        value['detection'][key] = value['detection']['random']
    elif damage == 'wrong_target':
        value['detection']['random']['detection_n_corrupted'] = 5
    elif damage == 'failed':
        value['errors'][f'detector={n45.FLAG_METHOD}|own'] = {'first': 'interrupted'}
    else:
        metric = 'chance_flag_precision' if damage == 'chance' else 'flag_' + damage
        flags[key][metric] = 0.125
    with path.open('a') as stream:
        stream.write(json.dumps(saved) + '\n')
    artificial.calls.clear()
    result = artificial.run()
    assert result['units_resumed'] == result['units_computed_this_run'] == 1
    assert len(artificial.calls) == len(n45.n32.ITLM_ALPHAS)
    assert artificial.run()['units_resumed'] == 2


def test_reject_flags_from_a_different_training_order(artificial):
    result = artificial.run()
    saved = json.loads(Path(result['checkpoint']['units']).read_text().splitlines()[0])
    with pytest.raises(ValueError, match='different fit'):
        n45_flags.check_injected(saved['value'], CONDITION, saved['ckpt_key'],
                                 n45_flags.training_id(TRAIN[::-1]), len(TRAIN),
                                 result['detectors'])


def unit(artificial, **changes):
    values = dict(ds='artificial', condition=CONDITION, fold=0, level=1., draw=0,
                  model='first', mi='first:base_1', learner_factories=artificial.factories,
                  y0=TRAIN + DAMAGED, cmask=DAMAGED, g_tr=TRAIN, is_clf=False,
                  errors=n45.n42._Errors(), unavailable={})
    return n45._GradeUnit(**dict(values, **changes))


@pytest.mark.parametrize('case,reason', [
    ('one_model', n45.REASON_NO_SECOND),
    ('classification', n45.REASON_FLAG_CLASSIFICATION),
    ('level_zero', n45.REASON_LEVEL_0),
    ('none', n45.REASON_NONE_MOVED),
    ('every', n45.REASON_EVERY_LABEL),
    ('undefined', n45.REASON_EVERY_LABEL),
])
def test_explicit_reason_instead_of_fabricated_flags(artificial, case, reason):
    changes = {
        'one_model': dict(learner_factories={'first': object()}),
        'classification': dict(is_clf=True, condition='uniform'),
        'level_zero': dict(level=0., cmask=None),
        'none': dict(cmask=np.zeros_like(DAMAGED)),
        'every': dict(cmask=np.ones_like(DAMAGED)),
        'undefined': dict(condition='grouped_shifted', cmask=None),
    }
    u = unit(artificial, **changes[case])
    saved = n45.grade_unit(u, TRAIN[:, None], HELD[:, None], None,
                           sink=SimpleNamespace(n_written=0), y_clean=TRAIN, y_val=HELD,
                           metric=None, task_type='classification' if u.is_clf else 'regression')
    assert not artificial.calls and not saved['flag_detection']
    assert saved['not_graded'] == {n45.FLAG_METHOD: reason}
    assert ('flag_target_hex' in saved) == (case in ('none', 'every'))


@pytest.mark.parametrize('bad', ['scores', 'short', 'two_dimensions', 'duplicate', 'missing', 'other'])
def test_reject_invalid_or_partial_method_output(artificial, monkeypatch, bad):
    u = unit(artificial)
    actual = [(key, FLAGGED) for key in names('second')]
    if bad == 'duplicate':
        actual.append(actual[0])
    elif bad == 'missing':
        actual.pop()
    elif bad == 'other':
        actual[0] = (names('first')[0], FLAGGED)
    else:
        invalid = {'scores': FLAGGED.astype(float), 'short': FLAGGED[:-1],
                   'two_dimensions': FLAGGED[:, None]}
        actual[0] = (actual[0][0], invalid[bad])
    monkeypatch.setattr(n45.n44, 'flag_detectors', lambda sp: actual)
    with pytest.raises(ValueError, match='n45'):
        n45.all_scores(u, n45.n44._Space('own', TRAIN[:, None], None, u), None)


def test_score_subset_does_not_make_flags(artificial, monkeypatch):
    u = unit(artificial)
    monkeypatch.setattr(n45, 'SCORE_DETECTORS', ('random',))
    monkeypatch.setattr(n45.n44, 'detector_scores', lambda *a: DAMAGED.astype(float))
    scores, flags, reasons = n45.all_scores(
        u, n45.n44._Space('own', TRAIN[:, None], None, u), None, detectors=['random'])
    assert list(scores) == ['random']
    assert not artificial.calls and not flags and not reasons


def test_labels_as_delivered_keep_only_held_out_flags(artificial, monkeypatch, tmp_path):
    def curator(flag, text, molecules, note, scores, spaces, folds):
        assert spaces and all(list(scores[space]) == ['random'] for space in spaces)
        return {'checked': True}

    monkeypatch.setattr(n45, 'collect_ground_truths', lambda *a: ([], {}))
    monkeypatch.setattr(n45.n22, '_flag_for_rows', lambda data, ds: (
        data['labels'] % 3 == 0, None, 'artificial'))
    monkeypatch.setattr(n45, 'grade_curator_flag', curator)
    monkeypatch.setattr(n45, 'SCORE_DETECTORS', ('random',))
    monkeypatch.setattr(n45.n44, 'detector_scores', lambda sp, key: np.arange(len(sp.u.y0)))
    result = n45.run_real_noise(*artificial.args)
    assert result['curator_flag']['checked']
    assert {key for _, key in result['per_row_scores_keys'].values()} == {'random'}
    fold = result['per_fold']['0']
    assert fold['train_indices'] == TRAIN.tolist()
    assert fold['held_out_indices'] == HELD.tolist()
    n45_flags.check_held_out(fold, TRAIN, HELD, result['flag_settings'])
    assert not fold['flags_not_run']
    for model, other in [('first', 'second'), ('second', 'first')]:
        records = fold['held_out_flags'][f'base_1@{model}']
        assert records == {key: {'n_flagged': 2, 'flags_hex': 'a0'} for key in names(other)}
    artificial.calls.clear()
    assert n45.run_real_noise(*artificial.args)['per_fold']['0'] == fold
    assert not artificial.calls
    path = tmp_path / n45.EXP_ID / f'artificial__{n45.REAL_NOISE_SUFFIX}.folds.jsonl'
    checkpoint = json.loads(path.read_text().splitlines()[-1])
    checkpoint['value']['meta']['held_out_flags']['base_1@first'].pop(names('second')[0])
    with path.open('a') as stream:
        stream.write(json.dumps(checkpoint) + '\n')
    assert n45.run_real_noise(*artificial.args)['per_fold']['0'] == fold
    assert len(artificial.calls) == 2 * len(n45.n32.ITLM_ALPHAS)
