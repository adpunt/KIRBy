"""Synthetic selections for the n44 ledger units. No datasets or fits."""
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import check_noise as check
from experiments.papers import plan as P


def cutoff(**changes):
    selected = dict(fold=3, conditions=['gaussian', 'uniform', 'grouped_flip', 'grouped_shifted'],
                    levels=[.25], cleanups=['remove'])
    return {'paper3': {'cutoff_sweep': dict(selected, **changes)}}


def variants(tmp_path, **changes):
    path = tmp_path / 'selected.json'
    spec = dict(cliff_definitions='all', results=[dict(method='random/remove')])
    path.write_text(json.dumps(dict(spec, **changes)))
    return {'paper3': {'variant_cleanups': str(path)}}


@pytest.mark.parametrize('ds,conditions', [('logd', ['gaussian', 'grouped_shifted']),
                                           ('herg', ['uniform', 'grouped_flip'])])
def test_global_conditions_match_experiment_and_output(ds, conditions, monkeypatch, tmp_path):
    from experiments.noise import n44_detect_and_clean as n44
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n44')
    monkeypatch.delenv('KIRBY_N44_SECOND_RUN', raising=False)
    settings = cutoff()
    request = P.cleanup_cutoff(ds, settings)
    assert request['conditions'] == conditions
    assert len(settings['paper3']['cutoff_sweep']['conditions']) == 4
    task = dict(task_type=P.dataset_info(ds)[1])
    assert n44.cutoff_sweep(task, ds, **request) == request
    monkeypatch.setenv('KIRBY_N44_CUTOFF_SWEEP', json.dumps(request))
    dest = Path(n44.sweep_output(tmp_path / 'noise'))
    units = P.cleanup_requests(ds, settings)
    assert [v[1] for v in units.values()] == conditions
    for key in units:
        assert P.result_file(tmp_path, 'paper3', ds, key).parent.parent == dest


def test_no_unit_for_another_task_or_smoke_fold():
    assert not P.cleanup_requests('herg', cutoff(conditions=['gaussian']))
    assert not P.cleanup_requests('logd', cutoff(conditions=['uniform']))
    assert not P.cleanup_requests('qm9_mu', cutoff())
    assert not P.cleanup_requests('logd', dict(cutoff(), paper3_smoke=True))
    assert P.cleanup_requests('logd', dict(cutoff(fold=0), paper3_smoke=True))


@pytest.mark.parametrize('bad', [
    dict(fold=5), dict(fold=-1), dict(fold=False), dict(fold=1.5), dict(fold='0'),
    dict(conditions=[]), dict(conditions=['gaussian', 'bad']), dict(conditions='uniform'),
    dict(cleanups=['rounds_delete']), dict(cleanups=['remove', 'bad']),
    dict(conditions=['uniform'], cleanups=['rewrite']), dict(extra=True), dict(levels=[]),
    dict(levels=[None]), dict(levels=[-1]), dict(levels=[float('nan')]), dict(levels=[False]),
    dict(levels=[1.5]), dict(conditions=['censoring'], levels=[1]),
])
def test_unknown_or_impossible_cutoff_fails_before_planning(bad):
    with pytest.raises(ValueError):
        P.cleanup_requests('logd', cutoff(**bad))


def test_variant_applicability(tmp_path):
    settings = variants(tmp_path)
    for ds in ('logd', 'herg', 'tz_her2_binary', 'flab_expression_adams'):
        conditions = [v[1] for v in P.cleanup_requests(ds, settings).values()]
        assert conditions == [k.split('__')[1] for k in P._paper3_noise_units(ds, ('n44',))]
    settings = variants(tmp_path, results=[dict(method='none/winsorise')])
    assert not P.cleanup_requests('herg', settings)
    assert P.cleanup_requests('logd', settings)


@pytest.mark.parametrize('bad', [
    dict(cliff_definitions=[]), dict(cliff_definition='old'), dict(results=[]),
    dict(results=[dict(method='random/remove', dataset='unknown')]),
    dict(results=[dict(method='missing/remove')]), dict(results=[dict(method='random/bad')]),
    dict(results=[dict(method='none/remove')]), dict(results=[dict(method='random/remove', typo=2)]),
    dict(results=[dict(method='random/remove', condition='unknown')]),
    dict(results=[dict(method='random/remove', condition='grouped_flip', dataset='tz_her2_binary')]),
    dict(results=[dict(method='random/remove', condition='grouped_shifted', dataset='flab_expression_adams')]),
    dict(results=[dict(method='random/remove', condition='uniform', dataset='logd')]),
])
def test_invalid_variant_is_not_silently_lost(tmp_path, bad):
    with pytest.raises(ValueError):
        P.cleanup_requests('logd', variants(tmp_path, **bad))


def example(tmp_path, settings):
    key, = P.cleanup_requests('logd', settings)
    path = P.result_file(tmp_path, 'paper3', 'logd', key)
    path.parent.mkdir(parents=True)
    cut = P.cleanup_cutoff('logd', settings)
    folds = [cut['fold']] if cut else [0]
    summary = dict(experiment=path.parent.name, result_layout='layout' + check.LAYOUT_SUFFIX,
                   result_status='ok', input_fingerprint=dict(only_folds=folds, labels_hash=51,
                       groups_hash=11, n_splits=5, n_samples=6000),
                   n_folds=5, folds_run=folds, levels=cut['levels'] if cut else [0., 1.],
                   noise_condition='gaussian', draws_per_nonzero_level=3,
                   cliff_definitions_named=None if cut else 'all', cutoff_sweep=cut,
                   model_inputs=['hybrid'], similarity={'rows_written_this_run': 1})
    summary['passes'] = sorted(check.expected_passes(summary))
    check.score_file(path, summary).write_text('{}\n')
    return path, key, folds, summary


def test_cutoff_rejects_stale_selection_or_fold(tmp_path):
    settings = cutoff(conditions=['gaussian', 'uniform'])
    path, key, folds, summary = example(tmp_path, settings)
    check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])
    with pytest.raises(ValueError, match='wrong cleanup request'):
        check.validate_result(path, 'logd', key, [0], summary, options=settings['paper3'])
    with pytest.raises(ValueError, match='stale cleanup request'):
        check.validate_result(path, 'logd', key, folds, summary, options=cutoff(fold=1)['paper3'])


def test_variant_rejects_changed_methods_even_with_unchanged_cliff_definitions(tmp_path):
    settings = variants(tmp_path, results=[dict(method='random/remove', condition='gaussian')])
    path, key, folds, summary = example(tmp_path, settings)
    spec = json.loads(Path(settings['paper3']['variant_cleanups']).read_text())
    fp = dict(second_run=spec, cutoff=None, input=summary['input_fingerprint'],
              layout=summary['result_layout'], condition='gaussian')
    records = path.parent / f"logd__gaussian__{summary['result_layout']}__second_run.folds.jsonl"
    records.write_text(''.join(json.dumps(dict(ckpt_key=[0, level, rep], fingerprint=fp)) + '\n'
                               for level, rep in summary['passes']))
    check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])
    variants(tmp_path, results=[dict(method='neighbor_residual/remove', condition='gaussian')])
    with pytest.raises(ValueError, match='stale cleanup request'):
        check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])
    new_key, = P.cleanup_requests('logd', settings)
    new_path = P.result_file(tmp_path, 'paper3', 'logd', new_key)
    path.parent.parent.rename(new_path.parent.parent)
    with pytest.raises(ValueError, match='stale variant fold'):
        check.validate_result(new_path, 'logd', new_key, folds, summary, options=settings['paper3'])
