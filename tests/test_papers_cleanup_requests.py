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


def variant_example(tmp_path, methods=('random/remove',), definitions='all'):
    from experiments.noise.d_vs_dprime import make_row
    settings = variants(tmp_path, cliff_definitions=definitions,
                        results=[dict(method=m, condition='gaussian') for m in methods])
    path, key, folds, summary = example(tmp_path, settings)
    spec = json.loads(Path(settings['paper3']['variant_cleanups']).read_text())
    summary.update(models=['rf'], task_type='regression', metric='rmse', lower_is_better=True,
                   cliff_definitions_named=definitions, cliff_definitions_by_fold={'0': {'passes': {}}})
    fp = dict(second_run=spec, cutoff=None, input=summary['input_fingerprint'],
              layout=summary['result_layout'], condition='gaussian', models=summary['models'],
              model_inputs=summary['model_inputs'], n_folds=5, levels=summary['levels'])
    if definitions != ['n25_existing']:
        digest = key.rsplit('__', 1)[1]
        summary['n44_request_id'] = fp['n44_request_id'] = summary['input_fingerprint']['n44_request_id'] = digest
    records = path.parent / f"logd__gaussian__{summary['result_layout']}__second_run.folds.jsonl"
    records.write_text(''.join(json.dumps(dict(ckpt_key=[0, level, rep], fingerprint=fp,
                                               value={'rf': {'base': ['a']}})) + '\n'
                               for level, rep in summary['passes']))
    rows = []
    for level, rep in summary['passes']:
        summary['cliff_definitions_by_fold']['0']['passes'][f'level={level:g}|draw={rep}'] = dict(
            n_definitions=1, cliff_molecules={'a|b': 2}, refused={}, named_but_not_built=[])
        for method in methods:
            twins = ['', '__shuffled_twin']
            if not method.startswith('none/'):
                twins.append('__shuffled_scores_twin')
            for arm in ('', '|cliff=a|b|arm=cliff_exempt', '|cliff=a|b|arm=random_exempt'):
                for twin in twins:
                    rows.append(make_row(
                        dataset='logd', experiment=summary['experiment'], method=f'n44/{method}{twin}',
                        method_setting=f'dspace=own|share=0.1{arm}', similarity_setting='none',
                        model_input='rf:hybrid', model='rf', noise_condition='gaussian', level=level,
                        draw=rep, fold=0, metric='rmse', lower_is_better=True, score_D=1.,
                        score_Dprime=.75, score_clean=.5, all_Dprime={'rmse': .75}))
    write_rows(path, summary, rows)
    return settings, path, key, folds, summary, rows


def write_rows(path, summary, rows):
    check.score_file(path, summary).write_text(''.join(json.dumps(r) + '\n' for r in rows))
    summary['similarity']['rows_written_this_run'] = len(rows)


def test_variant_rejects_changed_methods_even_with_unchanged_cliff_definitions(tmp_path):
    settings, path, key, folds, summary, _ = variant_example(tmp_path)
    check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])
    variants(tmp_path, results=[dict(method='neighbor_residual/remove', condition='gaussian')])
    with pytest.raises(ValueError, match='stale cleanup request'):
        check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])
    new_key, = P.cleanup_requests('logd', settings)
    new_path = P.result_file(tmp_path, 'paper3', 'logd', new_key)
    path.parent.parent.rename(new_path.parent.parent)
    with pytest.raises(ValueError, match='n44 request ID'):
        check.validate_result(new_path, 'logd', new_key, folds, summary, options=settings['paper3'])
    summary['n44_request_id'] = summary['input_fingerprint']['n44_request_id'] = new_key.rsplit('__', 1)[1]
    with pytest.raises(ValueError, match='stale variant fold'):
        check.validate_result(new_path, 'logd', new_key, folds, summary, options=settings['paper3'])


@pytest.mark.parametrize('bad', [{}, {'fold': 2}, {'draw': 5}, {'noise_condition': 'uniform'},
                                {'method': 'n44/neighbor_residual/remove'}, {'model': 'svm'},
                                {'gain': -1}, {'score_Dprime': None}, {'dataset': 'herg'}])
def test_invalid_score_rows(tmp_path, bad):
    settings, path, key, folds, summary, rows = variant_example(tmp_path)
    rows[0] = dict(rows[0], **bad) if bad else {}
    write_rows(path, summary, rows)
    with pytest.raises(ValueError, match='invalid variant score'):
        check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])


@pytest.mark.parametrize('missing', ['plain', 'cliff_exempt', 'random_exempt', 'shuffled_twin',
                                     'shuffled_scores_twin', 'whole_method', 'wrong_definition'])
def test_missing_controls_or_method_even_with_matching_count(tmp_path, missing):
    settings, path, key, folds, summary, rows = variant_example(
        tmp_path, methods=('random/remove', 'none/winsorise'), definitions=['a|b'])
    if missing == 'plain':
        rows.pop(0)
    elif missing == 'whole_method':
        rows = [row for row in rows if 'none/' not in row['method']]
    elif missing == 'wrong_definition':
        for row in rows:
            row['method_setting'] = row['method_setting'].replace('a|b', 'other')
    else:
        rows = [row for row in rows if missing not in row['method_setting'] + row['method']]
    write_rows(path, summary, rows)
    with pytest.raises(ValueError, match='variant'):
        check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])


def test_undefined_scores_declined_cleanups_and_refused_definitions(tmp_path):
    settings, path, key, folds, summary, rows = variant_example(tmp_path, definitions=['a|b', 'other'])
    for detail in summary['cliff_definitions_by_fold']['0']['passes'].values():
        detail['refused'] = {'other': 'undefined'}
    for row in rows[:10]:
        row.update(score_Dprime=float('nan'), gain=float('nan'), all_Dprime={'rmse': float('nan')})
    rows[9].pop('all_Dprime')
    write_rows(path, summary, rows[:10] + rows[18:])
    check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])
    rows.pop(1)
    write_rows(path, summary, rows[:9] + rows[17:])
    with pytest.raises(ValueError, match='control'):
        check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])


def test_resumed_controls_and_changed_files(tmp_path, monkeypatch):
    settings, path, key, folds, summary, rows = variant_example(tmp_path, ('none/winsorise',))
    summary.update(units_resumed=4)
    write_rows(path, summary, rows[::2] + rows[1::2])
    summary['similarity'] = dict(rows_on_disk_at_start=len(rows), rows_written_this_run=0)
    scores = check.score_file(path, summary)
    records = scores.with_suffix('').with_suffix('.folds.jsonl')

    def validate():
        check.validate_result(path, 'logd', key, folds, summary, options=settings['paper3'])

    definitions = summary.pop('cliff_definitions_by_fold')
    with pytest.raises(ValueError, match='missing cliff definitions'):
        validate()
    summary['cliff_definitions_by_fold'] = definitions
    validate()
    with monkeypatch.context() as mp:
        mp.setattr(check, '_check_variant_rows', lambda *a: pytest.fail('unnecessary second scan'))
        validate()
    summary['similarity']['rows_on_disk_at_start'] += 1
    with pytest.raises(ValueError, match='score count'):
        validate()
    summary['similarity']['rows_on_disk_at_start'] -= 1
    original = scores.read_bytes()
    scores.write_bytes(original + b'{"partial":')
    with pytest.raises(ValueError, match='byte offset'):
        validate()
    assert scores.read_bytes() == original + b'{"partial":'
    scores.write_bytes(original)
    validate()
    records.write_bytes(records.read_bytes().replace(b'gaussian', b'wrong___'))
    with pytest.raises(ValueError, match='stale variant fold'):
        validate()
    records.unlink()
    with pytest.raises(ValueError, match='missing variant evidence'):
        validate()


def test_variant_restarts_preserve_names_counts_and_refusals(tmp_path):
    from experiments.noise import n44_detect_and_clean as n44

    def load(version='current'):
        return n44.n07.FoldCheckpoint(tmp_path, n44.EXP_ID, 'logd', 'synthetic',
                                     tag='cliff_definitions', fingerprint={'id': version})

    original = load()
    first = n44._restore_cliff_records(original, 0, set())
    first['context'] = dict(definition_scope='per_fold', n_molecules_in_the_context=30)
    original.put(['context', 0], first['context'])
    completed = set()
    for level, rep in [(0., 0), (1., 0), (1., 1)]:
        detail = dict(n_definitions=2, cliff_molecules={'first': 7, 'second': 2 + rep},
                      refused={'third': 'undefined'}, named_but_not_built=[], cost=3)
        n44._save_cliff_pass(original, first, 0, level, rep, detail)
        completed.add((level, rep))
        restored = n44._restore_cliff_records(load(), 0, completed)
        assert restored == first
        n44._save_cliff_pass(load(), restored, 0, level, rep, dict(detail, cost=4))
        assert restored == first
    with pytest.raises(ValueError, match='Changed cliff definitions'):
        n44._save_cliff_pass(load(), restored, 0, 1., 1, dict(detail, refused={}))
    assert n44._restore_cliff_records(load(), 0, completed) == first
    for checkpoint, fold, keys in [(load('changed'), 0, completed), (load(), 1, completed),
                                   (load(), 0, completed | {(1., 2)})]:
        with pytest.raises(ValueError, match='Missing saved cliff definitions'):
            n44._restore_cliff_records(checkpoint, fold, keys)
