"""Check early results against an original Pruned fold that finished later."""
from copy import deepcopy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import augmentation, ledger, pruned_winners, training_views
from _papers_search_fixture import write_scores
from test_papers_paper2_inputs import early_run


def example(task, key, count=5):
    names = set(augmentation.views_for(task)['general'])
    learned = names.intersection(training_views.RULES)
    inputs = dict(views_sha256=dict.fromkeys(names - learned, '0' * 64),
                  splits=[dict(train_sha256='0' * 64, heldout_sha256='0' * 64) for _ in range(count)])
    inputs.update(labels_hash=13, groups_hash=17, labels_sha256='0' * 64, groups_sha256='0' * 64)
    widths = dict.fromkeys(names, 2048)
    if key == 's01':
        training = {name: dict(rule=training_views.RULES[name], features_sha256='1' * 64,
                               values_sha256='2' * 64) for name in learned}
        fold = dict(reps={k: dict(dim=n) for k, n in widths.items()}, training_views=training)
        result = dict(folds=[deepcopy(fold) for _ in range(count)])
    else:
        result = dict(_rep_dims=dict(per_rep=widths))
    target = result.setdefault('_meta', {}) if key == 'c01' else result
    result['input_fingerprint'] = dict(labels_hash=13, groups_hash=17)
    target['direct_inputs'] = inputs
    return result, inputs


@pytest.mark.parametrize('key', ['c01', 'c04', 's01'])
def test_independent_until_the_matching_fold_is_available(tmp_path, key):
    task = 'herg_ki'
    settings, current, searches = early_run(tmp_path, task)
    result, evidence = example(task, key)

    def check():
        training_views.check_saved_inputs(current, task, key, result, settings)

    check()
    # Other searches including both augmentation conditions have yet to finish.
    write_scores(tmp_path, task, 'pruned', 2, winners=True)
    searches['units']['search_f2']['status'] = 'ok'
    check()
    # The training-only hashes in a Pruned fold differ from the full task hashes.
    for field in ('labels_sha256', 'groups_sha256'):
        evidence[field] = '7' * 64
        with pytest.raises(ValueError, match='labels or groups.*fold 2'):
            check()
        evidence[field] = '0' * 64
    for field in ('labels_hash', 'groups_hash'):
        result['input_fingerprint'][field] += 1
        with pytest.raises(ValueError, match='labels or groups'):
            check()
        result['input_fingerprint'][field] -= 1
    for field in ('train_sha256', 'heldout_sha256'):
        evidence['splits'][2][field] = '9' * 64
        with pytest.raises(ValueError, match='samples.*fold 2'):
            check()
        evidence['splits'][2][field] = '0' * 64
    name = next(iter(evidence['views_sha256']))
    evidence['views_sha256'][name] = 'a' * 64
    with pytest.raises(ValueError, match='features.*fold 2'):
        check()
    evidence['views_sha256'][name] = '0' * 64
    if key == 's01':
        fold = result['folds'][2]
        original = deepcopy(fold)
        fold['training_views']['graph_kernel']['values_sha256'] = 'f' * 64
        with pytest.raises(ValueError, match='training features'):
            check()
        result['folds'][2] = original
    check()

    from experiments.papers.search_inputs import _paths
    _, path = _paths(settings, task, 'pruned', 2)
    before = json.loads(path.read_text())
    before['views_sha256'][name] = '1' * 64
    path.write_text(json.dumps(before))
    with pytest.raises(ValueError, match='different inputs'):
        check()


@pytest.mark.parametrize('key', ['c01', 'c04', 's01'])
@pytest.mark.parametrize('method', ['none', 'capped', 'uncapped'])
def test_finished_experiment_matches_an_unfinished_pruned_fold(tmp_path, monkeypatch, key, method):
    from experiments.papers import search_inputs

    task = 'herg_ki'
    settings, current, _ = early_run(tmp_path, task)
    result, evidence = example(task, key)
    monkeypatch.setattr(pruned_winners, 'bound_inputs', lambda *a, **kw: pytest.fail('unfinished'))
    write_scores(tmp_path, task, 'pruned', 2, method=method)
    _, path = search_inputs._paths(settings, task, 'pruned', 2, method)
    files = (current.path, tmp_path / ledger.SETTINGS_NAME, path)
    original = [p.read_bytes() for p in files]

    def check():
        training_views.check_saved_inputs(current, task, key, result, settings)

    check()
    for field in ('train_sha256', 'heldout_sha256'):
        evidence['splits'][2][field] = 'e' * 64
        with pytest.raises(ValueError, match='samples.*fold 2'):
            check()
        evidence['splits'][2][field] = '0' * 64
    for field in ('labels_sha256', 'groups_sha256'):
        evidence[field] = 'e' * 64
        with pytest.raises(ValueError, match='labels or groups.*fold 2'):
            check()
        evidence[field] = '0' * 64
    name = next(iter(evidence['views_sha256']))
    evidence['views_sha256'][name] = 'b' * 64
    with pytest.raises(ValueError, match='features.*fold 2'):
        check()
    evidence['views_sha256'][name] = '0' * 64
    check()
    assert [p.read_bytes() for p in files] == original


@pytest.mark.parametrize('key', ['c01', 'c04', 's01'])
def test_before_fitting_compare_published_inputs_only(tmp_path, monkeypatch, key):
    import numpy as np
    from experiments.papers import search_inputs

    task = 'herg_ki'
    settings, current, _ = early_run(tmp_path, task)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    labels = np.arange(30)
    folds = [(np.setdiff1d(labels, held), held) for held in np.array_split(labels, 5)]
    data = dict(labels=labels, groups=labels // 2)
    names = example(task, key)[1]['views_sha256']
    reps = {name: np.arange(60).reshape(30, 2) for name in names}
    expected = training_views.direct_inputs(reps, folds, data)
    before = current.path.read_bytes()
    check = training_views.experiment_inputs
    assert check(task, key, reps, folds, data) == expected
    write_scores(tmp_path, task, 'pruned', 3)
    _, path = search_inputs._paths(settings, task, 'pruned', 3)
    source = json.loads(path.read_text())
    for field in ('labels_sha256', 'groups_sha256'):
        source[field] = expected[field]
    source.update(expected['splits'][3])
    source['views_sha256'].update(expected['views_sha256'])
    source['widths'].update(dict.fromkeys(names, 2))
    path.write_text(json.dumps(source))
    saved = path.read_bytes()
    assert check(task, key, reps, folds, data) == expected
    with pytest.raises(ValueError, match=f'{task} {key} fold 3'):
        check(task, key, reps, [*folds[:3], folds[4], folds[3]], data)
    with pytest.raises(ValueError, match='labels or groups'):
        check(task, key, reps, folds, dict(data, labels=labels[::-1]))
    # A one-fold crash check uses fold zero alone.
    assert check(task, key, reps, folds[:1], data)['splits'] == expected['splits'][:1]
    assert saved == path.read_bytes() and current.path.read_bytes() == before


@pytest.mark.parametrize('key', ['c01', 'c04', 's01'])
def test_wrong_fold_cannot_move_an_experiment_checkpoint(tmp_path, monkeypatch, key):
    import numpy as np
    from experiments import _checkpoint
    from experiments.complexity import c01_rep_characterization as c01
    from experiments.complexity import c04_importance_as_metric as c04
    from experiments.similarity import s01_similarity_baseline as s01
    from experiments.papers import search_inputs

    task = 'herg_ki'
    settings, current, _ = early_run(tmp_path, task)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER2_TASK', task)
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_SEARCH_SPACE', 'full')
    labels = np.arange(60)
    data = dict(labels=labels, groups=labels // 2, dataset_name=task, domain='molecular',
                task_type='regression', reps=dict(ecfp4=labels[:, None]))
    write_scores(tmp_path, task, 'pruned', 0)
    _, path = search_inputs._paths(settings, task, 'pruned', 0)
    saved = json.loads(path.read_text())
    for field in ('labels', 'groups'):
        saved[field + '_sha256'] = search_inputs.digest(data[field])
    path.write_text(json.dumps(saved))
    original = path.read_bytes(), current.path.read_bytes()

    def unexpected(*a, **kw):
        pytest.fail('Opened a checkpoint before detecting the changed fold')

    monkeypatch.setattr(_checkpoint, 'experiment_checkpoint', unexpected)
    monkeypatch.setattr(c01, '_fit_checkpoint', unexpected)
    monkeypatch.setattr(c04, '_importance_checkpoint', unexpected)
    method = dict(c01=c01, c04=c04, s01=s01)[key]
    with pytest.raises(ValueError, match=f'training or held-out samples for {task} {key} fold 0'):
        method.run(data, dict(n_splits=5, importance_methods=['treeshap']), str(tmp_path),
                   task, force_rerun=True)
    assert (path.read_bytes(), current.path.read_bytes()) == original


def test_keep_measurements_separate_from_molecule_means(tmp_path, monkeypatch):
    task = 'herg_ic50'
    settings, current, searches = early_run(tmp_path, task)
    searches['units']['search_f0']['status'] = 'ok'
    monkeypatch.setattr(pruned_winners, 'bound_inputs', lambda *a, **kw: pytest.fail('molecule means'))
    for key in ('c01', 'c04', 's01'):
        result, evidence = example(task, key)
        training_views.check_saved_inputs(current, task, key, result, settings)
        for field in ('labels_hash', 'groups_hash', 'labels_sha256', 'groups_sha256'):
            value = evidence.pop(field)
            with pytest.raises(ValueError, match='labels or groups'):
                training_views.check_saved_inputs(current, task, key, result, settings)
            evidence[field] = value
        evidence['splits'].pop()
        with pytest.raises(ValueError, match='Incomplete feature'):
            training_views.check_saved_inputs(current, task, key, result, settings)


def test_one_fold_s01_check_without_completed_searches(tmp_path):
    task = 'herg_ki'
    settings, current, _ = early_run(tmp_path, task)
    settings['paper3_smoke'] = True
    result, evidence = example(task, 's01', 1)
    training_views.check_saved_inputs(current, task, 's01', result, settings)
    evidence['views_sha256']['unexpected'] = '1' * 64
    with pytest.raises(ValueError, match='Incomplete feature'):
        training_views.check_saved_inputs(current, task, 's01', result, settings)


@pytest.mark.parametrize('task', ['herg_ic50', 'herg_ki'])
@pytest.mark.parametrize('first,second', [
    ('c01', 'c04'), ('c01', 's01'), ('c04', 's01'),
    ('c04', 'c01'), ('s01', 'c01'), ('s01', 'c04')])
@pytest.mark.parametrize('smoke', [False, True])
def test_compare_finished_experiments_before_pruned(tmp_path, monkeypatch, task, first, second, smoke):
    from experiments.papers import audit, plan

    settings, current, _ = early_run(tmp_path, task)
    if smoke:
        settings['paper3_smoke'] = True
        (tmp_path / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    steps = {'c01': 'paper2', 'c04': 'paper2', 's01': 'paper3'}
    units = {key: dict(status='pending') for key in steps}
    for paper in set(steps.values()):
        current.row(task)['stages'].append(
            dict(name=paper, units={k: u for k, u in units.items() if steps[k] == paper}))

    def write(key, record):
        path = plan.result_file(tmp_path, steps[key], task, key)
        path = path.parent.with_name(key + '_example') / path.name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record))
        return path

    def matched(key):
        result, values = example(task, key, count=1 if smoke and key == 's01' else 5)
        if key == 's01':
            result['meta'] = {'dataset': task}
        else:
            result['dataset'] = task
        result['result_status'] = 'ok'
        result['input_fingerprint'].update(n_samples=50, n_splits=5)
        if key != 's01':
            learned = example(task, 's01')[0]['folds'][0]['training_views']
            fitted = [dict(training_views=deepcopy(learned),
                           training_view_widths=dict.fromkeys(learned, 2048)) for _ in range(5)]
            if key == 'c01':
                for name in learned:
                    result[name] = dict(profiles_by_fold=deepcopy(fitted))
            else:
                result['per_fold'] = fitted
        return result, values

    # The experiment readers validate the scores separately. Use only the
    # saved input records here to test the cross-check in the audit.
    def read(path, name, step, key):
        result = json.loads(path.read_text())
        training_views.check_saved_inputs(current, task, key, result, settings)
        return result

    monkeypatch.setattr(current, 'read_result', read)

    def check():
        return audit.checked_result(current, task, steps[second], second)

    result, _ = matched(second)
    units[second]['status'] = 'ok'
    write(second, result)
    assert check() == result
    original, _ = matched(first)
    path = write(first, original)
    units[first]['status'] = 'ok'
    assert check() == result
    fold = 0 if smoke and 's01' in (first, second) else 2
    for field in ('labels_sha256', 'groups_sha256', 'views_sha256', 'splits', 'features', 'width', 'n_samples'):
        changed, inputs = matched(first)
        if field == 'n_samples':
            changed['input_fingerprint']['n_samples'] += 1
        elif field == 'splits':
            inputs['splits'][fold]['heldout_sha256'] = '5' * 64
        elif field == 'views_sha256':
            inputs[field][next(iter(inputs[field]))] = '6' * 64
        elif field in ('features', 'width'):
            name = 'graph_kernel'
            fit = (changed[name]['profiles_by_fold'] if first == 'c01'
                   else changed['per_fold'] if first == 'c04' else changed['folds'])[fold]
            if field == 'features':
                fit['training_views'][name]['values_sha256'] = '7' * 64
            elif first == 's01':
                fit['reps'][name]['dim'] += 1
            else:
                fit['training_view_widths'][name] += 1
        else:
            inputs[field] = '8' * 64
        write(first, changed)
        with pytest.raises(ValueError, match=task + '.*' + second + '.*' + first):
            check()
        units[first]['status'] = 'running'
        assert check() == result
        units[first]['status'] = 'ok'
    path.write_text(json.dumps(original))
    assert check() == result


@pytest.fixture
def sharing(tmp_path, monkeypatch):
    import numpy as np
    from experiments.papers import main_augmentation as aug, search_inputs

    task = 'logd'
    settings, current, stage = early_run(tmp_path, task)
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    for key, value in ledger.settings_env(settings, 'pruned').items():
        monkeypatch.setenv(key, value)
    for method in ('none', 'capped', 'uncapped'):
        stage['units'][aug.key(1, method)] = dict(status='running')
    for step, keys in (('paper2', ('c01', 'c04')), ('paper3', ('s01',))):
        current.row(task)['stages'].append(dict(name=step, units={k: dict(status='running') for k in keys}))
    current.path.write_text(json.dumps(current.state))
    labels = np.arange(60)
    data = dict(labels=labels, groups=labels // 2,
                reps={k: np.arange(120).reshape(60, 2) for k in augmentation.views_for(task)['general']},
                augmentations={k: labels[:, None] for k in aug.donors(task)})
    folds = [(np.setdiff1d(labels, test), test) for test in np.array_split(labels, 5)]
    other = [folds[3], folds[1], folds[2], folds[0], folds[4]]

    def start(key, assignment=folds):
        if key in ('c01', 'c04', 's01'):
            return training_views.experiment_inputs(task, key, data['reps'], assignment, data)
        monkeypatch.setenv('KIRBY_CACHE_DIR', str(aug.cache(settings, 'pruned', key)))
        inputs = search_inputs.record(task, dict(data), *assignment[1], fold=1, n=5, seed=42,
                                      suffix=None, method=key)
        search_inputs.begin(tmp_path, inputs, outer_folds=assignment)
        return inputs

    return start, settings, current, data, folds, other


@pytest.mark.parametrize('first,second', [
    ('c01', 's01'), ('c04', 's01'), ('s01', 'c04'),
    ('c01', 'none'), ('c04', 'capped'), ('s01', 'uncapped'),
    ('none', 's01'), ('capped', 'c04'), ('uncapped', 'c01')])
def test_first_experiment_and_pruned_agree_before_fitting(sharing, first, second):
    from experiments.papers import main_augmentation as aug, search_inputs

    start, settings, current, data, folds, swapped = sharing
    state = current.path.read_bytes()
    start(first)
    record = current.root / 'experiment_inputs' / 'logd.json'
    original = record.read_bytes(), record.stat().st_mtime_ns
    # Both runs have exactly the same fold 1. Folds 0 and 3 differ.
    with pytest.raises(ValueError, match='training or held-out samples.*fold 0'):
        start(second, swapped)
    if second in ('none', *aug.METHODS):
        db, path = search_inputs._paths(settings, 'logd', 'pruned', 1, second)
        assert not db.exists() and not path.exists()
    expected = start(second)
    with pytest.raises(ValueError, match='training or held-out samples.*fold 0'):
        start(second, swapped)
    assert expected == start(second)
    assert original == (record.read_bytes(), record.stat().st_mtime_ns)
    assert state == current.path.read_bytes()


@pytest.mark.parametrize('field', ['labels', 'groups', 'reps'])
def test_experiments_do_not_share_different_inputs(sharing, field):
    start, _, current, data, _, _ = sharing
    start('s01')
    values = next(iter(data['reps'].values())) if field == 'reps' else data[field]
    values[0] += 1
    for key in ('c01', 'c04', 'none'):
        with pytest.raises(ValueError, match='labels or groups|fixed features'):
            start(key)
    values[0] -= 1
    start('none')
    record = current.root / 'experiment_inputs' / 'logd.json'
    content = json.loads(record.read_text())
    content['inputs']['splits'].pop()
    record.write_text(json.dumps(content))
    with pytest.raises(ValueError, match='saved inputs'):
        start('c04')
    with pytest.raises(ValueError, match='saved inputs'):
        start('none')


def test_one_fold_check_compares_only_the_first_fold(sharing):
    start, settings, current, _, folds, swapped = sharing
    settings['paper3_smoke'] = True
    (current.root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    one = start('s01', folds[:1])
    with pytest.raises(ValueError, match='training or held-out samples.*fold 0'):
        start('c04', swapped)
    start('none')
    full = start('c04')
    assert one['splits'] == full['splits'][:1]
    start('s01', folds[:1])
    # Never replace the full record with a shorter one.
    with pytest.raises(ValueError, match='training or held-out samples.*fold 3'):
        start('c04', [*folds[:3], folds[4], folds[3]])


def test_check_finished_result_from_before_the_new_input_file(sharing):
    from experiments.papers import plan

    start, settings, current, data, folds, swapped = sharing
    task = 'logd'
    old = training_views.direct_inputs(data['reps'], folds, data)
    file = plan.result_file(current.root, 'paper2', task, 'c01')
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(dict(dataset=task, result_status='ok', _meta=dict(direct_inputs=old))))
    current.stage_of(current.row(task), 'paper2')['units']['c01']['status'] = 'ok'
    current.path.write_text(json.dumps(current.state))
    for key in ('none', 'c04', 's01'):
        with pytest.raises(ValueError, match='training or held-out samples.*fold 0'):
            start(key, swapped)
    assert not (current.root / 'experiment_inputs').exists()
    start('none')
    assert start('s01') == old


@pytest.mark.parametrize('second', ['c04', 'capped'])
@pytest.mark.parametrize('same', [False, True])
def test_simultaneous_starts_compare_before_the_first_fit(sharing, second, same):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    start, _, current, data, folds, swapped = sharing
    barrier = Barrier(2, timeout=20)
    before = current.path.read_bytes()

    def run(key, assignment):
        barrier.wait()
        try:
            start(key, assignment)
        except ValueError as error:
            assert 'training or held-out samples' in str(error)
            return False
        return True

    with ThreadPoolExecutor(max_workers=2) as sessions:
        left = sessions.submit(run, 's01', folds)
        right = sessions.submit(run, second, folds if same else swapped)
        accepted = (left.result(), right.result())
    assert sum(accepted) == (2 if same else 1)
    selected = folds if accepted[0] else swapped
    assert current.path.read_bytes() == before
    assert start('c01', selected) == training_views.direct_inputs(data['reps'], selected, data)


def test_direct_input_symlink_is_never_followed(sharing, tmp_path):
    start, _, current, _, _, _ = sharing
    other = tmp_path / 'other'
    other.mkdir()
    (current.root / 'experiment_inputs').symlink_to(other, target_is_directory=True)
    for key in ('c04', 's01', 'none'):
        with pytest.raises(ValueError, match='Linked comparison path'):
            start(key)
    assert not list(other.iterdir())


def test_reading_finished_result_compares_before_any_search(sharing):
    start, settings, current, _, _, _ = sharing
    record = start('c04')
    result, evidence = example('logd', 's01')
    evidence.update(record)
    result['input_fingerprint'].update(labels_hash=record['labels_hash'], groups_hash=record['groups_hash'])
    training_views.check_saved_inputs(current, 'logd', 's01', result, settings)
    evidence['splits'][3]['heldout_sha256'] = '9' * 64
    with pytest.raises(ValueError, match='training or held-out samples.*fold 3'):
        training_views.check_saved_inputs(current, 'logd', 's01', result, settings)
