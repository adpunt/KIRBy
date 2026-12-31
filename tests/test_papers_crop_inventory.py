"""Short explicit requests for both registered Crop tasks, without a full enumeration."""
from copy import deepcopy
import json

import pytest

from test_papers_crop_sweep import DIRECT, VECTOR, QUANT, RF
from experiments.papers import crop_inventory as inventory, crop_models, crop_sweep, crop_views
from experiments.papers import ledger, model_sweep as sweep, plan, sweep_inventory, sweep_pairs


def view(name, width, **settings):
    return dict(name=name, settings=settings, width=width, seed=42)


def case(model, settings, **additions):
    return dict(model=model, settings=settings, seed=42, split='unique_sequence',
                preprocessing='training_mean_sd', partition=dict(split_seed=42, n_folds=5, fold=0),
                fit_limit_seconds=120, incompatible={}, additions=additions)


def direct():
    return dict(
        views=dict(observed=view('raw', 1), second=view('diff2', 2, boundary=0),
                   changes=view('changes', 5, window=5, boundary=0, ddof=0)),
        cases=dict(default=case('quant_386', dict(QUANT, n_estimators=2, quantile_divisor=8),
                                observed=['changes'], second=['observed']),
                   research=case('knn1_ed', dict(distance='squared_euclidean', tie='source_position'),
                                 observed=['changes'])),
        full_defaults=['default'], research_views=['changes'], additional_views=dict(research=['observed']),
        other_additions=[dict(case='default', base='observed', name='recovery', budget=2,
                              settings=dict(drop=.1, include_available=True))],
        source_fits=[])


def vector():
    return dict(views=dict(observed=view('raw', 46), stats=view('tsf_set', 21)),
                cases=dict(default=case('rf', dict(RF, n_estimators=2))), full_defaults=['default'],
                research_views=[], additional_views={}, other_additions=[], source_fits=[])


@pytest.mark.parametrize('split', ['unique_sequence', 'archive_train_unique_sequence'])
def test_independent_requirements_and_report(tmp_path, monkeypatch, capsys, split):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    source = tmp_path / 'source'
    settings = ledger.default_settings(tmp_path / 'cache', None)
    settings[sweep.STEP] = {}
    reviewed = dict(schema=sweep_inventory.REQUESTS, tasks={})
    for task, example in [(DIRECT, direct()), (VECTOR, vector())]:
        for fit in example['cases'].values():
            fit['split'] = split
        options, record = inventory.build(task, **example)
        reviewed['tasks'][task] = record
        settings[sweep.STEP][task] = options
    assert not any(settings['open'].values()) and settings['experiments_search'] is None
    path = tmp_path / 'requested.json'
    path.write_text(json.dumps(reviewed))
    schedule = dict(plan.sweep_rows(settings))
    ledger.PapersLedger(source).init(schedule, settings, pointer=False)
    capsys.readouterr()
    assert set(schedule) == {sweep.PREFIX+task for task in (DIRECT, VECTOR)}
    assert sweep_inventory.required(settings) == {DIRECT, VECTOR}
    _, _, saved = sweep_inventory._read(source, settings, {DIRECT, VECTOR}, path)
    results = {}
    for task, record in saved.items():
        units = sweep.units(task, settings)
        assert all(unit['split'] == split for unit in units.values())
        results[task] = units
        assert inventory.verify(task, record, settings, selection=True) == (
            (5, 3) if task == DIRECT else (2, 0))
        assert set(schedule[sweep.PREFIX+task]['stages'][0]['units']) == set(units)
        ledger.main(['--run', str(source), 'sweep-report', task])
        reported = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert {item['unit']: item['spec'] for item in reported} == units
    assert set(results[DIRECT]).isdisjoint(results[VECTOR])
    assert not ledger.CURRENT_PAPERS_FILE.exists()
    units = results[DIRECT]
    record = saved[DIRECT]
    pairs = sweep_pairs.pairs(units)
    assert len(pairs) == 4 and len(units) == 9
    before = deepcopy(settings)
    before[sweep.STEP][DIRECT]['fits'] = [f for f in before[sweep.STEP][DIRECT]['fits']
                                         if 'augmentation' not in f['configuration']]
    assert set(sweep.units(DIRECT, before)) == set(units) - pairs.keys()
    coverage = {}
    sweep_inventory.verify_task(DIRECT, record, units, coverage=coverage)
    deferred, available, waiting = coverage[DIRECT]
    assert not deferred and not waiting and len(available) == 1
    for key in pairs:
        incomplete = {k: spec for k, spec in units.items() if k != key}
        expected = 'other additions' if key in record['requested']['other_additions'] else 'whole additions'
        with pytest.raises(ValueError, match=expected):
            sweep_inventory.verify_task(DIRECT, record, incomplete)
    missing = {k: spec for k, spec in units.items() if spec['view'] != 'diff2'}
    with pytest.raises(ValueError, match='standalone'):
        sweep_inventory.verify_task(DIRECT, record, missing)


def test_archive_train_distinct_fit_keys_and_compatibility():
    from experiments.papers import crop_candidates, crop_classifiers, crop_data, crop_fit
    from test_papers_crop_sweep import TRAIN_CASES, fixtures
    from test_papers_crop_candidates import example

    cases = fixtures()
    for task in (DIRECT, VECTOR):
        requested = example(crop_data.TRAIN_SPLIT, 42)
        crop_candidates._validate(task, requested)
        previous, training = [], []
        for key, original in TRAIN_CASES.items():
            if cases[key][0] == task:
                training.append(cases[key][1])
                previous.append(cases[original][1])

        def planned(fits):
            return sweep.units(task, {sweep.STEP: {task: dict(fits=fits)}})

        earlier = planned(previous)
        new = planned(training)
        assert len(sweep_pairs.pairs(new)) == (2 if task == DIRECT else 0)
        assert all(spec['fold'] == 0 for spec in new.values())
        assert set(earlier).isdisjoint(new)
        assert all('training_sha256' not in spec['comparison'] for spec in earlier.values())
        assert all(spec['comparison']['training_sha256'] == crop_data.TRAIN_DIGEST for spec in new.values())
        assert planned(previous + training) == {**earlier, **new}
        assert len({crop_fit.view_identity(spec) for spec in (*earlier.values(), *new.values())}) == (
            len(earlier) + len(new))
        for field in ('fold', 'split_seed', 'n_folds'):
            changed = deepcopy(training)
            for fit in changed:
                fit['configuration']['partition'][field] += 1
            assert set(planned(changed)).isdisjoint(new)
        with pytest.raises(ValueError, match='preprocessing'):
            planned([dict(training[0], preprocessing='identity')])
    general = deepcopy(cases['archive_train_raw'][1])
    general['model'] = 'rocket_classifier'
    general['configuration']['model'] = dict(crop_classifiers.candidates('sequence'))['rocket_classifier']
    crop_sweep.specification(DIRECT, general)
    release = deepcopy(cases['historical'][1])
    release.update(split=crop_data.TRAIN_SPLIT, preprocessing='training_mean_sd')
    release['configuration']['partition'] = requested['partition']
    with pytest.raises(ValueError):
        crop_sweep.specification(DIRECT, release)


def test_pending_comparison_rejects_early_selection():
    example = direct()
    example['cases']['default']['additions']['second'] = None
    options, record = inventory.build(DIRECT, **example)
    st = {sweep.STEP: {DIRECT: options}}
    assert inventory.verify(DIRECT, record, st) == (5, 2)
    with pytest.raises(ValueError, match='waiting'):
        inventory.verify(DIRECT, record, st, selection=True)
    del example['cases']['default']['additions']['second']
    with pytest.raises(ValueError, match='narrow'):
        inventory.build(DIRECT, **example)


def test_prepare_isolated_files(tmp_path):
    path, out = tmp_path / 'explicit.json', tmp_path / 'out'
    request = {DIRECT: direct(), VECTOR: vector()}
    path.write_text(json.dumps(request))
    inventory.prepare(path, out)
    assert json.loads((out / 'crop_requests.json').read_bytes()) == request
    settings = json.loads((out / 'crop_settings.json').read_bytes())
    keys = json.loads((out / 'crop_keys.json').read_bytes())
    assert settings.keys() == {sweep.STEP}
    _, _, saved = sweep_inventory._read(tmp_path, settings, set(request), out / 'crop_inventory.json')
    for task in request:
        fits = sweep.units(task, settings)
        assert set(keys[task]) == set(fits)
        assert sweep_inventory.verify_task(task, saved[task], fits, selection=True) == (
            (5, 3) if task == DIRECT else (2, 0))
    with pytest.raises(FileExistsError):
        inventory.prepare(path, out)
    path.write_text('{"ucr_crop": {}, "ucr_crop": {}}')
    with pytest.raises(ValueError, match='Repeated'):
        inventory.prepare(path, out)


def test_independent_narrow_names():
    names = {n for n, _ in crop_views.candidates('sequence')}
    names.update(crop_views.open_settings('sequence'))
    names.update({'ts2vec', 'tnc', 't_loss', 'tst'})
    widths = {n: crop_views.channels(n) for n in names}
    assert {n: k for n, k in widths.items() if k < 3} == {
        n: count for n, (count, _) in inventory.NARROW.items()}
    assert all(bases and n not in bases and set(bases) <= names
               for n, (_, bases) in inventory.NARROW.items())
    example = direct()
    example['views']['observed']['width'] = 2
    with pytest.raises(ValueError, match='width'):
        inventory.build(DIRECT, **example)
    example = direct()
    example['views']['observed']['seed'] = 53
    with pytest.raises(ValueError, match='seeds'):
        inventory.build(DIRECT, **example)


def test_duplicate_season_names():
    from test_papers_crop_signals import BECK
    from test_papers_crop_sweep import request
    example = direct()
    legacy = view('double_logistic', 1, **BECK['fit'])
    modern = view('season', 1, **BECK)
    example['views'].update(legacy=legacy, modern=modern)
    with pytest.raises(ValueError, match='one name'):
        inventory.build(DIRECT, **example)
    fits = [request('quant', QUANT, v['name'], v['settings'], 'unique_sequence')
            for v in (legacy, modern)]
    adapter = crop_sweep.ADAPTERS[DIRECT]
    with pytest.raises(ValueError, match='one name'):
        list(adapter.units(dict(fits=fits)))
    fits[1]['configuration']['view']['fit']['max_nfev'] += 1
    assert len(list(adapter.units(dict(fits=fits)))) == 2


def test_no_wider_input_possible():
    from experiments.papers import crop_classifiers, crop_transfer
    options = dict(crop_classifiers.candidates('sequence'))
    options.update(crop_transfer.candidates('sequence'))
    for model in sorted({'knn1_difftw'} | crop_classifiers._SINGLE):
        example = direct()
        reason = dict(incompatible=f'{model} accepts exactly one trajectory')
        one = case(model, options[model], observed=reason)
        one['incompatible'] = dict(changes='Width 5', second='Width 2')
        example.update(research_views=['observed'], additional_views={})
        example['cases']['research'] = one
        generated, record = inventory.build(DIRECT, **example)
        st = {sweep.STEP: {DIRECT: generated}}
        assert inventory.verify(DIRECT, record, st, selection=True) == (4, 2)
    example = direct()
    example['cases']['default']['additions']['observed'] = dict(incompatible='Arbitrary omission')
    generated, record = inventory.build(DIRECT, **example)
    with pytest.raises(ValueError, match='can accept more'):
        inventory.verify(DIRECT, record, {sweep.STEP: {DIRECT: generated}})


def test_vector_widths():
    from experiments.papers import crop_embeddings
    for name, s in [*crop_views.candidates('vector'), *crop_embeddings.candidates('vector')]:
        width = crop_views.vector_width(name, s)
        assert width == 'fitted' or type(width) is int and width > 2
    example = vector()
    example['views']['observed']['width'] = 45
    with pytest.raises(ValueError, match='vector width'):
        inventory.build(VECTOR, **example)
    example = vector()
    example['views']['distances'] = view('ed_training', 'fitted')
    generated, record = inventory.build(VECTOR, **example)
    st = {sweep.STEP: {VECTOR: generated}}
    assert inventory.verify(VECTOR, record, st, selection=True) == (3, 0)
    raw = inventory.view_id(example['views']['observed'])
    record['views'][raw]['width'] = 'fitted'
    with pytest.raises(ValueError, match='name and width'):
        inventory.verify(VECTOR, record, st)
