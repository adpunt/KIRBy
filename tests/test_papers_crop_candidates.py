"""Compare the complete Crop proposal with a closed, disposable Paper 2 ledger."""
from collections import Counter
import json
import os
from pathlib import Path
import sys
import tempfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import crop_candidates as candidates
from experiments.papers import crop_sweep, ledger, model_sweep, plan


DIRECT, VECTOR = crop_sweep.INPUTS


def example(split, number):
    # Test values only. Every setting is supplied to the public enumerator.
    published = split in ('archive', 'bakeoff', 'multirocket')
    if split == 'archive':
        partition = {}
    elif published:
        partition = dict(resample=number)
    else:
        partition = dict(fold=0, n_folds=5, split_seed=42)
    return dict(split=split, partition=partition, seed=number, view_seed=42,
                extra_views=[], fit_limit_seconds=120,
                preprocessing='identity' if published else 'training_mean_sd')


def test_split_and_setting_validation():
    archive = example('archive', 0)
    for modified in [dict(seed=None), dict(view_seed=-1), dict(extra_views=[['raw', {}]]),
                     dict(extra_views=[['whittaker', {}]]), dict(extra_views=None),
                     dict(fit_limit_seconds=False), dict(extra_key=3), dict(split='test'),
                     dict(preprocessing='training_mean_sd')]:
        with pytest.raises(ValueError):
            next(candidates.enumerate_fits(DIRECT, dict(archive, **modified)))
    with pytest.raises(ValueError):
        next(candidates.enumerate_fits(DIRECT, dict(example('bakeoff', 5), seed=0)))
    with pytest.raises(ValueError):
        next(candidates.enumerate_fits(VECTOR, example('multirocket', 2)))


def test_inventory_and_incompatibilities():
    for task in (DIRECT, VECTOR):
        inventory = candidates.inventory(task)
        assert set(inventory['full']) <= {n for n, _ in inventory['models']}
        assert len(inventory['views']) == (22 if task == DIRECT else 111)
        extras = []
        for name, settings in inventory['open_views'].items():
            assert None in settings.values()
            if name == 'tnc':
                extras.extend([[name, dict(settings, window_size=i)] for i in (2, 4, 6, 8, 10)])
        if task == DIRECT:
            extras.extend([[n, dict(boundary=-1)] for n in ('diff1', 'diff2')])
        else:
            extras.append(['inceptiontime', dict(inventory['open_views']['inceptiontime'],
                                                 n_folds=2, split_seed=123)])
        request = dict(example('archive', 0), extra_views=extras)
        pairs = set()
        for i, j, fit, reason in candidates.enumerate_fits(task, request):
            assert (i, j) not in pairs
            pairs.add((i, j))
            if reason:
                with pytest.raises(ValueError):
                    crop_sweep.specification(task, fit)
            else:
                spec = crop_sweep.specification(task, fit)
                assert spec['comparison']['input'] == inventory['input']
                assert spec['comparison']['source_only'] == (fit['model'] in inventory['source_only'])
        assert len(pairs) == len(inventory['models']) * (len(inventory['views']) + len(extras))


@pytest.mark.parametrize('split,seed', [('archive', 42), ('individual', 42), ('unique_sequence', 42),
                                        ('bakeoff', 1), ('multirocket', 1)])
def test_exclusions_against_adapter(split, seed):
    """Check the reasons against the adapter independently of the expected counts."""
    tasks = [DIRECT] if split in ('bakeoff', 'multirocket') else [DIRECT, VECTOR]
    for task in tasks:
        for _, _, fit, why in candidates.enumerate_fits(task, example(split, seed)):
            if why:
                with pytest.raises(ValueError):
                    crop_sweep.specification(task, fit)


@pytest.mark.skipif(not os.getenv('KIRBY_CROP_CHECK_DIR'), reason='Save the complete lists on Seagate')
@pytest.mark.parametrize('protocol', ['archive', 'individual', 'unique_sequence', 'published'])
def test_full_ledger(protocol, monkeypatch):
    root = Path(tempfile.mkdtemp(prefix=f'list_{protocol}_', dir=os.environ['KIRBY_CROP_CHECK_DIR']))
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', root / 'pointer')
    for name, adapter in crop_sweep.ADAPTERS.items():
        if name not in model_sweep.ADAPTERS and not os.getenv('KIRBY_CROP_REQUIRE_REGISTERED'):
            monkeypatch.setitem(model_sweep.ADAPTERS, name, adapter)
        assert model_sweep.ADAPTERS.get(name) is adapter
    if protocol == 'published':
        requests = {DIRECT: [example(split, i) for split in ('bakeoff', 'multirocket')
                             for i in range(1, 30)]}
    else:
        seed = 0 if protocol == 'archive' else 42
        requests = {task: [example(protocol, seed)] for task in (DIRECT, VECTOR)}
    out = root / 'proposal'
    block, counts = candidates.write_fits(requests, out)
    for result in counts:
        inv = candidates.inventory(result['task'])
        assert result['fits'] + sum(result['excluded_by_reason'].values()) == (
            len(inv['models']) * len(inv['views']))
        if result['split'] in ('bakeoff', 'multirocket'):
            assert result['fits'] == {'bakeoff': 45, 'multirocket': 8}[result['split']]
        if result['task'] == VECTOR:
            # The full Catch22 archive is finite. TabPFN has 40 known
            # excessive widths on the archive and exceeds its sample limit
            # for every view on these two folds.
            expected = len(inv['models']) * len(inv['views'])
            expected -= 40 if protocol == 'archive' else 2 * len(inv['views'])
            assert result['fits'] == expected
    st = ledger.default_settings(root / 'cache', None)
    st.update(block)
    assert not any(st['open'].values()) and st['experiments_search'] is None
    source = root / 'closed'
    scheduled = dict(plan.sweep_rows(st))
    assert scheduled.keys() == {model_sweep.PREFIX + t for t in requests}
    ledger.PapersLedger(source).init(scheduled, st, pointer=False)
    states = candidates.verify(out, source)
    for task in requests:
        assert states[task] == dict(missing=len(st[model_sweep.STEP][task]['fits']))
    assert not ledger.CURRENT_PAPERS_FILE.exists()
    omitted = Counter()
    with (out / 'excluded.jsonl').open() as stream:
        for entry in map(json.loads, stream):
            omitted[entry['task'], entry['request']] += 1
    for result in counts:
        assert omitted[result['task'], result['exclusions_from_request']] == sum(
            result['excluded_by_reason'].values())
    print(json.dumps(dict(directory=str(root), verified=states, protocol=protocol)))


@pytest.mark.parametrize('split', ['multirocket', 'archive_train_unique_sequence'])
def test_explicit_fits_and_repeated_comparison(tmp_path, monkeypatch, split):
    monkeypatch.setattr(ledger, 'CURRENT_PAPERS_FILE', tmp_path / 'pointer')
    if DIRECT not in model_sweep.ADAPTERS and not os.getenv('KIRBY_CROP_REQUIRE_REGISTERED'):
        monkeypatch.setitem(model_sweep.ADAPTERS, DIRECT, crop_sweep.ADAPTERS[DIRECT])
    out = tmp_path / 'list'
    block, _ = candidates.write_fits({DIRECT: [example(split, 1)]}, out)
    first, second, *others = block[model_sweep.STEP][DIRECT]['fits']
    def select(*fits):
        return {model_sweep.STEP: {DIRECT: dict(fits=list(fits))}}
    explicit = select(second, first)
    current = ledger.default_settings(tmp_path / 'cache', None)
    current.update(explicit)
    source = tmp_path / 'source'
    ledger.PapersLedger(source).init(dict(plan.sweep_rows(current)), current, pointer=False)
    saved = (source / 'RUN_SETTINGS.json').read_bytes()
    preview = candidates.release_preview(source)
    # Explicit candidates still require the independent list of views and additions.
    assert set(preview) == {DIRECT}
    assert 'independent list' in preview[DIRECT]['hold']
    assert preview[DIRECT]['count'] == 0 and not preview[DIRECT]['runnable']
    assert preview[DIRECT]['states'] == {'pending': 2}
    assert len(model_sweep.units(DIRECT, current)) == 2
    assert (source / 'RUN_SETTINGS.json').read_bytes() == saved
    with pytest.raises(ValueError, match='missing fits'):
        candidates.verify(out, source)
    for bad in (select(), select(first, first), select(dict(first, seed=10)),
                {model_sweep.STEP: {}}, {}, select(*others)):
        with pytest.raises(ValueError):
            candidates.verify(out, source, supplied=bad, reports=tmp_path / 'failed')
    for i in range(2):
        dest = tmp_path / str(i)
        states = candidates.verify(out, source, supplied=explicit, reports=dest)
        assert states == {DIRECT: {'missing': 2}}
        assert not (dest / (DIRECT + '.evidence.jsonl')).read_bytes()
        excluded = (dest / 'outside_request.jsonl').read_text().splitlines()
        assert len(excluded) == len(others)
    key, spec = next(iter(model_sweep.units(DIRECT, current).items()))
    path = model_sweep.result_file(source, DIRECT, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(result_schema=model_sweep.SCHEMA, result_status='ok',
                                    task=DIRECT, unit=key, spec=spec, heldout_score=.5, seconds=1)))
    # The shared reader holds a score without its independent inventory.
    assert candidates.verify(out, source, supplied=explicit, reports=tmp_path / 'unreviewed') == {
        DIRECT: {'invalid': 1, 'missing': 1}}
    records = [json.loads(line) for line in
               (tmp_path / 'unreviewed' / (DIRECT + '.report.jsonl')).read_text().splitlines()]
    assert 'independent list' in next(r['error'] for r in records if r['unit'] == key)
    # Exercise the second, independent read after the shared one accepted a fit.
    from experiments.papers import crop_evidence, sweep_measurements

    with monkeypatch.context() as m:
        m.setattr(sweep_measurements.Measurements, 'check', lambda self, result: None)
        with pytest.raises(ValueError, match='Missing prediction evidence'):
            candidates.verify(out, source, supplied=explicit, reports=tmp_path / 'partial')

    proof = dict(accuracy=.5, seconds=1.0)
    archive = object()
    with monkeypatch.context() as m:
        def saved(output, data, *, require_checksums):
            assert output == path and data is archive and require_checksums
            return proof

        m.setattr(sweep_measurements.Measurements, 'check', lambda self, result: None)
        def wrong_archive():
            raise AssertionError('Read the wrong Crop archive for this split')

        training = split == candidates.crop_data.TRAIN_SPLIT
        m.setattr(candidates.crop_data, 'load', wrong_archive if training else lambda: archive)
        m.setattr(candidates.crop_data, 'load_training', (lambda: archive) if training else wrong_archive)
        m.setattr(crop_evidence, 'saved_fit', saved)
        path.with_suffix('.npz').touch()
        reports = tmp_path / 'verified'
        assert candidates.verify(out, source, supplied=explicit, reports=reports) == {
            DIRECT: {'ok': 1, 'missing': 1}}
        assert json.loads((reports / (DIRECT + '.evidence.jsonl')).read_text()) == proof
        proof['accuracy'] = .75
        with pytest.raises(ValueError, match='changed during evidence readback'):
            candidates.verify(out, source, supplied=explicit, reports=tmp_path / 'changed')
    with (out / 'expected.jsonl').open('a') as stream:
        stream.write(json.dumps(dict(task=DIRECT, fit=first)) + '\n')
    with pytest.raises(ValueError, match='Duplicate fit'):
        candidates.verify(out, source, supplied=explicit)
    assert not ledger.CURRENT_PAPERS_FILE.exists()
