"""The selected variant cleanups need verified standard cleanups on the same folds."""
import json

import pytest

from experiments.papers import plan as P, worker
from experiments.noise.noise_identity import hybrid_roles
from test_papers_ledger import env, make, set_field, stage


@pytest.fixture
def selected(env, monkeypatch):
    from experiments.cliffs import settings
    current = make(env, P.CHECKPOINT)
    choices = env / 'variants.json'
    cliffs = env / 'cliffs.json'
    cliffs.write_text(json.dumps(dict(settings.read(settings.SETTINGS_FILE), coefficients=['cosine'])))
    choices.write_text(json.dumps(dict(cliff_definitions='all', results=[
        dict(method='neighbor_residual/remove', dataset='logd', condition='gaussian')])))
    set_field(current, reduced_search_cutoff=.1, experiments_search='pruned',
              paper3=dict(variant_cleanups=str(choices), cliff_settings=str(cliffs)))
    with current.locked():
        current.extend(P.CHECKPOINT)
    key, = P.cleanup_requests('logd', current.settings())
    monkeypatch.setattr(current, 'reduced_search_ids', lambda ds: {ds: 'current-' + ds})
    monkeypatch.setattr(current, 'first_files_current', lambda *a: True)
    for ds in P.CHECKPOINT:
        units = stage(current, ds, 'paper3')['units']
        for name in P._paper3_noise_units(ds, ('n44',)):
            units[name].update(status='ok', verified_fold0=True, reduced_search_id='current-' + ds,
                               noise_training=[100, 101, 5],
                               noise_hybrid_roles=hybrid_roles(ds, {}))
    return current, key


@pytest.mark.parametrize('change', [dict(status='pending'), dict(verified_fold0=False),
                                    dict(reduced_search_id=None), dict(reduced_search_id='old'),
                                    dict(noise_hybrid_roles={}), dict(noise_training=None),
                                    dict(noise_training=[999, 101, 5]), dict(noise_training=[100, 999, 5])])
def test_variant_waits_for_standard_cleanups_on_every_representative_task(selected, change):
    current, key = selected
    row, step = current.row('logd'), stage(current, 'logd', 'paper3')
    assert current._verified_first_folds(('n44',))
    assert not current.checkpoint_ready()
    assert current.unit_hold_reason(row, step, key, clean_checked=True) is None
    other = P.CHECKPOINT[0]
    name = next(iter(P._paper3_noise_units(other, ('n44',))))
    stage(current, other, 'paper3')['units'][name].update(change)
    assert not current._verified_first_folds(('n44',))
    assert 'standard cleanup' in current.unit_hold_reason(row, step, key, clean_checked=True)


def test_later_variant_requires_current_first_and_later_standard_scores(selected):
    current, key = selected
    row, step = current.row('logd'), stage(current, 'logd', P.NOISE_REST_STEP)
    first = stage(current, 'logd', 'paper3')['units'][key]
    first.update(status='ok', verified_fold0=True, reduced_search_id='current-logd',
                 noise_hybrid_roles=hybrid_roles('logd', {}))
    standard = step['units']['n44__gaussian']
    standard.update(status='ok', reduced_search_id='old', noise_hybrid_roles=hybrid_roles('logd', {}))
    assert 'representative' in current.unit_hold_reason(row, step, key, clean_checked=True)
    options = dict(clean_checked=True, later_id='current-logd')
    assert 'standard cleanup' in current.unit_hold_reason(row, step, key, **options)
    standard['reduced_search_id'] = 'current-logd'
    assert current.unit_hold_reason(row, step, key, **options) is None
    standard['noise_hybrid_roles']['hybrid_bits'] = 'both'
    assert 'hybrid roles' in current.unit_hold_reason(row, step, key, **options)
    standard['noise_hybrid_roles'] = hybrid_roles('logd', {})
    first['noise_hybrid_roles']['hybrid_bits'] = 'both'
    assert 'fold 0 with the current hybrid roles' in current.unit_hold_reason(row, step, key, **options)
    first['noise_hybrid_roles'] = hybrid_roles('logd', {})
    first['reduced_search_id'] = 'old'
    assert 'fold 0' in current.unit_hold_reason(row, step, key, **options)


@pytest.mark.parametrize('step', ['paper3', P.NOISE_REST_STEP])
def test_cliff_selection_applies_to_each_task_before_claim_and_dispatch(selected, step):
    from pathlib import Path
    current, key = selected
    options = current.settings()['paper3']
    path = Path(options['cliff_settings'])
    other = path.with_name('other.json')
    other.write_bytes(path.read_bytes())
    set_field(current, paper3=dict(options, cliff_settings={'logd': str(path), 'qm9': str(other)}))
    row = current.row('logd')
    other.write_text('{}')
    args = ('logd', row, step, key, current.root)
    assert worker.command_for(*args)[1]['KIRBY_N44_REQUEST_ID'] == key.rsplit('__', 1)[1]
    stored = json.loads(path.read_text())
    path.write_text(json.dumps(dict(stored, held_out_cliff_rule='unused')))
    assert key in P.cleanup_requests('logd', current.settings())
    path.write_text(json.dumps(dict(stored, coefficients=['tanimoto'])))
    assert key not in P.cleanup_requests('logd', current.settings())
    hold = current.unit_hold_reason(row, stage(current, 'logd', step), key, clean_checked=True)
    assert 'extend --all' in hold
    with pytest.raises(ValueError, match='extend --all'):
        worker.command_for(*args)


def test_only_n25_existing_does_not_depend_on_current_cliff_settings(selected, monkeypatch):
    from pathlib import Path
    from experiments.papers import cliff_settings
    current, previous = selected
    options = current.settings()['paper3']
    path = Path(options['variant_cleanups'])
    path.write_text(json.dumps(dict(json.loads(path.read_text()), cliff_definitions=['n25_existing'])))
    Path(options['cliff_settings']).unlink()
    key, = P.cleanup_requests('logd', current.settings())
    assert key != previous
    assert not cliff_settings.issues(options, 'logd', key)
    monkeypatch.setenv('KIRBY_N44_REQUEST_ID', 'inherited')
    _, variables, _ = worker.command_for('logd', current.row('logd'), 'paper3', key, current.root)
    assert 'KIRBY_N44_REQUEST_ID' not in variables and 'KIRBY_CLIFF_SETTINGS' not in variables
    assert variables['KIRBY_N44_SECOND_RUN'] == str(path)


def test_later_standard_finish_records_and_invalidates_search(selected, monkeypatch):
    current, _ = selected
    key, step = 'n44__gaussian', P.NOISE_REST_STEP
    result = P.result_file(current.root, step, 'logd', key)
    result.parent.mkdir(parents=True, exist_ok=True)
    result.write_text('{}')
    monkeypatch.setattr(current, 'read_result', lambda *a: dict(
        input_fingerprint=dict(reduced_search_ids={'logd': 'current-logd'},
                               noise_hybrid_roles=hybrid_roles('logd', {}))))
    current.finish_unit('logd', step, key, 'ok')
    standard = stage(current, 'logd', step)['units'][key]
    assert standard['reduced_search_id'] == 'current-logd'
    assert standard['noise_hybrid_roles'] == hybrid_roles('logd', {})
    current.finish_unit('logd', step, key, 'failed')
    assert 'reduced_search_id' not in standard
    assert 'noise_hybrid_roles' not in standard


@pytest.mark.parametrize('step,folds', [('paper3', '0'), (P.NOISE_REST_STEP, '1,2,3,4')])
def test_worker_checks_variant_output_before_taking_the_ledger_lock(selected, monkeypatch, step, folds):
    current, key = selected
    monkeypatch.setenv('KIRBY_NOISE_ONLY_FOLDS', '3')
    monkeypatch.setenv('KIRBY_N44_REQUEST_ID', 'inherited')
    monkeypatch.setenv('KIRBY_SIMILARITY_SETTINGS', 'old')
    monkeypatch.setenv('KIRBY_NOISE_PROMOTE', 'n45')
    _, variables, _ = worker.command_for('logd', current.row('logd'), step, key, current.root)
    assert variables['KIRBY_NOISE_ONLY_FOLDS'] == folds
    assert variables['KIRBY_N44_REQUEST_ID'] == key.rsplit('__', 1)[1]
    assert variables['KIRBY_CLIFF_SETTINGS'] == current.settings()['paper3']['cliff_settings']
    assert variables['KIRBY_NOISE_PROMOTE'] == 'n44'
    assert 'KIRBY_SIMILARITY_SETTINGS' not in variables
    _, variables, _ = worker.command_for('logd', current.row('logd'), 'paper3', 's01', current.root)
    assert not {'KIRBY_NOISE_ONLY_FOLDS', 'KIRBY_NOISE_PROMOTE', 'KIRBY_N44_REQUEST_ID',
                'KIRBY_SIMILARITY_SETTINGS'}.intersection(variables)
    called = []
    def check(self, *args):
        called.append(args)
        raise ValueError('incomplete variant output')
    monkeypatch.setattr(worker.PapersLedger, 'read_result', check)
    with pytest.raises(ValueError, match='incomplete variant'):
        worker.verify_search(current.root, 'logd', step, key, None)
    assert called == [(P.result_file(current.root, step, 'logd', key), 'logd', step, key)]
