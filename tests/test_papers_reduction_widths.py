"""Synthetic pruned scores and input records. No fitting or dataset loading."""
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _papers_search_fixture import write_scores
from experiments import reduction_record as records
from experiments.papers import (full_search_audit, ledger, main_augmentation as aug,
                                pruned_winners, search_inputs, verify_reduced)
from kirby.find_best_hybrid import _rep_pool_key


TASK = 'herg_ki'
GRAPH = 'graph_kernel'
WIDTHS = (280, 270, 261, 285, 271)


def _searches(root, *, task=TASK, view=GRAPH, widths=WIDTHS, methods=(), change=None):
    root.mkdir(exist_ok=True)
    settings = ledger.default_settings(root / 'cache', None)
    if methods:
        settings['searches']['pruned'][aug.FIELD] = list(methods)
    (root / ledger.SETTINGS_NAME).write_text(json.dumps(settings))
    request = ledger.reduction_request(settings, {'dataset': task}, comparison=True)
    for fold, count in enumerate(widths):
        for index, method in enumerate(('none', *methods)):
            sizes = dict.fromkeys(full_search_audit._representations(task), 2048)
            assert view in sizes
            sizes[view] = count
            score = .25 if index == fold % (1 + len(methods)) else .5
            write_scores(root, task, 'pruned', fold, method=method, score_mean=score,
                         fold_scores=[score] * 5, rep_pool=_rep_pool_key([(k, (w,)) for k, w in sizes.items()]))
            _, marker = search_inputs._paths(settings, task, 'pruned', fold, method)
            details = json.loads(marker.read_text())
            details['widths'] = sizes
            for key in ('train', 'heldout', 'inner_splits'):
                details[key + '_sha256'] = records._digest([key, fold])
            for name, fitted in details.get('training_views', {}).items():
                fitted.update(features_sha256=records._digest([name, 'features', fold]),
                              values_sha256=records._digest([name, 'values', fold]))
            if change:
                change(details, method)
            marker.write_text(json.dumps(details))
            pruned_winners.save(root, settings, task, fold, details, method=method)
    return settings, request


def test_graph_widths_keep_every_fold_method_and_winner(tmp_path, monkeypatch):
    methods = ('none', 'capped', 'uncapped')
    settings, request = _searches(tmp_path, methods=methods[1:])
    before = {path: path.read_bytes() for path in tmp_path.glob('cache_pruned*/result_db/*.db')}
    checked = verify_reduced._check_scores(tmp_path, settings, TASK, request)
    assert not (tmp_path / 'cache_pruned' / 'reduced_search').exists()
    assert [f['widths'][GRAPH] for f in checked['folds']] == list(WIDTHS)
    for i, fold in enumerate(checked['folds']):
        assert set(fold['conditions']) == set(methods)
        assert all(m['aug_condition'] == methods[i % 3] for m in fold['models'].values())
        for method in methods:
            details, _ = search_inputs._saved(settings, TASK, 'pruned', i, method)
            assert fold['widths'] == details['widths']
            assert fold['training_views'] == details['training_views']
            assert fold['inputs_sha256'][method] == records._digest(details)
    request['records'] = {TASK: checked['id']}
    assert records.reduced_record(TASK, request)['id'] == checked['id']
    assert all(path.read_bytes() == contents for path, contents in before.items())
    monkeypatch.setattr(sqlite3, 'connect', lambda *a, **kw: pytest.fail('read scores on reuse'))
    assert records.saved_record(TASK, request)['id'] == checked['id']
    _, marker = search_inputs._paths(settings, TASK, 'pruned', 3, 'uncapped')
    details = json.loads(marker.read_text())
    details['training_views'][GRAPH]['rule'] = 'all-samples'
    marker.write_text(json.dumps(details))
    for read in (records.saved_record, records.reduced_record):
        with pytest.raises(ValueError, match='training view'):
            read(TASK, request)


@pytest.mark.parametrize('task,view,widths', [
    ('caco2', GRAPH, (324, 312, 309, 319, 323)),
    ('buchwald_hartwig', 'onehot_components', (42, 41, 42, 40, 41)),
])
def test_original_only_uses_the_same_reduction_rule(tmp_path, task, view, widths):
    _, variable = _searches(tmp_path / 'variable', task=task, view=view, widths=widths)
    fixed_root = tmp_path / 'fixed'
    _, fixed = _searches(fixed_root, task=task, view=view, widths=[widths[0]] * 5)
    result = records.reduced_record(task, variable, verify_only=True)
    previous = records.reduced_record(task, fixed)
    assert [f['widths'][view] for f in result['folds']] == list(widths)
    assert all(set(f) == {'models', 'source'} for f in previous['folds'])
    assert [f['models'] for f in result['folds']] == [f['models'] for f in previous['folds']]
    for key in ('rule', 'lists', 'grid', 'planned_per_fold'):
        assert result[key] == previous[key]
    # A historical equal-width record has no dependency on the newer reports.
    (fixed_root / 'pruned_winners').rename(fixed_root / 'unused')
    assert records.saved_record(task, fixed)['id'] == previous['id']
    assert records.reduced_record(task, fixed, verify_only=True)['id'] == previous['id']


def test_republished_evidence_cannot_revalidate_an_old_reduction(tmp_path):
    settings, request = _searches(tmp_path)
    published = records.reduced_record(TASK, request)
    target, = (tmp_path / 'cache_pruned' / 'reduced_search').glob('*.json')
    before = target.read_bytes()
    assert json.loads(before)['id'] == published['id']
    details, marker = search_inputs._saved(settings, TASK, 'pruned', 2)
    details['heldout_sha256'] = 'a' * 64
    marker.write_text(json.dumps(details))
    pruned_winners.save(tmp_path, settings, TASK, 2, details)
    pruned_winners.bound_inputs(tmp_path, settings, TASK, 2)
    for read in (records.saved_record, records.reduced_record):
        with pytest.raises(ValueError, match='changed training inputs'):
            read(TASK, request)
    assert target.read_bytes() == before


@pytest.mark.parametrize('task,view', [
    ('logd', 'ecfp4'), (TASK, 'ecfp4'), ('flab_expression_adams', 'esm2_entropy_top20'),
])
def test_fixed_width_cannot_change_even_with_a_training_view(tmp_path, task, view):
    _, request = _searches(tmp_path, task=task, view=view)
    with pytest.raises(ValueError, match='fixed view ' + view):
        records.reduced_record(task, request)


@pytest.mark.parametrize('key', ['train_sha256', 'features_sha256', 'values_sha256'])
def test_different_widths_need_distinct_training_evidence(tmp_path, key):
    def change(details, method):
        target = details if key == 'train_sha256' else details['training_views'][GRAPH]
        if details['fold'] in (1, 4):
            target[key] = 'f' * 64

    _, request = _searches(tmp_path, change=change)
    with pytest.raises(ValueError, match=key):
        records.reduced_record(TASK, request)


@pytest.mark.parametrize('field', [GRAPH, 'ecfp4', 'view_order'])
def test_original_inputs_cannot_change_between_folds(tmp_path, field):
    def change(details, method):
        if details['fold'] == 2:
            if field == 'view_order':
                details['view_order'].reverse()
            else:
                details['views_sha256'][field] = 'a' * 64

    _, request = _searches(tmp_path, change=change)
    with pytest.raises(ValueError, match='across folds'):
        records.reduced_record(TASK, request)


@pytest.mark.parametrize('field', ['features_sha256', 'values_sha256', 'inner_splits_sha256'])
def test_equal_width_does_not_prove_equal_training_inputs_across_methods(tmp_path, field):
    def change(details, method):
        if details['fold'] == 3 and method == 'capped':
            target = details if field == 'inner_splits_sha256' else details['training_views'][GRAPH]
            target[field] = 'e' * 64

    _, request = _searches(tmp_path, methods=('capped',), change=change)
    with pytest.raises(ValueError, match='across conditions'):
        records.reduced_record(TASK, request)


def test_cross_fold_variation_never_excuses_a_different_width_on_the_same_fold(tmp_path):
    settings, request = _searches(tmp_path, methods=('uncapped',))
    db, _ = search_inputs._paths(settings, TASK, 'pruned', 1, 'uncapped')
    with closing(sqlite3.connect(db)) as connection, connection:
        connection.execute("UPDATE results SET rep_pool=replace(rep_pool, '270', '271')")
    with pytest.raises(ValueError, match='widths across conditions'):
        records.reduced_record(TASK, request)


def test_each_score_identity_must_match_its_own_fold(tmp_path, monkeypatch):
    settings, request = _searches(tmp_path)
    path, _ = search_inputs._paths(settings, TASK, 'pruned', 2)
    read = records.standard_search

    def mismatched(db, *args, **kwargs):
        source = read(db, *args, **kwargs)
        if db == path:
            source.identity.update(changes)
        return source

    monkeypatch.setattr(records, 'standard_search', mismatched)
    other = records.source_path(request['cache'], TASK, 5, 0)
    first = read(other, TASK, records.standard_grid(TASK), verify_only=True)
    for changes in ({'rep_pool': first.identity['rep_pool']}, {'labels_hash': '42'},
                    {'groups_hash': '42'}, {'cv_splitter_id': 'other'}):
        with pytest.raises(ValueError, match='incompatible clean search settings'):
            records.reduced_record(TASK, request, verify_only=True)


def test_missing_evidence_cannot_authorise_a_width_change(tmp_path):
    settings, request = _searches(tmp_path)
    report = pruned_winners._file(tmp_path, TASK, 4)
    _, marker = search_inputs._paths(settings, TASK, 'pruned', 4)
    for path in (report, marker, tmp_path / ledger.SETTINGS_NAME):
        moved = path.rename(tmp_path / 'missing.json')
        with pytest.raises(ValueError, match='pruned training evidence'):
            records.reduced_record(TASK, request)
        moved.rename(path)
    assert not (tmp_path / 'cache_pruned' / 'reduced_search').exists()
