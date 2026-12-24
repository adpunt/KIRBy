"""Which Paper 2 comparisons can actually run while other folds are pending."""
import json

import pytest

from _papers_search_fixture import write_views, write_scores
from experiments.papers import (additional_search, audit, augmentation, ledger, paper2_comparisons,
                                plan, transfer, worker)


def new_run(tmp_path, names, **paper2):
    root = tmp_path / 'run'
    settings = ledger.default_settings(root / 'cache', None)
    settings['experiments_search'] = 'pruned'
    settings['open'].update(search_pruned=True, paper2=True)
    settings['paper2'].update(paper2)
    settings['searches']['pruned']['augmentation'] = ['capped', 'uncapped']
    current = ledger.PapersLedger(root)
    current.init({t: plan.build_row(t, settings=settings) for t in names}, settings, pointer=False)
    current.load()
    current.settings()
    return current, settings


def test_c21_uses_the_original_folds_while_c02_waits_for_augmentation(tmp_path):
    ds = 'logd'
    choice = dict(view=augmentation.views_for(ds)['general'][0], hybrid='pruned_winner',
                  top_n=2, n_seeds=1, candidate_ranking='residual_correlation', max_candidates=4)
    run, settings = new_run(tmp_path, [ds], c21_admission={ds: ['uncapped', 'capped']},
                            c21_comparison={ds: choice})
    write_views(settings, ds)
    with run.locked():
        row = run.row(ds)
        reps = run.stage_of(row, 'reps')
        reps['units']['reps']['status'] = 'ok'
        run.close_stage_if_done(ds, reps)
        step = run.stage_of(row, 'paper2')
        main = run.stage_of(row, 'search_pruned')
        assert len(main['units']) == 15
        for fold in range(5):
            assert 'c21' not in run.runnable_units(row, step)
            write_scores(run.root, ds, 'pruned', fold, winners=True)
            main['units'][f'search_f{fold}']['status'] = 'ok'
        ready = run.runnable_units(row, step)
        assert 'c21' in ready and 'c02' not in ready
    worker.prepared_command(ds, row, 'paper2', 'c21', run.root)
    with run.locked():
        run.stage_of(run.row(ds), 'search_pruned')['units']['search_f3']['status'] = 'failed'
    with pytest.raises(ValueError, match='original pruned searches'):
        worker.prepared_command(ds, row, 'paper2', 'c21', run.root)


def test_group_and_transfer_do_not_require_unrelated_results(tmp_path):
    names = ['logd', 'qm9', 'caco2']
    run, settings = new_run(tmp_path, names, transfer_pairs=[names[:2]],
                            c03=dict(groups={'study': names[:2]}, min_datasets=2))
    assert not dict(paper2_comparisons.rows(names, {}))
    unit, = transfer.units(settings)
    label = paper2_comparisons.name(unit)
    with run.locked():
        added = run.extend(names)
        assert set(added) == {'cross:c03', label}
        assert not run.extend(names)
    issues = []
    audit._verify_plan(run, set(names), settings, issues)
    assert not issues
    c03 = run.row('cross:c03')
    step = run.stage_of(c03, 'paper2')
    assert set(c03['datasets']) == {'logd', 'qm9'}
    assert 'is waiting for' in run.hold_reason(c03, step)
    assert plan.result_file(run.root, 'paper2', 'cross:c03', 'c03') == run.root / 'comparisons/c03.json'
    assert plan.unit_deps('paper2', 'c08') == []
    assert plan.unit_deps('paper2', 'c09') == ['c02', 'c06']
    cmd, env, directory = worker.command_for(label, run.row(label), 'paper2', unit, run.root, verify_only=True)
    assert cmd[-1] == unit and cmd[-2] == '--unit'
    assert json.loads(env[additional_search.REDUCED])['datasets'] == names[:2]
    assert env['KIRBY_SEARCH_AUG'] == 'none' and 'KIRBY_PAPERS_CLEAN_READ' not in env
    assert plan.result_file(run.root, 'paper2', label, unit) == directory / 'logd__qm9.json'
    assert 'caco2' not in run.row(label)['datasets']
    assert not run.runnable_units(run.row(label), run.stage_of(run.row(label), 'paper2'))
    with pytest.raises(ValueError, match='Incomplete comparison'):
        run.validate_result(directory / 'logd__qm9.json', label, 'paper2', unit, {})


def test_reaction_request_only_changes_its_own_task(tmp_path):
    a, b = 'buchwald_hartwig', 'bh_doyle_plates'
    run, _ = new_run(tmp_path, [a, b], cgr_representations={a: ['cgr_morgan']})
    key = 'opig_cgr_comparison'
    step = run.stage_of(run.row(a), 'paper2')
    assert key in step['units'] and key not in run.stage_of(run.row(b), 'paper2')['units']
    assert 'cgr_screen' in run.unit_hold_reason(run.row(a), step, key)
    assert additional_search.mode('paper2', key, a) == additional_search.REDUCED
    cmd, env, output = worker.command_for(a, run.row(a), 'paper2', key, run.root, verify_only=True)
    assert cmd[-1] == str(plan.result_file(run.root, 'paper2', a, key))
    assert 'KIRBY_PAPERS_CLEAN_READ' not in env and additional_search.REDUCED in env
