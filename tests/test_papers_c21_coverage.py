"""C21 source coverage is separate from verifying a supported calculation."""
from copy import deepcopy
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tests'), str(ROOT / 'src')]
from experiments.papers import augmentation, audit, ledger, paper2, paper_results, paper_start, plan


def supported(monkeypatch, engineered, hybrid):
    """Two folds with successful comparisons that kept zero augmentation features."""
    donors = ['donor'] if engineered else []
    views = dict(general=['view', 'other'], augmentation=donors)
    monkeypatch.setattr(augmentation, 'views_for', lambda task: views)
    spec = dict(view='view', top_n=2, hybrid=hybrid, n_seeds=1,
                candidate_ranking='residual_correlation', max_candidates=4)
    if hybrid == 'fixed':
        spec['hybrid_budgets'] = [2, 3]
    if not engineered:
        spec['sources'] = augmentation.OTHER_VIEWS
    methods = ['capped', 'uncapped']
    settings = dict(paper2=dict(c21_admission={'example': methods},
                                c21_comparison={'example': spec}))
    conditions = augmentation.single_conditions(2, other_views_only=not engineered)
    offers = {'A_baseline': [], 'B_aug': donors, 'C_topreps_n2': ['other'],
              'D_both_n2': ['donor', 'other'], 'R_rand_n2': ['other__rand'],
              'R_randaug': ['other__randaug']}
    models = ['first', 'second']
    data = dict(dataset='example', models=models, n_folds=2, result_version=augmentation.VERSION,
                paper2_comparison=dict(spec, methods=methods), admission_methods_run=methods,
                base_reps=['view'], base_dims=dict(view=4, other=4), aug_reps=donors, top_n=2,
                selection=hybrid, selection_scope='fold_train_rows',
                h1_skipped_reason=None if engineered else augmentation.NO_ENGINEERED,
                summary=dict(n_tests=len(models) * len(methods) * len(conditions), n_skipped=0),
                rep_results=[], hybrid_results=[])
    for model in models:
        for method in ['none', *methods]:
            baseline = method == 'none'
            common = dict(model=model, augmentation_strategy=method, decoys_planted=not baseline,
                          decoy_noise_per_fold=[0, 0], decoy_echo_per_fold=[0, 0])
            for condition in ['A_baseline'] if baseline else conditions:
                data['rep_results'].append(dict(
                    common, condition=condition, base_rep='view', aug_status='baseline' if baseline else 'ok',
                    aug_pool_reps=offers[condition],
                    per_fold=[dict(fold=i, base_heldout_score=.8, aug_heldout_score=None if baseline else .8,
                                   base_dim=4, n_base_kept=4, n_base_removed=0, n_base_displaced=0,
                                   n_added=0, final_dim=4, kept=[], kept_detail={},
                                   decoys=dict(noise=0, echo=0)) for i in range(2)]))
            if not baseline and not engineered:
                continue
            family = 'H0_hybrid' if baseline else f'H1_hybrid_aug__{method}'
            for budget in spec.get('hybrid_budgets', [None]):
                folds = [dict(fold=i, heldout_score=.7, kept_augmentations=[],
                              decoys=dict(noise=0, echo=0)) for i in range(2)]
                if budget is None:
                    for i, fold in enumerate(folds):
                        fold.update(winner='winner', budget=i + 2, training_rows_score=.9,
                                    original_blueprint=dict(augmentation_strategy='none', budget=i + 2))
                suffix = 'pruned_winner' if budget is None else f'b{budget}'
                data['hybrid_results'].append(dict(
                    common, condition_family=family, condition=f'{family}_{suffix}', budget=budget,
                    aug_status='ok', aug_pool_reps=[] if baseline else donors, per_fold=folds))
    return settings, data


def snapshot(monkeypatch, tmp_path, settings, data, status):
    current = audit.Snapshot(tmp_path)
    units = dict(c21=dict(status=status), c01=dict(status='ok'))
    # Use an independent Paper 3 experiment. C01 and S01 together would
    # require real saved feature values and folds, outside this C21 example.
    task = dict(kind='dataset', dataset='example', stages=[
        dict(name='paper2', units=units), dict(name='paper3', units=dict(s02=dict(status='ok')))])
    current.state = dict(kind='papers', rows=dict(example=task))
    current.load = lambda: current.state
    current.settings = lambda reload=True: settings
    current.reads = []

    def read(path, name, step, key):
        current.reads.append(key)
        if key == 'c21':
            paper2._check_c21(data, name, settings, 2, ['first', 'second'])
            return data
        return {}

    current.read_result = read
    monkeypatch.setattr(audit, 'Snapshot', lambda root: current)
    monkeypatch.setattr(audit, '_stamp', lambda path: 1)
    monkeypatch.setattr(plan, 'PAPER2_DATASETS', ['example'])
    monkeypatch.setattr(plan, 'PAPER3_DATASETS', ['example'])
    monkeypatch.setattr(paper_results, '_expected', lambda settings, paper, tasks: [('example', task)])
    return current


@pytest.mark.parametrize('engineered', [True, False])
def test_complete_source_evidence_and_independent_gaps(monkeypatch, tmp_path, capsys, engineered):
    settings, data = supported(monkeypatch, engineered, 'fixed')
    snapshot(monkeypatch, tmp_path, settings, data, 'ok')
    # Supply complete evidence after decoding. This avoids inventing condition
    # names or donor choices for the comparisons the writer cannot yet produce.
    view, hybrid = augmentation._source_evidence(data)
    required = [augmentation.TOP_FEATURES]
    if engineered:
        required.extend([augmentation.ENGINEERED, augmentation.BOTH])
    for source in required:
        hybrid[source] = {(model, method, b) for model, method in view[source] for b in (2, 3)}
    monkeypatch.setattr(augmentation, '_source_evidence', lambda result: (view, hybrid))
    assert paper_results.run(tmp_path, 2, verify=True) == 0
    out = capsys.readouterr().out
    assert 'Total | 2/2' in out and 'Incomplete | C21' not in out
    for start, evidence in (('full view', view), ('fixed hybrid', hybrid)):
        for source in required:
            missing = evidence[source].pop()
            assert paper_results.run(tmp_path, 2, verify=True) == 1
            assert f'{start} missing {source}' in capsys.readouterr().out
            evidence[source].add(missing)


@pytest.mark.parametrize('engineered', [True, False])
@pytest.mark.parametrize('hybrid', ['fixed', 'pruned_winner'])
def test_verified_file_still_leaves_hybrid_comparisons_missing(
        monkeypatch, tmp_path, capsys, engineered, hybrid):
    settings, data = supported(monkeypatch, engineered, hybrid)
    current = snapshot(monkeypatch, tmp_path, settings, data, 'ok')
    before = deepcopy((settings, data, current.state))
    args = ['--run', str(tmp_path), 'paper-results', '2']
    with pytest.raises(SystemExit) as done:
        ledger.main(args)
    assert done.value.code == 0
    assert 'Total | 2/2' in capsys.readouterr().out
    assert not current.reads
    with pytest.raises(SystemExit) as done:
        ledger.main(args + ['--verify'])
    assert done.value.code == 1
    out = capsys.readouterr().out
    assert 'Total | 1/2 | 0 | 0 | 0 | 0 | 1 incomplete' in out
    assert 'Incomplete | C21 | verified files' in out and 'Invalid |' not in out
    assert 'full view covers' in out and 'zero augmentation features' in out
    missing = 'fixed hybrid missing top features from other views alone'
    assert missing + (', both sources together' if engineered else '') + ' | example' in out
    assert ('no engineered features registered' in out) != engineered
    assert current.reads == ['c01', 'c21']
    assert (settings, data, current.state) == before
    assert paper_results.run(tmp_path, 3, verify=True) == 0
    assert 'C21' not in capsys.readouterr().out
    assert current.reads == ['c01', 'c21', 's02']


def test_missing_evidence_cannot_be_borrowed_from_other_comparisons(monkeypatch):
    settings, data = supported(monkeypatch, True, 'fixed')
    data['hybrid_results'][-1]['aug_pool_reps'] = []
    # The other model, method, random controls and unchanged summary remain.
    item = next(r for r in data['rep_results'] if r['condition'] == 'C_topreps_n2')
    item['aug_pool_reps'] = []
    paper2._check_c21(data, 'example', settings, 2, data['models'])
    assert 'fixed hybrid missing engineered features alone' in augmentation.result_gaps(data)
    assert 'full view missing top features from other views alone' in augmentation.result_gaps(data)


@pytest.mark.parametrize('missing', ['fold', 'registered donors'])
def test_invalid_file_stays_invalid(monkeypatch, tmp_path, capsys, missing):
    settings, data = supported(monkeypatch, True, 'fixed')
    if missing == 'fold':
        data['hybrid_results'][-1]['per_fold'].pop()
    else:
        data['aug_reps'] = []
    snapshot(monkeypatch, tmp_path, settings, data, 'ok')
    assert paper_results.run(tmp_path, 2, verify=True) == 1
    out = capsys.readouterr().out
    assert 'Invalid | example paper2 c21' in out and '1 invalid' in out
    assert 'Incomplete | C21' not in out and 'no engineered features registered' not in out


@pytest.mark.parametrize('engineered', [True, False])
@pytest.mark.parametrize('status', ['pending', 'running', 'ok'])
def test_preview_keeps_eligibility_and_counts_separate(monkeypatch, tmp_path, capsys, engineered, status):
    settings, data = supported(monkeypatch, engineered, 'fixed')
    current = snapshot(monkeypatch, tmp_path, settings, data, status)
    before = deepcopy((settings, current.state))
    task = current.row('example')
    step = current.stage_of(task, 'paper2')
    assert paper2.hold(settings, task, step, 'c21') is None
    paper_start._paper2_choices(current, settings)
    out = capsys.readouterr().out
    assert 'Incomplete | C21 | current writer' in out
    assert augmentation.result_gaps(data) in out
    assert ('both sources together' in out) == engineered
    assert ('C21 pending' in out) == (status == 'pending')
    assert f"{int(status == 'pending')} pending with no further Paper 2 settings required" in out
    assert not current.reads
    if status != 'ok':
        assert paper_results.run(tmp_path, 2, verify=True) == 1
        assert 'Incomplete | C21 | current writer' in capsys.readouterr().out
        assert current.reads == ['c01']
    assert (settings, current.state) == before
    assert paper2.hold(settings, task, step, 'c21') is None


def test_preview_does_not_choose_other_views_or_warn_for_unrelated_work(monkeypatch, tmp_path, capsys):
    settings, data = supported(monkeypatch, False, 'fixed')
    del settings['paper2']['c21_comparison']['example']['sources']
    current = snapshot(monkeypatch, tmp_path, settings, data, 'pending')
    before = deepcopy(settings)
    paper_start._paper2_choices(current, settings)
    out = capsys.readouterr().out
    assert 'Choose the other views explicitly' in out and 'Incomplete | C21' in out
    assert settings == before
    del current.stage_of(current.row('example'), 'paper2')['units']['c21']
    paper_start._paper2_choices(current, settings)
    assert 'C21' not in capsys.readouterr().out
    assert paper_results.run(tmp_path, 2, verify=True) == 0
    assert 'Incomplete | C21' not in capsys.readouterr().out
    assert current.reads == ['c01']
