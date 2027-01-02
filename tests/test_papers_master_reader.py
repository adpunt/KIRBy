"""Test the portable master list without importing any experiment worker."""
import subprocess
import sys

import pytest

from experiments.papers import master_check as coverage, master_list as master


def test_saved_tables_and_new_prompts_both_need_a_matching_guide_entry(tmp_path):
    source = """| Chat | Dataset prompts |
|---|---|
| Existing | [LSST](lsst_step2.md) |
| New | [UCR Crop](#ucr-crop) |

## LSST

See [saved tables](lsst_step2.md).

## UCR Crop

```text
Review the Crop data.
```
"""
    with pytest.raises(ValueError, match='Missing Step 2 tables'):
        coverage.dataset_briefs(source, tmp_path)
    (tmp_path / 'lsst_step2.md').write_text('Saved.')
    assert coverage.dataset_briefs(source, tmp_path) == ['LSST', 'Crop']
    with pytest.raises(ValueError, match='New datasets'):
        coverage.dataset_briefs(source.replace('## UCR Crop', '## Other'), tmp_path)
    with pytest.raises(ValueError, match='Check the saved'):
        coverage.dataset_briefs(source.replace('tables](lsst', 'tables](other'), tmp_path)


def test_portable_reader_works_in_a_separate_directory(tmp_path):
    guide = master.terminal_copy(tmp_path, prepare=True)
    for args, match in [
            ([], 'Dated ARC report'), (['--budget-times'], 'Awaiting comparable results on 23 tasks'),
            (['--budget-times', 'adme_rlm'], '12,517.39 → 17,870.78 s'),
            (['--budget-winners'], 'Above 2,000 won on 13 of 61 folds.'),
            (['--c33'], '7 of those also have all five C33 folds planned.'),
            (['--c33', 'logd'], 'logd 0/5 3/5 4/5 111,354.3 yes'),
            (['--c33', 'abagym_EGFR'], 'abagym_EGFR 5/5 5/5 3/5 13,761.7 no'),
            (['--c33', 'adme_rlm'], 'adme_rlm 4/5 3/5 — — yes'),
            (['--budget-winners', 'abagym_EGFR'], '0.4442 0.4451 svm 8,000 7,987'),
            (['--intake', 'Crop'], '4,899 validation samples'), (['--intake'], 'LSST held'),
            (['--intake', 'RML22'], '3 diagnostic fits in 26.97 seconds'),
            (['--intake', 'RML22'], '8bb35dec still needs ARC verification'),
            (['--intake', 'nucleotide'], '47 test samples sharing bases with training'),
            (['--intake', 'nucleotide'], '2 diagnostic fits in 14.47 seconds'),
            (['--intake', 'nucleotide'], 'All 12 diagnostic CPU fits reached Step 4 review'),
            (['--intake', 'nucleotide'], 'The other 10 passed in 73.05 seconds'),
            (['--intake', 'RoBo6'], 'Step 4 review received'),
            (['--intake', 'Crop'], '660 standalone sequence fits'),
            (['--intake', 'BEANS'], 'Shared registration remains unverified'),
            (['--intake', 'Crop'], 'Exclude the vector diagnostic from selection'),
            (['--intake', 'DroneRF'], '14 diagnostic fits and 2 saved-result checks'),
            (['--next'], 'aaf2ce00d2ee:tests/slurm_scripts/papers_december.py'),
            (['--next', 'times'], 'run_2026_12_18_72fe9ec7 --budget-times'),
            (['--next', 'c33'], '52c4258b3009:tests/slurm_scripts/papers_c33.sh | bash -s -- 52c4258b3009'),
            (['--next', 'live'], 'papers_worker.sh --run /data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7')]:
        result = subprocess.run([sys.executable, '-I', '-S', '-B', str(guide), *args],
                                cwd=tmp_path, check=True, capture_output=True, text=True, timeout=10)
        assert not result.stderr
        assert match in ' '.join(result.stdout.split())
        display = result.stdout.replace(str(guide), '<reader>')
        assert '/Users/apunt/' not in display and '/Volumes/' not in display
    assert list(tmp_path.iterdir()) == [guide]


def test_c33_preview_checks_the_command_and_run(tmp_path, monkeypatch):
    guide = tmp_path / 'guide.md'
    source = master.ARC.read_text(encoding='utf-8')
    monkeypatch.setattr(master, 'ARC', guide)
    for change in ('bad-revision', 'other-run', 'duplicate'):
        if change == 'duplicate':
            wrong = source + '\n## Preview C33 before prediction\n'
        elif change == 'other-run':
            wrong = source.replace('run_2026_12_18_72fe9ec7', 'run_other')
        else:
            wrong = source.replace('bash -s -- 52c4258b3009', 'bash -s -- 000000000000')
        guide.write_text(wrong, encoding='utf-8')
        with pytest.raises(ValueError, match='Check the C33 preview'):
            master.c33_session()
        with pytest.raises(ValueError, match='Check the C33 preview'):
            master.c33_session(times=True)


def test_live_pruned_times_use_only_the_reviewed_reader(capsys):
    assert master.main(['--next', 'c33']) == 0
    _, preview = capsys.readouterr().out.splitlines()
    assert master.main(['--next', 'times']) == 0
    where, cmd = capsys.readouterr().out.splitlines()
    assert 'interactive session' in where
    assert cmd == preview + ' --budget-times'
    assert '52c4258b3009:tests/slurm_scripts/papers_c33.sh | bash -s -- 52c4258b3009 ' in cmd
    assert all(s not in cmd for s in ('--apply', 'sbatch', 'git pull', 'replan', '--install'))


def test_later_method_totals_do_not_promote_unverified_scores(capsys):
    import re

    tasks = master.read_tasks()
    summary = master.SUMMARY.read_text(encoding='utf-8')
    base = master.read_folds(tasks, summary)
    (date, folds), additions = master.later_scores(tasks, summary, base)
    assert master._counts(base[1])['verified'] == 62
    assert folds['nt_H3K27me3'][:2] == ('verified', 'failed')
    assert folds['adme_hlm'] == ('verified',) * 5
    assert folds['chembl_qsar_fxa'][:2] == ('verified', 'verified')
    assert additions['Original']['chembl_qsar_fxa', 1] == {'svm': (2000,)}
    assert additions['Original']['nt_H3K27me3', 0] == {'dnn': (500,)}
    assert additions['Original']['chembl_qsar_mpro', 3] == {'lightgbm': (2000,)}
    assert master.main(['--topic', 'folds']) == 0
    report = capsys.readouterr().out
    methods = {}
    for name, updates in additions.items():
        line, = re.findall(rf'^{name} +((?:\d+ +){{5}}\d+)$', report, re.M)
        planned, complete, verified, pending, failed, unnamed = map(int, line.split())
        assert planned >= complete + failed
        assert pending == sum(v is None for v in updates.values())
        assert complete == verified + pending == (62 if name == 'Original' else 0) + len(updates) + unnamed
        assert planned == 5 * sum(name == 'Original' or bool(t['donors']) for t in tasks.values())
        methods[name] = planned, complete, verified, pending, failed, unnamed
    planned, complete, verified, pending, failed, unnamed = map(sum, zip(*methods.values()))
    assert planned == 505 and complete == verified == 83 and failed == 46 and unnamed == 0
    assert master._counts(folds)['verified'] == methods['Original'][2] - methods['Original'][5] == 80
    assert folds['caco2'] == ('verified',) * 5
    assert additions['Capped']['herg_ki', 0] == {'dnn': (2000,)}
    assert additions['Original']['caco2', 4] == {'dnn': (1000,)}
    assert additions['Original']['buchwald_hartwig', 2] == {'rf': (100,)}
    assert folds['flab_binding_adams'][:3] == ('verified',) * 3
    assert additions['Original']['flab_binding_adams', 2] == {'lightgbm': (500,)}
    assert additions['Original']['flab_binding_adams', 1] == {'lightgbm': (2000,)}
    assert additions['Capped']['ddg_combined', 0] == {'svm': (500,)}
    assert additions['Uncapped']['ddg_combined', 0] == {'svm': (500,)}
    assert master.main([]) == 0
    overview = capsys.readouterr().out
    assert len(overview.splitlines()) <= 9 and 'Four tasks paused' in overview
    assert f'{complete} of {planned} Pruned searches recorded complete' in overview
    assert f'{verified} verified, {pending} awaiting score checks' in overview
    assert '377 waiting jobs cover 319 ready' in overview
    assert any(line.startswith('python3 -B ') and line.endswith(' --next')
               for line in overview.splitlines())
    assert master.main(['--folds', 'recorded']) == 0
    checks = capsys.readouterr().out
    assert date in checks and 'Score checks ·' in checks
    assert master.main(['--task', 'ddg_combined']) == 0
    ddg = capsys.readouterr().out
    for name in ('Capped', 'Uncapped'):
        state = 'verified' if additions[name]['ddg_combined', 0] else 'recorded complete'
        assert f'{name} fold 0 · {state}' in ddg


def test_later_scores_reject_duplicates_impossible_or_stale_results():
    tasks = master.read_tasks()
    source = master.SUMMARY.read_text(encoding='utf-8')
    base = master.read_folds(tasks, source)
    first, = (s for s in source.splitlines() if s.startswith('| chembl_qsar_mpro | 2 | Original |'))
    for left, right in [
            (first, first + '\n' + first), (first, ''), ('| 2 | Original |', '| 0 | Original |'),
            ('2026-12-29 21:19:24 |', '2026-01-01 00:00:00 |'),
            ('| 17 | 0 |', '| 17 | 1 |'), ('| 17 | 0 |', '| 121 | 0 |'),
            ('| 17 | 0 |', '| 17 | -1 |'), ('42355.5 | rmse', '-1 | rmse'),
            ('53753.2 | rmse', '0 | rmse'), ('0.64289304 at 1000', 'NaN at 1000'),
            ('0.64289304 at 1000', '0.64289304 at 5000'),
            ('0.64289304 at 1000, rf 0.65597783 at 250', '0.64289304 at 1000'),
            ('| nt_H3K27me3 | 1 | failed |', '| nt_H3K27me3 | 0 | failed |')]:
        assert left in source
        with pytest.raises(ValueError):
            master.later_scores(tasks, source.replace(left, right, 1), base)


def test_caco2_finish_time_and_earlier_report_without_it():
    tasks = master.read_tasks()
    source = master.SUMMARY.read_text(encoding='utf-8')
    base = master.read_folds(tasks, source)
    finish = '| caco2 | 2 | Original | 2026-12-31 10:35:01 | 42355.5 |'
    assert source.count(finish) == 1
    earlier = source.replace(finish, finish.replace('2026-12-31 10:35:01', 'not reported'))
    assert master.later_scores(tasks, earlier, base) == master.later_scores(tasks, source, base)
    with pytest.raises(ValueError, match='caco2 fold 2'):
        master.later_scores(tasks, earlier.replace('ARC · report received 2027', 'ARC · 2027'), base)


def test_recent_wins_are_separate_from_timed_pairs(capsys):
    assert master.main(['--c33']) == 0
    current = capsys.readouterr().out
    assert 'chembl_qsar_fxa 2/2' in current and 'caco2 4/5' in current
    assert 'verified for 11 of 39' in current
    assert master.main(['--topic', 'budgets']) == 0
    text = capsys.readouterr().out
    assert '18 of 62 verified folds' in text and '24 of 76 verified folds' in text
    assert '25 of 80 verified folds' in text
    assert master.main(['--budget-times']) == 0
    timing = capsys.readouterr().out
    assert '29 Dec 2026' in timing and 'Awaiting comparable results on 23 tasks' in timing
    assert master.main(['--intake', 'Crop']) == 0
    assert '1,046 correct of 1,439 in 25.84 seconds' in ' '.join(capsys.readouterr().out.split())


@pytest.mark.parametrize('action', ['--task', '--budget-times'])
def test_later_winners_show_the_time_of_the_attempt_only(action, capsys):
    assert master.main([action, 'caco2']) == 0
    report = capsys.readouterr().out
    assert 'seconds for the last attempt across budgets' in report
    assert 'Original fold 2 · 42,355.5 s · RMSE · dnn 0.28074213 at 2000, svm 0.28717723 at 250' in report
    assert report.count('Original fold ') == 5
    assert 'Original fold 4 · 41,166.8 s · RMSE · dnn 0.28148073 at 1000' in report
    assert 'settings timed' not in report
    assert master.main([action, 'ddg_combined']) == 0
    report = capsys.readouterr().out
    assert 'Capped fold 0 · 12,344.7 s · Spearman · dnn 0.39020954 at 25' in report
    assert 'Uncapped fold 0 · 9,937.7 s · Spearman · dnn 0.29446723 at 1000' in report


def test_queue_topic_only_shows_latest_coverage(capsys):
    assert master.main(['--topic', 'queue']) == 0
    report = capsys.readouterr().out
    summary = ' '.join(report.split())
    assert '319 ready calculations' in summary and '377 waiting jobs' in summary
    assert '58 spare' in summary and '--next status' in summary
    assert '19:57:24 UTC' in summary and 'No active workers' in summary
    assert '248' not in report and '14441923' not in report
    assert len(report.splitlines()) <= 10
    assert max(map(len, report.splitlines())) <= 88


def test_waiting_jobs_and_ready_work_in_the_same_preview():
    import re

    history = master._section_text(master.SUMMARY.read_text(), 'What did the earlier ARC reports show?')
    text = ' '.join(master.plain(history).split())
    after = text.split('after opening the additional Pruned searches.', 1)[1].split('Three original searches', 1)[0]
    waiting, covered, ready = map(int, re.search(
        r'(\d+) waiting jobs covered (\d+) of (\d+) ready calculations', after).groups())
    extra = int(re.search(r'preview called for (\d+) more', after)[1])
    searches, pretraining, builds = map(int, re.search(
        r'(\d+) Pruned searches, (\d+) pretraining comparisons and (\d+) builds', after).groups())
    first, retries = map(int, re.search(r'(\d+) first attempts and (\d+) retries', after).groups())
    assert covered <= waiting and covered + extra == ready == searches + pretraining + builds == first + retries
    assert 'Neither paper nor any initial model sweep was open.' in after
    assert 'Before the additional Pruned searches.' in text


def test_c33_decisions_cover_every_task_once(capsys):
    tasks = master.read_tasks()
    assert master.main(['--c33']) == 0
    text = capsys.readouterr().out
    assert '54 folds' in text and 'No dataset selected' in text
    assert 'No C33 search opened on ARC' in text and 'same training fold' in text
    entries = [line.split() for line in text.splitlines() if line.split()[0] in tasks]
    assert [entry[0] for entry in entries] == list(tasks)
    assert ['herg', '0/5', '3/5', '3/5*', '78,262.5', 'yes'] in entries
    assert sum(entry[3] != '—' for entry in entries) == 13
    assert master.main(['--c33', 'unknown']) != 0


def test_c33_review_counts_named_tasks_once_and_separates_actual_width(capsys):
    assert master.main(['--c33', 'abagym_EGFR', 'logd', 'herg', 'logd']) == 0
    text = capsys.readouterr().out
    assert 'C33 is planned on 11 of 15 prediction folds.' in text
    assert 'would add 4 folds' in text and '54 folds' not in text
    assert 'abagym_EGFR | won on 3 of 5 folds | used over 2,000 on 2' in text
    assert 'logd | won on 4 of 5 folds | used over 2,000 on 4' in text
    assert 'herg | won on 3 of 5 folds | used over 2,000 on 3' in text
    assert 'abagym_EGFR 2/5' in text
    assert master.main(['--c33', 'abagym_EGFR', 'logd', 'herg', 'caco2']) == 0
    report = capsys.readouterr().out
    assert 'C33 is planned on 14 of 20 prediction folds.' in report
    assert 'would add 6 folds' in report and 'caco2 4/5' in report
    assert master.main(['--c33', 'abagym_EGFR', 'herg_ki']) == 0
    assert 'No additional C33 folds' in capsys.readouterr().out
    assert master.main(['--c33', 'logd', 'typo']) != 0


def test_original_pruned_winning_budgets():
    tasks = master.read_tasks()
    snapshot = master.read_folds(tasks, master.SUMMARY.read_text())
    winners = master.read_budgets(tasks, snapshot)
    outcomes = master.read_outcomes(snapshot)
    assert len(outcomes) == 62
    assert all(v[1] == 'yes' for v in outcomes.values())
    assert len(winners) == 62
    assert winners['adme_mdr1', 4] == {'svm': (500,)}
    assert winners['adme_hlm', 3] == {'dnn': (2000,)}
    assert master.budget_count(winners) == (
        '2,000 won outright on 18 of 62 verified folds. One more fold tied. Smaller budgets won on 43.')
    assert all(winners['adme_rlm', f] == {'svm': (2000,)} for f in range(4))
    assert winners['chembl_qsar_fxa', 0] == {'svm': (2000,)}
    assert winners['ginkgo_titer', 4] == {'rf': (500, 1000, 2000)}
    assert winners['cdr_flexibility_l3', 0] == {'xgboost': (250,)}
    assert master.budget_line(winners, 'qm9') is None
    # Two models sharing the best score still give just one fold.
    assert master.budget_count({('test', 0): {'a': (2000,), 'b': (1000,)},
                                ('test', 1): {'a': (500,)}}) == (
        '2,000 won outright on 0 of 2 verified folds. One more fold tied. Smaller budgets won on 1.')


@pytest.mark.parametrize('change', ['missing', 'repeated', 'wrong_budget', 'wrong_score',
                                   'extra', 'metric', 'partial'])
def test_original_pruned_budget_record_requires_all_models_and_matching_scores(tmp_path, change):
    tasks = master.read_tasks()
    snapshot = master.read_folds(tasks, master.SUMMARY.read_text())
    rows = master.BUDGETS.read_text().splitlines()
    index = next(i for i, row in enumerate(rows) if row.startswith('adme_mdr1\t3\tsvm\t'))
    fields = rows[index].split('\t')
    if change == 'missing':
        rows.pop(index)
    elif change == 'repeated':
        rows.append(rows[index])
    else:
        column, value = {'wrong_budget': (5, '1000'), 'wrong_score': (4, '0.7'), 'extra': (1, '4'),
                         'metric': (3, 'auc'), 'partial': (7, '')}[change]
        fields[column] = value
        rows[index] = '\t'.join(fields)
    bad = tmp_path / 'budgets.tsv'
    bad.write_text('\n'.join(rows))
    with pytest.raises(ValueError):
        master.read_budgets(tasks, snapshot, bad)


def test_all_saved_budget_times_are_paired_and_distinct_from_pruning():
    tasks = master.read_tasks()
    times = master.read_times(tasks)
    master.check_times(times, master.read_folds(tasks, master.SUMMARY.read_text()))
    measured = [record for models in times.values() for record in models.values()]
    assert len(times) == 16 and len(measured) == 34
    assert sum(r['folds'] for r in measured) == 127
    assert sum(r['best_2000'] for r in measured) == 37
    assert sum(r['tied_2000'] for r in measured) == 1
    assert sum(r['settings_timed_at_both'] for r in measured) == 22660
    assert sum(r['seconds_1000'] for r in measured) == pytest.approx(119327.70)
    assert sum(r['seconds_2000'] for r in measured) == pytest.approx(154819.49)
    assert times['ginkgo_colloidal']['svm']['best_2000'] == 4
    assert times['adme_rlm']['svm']['gain'] == pytest.approx(.0012193)
    assert times['abagym_EGFR']['svm']['gain'] == pytest.approx(.0112489)


@pytest.mark.parametrize('field,value', [
    ('score_1000', 'NaN'), ('score_2000', 'inf'), ('gain', '-999'), ('best_2000', '6'),
    ('tied_2000', '-1'), ('features_min', '0'), ('features_max', '2001'),
    ('settings_timed_at_both', '0'), ('seconds_1000', '0'), ('seconds_2000', '-1'),
    ('extra_seconds', '99'), ('model', 'other'), ('task', 'other'), ('metric', 'error'),
])
def test_invalid_budget_times_are_refused(tmp_path, field, value):
    data = master.TIMES.read_text().splitlines()
    bad = data[1].split('\t')
    bad[data[0].split('\t').index(field)] = value
    data[1] = '\t'.join(bad)
    path = tmp_path / 'times.tsv'
    path.write_text('\n'.join(data))
    with pytest.raises(ValueError):
        master.read_times(master.read_tasks(), path)


def test_partial_budget_times_cannot_drop_models_or_tasks(tmp_path):
    tasks = master.read_tasks()
    snapshot = master.read_folds(tasks, master.SUMMARY.read_text())
    path = tmp_path / 'times.tsv'
    heading, first, *rest = master.TIMES.read_text().splitlines()
    for lines in ([heading, *rest], [heading, first, first, *rest], [heading, *rest[1:]]):
        path.write_text('\n'.join(lines))
        with pytest.raises(ValueError):
            master.check_times(master.read_times(tasks, path), snapshot)


def test_outcomes_need_one_entry_per_verified_fold(tmp_path):
    tasks = master.read_tasks()
    snapshot = master.read_folds(tasks, master.SUMMARY.read_text())
    path = tmp_path / 'outcomes.tsv'
    header, first, *rest = master.OUTCOMES.read_text().splitlines()
    for lines in ([header, *rest], [header, first, first, *rest],
                  [header, first.replace('yes', 'invalid'), *rest]):
        path.write_text('\n'.join(lines))
        with pytest.raises(ValueError):
            master.read_outcomes(snapshot, path)


def test_earlier_overfitting_widths_use_actual_features_and_match_all_folds(tmp_path):
    tasks = master.read_tasks()
    results, sources = master.read_earlier(tasks)
    assert len(results) == len(sources) == 13
    assert len(results.keys() & master.read_times(tasks).keys()) == 7
    used = [n for models in results.values() for by_budget in models.values()
            for n in by_budget[8000][1]]
    assert len(used) == 122
    assert sum(n >= 5000 for n in used) == 44
    assert sum(n < 2000 for n in used) == 48
    assert results['buchwald_hartwig']['rf'][8000][1] == (910, 936, 932, 946, 963)
    assert results['buchwald_hartwig']['lightgbm'][8000][1] == (942, 936, 925, 922, 932)
    assert results['ginkgo_colloidal']['svm'][8000][1] == (134, 8000, 7657, 8000, 1488)
    example = master.EARLIER.read_text()
    path = tmp_path / 'wrong.tsv'
    for altered in (example.replace('134,8000,7657,8000,1488', '134,5000,7657,8000,1488'),
                    '\n'.join(example.splitlines()[:-1]), example + example.splitlines()[1] + '\n'):
        path.write_text(altered)
        with pytest.raises(ValueError, match='October'):
            master.read_earlier(tasks, path)


def test_c33_counts_gain_and_width_on_the_same_fold(tmp_path):
    earlier = master.read_earlier(master.read_tasks())
    results, _ = earlier
    gains = master.earlier_folds(earlier)
    assert len(gains) == 244
    for budget, target, reached, better in [(4000, 2001, 82, 38), (8000, 5000, 44, 27)]:
        group = [g for (t, m, b, f), g in gains.items()
                 if b == budget and results[t][m][b][1][f] >= target]
        assert len(group) == reached
        assert sum(g > 0 for g in group) == better
    path = tmp_path / 'damaged.tsv'
    lines = master.EARLIER_FOLDS.read_text().splitlines()
    broken = [lines[:-1], lines + [lines[1]]]
    for field, invalid in [('requested', '5000'), ('metric', 'rmse'), ('used', '1'),
                           ('heldout', 'nan'), ('fold', '-1'), ('gain', '0')]:
        entry = lines[1].split('\t')
        entry[lines[0].split('\t').index(field)] = invalid
        broken.append([lines[0], '\t'.join(entry), *lines[2:]])
    for data in broken:
        path.write_text('\n'.join(data) + '\n')
        with pytest.raises(ValueError, match='October'):
            master.earlier_folds(earlier, path)


def test_old_inner_scores_select_once_per_fold_without_using_the_test_score():
    earlier = master.read_earlier(master.read_tasks())
    folds = master.read_budget_choices(earlier)
    compared = {key: master.budget_comparison(values) for key, values in folds.items()}
    bigger = {key: first for key, (outcome, _, _, (first,)) in compared.items()
              if outcome == 'larger'}
    assert len(folds) == 61 and sum(map(len, folds.values())) == 122
    assert {t: sum(k == t for k, _ in bigger) for t, _ in bigger} == {
        'herg_ki': 1, 'caco2': 2, 'logd': 4, 'herg': 3, 'abagym_EGFR': 3}
    assert sum(r['requested'] in (4000, 8000) for r in bigger.values()) == 6
    assert sum(r['used'] > 2000 for r in bigger.values()) == 12
    assert sum(r['used'] >= 5000 for r in bigger.values()) == 4
    assert not any(5000 in r['grid'] for entries in folds.values() for r in entries)
    assert [k for k, v in compared.items() if v[0] == 'tie'] == [('herg', 4)]
    assert compared['caco2', 1][:3] == ('larger', .2829, .2811)
    assert compared['abagym_EGFR', 1][:3] == ('larger', .4442, .4451)
    assert bigger['abagym_EGFR', 0]['used'] == 1911
    assert bigger['logd', 3]['requested'] == 5028
    # Reversing model order cannot change a choice with one best inner score.
    assert all(master.budget_comparison(values[::-1]) == compared[key]
               for key, values in folds.items())


def test_october_heldout_scores_never_select_the_budget(tmp_path, capsys):
    earlier = master.read_earlier(master.read_tasks())
    folds = master.read_budget_choices(earlier)
    by_model = [r['heldout_comparison'] for entries in folds.values() for r in entries
                if r['heldout_comparison']]
    second = [gain for _, _, gain in by_model if gain is not None]
    assert len(by_model) == 25 and sum(gain > 0 for _, gain, _ in by_model) == 14
    assert len(second) == 17 and sum(gain > 0 for gain in second) == 9
    assert master.main(['--budget-winners']) == 0
    assert 'by budget 8/13 · first and second hybrids with matching requests 4/7' in capsys.readouterr().out
    assert master.main(['--budget-winners', 'logd']) == 0
    output = capsys.readouterr().out
    assert 'by budget 3/4 · first and second hybrids with matching requests 1/2' in output
    assert 'by budget +0.006781 · first against second hybrid -0.007067' in output
    key = ('logd', 1)
    header, *data = master.EARLIER_CHOICES.read_text().splitlines()
    index, = [i for i, line in enumerate(data) if line.startswith('logd\t1\tdnn\t')]
    path = tmp_path / 'changed.tsv'

    def change(field, value):
        values = data[index].split('\t')
        values[header.split('\t').index(field)] = value
        path.write_text('\n'.join([header, *data[:index], '\t'.join(values), *data[index+1:]]))
        return master.read_budget_choices(earlier, path)

    changed = change('larger_heldout', '1.0')
    assert master.budget_comparison(changed[key])[:3] == master.budget_comparison(folds[key])[:3]
    assert master.budget_comparison(changed[key])[3][0]['requested'] == 4022
    assert master.budget_comparison(changed[key])[3][0]['heldout_comparison'][1] < 0
    for field, bad in [('first_heldout', 'nan'), ('smaller_budget', '500'),
                       ('larger_width', '5000'), ('second_budget', '0')]:
        with pytest.raises(ValueError, match='October'):
            change(field, bad)


def test_october_choices_reject_missing_or_inconsistent_evidence(tmp_path):
    earlier = master.read_earlier(master.read_tasks())
    path = tmp_path / 'first.tsv'
    header, first, *rest = master.EARLIER_CHOICES.read_text().splitlines()
    for lines in ([header, *rest], [header, first, first, *rest]):
        path.write_text('\n'.join(lines))
        with pytest.raises(ValueError, match='October'):
            master.read_budget_choices(earlier, path)
    for field, bad in [('first_inner_score', 'NaN'), ('selected_budget', '5000'),
                       ('first_budget', '5000'), ('first_used', '2001'),
                       ('source_sha256', '0' * 64), ('model', 'other'),
                       ('metric', 'spearman'), ('inner_scores', '2000:0.3083,4000:0.3123')]:
        values = first.split('\t')
        values[header.split('\t').index(field)] = bad
        path.write_text('\n'.join([header, '\t'.join(values), *rest]))
        with pytest.raises(ValueError, match='October'):
            master.read_budget_choices(earlier, path)


def test_large_budget_report_shows_missing_tasks_and_disagreements(capsys):
    assert master.main(['--budget-winners', 'herg']) == 0
    text = capsys.readouterr().out
    assert 'Summary requested 2,000' in text and 'Ties at four decimals · 1' in text
    assert master.main(['--budget-winners', 'adme_rlm']) == 0
    assert 'no October' in capsys.readouterr().out
    assert master.main(['--budget-winners', 'broken']) == 1
    assert 'Unknown task' in capsys.readouterr().err


def test_c33_fold_counts_are_for_the_current_plan(capsys, tmp_path):
    tasks = master.read_tasks()
    assert len(tasks) == 39
    assert sum(item['c33_folds'] for item in tasks.values()) == 141
    for key, expected in [('all', '141 of 195 folds'), ('adme_rlm', 'folds 0–2 only'),
                          ('logd', 'folds 0–2 only'), ('abagym_EGFR', 'all five folds')]:
        assert master.main(['--budget-winners', key]) == 0
        output = capsys.readouterr().out
        assert expected in output
        if key == 'logd':
            assert 'No C33 result planned for folds 3 and 4' in output
            assert '5,028' in output
    path = tmp_path / 'tasks.tsv'
    lines = master.TASKS.read_text().splitlines()
    lines[1] = lines[1].rsplit('\t', 1)[0] + '\t4'
    path.write_text('\n'.join(lines))
    with pytest.raises(ValueError, match='C33 folds'):
        master.read_tasks(path)


def test_intake_distinguishes_arc_examples_from_clearance(capsys):
    assert master.main(['--intake']) == 0
    text = ' '.join(capsys.readouterr().out.split())
    assert 'Initial sweeps held' in text and 'all 9 CPU checks passed' in text
    assert 'Step 4 review only' in text and '2 saved-result checks passed' in text
    assert 'Two further RoBo6 fits with additions passed' in text
    assert '21-feature starting score is missing' in text and 'temporary registration' in text
    assert master.main(['--intake', 'Crop']) == 0
    crop = ' '.join(capsys.readouterr().out.split())
    assert '1,227 repeats among 4,800 held-out samples' in crop and 'DroneRF' not in crop
    assert master.main(['--choices', 'budgets']) == 0
    assert '54 further fold comparisons' in ' '.join(capsys.readouterr().out.split())


def test_dronerf_review_separates_diagnostics_from_initial_sweep(capsys):
    assert master.main(['--intake', 'dronerf']) == 0
    text = ' '.join(capsys.readouterr().out.split())
    assert 'initial sweep held' in text and 'Step 4 review only' in text
    assert '14 diagnostic fits and 2 saved-result checks in 105.75 seconds' in text
    assert 'temporary registration' in text and 'recovery' in text
    assert 'Type, mode and AR versus Bebop tested combined views only' in text
    assert 'zero tsfresh features' in text and 'needed 7 coefficients and had 6' in text
    assert 'RoBo6' not in text and 'Crop' not in text


def test_one_fold_can_improve_at_both_fixed_budgets_but_choose_a_third(capsys):
    assert master.main(['--budget-winners']) == 0
    report = capsys.readouterr().out
    assert '6 selected 4,000 or 8,000' in report
    assert '4,000 on 4 · 8,000 on 7 · either on 8.' in report
    assert master.main(['--budget-winners', 'logd']) == 0
    logd = capsys.readouterr().out
    assert 'in the current plan · 53 of 61' in report
    assert '4,000 or 8,000 on 8 · all larger requests on 11.' in report
    assert 'in the current plan · 3 of 5' in logd
    assert '4,000 or 8,000 on 1 · all larger requests on 2.' in logd
    assert '0 selected 4,000 or 8,000' in logd
    assert '4,000 on 1 · 8,000 on 1 · either on 1.' in logd


@pytest.mark.parametrize('host, job, partition, cluster, allowed', [
    ('arc-login01', '', '', '', False),
    ('arc-login02', '123', 'interactive', 'arc', False),
    ('arc-c297', '', 'interactive', 'arc', False),
    ('arc-c297', 'abc', 'interactive', 'arc', False),
    ('arc-c297', '123', 'medium', 'arc', False),
    ('arc-c297', '123', 'interactive', 'htc', False),
    ('arc-c297', '123', 'interactive', 'arc', True),
])
def test_interactive_command_checks_allocation_before_running_old_code(
        host, job, partition, cluster, allowed, capsys):
    assert master.main(['--next', 'live']) == 0
    command, = [s for s in capsys.readouterr().out.splitlines() if s.startswith('cd ')]
    guard = command.partition(' && ')[2].partition(' && bash tests/')[0]
    assert guard.startswith('[[') and guard.endswith(']]')
    # Exercise only the shell condition. A marker stands in for the worker.
    reply = subprocess.run(['bash', '-c', 'hostname() { echo "$example"; }\n' + guard + ' && echo allowed'],
                           env=dict(example=host, SLURM_JOB_ID=job, SLURM_JOB_PARTITION=partition,
                                    SLURM_CLUSTER_NAME=cluster), capture_output=True, text=True)
    assert (reply.returncode == 0) is allowed
    assert reply.stdout == ('allowed\n' if allowed else '')


def test_general_worker_uses_the_same_arguments_as_batch_workers(tmp_path, monkeypatch, capsys):
    assert master.main(['--next', 'live']) == 0
    command, = [s for s in capsys.readouterr().out.splitlines() if s.startswith('cd ')]
    assert command.split('papers_worker.sh ')[1].split() == [
        '--run', '/data/stat-ecr/scat9264/papers/run_2026_12_18_72fe9ec7']
    original = master.ARC.read_text()
    page = tmp_path / 'guide.md'
    monkeypatch.setattr(master, 'ARC', page)
    for bad in ('--dataset sweep:ucr_crop', '--stage model_sweep', '--unit fit__0', '--max-units 1'):
        page.write_text(original.replace(command, command + ' ' + bad))
        assert master.main(['--next', 'live']) == 1
        assert not capsys.readouterr().out


def test_advance_preview_uses_same_short_reader(monkeypatch, capsys):
    monkeypatch.setattr(master, '_check_copy', lambda *a: None)
    monkeypatch.setattr(master, 'COPY', True)
    assert master.main(['--next', 'ahead']) == 1
    assert not capsys.readouterr().out
    assert master.main(['--next', 'sessions']) == 0
    output = capsys.readouterr().out
    commands = [s for s in output.splitlines() if s.startswith('cd ')]
    assert commands == [master._arc_command('queue') + ' --ahead 39']
    assert not any(word in output for word in ('--preview-id', 'scancel', 'scontrol', 'sbatch', '--details'))


def test_paper2_open_is_explicit_and_distinct_from_progress(tmp_path, monkeypatch, capsys):
    assert master.main(['--next', 'paper2-status']) == 0
    status, = capsys.readouterr().out.splitlines()
    assert status.endswith(' -B - --progress') and 'open-paper2' not in status
    assert master.main(['--next', 'open-paper2']) == 0
    _, session, _, command = capsys.readouterr().out.splitlines()
    assert session.startswith('srun --clusters=arc -p interactive ') and '--mem=16G' in session
    assert command.endswith('python3 -Bu "$L" open-paper2 --wait')
    assert 'cc1e95d93254:tests/slurm_scripts/papers_december.py' in command
    assert not any(word in command for word in ('--preview-id', 'scancel', 'scontrol', 'sbatch'))
    original = master.ARC.read_text()
    page = tmp_path / 'guide.md'
    monkeypatch.setattr(master, 'ARC', page)
    for text in (command, session):
        page.write_text(original.replace(text, text + ' --other'))
        assert master.main(['--next', 'open-paper2']) == 1
        assert not capsys.readouterr().out


def test_paper2_shows_the_checked_preview_only(tmp_path, monkeypatch, capsys):
    assert master.main(['--next', 'paper2']) == 0
    line, = capsys.readouterr().out.splitlines()
    assert line.endswith('git --no-pager show 0ee3470aaaa5:PAPERS_LEDGER_REVIEW/paper2_arc.py | /data/stat-cadd/scat9264/py311-kirby/bin/python3 -B -')
    page = tmp_path / 'guide.md'
    page.write_text(master.ARC.read_text().replace(line, line + ' --apply'))
    monkeypatch.setattr(master, 'ARC', page)
    assert master.main(['--next', 'paper2']) == 1
    assert not capsys.readouterr().out


def test_status_uses_only_the_new_count_command(tmp_path, monkeypatch, capsys):
    assert master.main(['--next', 'status']) == 0
    line, = capsys.readouterr().out.splitlines()
    assert line == master._arc_command() + ' counts'
    assert not any(arg in line for arg in ('--details', '--preview-id', '--ahead', 'scontrol'))
    page = tmp_path / 'guide.md'
    page.write_text(master.ARC.read_text().replace(line, line + ' queue'))
    monkeypatch.setattr(master, 'ARC', page)
    assert master.main(['--next', 'status']) == 1
    assert not capsys.readouterr().out


def test_run_without_chat_only_prints_the_pinned_reader(tmp_path, monkeypatch, capsys):
    assert master.main(['--next']) == 0
    line, = capsys.readouterr().out.splitlines()
    assert line == master._arc_command()
    assert master.main(['--next', 'worker']) == 0
    assert capsys.readouterr().out.splitlines() == [line]
    assert 'git fetch --quiet --no-tags origin similarity-metrics-study' in line
    assert 'aaf2ce00d2ee:tests/slurm_scripts/papers_december.py' in line
    assert line.endswith('> "$L" && python3 -B "$L"')
    for action in ('sbatch', 'srun ', '--apply', '--preview-id', 'git pull', ' install', ' c04', ' retries'):
        assert action not in line
    guide = tmp_path / 'guide.md'
    before = master.ARC.read_text()
    monkeypatch.setattr(master, 'ARC', guide)
    for changed in [line + ' install', line.replace('aaf2ce00d2ee', 'HEAD'),
                    line.replace('next.XXXXXXXX', 'RUN_SETTINGS.json')]:
        guide.write_text(before.replace(line, changed))
        assert master.main(['--next']) == 1
        assert not capsys.readouterr().out


@pytest.mark.parametrize('action', ['queue', 'crop', 'crop-status', 'groups', 'checks', 'scores', 'c01-check'])
def test_single_command_for_queue_or_private_checks(action, tmp_path, capsys, monkeypatch):
    assert master.main(['--next', action]) == 0
    line, = capsys.readouterr().out.splitlines()
    if action in ('queue', 'groups', 'checks', 'scores', 'c01-check'):
        assert line == master._arc_command() + ' ' + action
    else:
        assert line in (master.REVIEW / 'crop.md').read_text().splitlines()
        assert line == master._arc_command() + ' ' + action
    assert not any(part in line for part in ('--preview-id', '--apply', 'git pull', ' install', 'sbatch'))
    guide = tmp_path / 'guide.md'
    guide.write_text(master.ARC.read_text().replace(line, line + ' --apply'))
    monkeypatch.setattr(master, 'ARC', guide)
    assert master.main(['--next', action]) == 1
    assert not capsys.readouterr().out


def test_october_two_thousand_as_a_reason_to_check_larger_budgets():
    from collections import Counter

    earlier = master.read_budget_choices(master.read_earlier(master.read_tasks()))
    seen = Counter()
    exceptions = []
    for key, entries in earlier.items():
        best = min if entries[0]['metric'] == 'rmse' else max
        small = best(item['grid'][k] for item in entries for k in (10, 25, 50, 100, 250, 500, 1000))
        at_limit = best(item['grid'][2000] for item in entries)
        assert at_limit != small
        first = at_limit == best(at_limit, small)
        outcome = master.budget_comparison(entries)[0]
        seen[first, outcome] += 1
        if not first and outcome == 'larger':
            exceptions.append(key)
    assert seen == {(True, 'larger'): 11, (True, 'smaller'): 10, (True, 'tie'): 1,
                    (False, 'larger'): 2, (False, 'smaller'): 37}
    assert sorted(exceptions) == [('abagym_EGFR', 1), ('abagym_EGFR', 4)]
