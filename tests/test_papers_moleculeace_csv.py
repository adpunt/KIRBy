"""Synthetic CSV contents and a stub scorer. No downloads or model fits."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from _papers_moleculeace_fixture import benchmark_source
from experiments import opig_moleculeace_cliff_check as check
from experiments.papers.paper3_results import MOLECULEACE_TARGETS


@pytest.fixture
def run(monkeypatch, tmp_path):
    folder = tmp_path / 'inputs'
    folder.mkdir()
    files = [folder / f'{name}.csv' for name in sorted(MOLECULEACE_TARGETS)]
    for path in files:
        path.write_bytes(path.stem.encode())
    output = tmp_path / 'result.json'
    partial = tmp_path / 'result.json.partial.jsonl'
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPER3_SMOKE', '1')
    monkeypatch.setattr(sys, 'argv', ['check', '--no-fetch', '--data-dir', str(folder),
                                      '--output', str(output)])
    monkeypatch.setattr(check, 'fetch', lambda *a: pytest.fail('Unexpected download'))
    monkeypatch.setattr(check, 'installed_package_files', lambda: pytest.fail('Unexpected package data'))
    called = []
    monkeypatch.setattr(check.cr, 'SIMILARITY_NEEDS', {'ecfp4': 'smiles'})
    monkeypatch.setattr(check.cr, 'GAP_CRITERIA', ['gap'])

    def score(path, named_only):
        called.append(Path(path))
        target = Path(path).stem
        row = dict(fold=0, scope='per_fold', similarity='ecfp4', gap='gap', similarity_used_labels=False,
                   n_cliff_pairs_ours=1, n_similar_pairs=2, gap_cutoff_label_units=1.,
                   n_cliff_molecules_ours=2, **check.cr.score_against_labels([1, 1, 0, 0], [1, 0, 1, 0]))
        fold = dict(fold=0, target=target, n_molecules=4, n_cliff_molecules_moleculeace=2,
                    n_unique_smiles=4, label_median_absolute_deviation=.5,
                    scope='per_fold', rows=[row], errors={})
        return dict(target=target, n_molecules=5, scope='per_fold', rows=[row], per_fold=[fold])

    monkeypatch.setattr(check, 'score_target', score)
    return SimpleNamespace(files=files, output=output, partial=partial, called=called, score=score)


def test_only_current_target_digests_resume(run):
    assert check.main() == 0
    assert run.called == run.files
    records = [json.loads(line) for line in run.partial.read_text().splitlines()]
    expected = {p.stem: hashlib.sha256(p.read_bytes()).hexdigest() for p in run.files}
    for rows in (records, json.loads(run.output.read_text())['per_target']):
        assert {r['target']: r['_moleculeace_input'] for r in rows} == expected

    # A same-size change, a legacy record, a different hash and a different run.
    changed = run.files[0]
    changed.write_bytes(changed.read_bytes()[::-1])
    del records[1]['_moleculeace_input']
    records[2]['_moleculeace_input'] = '0' * 64
    records[3]['_identity']['smoke'] = False
    # A later stale record must leave the valid record for this target available.
    records.append(dict(records[4], _moleculeace_input='1' * 64))
    interrupted = ''.join(json.dumps(r) + '\n' for r in records) + '{"target":'
    run.partial.write_text(interrupted)
    run.called.clear()
    assert check.main() == 0
    assert run.called == run.files[:4]
    assert run.partial.read_text().startswith(interrupted + '\n')
    expected[changed.stem] = hashlib.sha256(changed.read_bytes()).hexdigest()
    rows = json.loads(run.output.read_text())['per_target']
    assert {r['target']: r['_moleculeace_input'] for r in rows} == expected
    run.called.clear()
    assert check.main() == 0
    assert not run.called


def test_attempt_reports_distinct_targets_and_skips_an_interrupted_record(run, capsys):
    assert check.main() == 0
    assert 'MoleculeACE progress: 30/30 targets saved' in capsys.readouterr().out
    expected = json.loads(run.output.read_bytes())['per_target']
    complete = run.partial.read_bytes().splitlines(keepends=True)
    run.partial.write_bytes(b''.join(complete[1:] + [complete[1]]) + b'{"target":"\\xe2')
    run.called.clear()
    assert check.main() == 0
    progress = [s for s in capsys.readouterr().out.splitlines() if s.startswith('MoleculeACE progress:')]
    assert progress == ['MoleculeACE progress: 29/30 targets saved', 'MoleculeACE progress: 30/30 targets saved']
    assert run.called == run.files[:1]
    assert json.loads(run.output.read_bytes())['per_target'] == expected
    run.called.clear()
    assert check.main() == 0 and not run.called
    assert json.loads(run.output.read_bytes())['per_target'] == expected


def test_papers_never_appends_to_a_linked_comparison(run):
    other = run.partial.with_name('previous.jsonl')
    other.write_text('earlier result')
    run.partial.symlink_to(other)
    assert check.main() == 1 and not run.called
    assert other.read_text() == 'earlier result'


def test_change_during_scoring_is_never_recorded(run, monkeypatch):
    def change_current(path, named_only):
        Path(path).write_text('changed')
        return run.score(path, named_only)

    monkeypatch.setattr(check, 'score_target', change_current)
    assert check.main() == 1
    assert not run.partial.exists()
    assert not run.output.exists()


def test_partial_score_needs_the_matthews_correlation(run):
    assert check.main() == 0
    records = [json.loads(line) for line in run.partial.read_text().splitlines()]
    for rows in (records[1]['rows'], records[1]['per_fold'][0]['rows']):
        del rows[0]['matthews_correlation']
    run.partial.write_text(''.join(json.dumps(rec) + '\n' for rec in records))
    run.called.clear()
    assert check.main() == 0
    assert run.called == run.files[1:2]
    assert json.loads(run.output.read_text())['pooled'][0]['matthews_correlation_pooled'] == 0.


@pytest.mark.parametrize('part,field,value', [
    ('score', 'n_similar_pairs', -1), ('score', 'n_similar_pairs', 7),
    ('score', 'n_cliff_pairs_ours', None), ('score', 'n_cliff_pairs_ours', 2),
    ('score', 'n_cliff_pairs_ours', 0), ('score', 'n_cliff_pairs_ours', True),
    ('score', 'gap_cutoff_label_units', None), ('score', 'gap_cutoff_label_units', float('nan')),
    ('score', 'gap_cutoff_label_units', -1.), ('score', 'n_ours', 2.0),
    ('score', 'fold', False), ('fold', 'fold', False), ('fold', 'n_unique_smiles', 5),
    ('fold', 'label_median_absolute_deviation', None), ('fold', 'label_median_absolute_deviation', -1.),
])
def test_only_the_target_with_unusable_fold_or_pair_evidence_is_repeated(run, part, field, value):
    assert check.main() == 0
    records = [json.loads(line) for line in run.partial.read_text().splitlines()]
    damaged = records[1]
    fold = damaged['per_fold'][0]
    entry = fold if part == 'fold' else fold['rows'][0]
    if value is None:
        del entry[field]
    else:
        entry[field] = value
    damaged['rows'] = fold['rows']
    run.partial.write_text(''.join(json.dumps(rec) + '\n' for rec in records))
    run.called.clear()
    assert check.main() == 0
    assert run.called == run.files[1:2]
    assert len(json.loads(run.output.read_text())['per_target']) == len(run.files)


def test_papers_rejects_unreadable_cliff_labels(tmp_path, monkeypatch):
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.setenv('KIRBY_PAPER3', '1')
    bad = tmp_path / 'invalid.csv'
    bad.write_text('smiles,y [pEC50/pKi],cliff_mol\nC,1.0,unknown\n')
    with pytest.raises(ValueError, match='Invalid MoleculeACE inputs'):
        check.score_target(bad)


def test_incomplete_target_keeps_the_previous_file_and_valid_scores(run, monkeypatch):
    assert check.main() == 0
    previous = run.output.read_bytes()
    run.files[1].write_text('new')
    run.called.clear()

    def incomplete(path, named_only):
        result = run.score(path, named_only)
        result['rows'][0]['matthews_correlation'] = 0.99
        return result

    with monkeypatch.context() as patch:
        patch.setattr(check, 'score_target', incomplete)
        assert check.main() == 1
    assert run.called == run.files[1:2]
    assert run.output.read_bytes() == previous
    run.called.clear()
    assert check.main() == 0
    assert run.called == run.files[1:2]


def test_change_to_resumed_target_prevents_publication(run, monkeypatch):
    assert check.main() == 0
    before = run.output.read_bytes()
    run.files[-1].write_text('needs a new score')
    run.called.clear()

    def change_previous(path, named_only):
        run.files[0].write_text('changed while scoring the last target')
        return run.score(path, named_only)

    monkeypatch.setattr(check, 'score_target', change_previous)
    assert check.main() == 1
    assert run.called == run.files[-1:]
    assert run.output.read_bytes() == before


@pytest.mark.parametrize('problem', ['wrong', 'missing', 'duplicate'])
def test_papers_requires_the_distinct_benchmark_targets(run, problem, capsys):
    if problem == 'duplicate':
        names = [p.stem for p in run.files]
        names[-1] = names[0]
        sys.argv.extend(['--targets', ','.join(names)])
    else:
        run.files[0].rename(run.files[0].with_name('wrong.csv' if problem == 'wrong' else 'missing.txt'))
    assert check.main() == 2
    assert '30 distinct MoleculeACE' in capsys.readouterr().err
    assert not run.called


@pytest.mark.parametrize('unset', ['KIRBY_PAPERS_RUN', 'KIRBY_PAPER3'])
def test_other_runs_keep_their_original_partial_format(run, monkeypatch, unset):
    monkeypatch.delenv(unset)
    sys.argv.extend(['--targets', run.files[0].stem])
    assert check.main() == 0
    assert '_moleculeace_input' not in json.loads(run.partial.read_text())
    assert '_moleculeace_input' not in json.loads(run.output.read_text())['per_target'][0]
    assert check.main() == 0
    assert run.called == run.files[:1]


def test_missing_papers_folder_never_uses_installed_files(run, monkeypatch):
    monkeypatch.setattr(sys, 'argv', ['check', '--no-fetch', '--data-dir', str(run.output.parent / 'missing'),
                                      '--output', str(run.output)])
    assert check.main() == 2
    assert not run.called and not run.output.exists()

def test_keep_completed_folds_within_a_target(tmp_path, monkeypatch):
    from experiments.cliffs import moleculeace_agreement, pair_checkpoints

    monkeypatch.setenv("KIRBY_PAPER3", "1")
    monkeypatch.setenv("KIRBY_PAPERS_RUN", str(tmp_path))
    monkeypatch.delenv("KIRBY_PAPER3_SMOKE", raising=False)
    src = tmp_path / "CHEMBL1862_Ki.csv"
    src.write_text(benchmark_source())
    saved = tmp_path / 'comparison.json.folds.jsonl'
    inputs = {src.stem: pair_checkpoints._file(src)}

    def resume():
        progress = check.FoldProgress(saved, inputs)
        return check.score_target(src, verbose=False, progress=progress)

    score = check._score_rows
    target = check.score_target(src, verbose=False)
    calls = []
    interrupt = True

    def run_fold(*args):
        if interrupt and len(calls) == 2:
            raise KeyboardInterrupt
        calls.append(len(args[1]))
        return score(*args)

    monkeypatch.setattr(check, '_score_rows', run_fold)
    with pytest.raises(KeyboardInterrupt):
        resume()
    first = saved.read_bytes()
    assert len(first.splitlines()) == 2
    assert len(calls) == 2
    with saved.open('ab') as fh:
        fh.write(b'{"interrupted":')
    interrupt = False
    assert resume() == target
    assert saved.read_bytes().startswith(first)
    assert len(calls) == 5
    calls.clear()
    previous = saved.read_bytes()
    assert resume() == target and not calls and saved.read_bytes() == previous

    # A changed count, a damaged score and a different training split each
    # invalidate just one saved fold.
    lines = previous.splitlines()
    one = json.loads(lines[0])
    one['result']['rows'][0]['n_similar_pairs'] += 1
    lines[0] = json.dumps(one).encode()
    another = json.loads(lines[1])
    another.pop('_sha256')
    another['n_train'] -= 1
    lines[1] = json.dumps(pair_checkpoints.sealed(another)).encode()
    saved.write_bytes(b'\n'.join(lines) + b'\n')
    assert resume() == target and len(calls) == 2
    calls.clear()
    splitter = moleculeace_agreement.scaffold_folds

    def changed(*args):
        folds = splitter(*args)
        fold, train, held = folds[-1]
        folds[-1] = (fold, train[::-1], held)
        return folds

    monkeypatch.setattr(moleculeace_agreement, 'scaffold_folds', changed)
    resume()
    assert len(calls) == 1
    calls.clear()
    assert not check.FoldProgress(saved, {src.stem: '0' * 64}).records
    with monkeypatch.context() as patch:
        patch.setattr(check.cr, 'GAP_COMPARISON', '<')
        assert not check.FoldProgress(saved, inputs).records
    prior = saved.read_bytes()
    assert not check.FoldProgress(saved, inputs, force=True).records
    copy, = tmp_path.glob(saved.name + '.prior-*')
    assert copy.read_bytes() == prior
    saved.symlink_to(copy)
    with pytest.raises(ValueError, match='private'):
        resume()
    assert copy.read_bytes() == prior


def test_fingerprints_reused_but_held_out_labels_and_molecules_cannot_affect_training(tmp_path, monkeypatch):
    import numpy as np
    from experiments.cliffs import moleculeace_agreement
    from experiments.papers.check_moleculeace_files import read_source

    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv('KIRBY_PAPER3_SMOKE', raising=False)
    path = tmp_path / 'CHEMBL1862_Ki.csv'
    path.write_text(benchmark_source())
    smiles, y, flags = read_source(path)
    indices = np.arange(len(y))
    # Freeze the assignment before changing either structure or activity.
    folds = [(f, indices[indices // 2 != f], indices[indices // 2 == f]) for f in range(5)]
    monkeypatch.setattr(moleculeace_agreement, 'scaffold_folds', lambda *args: folds)
    fingerprints, pairs = [], []
    build = check.cr._bits_from
    rule = check.cr.SIMILARITY_CRITERIA['stereoisomer_pairs']

    def bits(mols, kind, n_bits):
        fingerprints.append((kind, n_bits, len(mols)))
        return build(mols, kind, n_bits)

    def counted(ctx):
        pairs.append(ctx.n)
        return rule(ctx)

    monkeypatch.setattr(check.cr, '_bits_from', bits)
    monkeypatch.setitem(check.cr.SIMILARITY_CRITERIA, 'stereoisomer_pairs', counted)
    actual = check.score_target(path, verbose=False)['per_fold']
    assert pairs == [8] * 5
    assert len(fingerprints) == 5
    assert ('ecfp4', 1024, 10) in fingerprints and ('ecfp4', 2048, 10) in fingerprints
    for f, train, _ in folds:
        ctx = check.cr.CliffContext(y[train], smiles=[smiles[i] for i in train], dataset_name=path.stem)
        isolated = check._score_rows(ctx, np.asarray(flags, dtype=bool)[train], 0, False, False)
        isolated.update(scope='per_fold', fold=f)
        for item in isolated['rows']:
            item.update(scope='per_fold', fold=f, similarity_used_labels=False)
        assert actual[f] == isolated

    lines = path.read_text().splitlines()
    lines[1:3] = ['CCO,100,1', 'N,-100,0']
    path.write_text('\n'.join(lines) + '\n')
    changed = check.score_target(path, verbose=False)['per_fold']
    assert changed[0] == actual[0]
    assert changed[1] != actual[1]


@pytest.mark.parametrize('report', ['independent', 'definitions', 'model'])
def test_moleculeace_zero_agreement_precedes_inverse_and_undefined(report):
    from experiments.cliffs import moleculeace_agreement, moleculeace_cliff_model

    # The supplied labels are the same two positives and two negatives for each comparison.
    cases = [('constant', None, (0, 0, 2, 2)), ('inverse', -1.0, (0, 2, 2, 0)),
             ('zero', 0.0, (1, 1, 1, 1)), ('same', 1.0, (2, 0, 0, 2)),
             ('also zero', 0.0, (1, 1, 1, 1))]
    records = []
    for name, score, (tp, fp, fn, tn) in cases:
        records.append(dict(fold=0, definition_scope='per_fold', scope='per_fold',
                            definition=name, similarity=name, gap='absolute_1',
                            both=tp, ours_only=fp, theirs_only=fn, neither=tn, n_molecules=4,
                            matthews_correlation=score, coefficient='tanimoto', is_reference=False,
                            similarity_setting=0.90, similarity_used_labels=False, representation='ecfp4',
                            gap_form='absolute', gap_setting=1, arm='model', what_it_is=name, model=name))
    results = [{'rows': records}]
    if report == 'independent':
        summary = check.pool(results)
        key = 'matthews_correlation_pooled'
    elif report == 'definitions':
        summary = moleculeace_agreement.pool(results)
        key = 'matthews_correlation_pooled'
    else:
        summary = moleculeace_cliff_model.summarise(results)
        key = 'matthews_correlation_median'
    assert [item[key] for item in summary] == [1.0, 0.0, 0.0, -1.0, None]


def test_verify_moleculeace_gap_and_named_results(tmp_path, monkeypatch):
    """A matching target summary alone does not establish a valid fold."""
    from experiments.papers.paper3_results import check_benchmark_target

    monkeypatch.setenv('KIRBY_PAPER3', '1')
    monkeypatch.setenv('KIRBY_PAPERS_RUN', str(tmp_path))
    monkeypatch.delenv('KIRBY_PAPER3_SMOKE', raising=False)
    path = tmp_path / 'CHEMBL1862_Ki.csv'
    path.write_text(benchmark_source())
    target = check.score_target(path, verbose=False)
    # Read the duplicated summaries as independent records, as on a restart.
    target = json.loads(json.dumps(target))
    folds = list(range(5))
    check_benchmark_target(target, folds)
    first = target['per_fold'][0]

    def reject(record, key, bad, message):
        with monkeypatch.context() as change:
            change.setitem(record, key, bad)
            current = [r for f in target['per_fold'] for r in f['rows']]
            with pytest.raises(ValueError, match=message):
                check_benchmark_target(dict(target, rows=current), folds)

    for gap in check.cr.GAP_CRITERIA:
        if gap != 'solved_target_15pct':
            record = next(r for r in first['rows'] if r['gap'] == gap)
            reject(record, 'gap_cutoff_label_units', record['gap_cutoff_label_units'] + .5, 'cutoff')
    # A constant but wrong cutoff shared across the similarity rules is also invalid.
    with monkeypatch.context() as change:
        for r in first['rows']:
            if r['gap'] == 'absolute_1':
                change.setitem(r, 'gap_cutoff_label_units', 2.)
        with pytest.raises(ValueError, match='absolute_1 cutoff'):
            check_benchmark_target(target, folds)

    reject(first, 'label_median_absolute_deviation',
           first['label_median_absolute_deviation'] + 1, 'cutoff')
    reject(first, 'pct_cliff_molecules_moleculeace', 101., 'pct_cliff')
    reject(first['rows'][0], 'pct_cliff_molecules_ours', 101., 'pct_cliff')
    named = first['named_rules']
    reject(named, 'moleculeace', named['n01'], 'moleculeace result')
    reject(named['moleculeace'], 'matthews_correlation', .237, 'moleculeace result')
    reject(named, 'dablander', named['moleculeace'], 'dablander result')
    check_benchmark_target(target, folds)
