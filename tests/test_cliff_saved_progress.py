"""Read only synthetic classifier output files."""
import json

from experiments.cliffs import cliff_run_progress as progress


def _report(root, capsys):
    assert progress.main(['--pairs-only', '--root', str(root)]) == 0
    return capsys.readouterr().out


def _attempt(score, name='A', rep='a'):
    identity = dict(targets=['A', 'B'], representations=[rep],
                    axes=dict(pair_training_scope=['per_target', 'pooled']))
    rows = [dict(target=name, fold=f, pair_training_scope='per_target',
                 classifier_kind='twin', model='x', representation=rep,
                 pair_input='twin', potency_cutoff_log_units=2.,
                 label_rule='threshold', held_out_group='neither_seen',
                 matthews_correlation=score) for f in range(5)]
    return dict(target=name, rows=rows, _identity=identity)


def test_missing_empty_invalid_and_folds_only(tmp_path, capsys):
    assert 'Missing pair classifier output folder' in _report(tmp_path, capsys)
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    (out / 'cliff_classifier_sweep.A.fold0.json').write_text('{"rows":')
    text = _report(tmp_path, capsys)
    assert 'No regular partial file' in text
    assert 'Saved fold files = 1' in text and 'A.fold0.json' in text
    assert 'targets with scores' not in text
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    partial.write_text(' \n')
    assert 'Empty partial file' in _report(tmp_path, capsys)
    partial.write_text('{}\n[]\n' + json.dumps(_attempt('bad')) + '\n{"target":')
    text = _report(tmp_path, capsys)
    assert 'invalid or incomplete records = 4' in text
    assert 'No verified target records' in text
    assert 'targets with scores' not in text


def test_original_target_records_are_named_without_mixing_scores(tmp_path, capsys):
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    old = _attempt(.8)
    old.pop('_identity')
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    partial.write_text(json.dumps(old) + '\n')
    text = _report(tmp_path, capsys)
    assert 'excluded from scores | A' in text
    assert 'Empty partial file' not in text and '0.8000' not in text


def test_final_report_on_its_own(tmp_path, capsys):
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    final = out / 'cliff_classifier_sweep.json'
    final.write_text(json.dumps(dict(seconds=42, per_target=[_attempt(.6789)]), indent=2))
    text = _report(tmp_path, capsys)
    assert str(final) in text and '42 seconds for one session' in text
    assert 'scores and completion unverified' in text
    assert 'No regular partial file' in text
    assert '0.6789' not in text


def test_progress_reports_incomplete_fits_without_mixing_scores(tmp_path, capsys):
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    (out / 'cliff_classifier_sweep.A.fold0.fits.jsonl').write_text('{"interrupted":')
    good = _attempt(.6789)
    broken = dict(good, rows=good['rows'][:1], errors={'fit': 'cannot fit'})
    (out / 'cliff_classifier_sweep.partial.jsonl').write_text(
        json.dumps(good) + '\n' + json.dumps(broken) + '\n')
    text = _report(tmp_path, capsys)
    assert 'cannot fit' in text and 'individual fits' in text
    assert '0.6789' not in text


def test_keep_settings_separate_and_exclude_unverified_rows(tmp_path, capsys):
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    smoke = _attempt(.9876)
    smoke['_identity']['smoke'] = True
    fold0 = _attempt(.9876)
    fold0['rows'] = fold0['rows'][:1]
    old = _attempt(.9876, 'pooled')
    pooled = _attempt(.1234, 'B')
    pooled['target'] = 'pooled'
    for row in old['rows'] + pooled['rows']:
        row['pair_training_scope'] = 'pooled'
    records = [_attempt(.1), _attempt(.3, 'B'), _attempt(.6, rep='b'),
               smoke, fold0, old, pooled]
    partial.write_text('bad\n' + '\n'.join(map(json.dumps, records)))
    text = _report(tmp_path, capsys)
    assert text.count('Separate sweep settings') == 2
    assert '0.1000 0.2000 0.3000 (2)' in text
    assert '0.6000 0.6000 0.6000 (1)' in text
    assert '0.1234 0.1234 0.1234 (1)' in text
    assert '0.9876' not in text
    assert 'smoke records = 1' in text
    assert 'records with only fold 0 = 1' in text
    assert 'earlier combined records without target names = 1' in text
    assert 'invalid or incomplete records = 1' in text


def test_combined_and_separate_scores_must_describe_the_same_inputs(tmp_path, capsys):
    out = tmp_path / 'cliff_pair_sweep'
    out.mkdir()
    partial = out / 'cliff_classifier_sweep.partial.jsonl'
    single = _attempt(.1111, 'A')
    single['_identity']['inputs'] = {'A': 'new'}
    other = _attempt(.2222, 'B')
    other['_identity']['inputs'] = {'B': 'unchanged'}
    combined = _attempt(.9876, 'B')
    combined['target'] = 'pooled'
    combined['_identity']['inputs'] = {'A': 'old', 'B': 'unchanged'}
    for score in combined['rows']:
        score['pair_training_scope'] = 'pooled'

    def report(*items):
        partial.write_text('\n'.join(map(json.dumps, items)))
        return _report(tmp_path, capsys)

    text = report(combined, other, single)
    assert 'Excluded pooled scores after input changes for A' in text
    assert '0.9876' not in text and '0.2222' in text and '0.1111' in text
    text = report(single, other, combined)
    assert 'Excluded A scores after input changes for A' in text
    assert '0.1111' not in text and '0.2222' in text and '0.9876' in text
