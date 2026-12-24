"""Synthetic CSV contents and a stub scorer. No downloads or model fits."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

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

    def score(path, named_only):
        called.append(Path(path))
        return {'target': Path(path).stem, 'rows': []}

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


def test_change_during_scoring_is_never_recorded(run, monkeypatch):
    def change_current(path, named_only):
        Path(path).write_text('changed')
        return run.score(path, named_only)

    monkeypatch.setattr(check, 'score_target', change_current)
    assert check.main() == 1
    assert not run.partial.exists()
    assert not run.output.exists()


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
