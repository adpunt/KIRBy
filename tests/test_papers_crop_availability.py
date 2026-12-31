"""The ARC reader reports unavailable imports without fitting models."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from PAPERS_LEDGER_REVIEW.crop_arc import availability, coverage, first, ordinary
from experiments.papers import sweep_resources
from slurm_scripts import papers_install, papers_interactive


def test_missing_encoder_does_not_hide_other_imports(monkeypatch, capsys):
    calls = []

    def encoder(view, paths):
        calls.append(view)
        if view == 'ts2vec':
            raise ValueError('No TS2Vec folder')

    def package(name):
        return SimpleNamespace(make_network=None)

    def failed():
        raise ImportError('No aeon')

    monkeypatch.setattr(availability, '_packages', failed)
    monkeypatch.setattr(availability, '_tsfresh', lambda: None)
    monkeypatch.setattr(availability, '_encoder', encoder)
    monkeypatch.setattr(availability, 'import_module', package)
    result = availability.imports({'PYTHONPATH': 'example'})
    assert calls == ['ts2vec', 't_loss', 'tst']
    assert {k for k, v in result.items() if v} == {'QUANT', 'ts2vec'}
    report = capsys.readouterr().out
    assert 'No TS2Vec folder' in report and 'No aeon' in report
    with pytest.raises(ValueError, match='ARC Crop paths'):
        availability.imports({})


def test_unchanged_normal_checkout_cannot_run_private_check(monkeypatch, tmp_path):
    monkeypatch.setattr(ordinary, 'PRODUCTION', tmp_path / 'run')
    monkeypatch.setattr(papers_interactive, 'allocation', lambda *a, **k: pytest.fail('unexpected job query'))
    with pytest.raises(ValueError, match='private Crop checkout'):
        availability.main('1' * 40)


@pytest.mark.parametrize('missing', [False, True])
def test_report_is_read_before_imports(tmp_path, monkeypatch, missing):
    revision = 'e' * 40
    run = tmp_path / 'run'
    folder = tmp_path / ('preview_' + revision) / 'PAPERS_LEDGER_REVIEW' / 'crop_arc'
    folder.mkdir(parents=True)
    monkeypatch.chdir(folder.parents[1])
    for module in (availability, coverage, first, ordinary, papers_interactive, sweep_resources):
        monkeypatch.setattr(module, '__file__', str(folder / Path(module.__file__).name))
    monkeypatch.setattr(ordinary, 'PRODUCTION', run)
    monkeypatch.setattr(papers_install, 'head', lambda repo: revision)
    events = []
    monkeypatch.setattr(papers_interactive, 'allocation',
                        lambda root, crop_task: events.append((root, crop_task)))
    monkeypatch.setattr(first, 'live_counts', lambda root: events.append(('counts', root)))
    monkeypatch.setattr(coverage, 'review', lambda root: ('review', root))
    monkeypatch.setattr(coverage, 'show', events.append)
    monkeypatch.setattr(sweep_resources, 'crop_environment', lambda *args: {'PYTHONPATH': 'paths'})

    def inspect(paths):
        assert sys.path[0] == 'paths'
        assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
        events.append(('imports', paths))
        return {'QUANT': 'unavailable' if missing else None}

    monkeypatch.setattr(availability, 'imports', inspect)
    monkeypatch.setattr(sys, 'path', sys.path.copy())
    with patch.dict(os.environ):
        if missing:
            with pytest.raises(SystemExit, match='unavailable'):
                availability.main(revision)
        else:
            availability.main(revision)
    assert events == [(run, 'ucr_crop'), ('counts', run), ('review', run),
                      ('imports', {'PYTHONPATH': 'paths'})]
    assert not run.exists()
