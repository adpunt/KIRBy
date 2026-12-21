"""Synthetic molecule lists and copied search files for the isolated worker."""
from collections import Counter
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiments.papers import ledger, pretraining_inputs as inputs, pretraining_smoke as smoke
from test_papers_pretraining_files import prepared  # noqa: F401
from test_papers_pretraining_smoke import TASK, UNIT, _write_searches, source  # noqa: F401


@pytest.mark.parametrize('explicit', [True, False])
def test_selected_builds_include_both_lists_and_activity_without_rehashing(prepared, monkeypatch, explicit):
    pt, repo = prepared
    paths = [repo / code for code in inputs.CORPORA]
    if explicit:
        pt['molecule_lists'] = dict.fromkeys(inputs.CORPORA)
    settings = dict(pretraining=pt)
    calls = Counter()
    digest = inputs.digest

    def count(path):
        calls[Path(path)] += 1
        return digest(path)

    monkeypatch.setattr(inputs, 'digest', count)
    identity = smoke._inputs(settings, 'hidden_features', paths if explicit else None)
    assert set(identity) == set(inputs.CORPORA)
    assert smoke._corpora(settings['pretraining']) == identity
    for path in paths:
        assert identity[path.name]['molecules_sha256'] == digest(path)
        assert identity[path.name]['path'] == str(path)
        assert calls[path] == 1
    activity = repo / 'chembl.pActivity'
    assert identity['chembl']['activity_sha256'] == digest(activity)
    assert calls[activity] == 1
    activity.write_text('broken\n')
    with pytest.raises(ValueError, match='pActivity'):
        smoke._inputs(settings, 'hidden_features', paths if explicit else None)


def test_unselected_list_stays_unset_but_configured_second_list_is_checked(prepared):
    pt, repo = prepared
    (repo / 'chembl_zinc15').write_text('changed\n')
    with pytest.raises(ValueError, match='Molecule list changed'):
        smoke._inputs(dict(pretraining=pt), 'chembl_activity', None)
    pt['molecule_lists']['chembl_zinc15'] = None
    assert set(smoke._inputs(dict(pretraining=pt), 'chembl_activity', None)) == {'chembl'}


def _replace_build(repo, code, field):
    build = repo / (code + '.build.json')
    record = json.loads(build.read_text())
    if field == 'source':
        record['source'] = 'other synthetic source'
    else:
        path = repo / ('chembl.pActivity' if field == 'activity_sha256' else code)
        path.write_text(path.read_text().replace('1', '11', 1) if field == 'activity_sha256'
                        else 'CCCCCCC' + path.read_text())
        record[field] = inputs.digest(path)
    build.write_text(json.dumps(record))


def test_reject_valid_replacement_lists_and_changed_search_copies(source, prepared, tmp_path, monkeypatch):
    _, repo = prepared
    _write_searches(source, monkeypatch)
    root = tmp_path / 'isolated'
    smoke.prepare(source.root, root, TASK, UNIT, write=True)
    settings = ledger.read_settings(root)
    saved = json.loads((root / 'pretraining_source.json').read_text())
    assert saved['corpora'] == smoke._corpora(settings['pretraining'])

    for code, field in [('chembl', 'activity_sha256'), ('chembl_zinc15', 'molecules_sha256'),
                        ('chembl', 'source')]:
        files = [repo / code, repo / (code + '.build.json'), repo / 'chembl.pActivity']
        original = {p: p.read_bytes() for p in files}
        _replace_build(repo, code, field)
        assert smoke._corpora(settings['pretraining']) != saved['corpora']
        with pytest.raises(ValueError, match='Changed pretraining molecule lists'):
            smoke.verify_inputs(settings, root, TASK)
        for path, contents in original.items():
            path.write_bytes(contents)

    cache = Path(ledger.search_cache(settings, smoke.SEARCH))
    for folder in ('baselines', 'fold_scores', 'papers_inputs'):
        name = next(k for k in saved['sha256'] if k.startswith(folder + '/'))
        path = cache / name
        original = path.read_bytes()
        # Trailing whitespace preserves JSON values but changes the copied bytes.
        path.write_bytes(original + b' ')
        with pytest.raises(ValueError, match='Changed pretraining search copy'):
            smoke.verify_inputs(settings, root, TASK)
        path.write_bytes(original)
    smoke.verify_inputs(settings, root, TASK)
