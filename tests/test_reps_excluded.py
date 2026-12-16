"""KIRBY_SEARCH_REPS_EXCLUDE: the representation names a search leaves out.

The representations are not one of the six settings a search covers
(decided_grid.AXES), so a search whose candidate list is shorter can only be made
by shortening the list the caller builds. These check the one reader of that
variable and the two places that apply it.
"""
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for p in (REPO / 'src', REPO / 'tests', REPO / 'tests' / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments import decided_grid as DG       # noqa: E402


@pytest.fixture(autouse=True)
def _clear(monkeypatch):
    monkeypatch.delenv('KIRBY_SEARCH_REPS_EXCLUDE', raising=False)


def test_unset_changes_nothing(capsys):
    names = ['mhg_gnn', 'mordred', 'grover', 'ecfp4']
    assert DG.reps_excluded_env() == []
    assert DG.drop_excluded_reps(names, 'logd', 'general') == names
    assert capsys.readouterr().out == ''


def test_named_representations_come_out(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', 'mordred,grover')
    assert DG.reps_excluded_env() == ['mordred', 'grover']
    kept = DG.drop_excluded_reps(['mhg_gnn', 'mordred', 'grover', 'ecfp4'],
                                 'logd', 'general')
    assert kept == ['mhg_gnn', 'ecfp4']


def test_order_is_kept(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', 'avalon')
    assert DG.drop_excluded_reps(['pdv', 'avalon', 'ecfp4', 'maccs']) == [
        'pdv', 'ecfp4', 'maccs']


def test_a_name_this_list_never_had_is_reported_not_raised(monkeypatch, capsys):
    # mordred is in nine of the eleven Papers 2 and 3 molecular lists and not in
    # caco2's, so a list that never had it is not an error.
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', 'mordred')
    kept = DG.drop_excluded_reps(['graph_kernel', 'ecfp4'], 'caco2', 'general')
    assert kept == ['graph_kernel', 'ecfp4']
    out = capsys.readouterr().out
    assert 'mordred' in out and 'not' in out


def test_a_name_the_code_has_no_place_for_raises(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', 'mordrd')
    with pytest.raises(ValueError) as e:
        DG.reps_excluded_env()
    assert 'mordrd' in str(e.value)


def test_a_builder_only_name_does_not_raise(monkeypatch):
    # dimenetpp, schnet and unimol have a builder in get_representations and are
    # in no dataset's list and in no preset.
    for name in ('dimenetpp', 'schnet', 'unimol'):
        monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', name)
        assert DG.reps_excluded_env() == [name]


def test_builder_names_are_read_from_the_source():
    names = DG._builder_rep_names()
    assert 'ecfp4' in names and 'dimenetpp' in names
    assert len(names) > 30


def test_leaving_nothing_raises(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', 'ecfp4,maccs')
    with pytest.raises(ValueError) as e:
        DG.drop_excluded_reps(['ecfp4', 'maccs'], 'logd', 'general')
    assert 'no representation at all' in str(e.value)


def test_whitespace_and_empty_entries(monkeypatch):
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', ' mordred , , grover ')
    assert DG.reps_excluded_env() == ['mordred', 'grover']
    monkeypatch.setenv('KIRBY_SEARCH_REPS_EXCLUDE', '   ')
    assert DG.reps_excluded_env() == []
