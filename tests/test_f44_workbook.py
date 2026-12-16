"""Read back the optional workbook from synthetic f44 results."""
import json
from pathlib import Path
import sys

import pytest

pytest.importorskip('xlsxwriter')
openpyxl = pytest.importorskip('openpyxl')
sys.path.insert(0, str(Path(__file__).resolve().parent / 'experiments' / 'framework'))
import f44_workbook as workbook


def synthetic(folder, lower):
    settings = dict(dataset=folder.name, input_kind='per_series' if lower else 'per_time_step',
                    views=['raw'], models=['model'], budgets=[2], methods=['a@net', 'b'],
                    n_outer_folds=2, internal_evaluators=['fake'], allocation_methods=['fixed'])
    manifest = dict(settings=settings, metric='rmse' if lower else 'daily_ic',
                    lower_is_better=lower, run_id=folder.name, code='abc123')
    folder.mkdir()
    (folder / 'manifest.json').write_text(json.dumps(manifest))
    for fold in range(2):
        path = folder / f'fold_{fold}'
        path.mkdir()
        for method in settings['methods']:
            identity = dict(method=method, fold=fold, run_id=folder.name)
            score = dict(model='model', budget=2, features=2, best_single_view='raw',
                         best_single_score=.5, hybrid=.25, internal_evaluator='fake',
                         allocation_method='fixed')
            result = dict(identity, status='ok', scores=[score], seconds=10,
                          importance_seconds=4, network_seconds=2, shared_network_seconds=3,
                          importance=dict(raw=[1, 0, 2]))
            if lower and fold == 1:
                if method == 'b':
                    continue
                result = dict(identity, status='timeout', error='=test')
            (path / f'{method}.json').write_text(json.dumps(result))
    return folder


def test_separate_tasks_with_incomplete_folds(tmp_path):
    a = synthetic(tmp_path / 'first', True)
    b = synthetic(tmp_path / 'second', False)
    output = tmp_path / 'results.xlsx'
    workbook.main(['--run', str(a), '--run', str(b), '--output', str(output)])
    book = openpyxl.load_workbook(output)
    assert book.sheetnames == list(workbook.SHEETS)
    for sheet in book:
        assert sheet.auto_filter.ref and sheet.freeze_panes == 'E2'
        assert list(next(sheet.values))[:4] == workbook.IDENTITY

    def values(title):
        return list(book[title].values)[1:]

    paired = values('Paired scores')
    assert len(paired) == 4
    assert paired[0][:4] == ('first', 'per_series', 'rmse', 1)
    assert paired[0][-5:] == (1, 2, .5, .25, .25)
    assert paired[2][:4] == ('second', 'per_time_step', 'daily_ic', 2)
    assert paired[2][-5:] == (2, 2, .5, .25, -.25)
    assert [v[11] for v in values('Fold scores')] == [.25] * 2 + [-.25] * 4
    assert values('Time')[2][-5:] == (2, 20, 8, 4, 6)
    assert values('Fold time')[0][-4:] == (10, 4, 2, 3)
    assert values('Agreement')[0][-2:] == (1, 1)
    assert values('Fold agreement')[1][-1] == 'Fewer than 3 features'
    assert [v[5] for v in values('Issues')] == ['timeout', 'missing']
    assert book['Issues']['L2'].data_type == 's'
    settings = {v[4]: v[5] for v in values('Settings') if v[3] == 1}
    assert settings['Complete'] is False and settings['code'] == 'abc123'
    assert json.loads(settings['methods']) == ['a@net', 'b']
    assert settings['Run folder'] == str(a.resolve())


def test_preserve_previous_workbook_when_input_breaks(tmp_path):
    run = synthetic(tmp_path / 'task', False)
    output = tmp_path / 'results.xlsx'
    workbook.export([run], output)
    before = output.read_bytes()
    with pytest.raises(FileNotFoundError):
        workbook.export([run, tmp_path / 'missing'], output)
    assert output.read_bytes() == before
    assert set(tmp_path.iterdir()) == {output, run}
