"""Export f44 reports to Excel. Repeat --run FOLDER for additional runs."""
import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

if __package__:
    from . import f44_analyse
else:
    import f44_analyse


IDENTITY = ['Prediction task', 'Input kind', 'Metric', 'Run']
MODEL = ['Importance method', 'Model', 'Budget (features)']
TIME = ['Total (s)', 'Importance (s)', 'Network fit (s)', 'Network including shared fits (s)']
PAIR = ['First method', 'Second method', 'View', 'Features compared']
SHEETS = {
    'Paired scores': MODEL + ['Paired folds', 'Planned folds', 'Mean single view',
                              'Mean hybrid', 'Mean gain (+ hybrid better)'],
    'Fold scores': MODEL + ['Fold', 'Best single view', 'Single score', 'Hybrid score',
                            'Gain (+ hybrid better)', 'Features', 'Allocation method', 'Internal evaluator'],
    'Time': ['Importance method', 'Completed folds'] + TIME,
    'Fold time': ['Importance method', 'Fold'] + TIME,
    'Agreement': PAIR + ['Defined folds', 'Mean Spearman'],
    'Fold agreement': PAIR + ['Fold', 'Feature count', 'Spearman', 'Reason if undefined'],
    'Issues': ['Fold', 'Status', 'Importance method', 'Second method', 'View', 'Model',
               'Budget (features)', 'Error'],
    'Settings': ['Setting', 'Value'],
}


def _records(run, report):
    for item in report['performance']:
        model = [item['method'], item['model'], item['budget']]
        yield 'Paired scores', model + [item['paired_folds'], report['n_outer_folds'],
                                        item['mean_best_single_score'], item['mean_hybrid'],
                                        item['mean_difference']]
        for f in item['per_fold']:
            yield 'Fold scores', model + [f['fold'], f['best_single_view'], f['best_single_score'],
                                          f['hybrid'], f['difference'], f['features'],
                                          f['allocation_method'], f['internal_evaluator']]
    for item in report['timings']:
        for title, entry in [('Time', item), *(('Fold time', f) for f in item['per_fold'])]:
            yield title, [item['method'], entry.get('fold', item['completed_folds']),
                          *(entry[k] for k in f44_analyse.TIMING)]
    for item in report['agreement']:
        for key, label in [('all_features', 'All'), ('nonzero_union', 'Nonzero in either method')]:
            pair = item['methods'] + [item['view'], label]
            yield 'Agreement', pair + [item[key]['defined_folds'], item[key]['mean_spearman']]
            for f in item['per_fold']:
                s = f.get(key, {})
                yield 'Fold agreement', pair + [f['fold'], s.get('features'), s.get('spearman'),
                                                s.get('reason', f.get('error'))]
    for issue in report['issues']:
        methods = issue.get('methods', [issue.get('method'), None])
        yield 'Issues', [issue['fold'], issue['status'], *methods, issue.get('view'),
                         issue.get('model'), issue.get('budget'), issue.get('error')]
    yield 'Settings', ['Run folder', str(run.resolve())]
    yield 'Settings', ['Complete', report['complete']]
    manifest = json.loads((run / 'manifest.json').read_text())
    settings = manifest.pop('settings')
    for key, value in {**manifest, **settings}.items():
        text = json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict)) else value
        yield 'Settings', [key, text]


def export(runs, output):
    try:
        import xlsxwriter
    except ImportError:
        raise SystemExit('Excel export requires the optional XlsxWriter package.') from None
    output = Path(output)
    if not runs or output.suffix.lower() != '.xlsx':
        raise ValueError('Supply at least one run and an .xlsx output file')
    output.parent.mkdir(parents=True, exist_ok=True)
    options = dict(tmpdir=str(output.parent), constant_memory=True,
                   strings_to_formulas=False, strings_to_urls=False)
    with NamedTemporaryFile(dir=output.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with xlsxwriter.Workbook(str(temp), options) as book:
            header = book.add_format(dict(bold=True, font_color='white', bg_color='#18495B',
                                          text_wrap=True, valign='vcenter'))
            gain = book.add_format(dict(num_format='+0.000000;-0.000000;0'))
            counts = dict.fromkeys(SHEETS, 1)
            for title, fields in SHEETS.items():
                sheet = book.add_worksheet(title)
                sheet.freeze_panes(1, len(IDENTITY))
                sheet.set_row(0, 36)
                sheet.write_row(0, 0, IDENTITY + fields, header)
                for col, name in enumerate(IDENTITY + fields):
                    width = 8 if name == 'Run' else 80 if name in ('Value', 'Error') else (
                        44 if 'method' in name or name in ('Prediction task', 'Setting') else 19)
                    sheet.set_column(col, col, width, gain if 'gain' in name.lower() else None)
            for number, run in enumerate(runs, 1):
                report = f44_analyse.report(run)
                identity = [report['dataset'], report['input_kind'], report['metric'], number]
                for title, values in _records(Path(run), report):
                    sheet = book.get_worksheet_by_name(title)
                    if sheet.write_row(counts[title], 0, identity + values):
                        raise ValueError(f'Excel size limit exceeded on {title}')
                    counts[title] += 1
            for title, count in counts.items():
                book.get_worksheet_by_name(title).autofilter(
                    0, 0, count - 1, len(IDENTITY) + len(SHEETS[title]) - 1)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, action='extend', nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    export(args.run, args.output)


if __name__ == '__main__':
    main()
