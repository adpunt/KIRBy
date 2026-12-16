"""Show the status and time of each check in an isolated Paper 3 run."""
import argparse
import json
import math
from pathlib import Path


def first_pair(root, path, key):
    """Read every saved score and show the first finite pair, without selecting on score."""
    if not path or not path.exists() or path.suffix != '.json':
        return None
    result = json.loads(path.read_text())
    files = []
    if result.get('rows_file'):
        p = Path(result['rows_file'])
        if p.resolve().is_relative_to(root.resolve()):
            files.append(p)
    layout = result.get('result_layout')
    if layout:
        names = [path.stem]
        if key == 'n46':
            names = []
            for condition in result.get('conditions_written', {}):
                detail = path.with_name(f'{path.stem}__{condition}.json')
                child = json.loads(detail.read_text())
                child_layout = child.get('result_layout', '')
                if child_layout.endswith(layout):
                    files.append(path.with_name(f'{detail.stem}__{child_layout}.rows.jsonl'))
        files.extend(path.with_name(f'{name}__{layout}.rows.jsonl') for name in names)
    pair = None
    for full in files:
        if not full.exists():
            continue
        with full.open() as data:
            for line in data:
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry.get('fold') != 0 or pair is not None:
                    continue
                a, b = (('score_cliff', 'score_non_cliff') if key == 'error_by_cliff_status'
                        else ('score_D', 'score_Dprime'))
                if all(isinstance(entry.get(k), (int, float)) and math.isfinite(entry[k])
                       for k in (a, b)):
                    pair = (entry.get('metric') or result.get('metric_name'), entry[a], entry[b])
    return pair


def report(root):
    from experiments.papers import ledger, plan
    if not ledger.read_settings(root).get('paper3_smoke'):
        raise ValueError('Expected a separate Paper 3 smoke run')
    current = ledger.PapersLedger(root)
    current.load()
    for ds, row in current.state['rows'].items():
        for step in row['stages']:
            for key, work in step['units'].items():
                status = work['status']
                if status == 'pending':
                    status = current.unit_hold_reason(row, step, key) or status
                pair = None
                if status == 'ok':
                    path = plan.result_file(root, step['name'], ds, key)
                    pair = first_pair(root, path, key)
                yield (ds, step['name'], key, status, work.get('seconds'),
                       *(pair or (None, None, None)))


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True, type=Path)
    args = parser.parse_args()
    print('First finite untreated and treated scores, or cliff and non-cliff scores for error_by_cliff_status.')
    print('Dataset\tStep\tExperiment\tStatus\tSeconds\tMetric\tFirst score\tSecond score')
    for record in report(args.run):
        print(*(v if v is not None else '—' for v in record), sep='\t')
