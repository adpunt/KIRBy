"""Validate saved Paper 3 noise results or run local crash checks on Seagate."""
import json
from pathlib import Path
import os
import signal
import subprocess
import sys
import tempfile
import time


LAYOUT_SUFFIX = '__paper3_20261216_v2'
STRUCTURE = ('sources', 'repeat_measurements', 'real_censoring')


def score_file(path, summary):
    return path.with_name(f"{path.stem}__{summary['result_layout']}.rows.jsonl")


def score_count(summary):
    counts = summary.get('rows') or summary.get('similarity') or {}
    return counts.get('rows_on_disk_at_start', 0) + counts.get('rows_written_this_run', 0)


def expected_passes(summary):
    """The noise levels and repetitions for one injected condition."""
    condition = summary['noise_condition']
    passes = {(level, rep) for level in summary['levels'] if level
              for rep in range(summary['draws_per_nonzero_level'])}
    if (condition in ('gaussian', 'uniform')
            or summary['experiment'].startswith(('n46_', 'n47_'))):
        passes.add((0, 0))
    return passes


def validate_result(path, dataset, unit_key, expected_folds, summary):
    """Check the summary and companion files without reading millions of scores under the ledger lock."""
    path = Path(path)
    exp, _, condition = unit_key.partition('__')
    folds = list(expected_folds)

    def require(ok, reason):
        if not ok:
            raise ValueError(f'{path}: {reason}')

    stem = f'{dataset}__{condition}' if condition else dataset
    require(path.stem == stem, 'wrong prediction task or condition')
    require(summary.get('dataset', dataset) == dataset, 'wrong prediction task')
    if summary.get('skipped') and summary.get('policy') == 'condition_needs_groups':
        from experiments.papers.plan import CHECKPOINT
        require(dataset not in CHECKPOINT and condition in ('grouped_flip', 'grouped_shifted')
                and summary.get('noise_condition') == condition, 'unexpected skipped condition')
        return
    require(str(summary.get('result_layout')).endswith(LAYOUT_SUFFIX), 'old noise result')
    require(not summary.get('skipped') and summary.get('result_status') == 'ok',
            'missing measurements')
    fp = summary.get('input_fingerprint') or {}
    require(fp.get('labels_hash') is not None and fp.get('n_splits') == 5,
            'missing training data identity or wrong outer split')
    if not condition and exp == 'n46':
        require(set(summary.get('conditions_written', {})) == set(STRUCTURE),
                'missing structure results')
        for name in STRUCTURE:
            part = path.with_name(f'{dataset}__{name}.json')
            detail = json.loads(part.read_text())
            require(detail.get('input_fingerprint', {}).get('labels_hash') == fp['labels_hash'],
                    'inconsistent training labels')
            validate_result(part, dataset, f'n46__{name}', folds, detail)
        return
    require(fp.get('only_folds') == folds, 'wrong requested folds')
    require(summary.get('experiment') == path.parent.name and path.parent.name.startswith(exp + '_'),
            'wrong experiment')
    if (condition in ('repeat_measurements', 'real_censoring') and summary.get('not_applicable')
            and 'noise_condition' not in summary):
        return
    require(summary.get('noise_condition', summary.get('part')) == condition, 'wrong noise condition')
    require(summary.get('n_folds') == 5, 'wrong outer fold count')
    if condition != 'real_censoring':
        require(summary.get('folds_run') == folds, 'wrong completed folds')
    require(not any('inject|' in k for k in summary.get('errors', {})), 'noise injection failed')
    if condition not in STRUCTURE and condition != 'labels_as_delivered':
        require(summary.get('draws_per_nonzero_level') == (1 if condition == 'censoring' else 3),
                'wrong repetition count')
        if summary.get('task_type') == 'classification':
            from experiments.dataset_policy import CLASSIFICATION_NOISE_LEVELS
            levels = list(CLASSIFICATION_NOISE_LEVELS)
        else:
            small = (dataset in ('qm9', 'qm9_mu', 'qm9_alpha') or
                     summary.get('knn_group') == 'full_knn' or
                     ('knn_group' not in summary and fp['n_samples'] <= 5000))
            if condition == 'censoring':
                levels = [0, .10, .25, .40] if small else [0, .25]
            else:
                levels = [0, .5, 1, 1.5] if small else [0, 1]
        require(summary.get('levels') == levels, 'wrong noise levels')
        if exp in ('n43', 'n44', 'n45'):
            require({tuple(p) for p in summary.get('passes', [])} == expected_passes(summary),
                    'incomplete noise levels or repetitions')
        if exp == 'n44':
            require(summary.get('cutoff_sweep') is None and summary.get('cliff_definitions_named') is None,
                    'expected the standard cleanup run')
    if exp == 'n45':
        require(summary.get('units_computed_this_run', 0) + summary.get('units_resumed', 0) > 0,
                'missing detector grades')
        graded = summary.get('summary', {})
        require(set(graded.get('ceiling', {})) == {f'{lv:g}' for lv, _ in expected_passes(summary)},
                'incomplete detector grading')
        if condition in ('gaussian', 'uniform'):
            real = json.loads(path.with_name(f'{dataset}__real_noise.json').read_text())
            require(real.get('experiment') == summary['experiment'] and
                    real.get('input_fingerprint') == fp and 'database_disagreement' in real and
                    'curator_flag' in real, 'missing or stale grading of the labels as delivered')
            if not all(real[key].get('skipped') for key in ('database_disagreement', 'curator_flag')):
                per_fold = real.get('per_fold', {})
                require(set(per_fold) == set(map(str, folds))
                        and all(not v.get('error') for v in per_fold.values())
                        and real.get('per_row_scores_keys')
                        and path.with_name(f'{dataset}__real_noise_per_row.npz').is_file(),
                        'incomplete real-noise detector grades')
        if condition in ('outlier_p05', 'outlier_only_p05', 'shift_only_p10', 'censoring'):
            require(score_count(summary) > 0, 'missing flags of known content')
        if not score_count(summary):
            # Some conditions have no flags of known content.
            return
    if exp == 'n47' and condition == 'gaussian':
        part = path.with_name(f'{dataset}__labels_as_delivered.json')
        validate_result(part, dataset, 'n47__labels_as_delivered', folds, json.loads(part.read_text()))
    scores = score_file(path, summary)
    require(score_count(summary) > 0 and scores.is_file() and scores.stat().st_size,
            'missing held-out scores')


def main():
    drive = Path('/Volumes/seagate')
    if not drive.is_mount():
        raise SystemExit('Mount /Volumes/seagate before running the checks')
    out = Path(tempfile.mkdtemp(dir=drive, prefix='paper3_noise_checks_'))
    print(out, flush=True)
    directory = Path(__file__).resolve().parents[1] / 'noise'
    repo = directory.parents[2]
    env = dict(os.environ, TMPDIR=str(out), MPLCONFIGDIR=str(out / 'mpl'),
               PYTHONDONTWRITEBYTECODE='1', KMP_DUPLICATE_LIB_OK='TRUE',
               PYTHONPATH=os.pathsep.join(map(str, (repo / 'src/noise_inject',
                                                    repo / 'tests', repo / 'src'))))
    failed = []
    for number in (43, 44, 45, 46, 47):
        path = out / f'n{number}.log'
        start = time.monotonic()
        with path.open('w') as log:
            proc = subprocess.Popen([sys.executable, '-B', '-u', f'_smoke_n{number}.py'],
                                    cwd=directory, env=env, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
            try:
                status = proc.wait(150)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                status = 'timeout'
        lines = path.read_text(errors='replace').splitlines()
        print(f'n{number} {status} {time.monotonic() - start:.1f} seconds', flush=True)
        print(*[line for line in lines if 'FAIL' in line], *lines[-10:], sep='\n', flush=True)
        if status:
            failed.append(number)
    return bool(failed)


if __name__ == '__main__':
    sys.exit(main())
