"""One isolated Crop check on the ARC package already tested on the training file."""
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
import re
from pathlib import Path
import sys

TASK = 'ucr_crop'
UNIT = 'fit__e000c114b15b7f254766576e919fcc05e264d3b4335754a86ed5844f697288b7'
PRIVATE = 'fit__d9513198d2077b913a7ee96a5e6e179b8a395a0d89daab32cc245ff56ed8ffcb'
FILES = {
    'requests.json': 'd78e4fab2e8f7e38fc0a6e29a4b0851bedace0e805d45f4dd9eb940a5ed6ba3e',
    'crop_settings.json': '4901301c41d5e336f325a9725fbc6927456c4c976039efa2581c53bcd36ff7a0',
    'crop_keys.json': 'df2314bcea0ab92388a943eae4989cc2ceb93024910669c76b7b6b3e20383833',
    'crop_inventory.json': '2de5cb6d64b320995457464a58fb9d36c2c81a4928e9bdca63f33ea526644b20',
    'expected_fits.jsonl': 'b54dd6f33d60fca0fe4092f9a9c762ae1c3f497f2bc66981b60026ceef8f95a4',
    'partitions.json': 'a1ca6b5bd1117824fadfb33671ef9ed2b945523c880dc2106572f91a8358dc28',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    require(path.is_file() and not path.is_symlink(), f'Check {path}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(path):
    require(sha(path) == FILES[path.name], f'Different Crop proposal or split in {path.name}')


def snapshot(root):
    return {str(p.relative_to(root)): (p.stat().st_mtime_ns, sha(p))
            for p in root.rglob('*') if p.is_file()}


def prepare(work):
    from experiments.papers import crop_inventory, model_sweep, sweep_intake, sweep_resources

    checked = work / 'checked'
    closed = work / 'closed'
    compare(work / 'requests.json')
    crop_inventory.prepare(work / 'requests.json', checked)
    for name in ('crop_keys.json', 'crop_inventory.json', 'crop_settings.json'):
        compare(checked / name)
    expected = sweep_intake.prepare(checked, closed, verify_training=True)
    compare(expected)
    compare(closed / 'partitions.json')
    settings = json.loads((closed / 'RUN_SETTINGS.json').read_bytes())
    fits = model_sweep.units(TASK, settings)
    require(len(fits) == 660 and not any(settings['open'].values()), 'Check the closed fit list')
    require(set(sweep_resources.requirements(fits, task=TASK).values()) == {'cpu'},
            'Check CPU eligibility for every requested fit')
    require({spec['fit_limit_seconds'] for spec in fits.values()} == {10800},
            'The limit must be 10,800 seconds for each initial fit')
    spec = fits[UNIT]
    require((spec['model'], spec['view'], spec['fold']) == ('quant_386', 'raw', 0)
            and spec['configuration']['model']['n_estimators'] == 200, 'Check the first QUANT fit')
    print(f'Checked 660 CPU fit keys, five ordered splits and the inventory | {UNIT}')
    return spec


def run_check(work, spec, job, memory):
    from experiments.papers import ledger, model_sweep as sweep, worker

    target = work / 'single'
    check = ledger.make_sweep_smoke(work / 'closed', target, TASK, UNIT)
    name, key = sweep.check_smoke(check, check.settings())
    require(key == PRIVATE and sweep.units(TASK, check.settings()) == {key: spec},
            'The private fit differs from the requested settings')
    # The private worker can stop early without changing the requested fit.
    with (work / 'worker.log').open('x') as log, redirect_stdout(log):
        status = worker.main(['--run', str(target), '--dataset', name, '--unit', key,
                              '--stage', sweep.STEP, '--max-units', '1', '--no-sync',
                              '--mem-gb', str(memory), '--unit-timeout', '240'])
    require(status in (None, 0), f'Check {work / "worker.log"}')
    lines = (work / 'worker.log').read_text().splitlines()
    headers = [s for s in lines if s.startswith('papers worker ') and '  mem ' in s]
    require(len(headers) == 1 and f':{job}:' in headers[0] and f'  mem {memory} GB  ' in headers[0],
            'Worker startup differs from the ARC allocation')
    print(headers[0])


def read_saved(work, spec, job, memory, *, ordinary=False):
    import numpy as np
    from experiments.papers import audit, crop_data, crop_evidence, crop_fit, ledger, model_sweep as sweep

    target = work / ('ordinary' if ordinary else 'single')
    key = UNIT if ordinary else PRIVATE
    require(audit.run(target, verify=True) == 0, 'The saved fit failed its audit')
    output = io.StringIO()
    with redirect_stdout(output):
        ledger.main(['--run', str(target), 'sweep-report', TASK])
    report = json.loads(output.getvalue())
    require(report['status'] == report['ledger_status'] == 'ok'
            and report['unit'] == key and report['review_id'] is None,
            'Check the private worker result and ledger status')
    path = sweep.result_file(target, TASK, key)
    sweep.validate(json.loads(path.read_bytes()), TASK, key, ledger.read_settings(target))
    data = crop_data.load_training()
    observed, meta, score = crop_evidence._read_result(path, data)
    env = meta['runtime']['environment']
    require(env['SLURM_JOB_ID'] == job and float(env['KIRBY_JOB_MEMORY_GB']) == memory,
            'Fit job or memory differs from worker startup')
    require(observed == spec and report['spec'] == spec and report['heldout_score'] == score
            and 0 < report['seconds'] <= spec['fit_limit_seconds'], 'Check the saved score and settings')
    require(meta['train_shape'] == [5761, 46, 1] and meta['test_shape'] == [1439, 46, 1]
            and meta['repeats_in_training'] == 0, 'Check training and validation samples')
    train, valid = crop_data.indices(data, spec['split'], spec['configuration']['partition'])
    with np.load(path.with_suffix('.npz'), allow_pickle=False) as arrays:
        require(np.array_equal(arrays['train_ids'], data.ids[train])
                and np.array_equal(arrays['test_ids'], data.ids[valid])
                and meta['evidence_sha256'] == crop_fit.evidence_digests(arrays),
                'Check the order and saved inputs')
    return dict(job=job, memory_gib=memory, correct=meta['correct'], seconds=report['seconds'],
                peak_rss_bytes=meta['peak_rss_bytes'], unit=UNIT, diagnostic=None if ordinary else PRIVATE,
                report=report)


# Training-only diagnostic with two trees, checked on the Mac with scikit-learn 1.7.2.
RECOVERY = 'fit__083bd7dec62dd59017035e4b6b00135f18abab7790990148f708b8cea3875b44'
MAC = {
    'train_ids': 'bac9717ec5b727d51b1d63fbfbc09ea4e1a22596c27a2a787aa927f3ebe283f8',
    'test_ids': '266dfaa1742f64eff217208bfce449e50815570f522ffa7ed1eb0ce8f9be314b',
    'y_true': '720dfe7d398338ad93410fc02469e936552d16988385fa3c3e8816ce99542752',
    'feature_names': '8cb578e042e659400388bbf80659b30fcd8e8e55d24a78a4c7f1cf07b42fce09',
    'training raw': 'd38222a6f959df6167444a4f9603d4a231870070361642d761b9cd1af0f958ed',
    'validation raw': '4149cad33063e0115f57f229bf97879614e2bcf506f426c6c2970879935c680c',
    'training addition': 'cb2bae8acaeea277875d1eb363e15d1d1362c9681679ad942ab620993c26c30a',
    'validation addition': '5dfcdc2ae05865652ad88fbe69628c8df9f47879dd04147ada708956d2d418d7',
    'training combined': '5068987c7ee8207a6622cebea9b4f1035590f1e5d0fc3c826747794e80613b83',
    'validation combined': '9686a682f1b9c13ee260213001e1b890106b3db8052b2b86283d8c0cf5666655',
    'probabilities': '8fce7cb62ed08a6aaf996f1596898586f95b84111cba8e2bccbeab44923a984f',
    'y_pred': '9a97df2798bbe504fcaf4bec7751e1d9b27612bfde546152a87268600e3c75e7',
}


def compare_recovery(directory):
    """Compare the earlier diagnostic without fitting or opening published test data."""
    from experiments.papers import crop_data, crop_evidence, crop_fit

    output = directory / 'model_sweep' / TASK / (RECOVERY + '.json')
    spec, meta, _ = crop_evidence._read_result(output, crop_data.load_training())
    require(spec['split'] == 'archive_train_unique_sequence'
            and meta['train_shape'] == [5761, 46, 3] and meta['test_shape'] == [1439, 46, 3]
            and meta['repeats_in_training'] == 0, 'Check the earlier recovery split')
    require(meta['runtime']['files']['experiments.papers.crop_fit']['sha256'] == sha(Path(crop_fit.__file__)),
            'Check the earlier recovery code')
    observed = dict(meta['evidence_sha256'])
    addition = meta['view']['augmentation']
    require(addition['name'] == 'recovery' and addition['width'] == 2, 'Check the two added trajectories')
    for part, label in [('training', 'training'), ('heldout', 'validation')]:
        observed[label + ' raw'] = addition[part]['starting']
        observed[label + ' addition'] = addition[part]['added']
        observed[label + ' combined'] = meta['view']['input_sha256'][part]
    require(observed.keys() == MAC.keys() and all(
        isinstance(x, str) and re.fullmatch('[0-9a-f]{64}', x)
        for x in observed.values()), 'Missing recovery evidence')
    different = [name for name in MAC if MAC[name] != observed[name]]
    require(any(k in different for k in ('y_true', 'y_pred')) or meta['correct'] == 810,
            'Identical labels and predictions must give the same count')
    print(f"Crop recovery | {meta['correct']}/1439 correct | Mac 810/1439 | "
          f"saved checksums differing {len(different)}/{len(MAC)} | {', '.join(different) or 'all match'}")
    for name in different:
        print(f'{name} | {observed[name]}')
    return different


def main():
    from experiments.papers import crop_data, crop_fit, crop_inventory, ledger, model_sweep, sweep_intake, worker

    work = Path.cwd().resolve()
    for module in (worker, ledger, crop_data, crop_fit, crop_inventory, model_sweep, sweep_intake):
        require((work / 'code') in Path(module.__file__).resolve().parents,
                f'Check the isolated import for {module.__name__}')
    ledger.CURRENT_PAPERS_FILE = work / 'unused'
    job = os.environ['SLURM_JOB_ID']
    memory = float(os.environ['KIRBY_JOB_MEMORY_GB'])
    spec = prepare(work)
    before = snapshot(work / 'closed')
    try:
        run_check(work, spec, job, memory)
        saved = read_saved(work, spec, job, memory)
    finally:
        require(before == snapshot(work / 'closed') and not ledger.CURRENT_PAPERS_FILE.exists(),
                'Check the private source and pointer')
    with (work / 'review.json').open('x') as out:
        json.dump(saved, out, indent=2)
    print(f"ARC {job} | {memory} GiB | raw QUANT 200 trees | {saved['correct']}/1439 correct | "
          f"{saved['seconds']:.2f} s | audit and ordered inputs verified")
    print('Private check only. No live settings, results or jobs changed.')


if __name__ == '__main__':
    try:
        if len(sys.argv) == 3 and sys.argv[1] == '--recovery':
            compare_recovery(Path(sys.argv[2]))
        elif len(sys.argv) == 1:
            main()
        else:
            sys.exit('Check the requested Crop command.')
    except (KeyError, OSError, ValueError, RuntimeError) as exc:
        sys.exit(f'Crop check stopped | {exc} | see {Path.cwd()}')
