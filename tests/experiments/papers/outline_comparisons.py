"""Paper 2 MODNet results and two tentative comparisons.

The two tentative comparisons only report missing inputs. Neither can
be claimed as a job or counted as a completed Paper 2 result.
"""
import argparse
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import fmean
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


MODNET = 'opig_modnet_feature_scores'
PREFIX = MODNET + '__'
GENERATOR = 'opig_generator_scoring_swap'
BINDING = 'tz_her2_binary'
LLR = ('esmc_llr', 'antiberty_llr')
MEASURES = ('mutual_information', 'pearson', 'spearman', 'distance_correlation')
REFERENCE = ('mutual_information_file', 'file')


def generator_readiness(manifest):
    """Check the four reported feature sets separately at each recorded budget."""
    if (not isinstance(manifest, dict) or manifest.get('experiment') != GENERATOR
            or manifest.get('steering_dataset') != 'herg_ki'
            or manifest.get('oracle_dataset') != 'herg'
            or manifest.get('steering_model') != 'lightgbm'):
        raise ValueError('Expected the hERG Ki and hERG blocking comparison')
    choices = manifest.get('arms')
    if not isinstance(choices, dict) or not all(isinstance(k, str) for k in choices):
        raise ValueError('Missing feature sets')
    budgets = sorted(int(k[3:]) for k in choices if re.fullmatch('C_b[1-9][0-9]*', k))
    expected = {'B', 'E'} | {f'{kind}_b{b}' for b in budgets for kind in ('C', 'D')}
    if not budgets or set(choices) != expected:
        raise ValueError('Expected ECFP4, the best single view, a hybrid and its random comparison')
    duplicates = 'arms_this_one_is_feature_identical_to'
    widths = {}
    for key, spec in choices.items():
        if not isinstance(spec, dict):
            raise ValueError(f'Missing feature details for {key}')
        width = spec.get('features_the_predictor_sees')
        same = spec.get(duplicates)
        views = spec.get('representations_used')
        if (type(width) is not int or width <= 0 or not isinstance(same, list)
                or any(not isinstance(k, str) or k not in choices or k == key for k in same)
                or not isinstance(views, list) or not views
                or not all(isinstance(v, str) and v for v in views)):
            raise ValueError(f'Incomplete feature details for {key}')
        widths[key] = width
    if choices['B']['representations_used'] != ['ecfp4'] or len(choices['E']['representations_used']) != 1:
        raise ValueError('Check the two single views')
    if choices['E']['representations_used'] == ['ecfp4']:
        raise ValueError('ECFP4 is already the best single view')
    for budget in budgets:
        hybrid, random = f'C_b{budget}', f'D_b{budget}'
        if widths[hybrid] != widths[random]:
            raise ValueError(f'Hybrid and random features differ in size at budget {budget}')
        group = {'B', 'E', hybrid, random}
        for key in sorted(group):
            same = group.intersection(choices[key][duplicates])
            if same:
                raise ValueError(f'{key} and {min(same)} use identical features at budget {budget}')
    overlap = manifest.get('molecule_overlap')
    counts = ('molecules_in_steering_set', 'molecules_in_oracle_set', 'molecules_in_both_sets',
              'oracle_molecules_rdkit_could_not_parse', 'molecules_left_to_fit_the_oracle_on')
    if (not isinstance(overlap, dict)
            or any(type(overlap.get(name)) is not int or overlap[name] < 0 for name in counts)):
        raise ValueError('Missing molecule counts for hERG Ki and hERG blocking')
    first, second, shared, unreadable, kept = (overlap[name] for name in counts)
    if not first or not kept or kept + shared + unreadable != second:
        raise ValueError('Check how many shared hERG molecules were removed')
    return budgets


def _complete(rows, task, step, key):
    from experiments.papers import ledger

    if task not in rows or rows[task].get('dataset') != task:
        return False
    stage = ledger.PapersLedger.stage_of(rows[task], step)
    return bool(stage and stage['units'].get(key, {}).get('status') == 'ok')


def _ranking_inputs(root, rows):
    """Check private view records only. The old full-sample score cannot answer this question."""
    import numpy as np
    from experiments.papers import plan, representation_cache

    missing = []
    if (not _complete(rows, BINDING, 'paper2', 'c02')
            or not plan.result_file(root, 'paper2', BINDING, 'c02').is_file()):
        missing.append('C02')
    folder = Path(root) / 'cache' / 'rep_cache' / BINDING
    signatures = set()
    for view in LLR:
        path = folder / f'{view}.npy'
        marker = path.with_suffix('.inputs.sha256')
        if not (path.is_file() and marker.is_file() and path.with_suffix('.build.json').is_file()):
            missing.append(view)
            continue
        if marker.is_symlink() or marker.stat().st_size != 64:
            raise ValueError(f'Check the mutation inputs for {view}')
        if path.is_symlink():
            raise ValueError(f'Check the private mutation inputs for {view}')
        signature = marker.read_text()
        representation_cache.check_view_inputs(path, signature)
        order = representation_cache._requested_order(folder)
        values = representation_cache.load_view(
            path, dict(n_rows=order[0], sha1=order[1]), extra_inputs=signature)
        if values.shape != (order[0], 3) or not np.isfinite(values).all():
            raise ValueError(f'Expected the sum, mean and minimum per variant for {view}')
        signatures.add(signature)
    if len(signatures) > 1:
        raise ValueError('Different variants or mutations in the two views')
    return 'waiting for ' + ', '.join(missing) if missing else 'check the same held-out variants against C02'


def report(current, settings):
    """Report the choices and existing files without creating comparison work."""
    config = settings.get('paper2') or {}
    if not units(settings):
        print('MODNet | waiting for Matbench tasks, published folds, model settings and C02 hybrids')
    if current.state.get('kind') != 'papers':
        return
    rows = current.state['rows']
    if {'herg_ki', 'herg'} <= rows.keys():
        message = 'no feature comparison file selected'
        path = config.get('generator_manifest')
        if path is not None:
            try:
                if not Path(path).is_file() or Path(path).stat().st_size > 2**20:
                    raise ValueError('Check the generator feature comparison file')
                budgets = generator_readiness(json.loads(Path(path).read_text()))
                message = f'four distinct inputs reported at {len(budgets)} budgets'
            except (ValueError, TypeError, OSError) as exc:
                message = str(exc)
        print(f'Tentative generator comparison | {message} | '
              'the script samples real features and the outline specifies Gaussian noise')
    if BINDING in rows:
        try:
            message = _ranking_inputs(current.root, rows)
        except (OSError, TypeError, KeyError, ValueError) as exc:
            message = str(exc)
        print(f'Tentative trastuzumab ranking | {message} | decision needed on held-out AUROC')


def named(key):
    return isinstance(key, str) and key.startswith(PREFIX)


def dependencies(key):
    from kirby.datasets.matbench import MATBENCH_TASKS

    task = key[len(PREFIX):] if named(key) else None
    if task not in MATBENCH_TASKS:
        raise ValueError(f'Unknown MODNet comparison {key!r}')
    return (task,)


def units(settings):
    chosen = (settings.get('paper2') or {}).get('modnet_feature_scores')
    if chosen is None:
        return []
    if not isinstance(chosen, dict):
        raise ValueError('Expected paper2.modnet_feature_scores by Matbench task')
    keys = []
    for task in chosen:
        key = PREFIX + str(task)
        dependencies(key)
        keys.append(key)
    return sorted(keys)


def result_file(root, key):
    task, = dependencies(key)
    return Path(root) / 'comparisons' / MODNET / f'{task}.json'


def _request(root, settings, key, rows):
    from experiments.papers import full_check, plan

    task, = dependencies(key)
    if key not in units(settings):
        raise ValueError(f'Select {task} in paper2.modnet_feature_scores')
    if task not in plan.PAPER2_DATASETS:
        raise ValueError(f'{task} needs registration with its published Matbench folds')
    if (settings.get('n_outer_folds') != 5 or settings.get('experiments_search') != 'pruned'
            or task in settings.get('future_work', ())):
        raise ValueError(f'MODNet needs {task} C02 from five pruned folds')
    request = settings['paper2']['modnet_feature_scores'][task]
    if not isinstance(request, dict) or request.get('protocol') != 'fit_preset':
        raise ValueError('Confirm the MODNet settings search. B04 supports fit_preset only.')
    hybrids = request.get('hybrids')
    if (not isinstance(hybrids, list) or not hybrids
            or any(not isinstance(h, str) or not re.fullmatch('[a-z0-9_]+_hybrid[12]', h)
                   for h in hybrids) or len(set(hybrids)) != len(hybrids)):
        raise ValueError(f'Select distinct C02 hybrids for {task} by model and position')
    if (set(request) != {'protocol', 'hybrids', 'seed', 'root', 'python'}
            or type(request.get('seed')) is not int or not 0 <= request['seed'] < 2**32
            or not all(isinstance(request[f], str) and Path(request[f]).is_absolute()
                       for f in ('root', 'python'))):
        raise ValueError(f'Check the MODNet seed, data directory and Python path for {task}')
    for step, unit in (('reps', 'reps'), ('paper2', 'c02')):
        if not _complete(rows, task, step, unit):
            raise ValueError(f'MODNet is waiting for {task} {unit}')
    base = Path(request['root'])
    bench = base / 'benchmarks_protocol' / 'matbench'
    c02 = plan.result_file(root, 'paper2', task, 'c02')
    full_check._plain(Path(root), c02)
    full_check._plain(Path(root), result_file(root, key))
    files = dict(c02=c02, data=base / 'matbench' / 'data' / f'{task}.json.gz',
                 published=bench / 'modnet_v0.1.12' / 'results.json.gz',
                 features=bench / 'modnet_features' / f'{task}_moddata.pkl.gz')
    for k in range(5):
        for h in hybrids:
            files[f'{k}_{h}'] = bench / 'hybrid_features' / f'{task}_fold{k}_{h}.npz'
    if not Path(request['python']).is_file() or not os.access(request['python'], os.X_OK):
        raise ValueError(f'Waiting for the MODNet environment for {task}')
    for path in files.values():
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f'Waiting for {path}')
    return request, files


def hold(root, settings, key, rows):
    try:
        _request(root, settings, key, rows)
    except (ValueError, TypeError, OSError, KeyError) as exc:
        return str(exc)
    return None


def command(python, root, settings, key):
    dependencies(key)
    if key not in units(settings):
        raise ValueError('MODNet comparison not selected')
    return [python, '-u', str(Path(__file__).resolve()), '--run', str(root), '--unit', key]


def _grid(hybrids):
    """The published redundancy file only describes MODNet's own features."""
    options = [('modnet', *REFERENCE)]
    for inputs in ['modnet', *(f'hybrid:{h}' for h in hybrids)]:
        options.extend((inputs, measure, rule) for measure in MEASURES for rule in ('drop', 'keep'))
    return options


def _nonnegative(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def modnet_results(records, task, hybrids, folds):
    """Check the standalone file and report the mean of the five test MAEs.

    This checks score coverage. Compound identity is verified separately.
    The standalone file can contain other tasks and earlier debug fits.
    """
    if not isinstance(records, list) or len(folds) != 5:
        raise ValueError('Expected five Matbench test folds and the MODNet score list')
    required = _grid(hybrids)
    scores = {}
    for rec in records:
        if not isinstance(rec, dict) or not isinstance(rec.get('task'), str):
            raise ValueError('Invalid MODNet score record')
        if rec['task'] != task or rec.get('fast') is True:
            continue
        option = tuple(rec.get(f) for f in ('inputs', 'measure', 'low_information'))
        if option not in required:
            continue
        k = rec.get('fold')
        if (rec.get('fast') is not False or type(k) is not int or k not in range(5)
                or (option, k) in scores or rec.get('error') or rec.get('skipped')):
            raise ValueError(f'Invalid or repeated MODNet score on {task} fold {k}')
        expected = folds[k]
        width, ranked, top = (rec.get(f) for f in ('n_features', 'n_ranked', 'top_features'))
        if (any(type(rec.get(f)) is not int or rec[f] != expected[f]
                for f in ('n_train', 'n_test'))
                or not all(_nonnegative(rec.get(f)) for f in ('mae', 'seconds_scoring', 'seconds_training'))
                or type(width) is not int or type(ranked) is not int or not 0 < ranked <= width
                or (option[0] != 'modnet' and width != expected['widths'][option[0]])
                or not isinstance(top, list) or len(top) != min(100, ranked)
                or not all(isinstance(name, str) and name.strip() for name in top)
                or len(set(top)) != len(top)):
            raise ValueError(f'Incomplete MODNet result for {task} fold {k} {option}')
        scores[option, k] = rec
    if len(scores) != 5 * len(required):
        raise ValueError(f'{task} has {len(scores)} of {5 * len(required)} MODNet scores')
    result = []
    for option in required:
        per_fold = [scores[option, k] for k in range(5)]
        result.append(dict(inputs=option[0], measure=option[1], low_information=option[2],
                           mean_mae=fmean(r['mae'] for r in per_fold), per_fold=per_fold))
    return result


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sources(root, settings, key):
    """No MODNet imports or feature construction during result audits."""
    from experiments.papers import ledger, pretraining_inputs, search_inputs, selected_features

    task, = dependencies(key)
    current = ledger.PapersLedger(root)
    current.load()
    if current.state.get('kind') != 'papers' or current.settings() != settings:
        raise ValueError('Expected current settings for a Papers run')
    request, files = _request(root, settings, key, current.state['rows'])
    searches = []
    for k in range(5):
        record, _ = search_inputs._saved(settings, task, 'pruned', k)
        if not record:
            raise ValueError(f'Missing main search inputs for {task} fold {k}')
        searches.append({name: record[name] for name in (
            'train_sha256', 'heldout_sha256', 'labels_sha256', 'groups_sha256')})
    scripts = Path(__file__).resolve().parents[1]
    files.update(comparison=scripts / f'{MODNET}.py',
                 b04=scripts / 'benchmarks' / 'b04_matbench_modnet_published.py')
    identity = dict(task=task, request=request, searches=searches, modnet_version='0.1.12',
                    conditions=selected_features.expected(settings, task, 'paper2', 'c02'),
                    sha256={name: pretraining_inputs.checked_digest(path) for name, path in files.items()})
    return current, files, identity


def _check_export(path, ids, tr, te, selected):
    """Check the exact export format written by opig_modnet_hybrid_features."""
    import numpy as np

    width = selected['n_features_built']
    with np.load(path, allow_pickle=False) as arrays:
        if (not np.array_equal(arrays['ids'], ids)
                or not np.array_equal(arrays['train_index'], tr)
                or not np.array_equal(arrays['test_index'], te)
                or not np.array_equal(arrays['feature_names'], [f'h{j}' for j in range(width)])):
            raise ValueError(f'Wrong compounds, fold or features at {path}')
        for name, indices in (('X_train', tr), ('X_test', te)):
            values = arrays[name]
            if (values.shape != (len(indices), width) or values.dtype.kind not in 'fiub'
                    or not np.isfinite(values).all()):
                raise ValueError(f'Invalid {name} at {path}')
        expected = {key: selected[key] for key in (
            'label', 'allocation_method', 'importance_method', 'budget', 'internal_evaluator',
            'rep_count', 'step_size', 'n_features', 'aug_condition')}
        expected['score_mean'] = selected['train_score']
        if json.loads(str(arrays['recipe'])) != expected:
            raise ValueError(f'Exported hybrid differs from C02 at {path}')
    return width


def _prepare(current, files, identity):
    """Use official Matbench IDs and folds. A group split with the same counts is insufficient."""
    import numpy as np
    from unittest.mock import patch
    from experiments.papers import search_inputs
    from kirby.datasets.matbench import load_matbench

    task = identity['task']
    c02 = json.loads(files['c02'].read_text())
    current.validate_result(files['c02'], task, 'paper2', 'c02', c02)
    with patch.dict(os.environ, MATMINER_DATA=str(files['data'].parent)), patch(
            'requests.Session.request', side_effect=ValueError('Missing local Matbench inputs')):
        source = load_matbench(task)
    ids = source['ids']
    labels = np.asarray(source['labels'])
    membership = np.asarray(source['matbench_fold'])
    if (labels.shape != membership.shape or labels.shape != (len(ids),)
            or len(set(ids)) != len(ids) or set(membership) != set(range(5))
            or not np.isfinite(labels).all()):
        raise ValueError(f'Invalid Matbench samples for {task}')
    with gzip.open(files['published']) as f:
        published = json.load(f)['tasks'][task]['results']
    folds = []
    for k in range(5):
        tr, te = np.flatnonzero(membership != k), np.flatnonzero(membership == k)
        match = dict(train_sha256=search_inputs.digest(tr), heldout_sha256=search_inputs.digest(te),
                     labels_sha256=search_inputs.digest(labels), groups_sha256=search_inputs.digest(source['groups']))
        record = c02['per_fold'][k]
        reference = published[f'fold_{k}']
        mae = reference['scores']['mae']
        if (identity['searches'][k] != match or record['fold'] != k
                or record['n_train'] != len(tr) or record['n_val'] != len(te)
                or not _nonnegative(mae) or set(reference['data']) != {ids[i] for i in te}):
            raise ValueError(f'{task} fold {k} differs from the published Matbench split')
        estimates = dict(predictions=[reference['data'][ids[i]] for i in te])
        if not math.isclose(_mae(estimates, labels[te].tolist()), mae, abs_tol=1e-12):
            raise ValueError(f'Different published MAE for {task} fold {k}')
        widths = {}
        for h in identity['request']['hybrids']:
            model, slot = h.rsplit('_', 1)
            chosen = record['standard_selection'].get(model, {}).get('hybrids', [])
            selected = [entry for entry in chosen if entry['slot'] == slot]
            if len(selected) != 1:
                raise ValueError(f'Missing {task} C02 {h} on fold {k}')
            widths[f'hybrid:{h}'] = _check_export(files[f'{k}_{h}'], ids, tr, te, selected[0])
        folds.append(dict(n_train=len(tr), n_test=len(te), widths=widths, published_mae=mae))
    return dict(ids=ids, labels=labels.tolist(), membership=membership.tolist(), folds=folds)


def _checkpoint(directory, source, record, heldout):
    """Save or read one fit with its actual predictions, before starting another."""
    import tempfile

    path = directory / f"{_digest([record[f] for f in ('fold', 'inputs', 'measure', 'low_information')])}.json"
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError(f'Linked MODNet result at {path}')
    if path.is_file():
        saved = json.loads(path.read_text())
        if (saved['source'] != source or saved['sha256'] != _digest(saved['score'])
                or any(saved['score'].get(k) != v for k, v in record.items())):
            raise ValueError(f'Changed MODNet fit at {path}')
        return saved['score']
    if 'predictions' not in record:
        return None
    record['mae'] = _mae(record, heldout)
    with tempfile.NamedTemporaryFile(dir=directory, mode='w', delete=False) as tmp:
        try:
            json.dump(dict(source=source, score=record, sha256=_digest(record)), tmp, allow_nan=False)
            tmp.flush()
            os.fsync(tmp.fileno())
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    return record


def _mae(record, heldout):
    predictions = record['predictions']
    if (not isinstance(predictions, list) or not heldout or len(predictions) != len(heldout)
            or not all(type(p) in (int, float) and math.isfinite(p) for p in predictions)):
        raise ValueError('Expected a finite MODNet prediction for every test compound')
    return fmean(abs(a - b) for a, b in zip(predictions, heldout))


def _score():
    """Only this child uses the separate B04 environment. The standalone output is never opened."""
    import importlib.metadata
    import time
    import numpy as np
    from unittest.mock import patch

    job = json.load(sys.stdin)
    task, request = job['identity']['task'], job['identity']['request']
    if (not os.environ.get('KIRBY_PAPERS_RUN') or request['protocol'] != 'fit_preset'
            or importlib.metadata.version('modnet') != '0.1.12'):
        raise ValueError('Expected B04 with MODNet 0.1.12 in a Papers run')
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import opig_modnet_feature_scores as script
    from matminer.datasets import load_dataset
    from modnet import ext_data
    from modnet.matbench.benchmark import matbench_kfold_splits
    from modnet.preprocessing import MODData
    from pymatgen.core import Composition

    jobs = int(os.environ['SLURM_CPUS_PER_TASK'])
    directory = Path(job['directory'])
    reference = Path(ext_data.__file__).parent / 'data' / 'features_cross'
    if not reference.is_file():
        raise ValueError(f'Missing MODNet reference file at {reference}')
    data = MODData.load(str(script.b04.FEATURES / f'{task}_moddata.pkl.gz'))
    with patch('requests.Session.request', side_effect=ValueError('Missing local Matbench inputs')):
        raw = load_dataset(task)
    materials = data.df_structure['structure']
    if 'structure' in raw:
        aligned = materials.tolist() == raw['structure'].tolist()
    else:
        aligned = [x.composition for x in materials] == raw['composition'].map(Composition).tolist()
    if (not aligned or not data.df_targets.index.equals(data.df_featurized.index)
            or not data.df_targets.index.equals(data.df_structure.index)
            or data.cross_nmi is not None):
        raise ValueError('Check B04 compounds, order and unranked features')
    labels = data.df_targets[script.b04.TARGET].to_numpy()
    membership = np.asarray(job['samples']['membership'])
    splits = list(matbench_kfold_splits(data))
    if (not np.array_equal(labels, job['samples']['labels']) or len(splits) != 5
            or any(not np.array_equal(te, np.flatnonzero(membership == k))
                   or not np.array_equal(tr, np.flatnonzero(membership != k))
                   for k, (tr, te) in enumerate(splits))):
        raise ValueError('MODNet targets or sample order differ from the published Matbench folds')
    for k, (tr, te) in enumerate(splits):
        y_test = labels[te].tolist()
        for inputs, measure, rule in _grid(request['hybrids']):
            score = dict(task=task, fold=k, inputs=inputs, measure=measure, low_information=rule,
                         fast=False, n_train=len(tr), n_test=len(te))
            done = _checkpoint(directory, job['source'], score, y_test)
            if done is None:
                if inputs == 'modnet':
                    train, test = data.split((tr, te))
                else:
                    train, test = script.hybrid_fold(script.HYBRID_DIR, task, k,
                                                     inputs.split(':')[1], tr, te, labels)
                start = time.monotonic()
                ranked = script.rank_features(train, measure, rule, jobs, request['seed'])
                fitted = time.monotonic()
                predictions = script.b04._train_fold(k, train, test, jobs, False)
                score.update(predictions=predictions.tolist(), seconds_scoring=fitted - start,
                             seconds_training=time.monotonic() - fitted, n_ranked=int(ranked),
                             n_features=int(train.df_featurized.shape[1]),
                             top_features=list(train.optimal_features[:script.TOP]))
                done = _checkpoint(directory, job['source'], score, y_test)
            if _mae(done, y_test) != done['mae']:
                raise ValueError('Saved MODNet predictions and MAE disagree')
            print(f"{task} fold {k} | {inputs} | {measure} | {rule} | MAE {done['mae']}", flush=True)


def _job(root, key, identity, samples):
    from experiments.papers import full_check

    source = _digest([identity, samples])
    path = result_file(root, key)
    directory = path.parent / 'partial' / path.stem / source
    full_check._plain(Path(root), directory)
    return dict(identity=identity, samples=samples, directory=str(directory), source=source)


def _summary(job):
    identity, samples = job['identity'], job['samples']
    task, hybrids = identity['task'], identity['request']['hybrids']
    records = []
    for k in range(5):
        targets = [y for y, fold in zip(samples['labels'], samples['membership']) if fold == k]
        for inputs, measure, rule in _grid(hybrids):
            score = _checkpoint(Path(job['directory']), job['source'],
                                dict(task=task, fold=k, inputs=inputs, measure=measure,
                                     low_information=rule, fast=False), targets)
            if score is None or _mae(score, targets) != score['mae']:
                raise ValueError(f'Missing or changed MODNet score on {task} fold {k}')
            score.pop('predictions')
            records.append(score)
    groups = modnet_results(records, task, hybrids, samples['folds'])
    reference = [f['published_mae'] for f in samples['folds']]
    return dict(experiment=MODNET, task=task, result_status='ok', source=job['source'], inputs=identity,
                published_mae=reference, published_mean_mae=fmean(reference), scores=groups)


def validate(data, root, settings, key):
    """Recompute MAEs from private predictions and verify the current C02 files."""
    from experiments.papers import full_check

    try:
        _, _, identity = _sources(root, settings, key)
        if not re.fullmatch('[0-9a-f]{64}', data['source']):
            raise ValueError('Invalid MODNet source')
        path = result_file(root, key)
        proof = path.parent / 'partial' / path.stem / data['source'] / 'samples.json'
        full_check._plain(Path(root), proof)
        job = _job(root, key, identity, json.loads(proof.read_text()))
        if data['source'] != job['source'] or _digest(data) != _digest(_summary(job)):
            raise ValueError('Changed MODNet scores, settings or inputs')
    except (OSError, TypeError, KeyError, IndexError, AttributeError) as exc:
        raise ValueError(f'Incomplete MODNet comparison for {key}. {exc}') from exc


def main():
    import subprocess
    from experiments.papers import full_check, ledger

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--unit', required=True)
    args = parser.parse_args()
    root, key = args.run.resolve(), args.unit
    settings = ledger.read_settings(root)
    if (not os.environ.get('KIRBY_PAPERS_RUN') or Path(os.environ['KIRBY_PAPERS_RUN']).resolve() != root
            or settings['open'].get('paper2') is not True or not os.environ.get('SLURM_CPUS_PER_TASK')):
        raise ValueError('Run MODNet through an open Paper 2 ledger on an allocated node')
    current, files, identity = _sources(root, settings, key)
    job = _job(root, key, identity, _prepare(current, files, identity))
    request = identity['request']
    directory = Path(job['directory'])
    full_check._save(root, directory / 'samples.json', job['samples'])
    env = dict(os.environ, KIRBY_MATBENCH_ROOT=request['root'], MATMINER_DATA=str(files['data'].parent))
    env.pop('PYTHONPATH', None)
    subprocess.run([request['python'], '-B', '-u', str(Path(__file__).resolve()), '--score'],
                   input=json.dumps(job, allow_nan=False), text=True, check=True, env=env, cwd=directory)
    result = _summary(job)
    validate(result, root, settings, key)
    full_check._save(root, result_file(root, key), result)
    print(f"{identity['task']} | {len(result['scores'])} comparisons over five published folds")


if __name__ == '__main__':
    if sys.argv[1:] == ['--score']:
        _score()
    else:
        main()
