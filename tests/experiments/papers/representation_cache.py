"""Reuse vector views only with the sample order from the original build."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile


COMPONENT_VIEWS = frozenset(('onehot_components', 'component_descriptors', 'ligand_descriptors'))
ENTROPY_VIEW = 'esm2_entropy_top20'
ENTROPY_INPUTS = '_esm2_entropy_inputs'
# hERG blocking only. Match MolCLR's prediction loader (24 December 2026).
HERG_EXPLICIT_HYDROGENS = True
MOLECULAR_INPUTS = {('qm9', 'selformer'), ('herg', 'molclr')}


def molecular_input(folder, name):
    if (folder, name) == ('qm9', 'selformer'):
        from experiments.papers.qm9_structures import SOURCE_SHA256
        return dict(source=SOURCE_SHA256, coordinate_stereochemistry=True,
                    strict=True, verify_identity=True)
    if (folder, name) == ('herg', 'molclr'):
        if type(HERG_EXPLICIT_HYDROGENS) is not bool:
            raise ValueError('hERG MolCLR hydrogen handling has not been chosen')
        return dict(explicit_hydrogens=HERG_EXPLICIT_HYDROGENS, atom_index='atomic_number_minus_one')
    return None


def build_molecular_view(folder, name, smiles):
    """Use only the approved conversion for the affected task and view."""
    inputs = molecular_input(folder, name)
    if (folder, name) == ('qm9', 'selformer'):
        from experiments.papers import check_qm9_selfies
        return check_qm9_selfies.build(smiles)
    if (folder, name) == ('herg', 'molclr'):
        import numpy as np
        from kirby.representations.molecular import create_molclr
        values = create_molclr(smiles, explicit_hydrogens=inputs['explicit_hydrogens'])
        if values.shape != (len(smiles), 512) or not np.isfinite(values).all():
            raise ValueError('Incomplete hERG blocking MolCLR embeddings')
        return values
    raise ValueError(f'Unexpected molecular view {name} for {folder}')


# An ordinary BERT fallback and the native encoder both return 768 features.
# A sample order or a successful read cannot distinguish the two.
DNABERT2_ENCODER = hashlib.sha256(
    b'zhihan1996/DNABERT-2-117M|verified native encoder|masked mean|v1').hexdigest()
# Unmapped reactions can also produce nonempty binary vectors. Earlier
# arrays lack evidence of a successful atom mapping for each reaction.
PRIVATE_BUILDERS = {
    'dnabert2': DNABERT2_ENCODER,
    'cgr_morgan': hashlib.sha256(
        b'RXNMapper|shared atom map for every reaction|chython|CGR Morgan|v1').hexdigest(),
}


def _write_record(path, contents):
    """Publish complete private records without writing through a file alias."""
    if (path.is_symlink() or path.parent.is_symlink() or path.parent.parent.is_symlink()
            or (path.exists() and (not path.is_file() or path.stat().st_nlink != 1))):
        raise ValueError(f'Expected a private view record at {path}')
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        try:
            tmp.write(contents)
            tmp.close()
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)


def component_identity(components, count):
    """Reaction SMILES alone do not identify the ordered component records."""
    if (not isinstance(components, (list, tuple)) or len(components) != count
            or not all(isinstance(c, dict) and c for c in components)):
        raise ValueError('Expected component records for every reaction')
    payload = json.dumps(components, sort_keys=True, allow_nan=False, separators=(',', ':'))
    return hashlib.sha256(payload.encode()).hexdigest()


def check_view_inputs(path, signature, *, publishing=False):
    """Bind a private view to extra inputs missing from the folder's order record."""
    signature = PRIVATE_BUILDERS.get(path.stem, signature)
    if signature is None:
        return
    if (not re.fullmatch('[0-9a-f]{64}', signature) or path.is_symlink()
            or path.parent.is_symlink() or (publishing and path.parent.parent.is_symlink())):
        raise ValueError(f'Expected a private view with verified inputs at {path}')
    marker = path.with_suffix('.inputs.sha256')
    if (marker.is_symlink() or (marker.exists() and marker.stat().st_nlink != 1)
            or (path.exists() and path.stat().st_nlink != 1)):
        raise ValueError(f'Linked input record at {marker}')
    if path.exists() or not publishing:
        if (not marker.is_file() or marker.stat().st_size != 64
                or marker.read_bytes() != signature.encode()):
            raise ValueError(f'Missing or changed view inputs at {path}')
        return
    # The caller holds the same lock used to publish the array. An interrupted
    # build can leave a marker but cannot leave an array without its marker.
    _write_record(marker, signature.encode())


def folder_name(task):
    """All QM9 prediction tasks read views of the same molecules."""
    return 'qm9' if task.startswith('qm9_') else task


def arrays(folder):
    """An earlier whole-dataset entropy array cannot supply a training fold."""
    return (p for p in folder.glob('*.npy')
            if p.stem != ENTROPY_VIEW and not p.name.startswith('._')
            and not p.name.endswith('.tmp.npy'))


def _stamp(path):
    try:
        s = path.stat()
    except FileNotFoundError:
        return None
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def _source_record(path):
    # Mount device numbers can differ across Slurm nodes.
    stamp = _stamp(path)
    return [str(path.absolute()), *stamp[1:]] if stamp else None


def _check_contents(path, values, count):
    """Only inspect values during a build or a worker load, outside the ledger lock."""
    if path.parent.name == 'qm9' and path.stem == 'selformer':
        if values.shape != (count, 768) or not values.any(axis=1).all():
            raise ValueError(f'Incomplete QM9 SELFormer embeddings at {path}')
    if path.stem == 'cgr_morgan':
        from experiments.papers.check_reaction import check_fingerprints
        check_fingerprints(values, count)
    elif path.stem == 'rxnfp':
        from experiments.papers.check_reaction import check_rxnfp
        check_rxnfp(values, count)


def private_build_record(path, temporary, values, identity, extra_inputs):
    """Prepare the record before taking the folder lock. Rename changes ctime."""
    from experiments.papers.search_inputs import digest

    _check_contents(path, values, identity['n_rows'])
    record = dict(
        folder=path.parent.name, view=path.name, order=[identity['n_rows'], identity['sha1']],
        file=list(_stamp(temporary)[1:4]), values_sha256=digest(values),
        inputs_sha256=PRIVATE_BUILDERS.get(path.stem, extra_inputs),
    )
    if (path.parent.name, path.stem) in MOLECULAR_INPUTS:
        record['molecular_input'] = molecular_input(path.parent.name, path.stem)
    return json.dumps(record).encode()


def publish_private_record(path, record):
    """The caller holds .build.lock and will next rename the complete array."""
    _write_record(path.with_suffix('.build.json'), record)


def _check_private(path, stamp, order, *, values=None, extra_inputs=None):
    """Claims check small records. Workers also hash the values already in memory."""
    marker = path.with_suffix('.build.json')
    if not marker.exists() and not marker.is_symlink():
        if values is not None and (path.parent.name, path.stem) in MOLECULAR_INPUTS:
            raise ValueError(f'Missing molecular input record at {marker}')
        # Header audits and link_verified also inspect historical shared folders.
        # Every private publish, including before these records, uses .build.lock.
        # A link replaced by a regular file may be the first private view here.
        run = os.environ.get('KIRBY_PAPERS_RUN')
        if (not (path.parent / '.build.lock').exists()
                and not (path.parent / '_linked_views.json').exists()
                and not (values is not None and run and (Path(run) / 'RUN_SETTINGS.json').is_file())):
            return
        raise ValueError(f'Missing private view record at {marker}')
    if (path.parent.is_symlink() or path.stat().st_nlink != 1
            or marker.is_symlink() or not marker.is_file()
            or marker.stat().st_nlink != 1 or marker.stat().st_size > 4096):
        raise ValueError(f'Invalid private view or record at {path}')
    try:
        record = json.loads(marker.read_bytes())
    except (ValueError, RecursionError) as exc:
        raise ValueError(f'Invalid private view record at {marker}') from exc
    if (not isinstance(record, dict) or record.get('folder') != path.parent.name
            or record.get('view') != path.name or record.get('order') != list(order)
            or record.get('file') != list(stamp[1:4])
            or not isinstance(record.get('values_sha256'), str)
            or not re.fullmatch('[0-9a-f]{64}', record['values_sha256'])
            or 'inputs_sha256' not in record):
        raise ValueError(f'Changed private view or build record at {path}')
    if (path.parent.name, path.stem) in MOLECULAR_INPUTS:
        expected_input = molecular_input(path.parent.name, path.stem)
        if json.dumps(record.get('molecular_input'), sort_keys=True) != json.dumps(expected_input, sort_keys=True):
            raise ValueError(f'Missing or changed molecular inputs at {path}')
    signature = record['inputs_sha256']
    expected = PRIVATE_BUILDERS.get(path.stem, extra_inputs)
    if (values is not None or path.stem in PRIVATE_BUILDERS) and signature != expected:
        raise ValueError(f'Missing or changed view inputs at {path}')
    if signature is not None:
        if not isinstance(signature, str):
            raise ValueError(f'Invalid private view inputs at {path}')
        check_view_inputs(path, signature)
    if values is not None:
        from experiments.papers.search_inputs import digest
        if record['values_sha256'] != digest(values):
            raise ValueError(f'Changed private view values at {path}')


def load_view(path, identity, *, extra_inputs=None):
    """Verify the exact array being returned, before sampling or dtype conversion."""
    import numpy as np

    before = _stamp(path)
    linked = path.is_symlink()
    check_linked_array(path)
    if before is None:
        raise ValueError(f'Missing view at {path}')
    order = _requested_order(path.parent)
    if order != (identity['n_rows'], identity['sha1']):
        raise ValueError(f'Changed sample order at {path}')
    values = np.load(path, allow_pickle=False)
    check_vector(path, values, order[0])
    _check_contents(path, values, order[0])
    if not linked:
        _check_private(path, before, order, values=values, extra_inputs=extra_inputs)
    if linked != path.is_symlink() or before != _stamp(path):
        raise ValueError(f'View changed during load at {path}')
    return values


def check_linked_array(path):
    """Reject a changed source on every subsequent read, including resumed searches."""
    if path.stem == ENTROPY_VIEW:
        raise ValueError(f'Use ESM-2 residue vectors for training folds instead of {path}')
    if path.stem in PRIVATE_BUILDERS:
        check_view_inputs(path, None)
    if not path.is_symlink():
        return
    if (path.parent.name, path.stem) in MOLECULAR_INPUTS:
        raise ValueError(f'Use a private build with verified molecular inputs at {path}')
    check_original_link(path)


def check_original_link(path):
    """Verify the original file before archiving a link, without accepting the view for fits."""
    record = path.parent / '_linked_views.json'
    if (record.is_symlink() or not record.is_file() or record.stat().st_size > 2 ** 20):
        raise ValueError(f'No original file record for linked view at {path}')
    sources = json.loads(record.read_bytes())
    source = Path(os.readlink(path))
    if (not isinstance(sources, dict) or not source.is_absolute()
            or not sources.get(path.name) or sources[path.name] != _source_record(source)):
        raise ValueError(f'Changed linked view at {path}')


@lru_cache(maxsize=512)
def _read(path, contents):
    try:
        record = json.loads(contents)
        if (not isinstance(record, dict)
                or type(record.get('n_rows')) is not int or record['n_rows'] <= 0
                or not isinstance(record.get('sha1'), str)
                or not re.fullmatch('[0-9a-f]{40}', record['sha1'])
                or record.get('stamped_by') != 'the run that built the arrays'):
            raise ValueError('missing sample order from the original build')
        return record['n_rows'], record['sha1']
    except (ValueError, OSError, RecursionError) as err:
        raise ValueError(f'Unverified representation cache at {path}. {err}') from err


def _stored_order(folder):
    path = folder / '_identity.json'
    stamp = _stamp(path)
    if stamp is None or stamp[2] > 65536 or not path.is_file():
        raise ValueError(f'Unverified representation cache at {path}. missing or invalid file')
    # A changed sample hash has the same size and can share the earlier file timestamps.
    return _read(path, path.read_bytes())


def _requested_order(folder):
    """Only the full corrected order can identify the Papers QM9 views."""
    order = _stored_order(folder)
    if folder.name == 'qm9':
        from experiments.papers.qm9_structures import ORDER
        if order != ORDER:
            raise ValueError(f'Earlier QM9 views at {folder} have {order[0]} molecules. '
                             'Build private views in the corrected sample order.')
    return order


def build_order(folder, expected=None):
    """An empty folder can be built. Never infer the original order from a later load."""
    folder = Path(folder)
    if next(arrays(folder), None) is None and not (folder / ENTROPY_INPUTS).exists():
        return None
    order = _requested_order(folder)
    if expected is not None and order != (expected['n_rows'], expected['sha1']):
        raise ValueError(f'The original sample order at {folder} differs from the current samples')
    return order


def entropy_cache_info(folder):
    """Check the private residue cache against the same ordered samples as other views."""
    root = folder / ENTROPY_INPUTS
    if folder.is_symlink() or root.is_symlink() or (root.exists() and not root.is_dir()):
        raise ValueError(f'Expected a private ESM-2 view directory at {root}')
    if not root.is_dir():
        return None
    # The search directories link rep_cache to this run's private directory.
    if folder.parent.is_symlink():
        run = os.environ.get('KIRBY_PAPERS_RUN')
        if not run or folder.parent.resolve() != Path(run).resolve() / 'cache' / 'rep_cache':
            raise ValueError(f'Unexpected representation link at {folder.parent}')
        root = root.resolve()
    from kirby.representations.antibody import esm2_entropy_cache_info

    info = esm2_entropy_cache_info(root)
    if info is not None:
        if (info['n_samples'], info['order_sha1']) != _requested_order(folder):
            raise ValueError(f'Changed ESM-2 sample order at {root}')
        if info['width'] not in (1280, 2560):
            raise ValueError(f'Unexpected ESM-2 view width at {root}')
    return info


def view_present(folder, name):
    """A training fold needs ESM-2 residues even if an older matrix still exists."""
    if name == ENTROPY_VIEW:
        return entropy_cache_info(folder) is not None
    return (folder / f'{name}.npy').is_file()


def check_vector(path, values, n_samples):
    """The Papers vector tasks store a matrix of samples by features."""
    import numpy as np

    if path.stem == ENTROPY_VIEW:
        raise ValueError(f'A single matrix cannot supply every ESM-2 training fold at {path}')
    if not isinstance(values, np.ndarray) or values.ndim != 2 or not values.shape[1]:
        raise ValueError(f'Expected a vector view with at least one feature at {path}')
    if not n_samples or values.shape[0] != n_samples:
        raise ValueError(f'Cached sample count disagrees with the original build at {path}')
    if values.dtype.kind not in 'biuf':
        raise ValueError(f'Expected numeric or binary features at {path}')


@lru_cache(maxsize=4096)
def _header(path, stamp, samples):
    """Avoid reopening unchanged arrays on each claim. Never retain the mapping."""
    import numpy as np

    values = np.load(path, mmap_mode='r', allow_pickle=False)
    check_vector(path, values, samples)
    if _stamp(path) != stamp:
        raise ValueError(f'View changed during verification at {path}')


def check_arrays(folder, names):
    """Read the array headers. The actual sample order is checked when loading."""
    names = tuple(names)
    files = [(folder / f'{name}.npy') for name in names if name != ENTROPY_VIEW]
    stamps = [(path, _stamp(path)) for path in files]
    # A requested view proves the folder contains arrays without listing the directory.
    order = _requested_order(folder) if any(stamp for _, stamp in stamps) else build_order(folder)
    missing = [path.name for path, stamp in stamps if stamp is None]
    if ENTROPY_VIEW in names and entropy_cache_info(folder) is None:
        missing.append(ENTROPY_INPUTS)
    if missing:
        raise ValueError(f'Missing views in {folder} | {", ".join(missing)}')
    for path, stamp in stamps:
        check_linked_array(path)
        if not path.is_symlink():
            _check_private(path, stamp, order)
        _header(path, stamp, order[0] if order else None)
    return order


def _check_link(reps, search_cache):
    actual = Path(search_cache) / 'rep_cache'
    if not actual.is_dir() or actual.resolve() != reps.resolve():
        raise ValueError(f'Missing or mismatched representation directory at {actual}')


def check_complete(cache, task, search_cache=None):
    """A recorded build can outlive a file or the link used by the search."""
    reps = Path(cache) / 'rep_cache'
    if search_cache is not None:
        _check_link(reps, search_cache)
    return check_arrays(reps / folder_name(task), required_views(task))


def required_views(task):
    """Use the same general and augmentation lists as load_noise_data."""
    from experiments.noise.noise_helpers import DATASET_REPS, REP_LIST_FROM

    views = DATASET_REPS[REP_LIST_FROM.get(task, task)]
    if not views['general']:
        raise ValueError(f'No registered general views for {task}')
    return list(dict.fromkeys([*views['general'], *views.get('augmentation', [])]))


def first_build_pending(stage):
    """A queued first build must never become a retry after a different worker runs."""
    if (not stage or stage['name'] != 'reps' or stage['status'] != 'pending'
            or set(stage['units']) != {'reps'}):
        return False
    work = stage['units']['reps']
    return (work['status'] == 'pending' and work['attempts'] == 0
            and all(work.get(k) is None for k in
                    ('job', 'host', 'started', 'ended', 'heartbeat', 'log', 'rc', 'error', 'seconds')))


def first_build_request(root, settings, task):
    """Rechecked by the worker under the ledger lock, including the view list."""
    names = required_views(task)
    request = [str(root), task, names, settings.get('shared_cache'),
               settings['cache_dir'], settings['n_outer_folds'], settings.get('aug_conditions'),
               bool(settings.get('worker_smoke')), bool(settings.get('paper3_smoke'))]
    if ENTROPY_VIEW in names:
        request.append(ENTROPY_INPUTS)
    return hashlib.sha256(json.dumps(request).encode()).hexdigest()


def report(root):
    """Check only the registered vector tasks in this run, without launching a loader."""
    from experiments.papers import ledger, plan

    current = ledger.PapersLedger(root)
    state = current.load()
    if state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    settings = current.settings()
    requests = [task for task in plan.PAPER2_DATASETS
                if state['rows'].get(task, {}).get('kind') == 'dataset']
    if not requests:
        raise ValueError('No registered vector prediction tasks in this run')
    passed = 0
    for task in requests:
        try:
            reps = Path(settings['cache_dir']) / 'rep_cache'
            names = required_views(task)
            order = check_arrays(reps / folder_name(task), names)
            for stage in state['rows'][task]['stages']:
                name = stage['name']
                if name == 'reps' and stage['status'] != 'done':
                    raise ValueError(f"Representation build is {stage['status']}")
                if name in plan.ACTIVE_SEARCH_STEPS and stage['units']:
                    _check_link(reps, ledger.search_cache(settings, name[len('search_'):]))
        except (OSError, ValueError, KeyError, EOFError, OverflowError) as exc:
            print(f'{task} | check required | {exc}')
            continue
        passed += 1
        print(f'{task} | {len(names)} views | {order[0]} samples | original build record present')
    print(f'{passed} of {len(requests)} prediction tasks passed the build record and header checks.')
    print('The loader checks the sample order before fitting.')
    return int(passed != len(requests))


def _replace_conflict(folder, source, name, identity, generate, reason):
    """Use the current calculation in a new run. Never pick one of two differing files."""
    from experiments._shared import _publish_papers_view, as_rep_dtype
    from experiments.papers import ledger

    settings = ledger.read_settings(os.environ['KIRBY_PAPERS_RUN'])
    private = Path(settings['cache_dir'])
    shared = Path(settings['shared_cache'])
    dest = folder / f'{name}.npy'
    if (folder != private / 'rep_cache' / folder.name or private.is_symlink()
            or folder.is_symlink() or folder.parent.is_symlink()
            or private.resolve().is_relative_to(shared.resolve())
            or source != shared.absolute() / 'rep_cache' / folder.name / dest.name
            or not dest.is_symlink() or not dest.samefile(source)):
        raise ValueError(f'Cannot rebuild outside a private Papers cache at {dest}')
    print(f'  {name} | {reason}. Rebuilding in {folder}.', flush=True)
    values = generate()
    if values is None:
        raise ValueError(f'Failed to rebuild {name} for {folder.name}')
    return _publish_papers_view(dest, as_rep_dtype(values), identity, replace_link=source)


def _source(linked):
    """Use the source record. The private copy gets a new date when the run starts."""
    check_linked_array(linked)
    source = Path(os.readlink(linked))
    if (not source.is_absolute() or source.parent.parent.name != 'rep_cache'
            or source.name != linked.name or source.parent.name != linked.parent.name):
        raise ValueError(f'Check linked view source at {linked}')
    stamp = _stamp(source.parent / '_identity.json')
    if (stamp is None or _stored_order(source.parent) != _stored_order(linked.parent)
            or _stamp(source.parent / '_identity.json') != stamp):
        raise ValueError(f'Changed source sample order for {linked}')
    return source, source.stat().st_mtime_ns < stamp[3]


def _verify_antibody(folder, names, data, rebuild):
    from experiments._shared import _ab_row_identity, _rep_identity
    from experiments.papers.antibody_cache import matches_survey, rebuild_reason, survey_path
    from kirby.representations.antibody import ANTIBODY_REPS

    heavy, light = data['heavy_seqs'], data['light_seqs']
    matched, unavailable = [], []
    for name in names:
        if name == ENTROPY_VIEW:
            info = entropy_cache_info(folder)
            view = data['reps'][name]
            order = _rep_identity(_ab_row_identity(heavy, light))
            if (info is None or info['order_sha1'] != order['sha1']
                    or info['width'] != (2560 if light is not None and any(light) else 1280)
                    or getattr(view, 'shape', None) != (order['n_rows'], info['width'])
                    or getattr(getattr(view, 'table', None), 'identity', None) != info['identity']):
                raise ValueError(f'Unverified ordered ESM-2 residue inputs at {folder}')
            continue
        linked = folder / f'{name}.npy'
        if not linked.is_symlink():
            continue
        source, older = _source(linked)
        reason = rebuild_reason(source, data['reps'][name], heavy, light)
        if not older and not reason:
            # A newer date does not resolve a disagreement with an independent
            # copy indexed by the complete ordered input.
            other = survey_path(source.parents[2], heavy, light, name)
            if not other.is_file() or other.is_symlink() or other.samefile(linked):
                unavailable.append(name)
                continue
        if not reason and matches_survey(source.parents[2], linked, data['reps'][name], heavy, light):
            matched.append(name)
            continue
        if not rebuild or name not in ANTIBODY_REPS:
            raise ValueError(f'Unverified ordered antibody inputs at {linked}')
        from experiments.papers.check_numbering import require_for
        require_for([name])
        data['reps'][name] = _replace_conflict(
            folder, source, name, _ab_row_identity(heavy, light),
            lambda: ANTIBODY_REPS[name](heavy, light), reason or 'no matching ordered survey copy')
    if matched:
        print(f'  Ordered antibody survey matches {len(matched)} linked views.')
    if unavailable:
        print(f'  No independent ordered antibody survey for {", ".join(unavailable)}.')


def verify_loaded(folder, names, data, *, rebuild=False):
    """Check the current loader, including the all-cached path of precompute_reps."""
    import numpy as np
    from experiments._shared import as_rep_dtype

    missing = set(names).difference(data['reps'])
    if missing:
        raise ValueError(f'The loader omitted requested views at {folder} | {sorted(missing)}')
    if data.get('domain') == 'antibody':
        return _verify_antibody(folder, names, data, rebuild)
    # The nucleotide loader checks all sequences before selecting 5,000.
    if data.get('domain') != 'molecular' or data.get('smiles') is None:
        for name in names:
            linked = folder / f'{name}.npy'
            if linked.is_symlink() and _source(linked)[1]:
                raise ValueError(f'Unverified sample order for earlier view at {linked}')
        return
    from experiments.papers.descriptor_checks import descriptor_issue

    smiles = list(data['smiles'])
    key = hashlib.sha256('\n'.join(smiles).encode()).hexdigest()[:16]
    matched, unavailable = [], []
    for name in names:
        linked = folder / f'{name}.npy'
        values = data['reps'][name]
        issue = descriptor_issue(name, values, smiles)
        if issue and (not rebuild or not linked.is_symlink()):
            raise ValueError(f'Check {linked}. {issue}')
        if not linked.is_symlink():
            continue
        source, older = _source(linked)
        if name == 'selformer':
            import selfies
            from kirby.representations.molecular import _selformer_inputs
            _selformer_inputs(smiles, selfies.encoder)
        original = 'graph_kernel_filtered' if name == 'graph_kernel' else name
        other = source.parents[2] / 'reps' / key / f'{original}.npy'
        before = _stamp(other)
        def rebuild_molecular(reason):
            from find_best_hybrid_molecular import get_representations

            def build():
                fresh = get_representations(smiles, name, cache=False).get(name)
                if fresh is not None:
                    problem = descriptor_issue(name, fresh, smiles)
                    if problem:
                        raise ValueError(f'Failed to rebuild {linked}. {problem}')
                return fresh

            return _replace_conflict(folder, source, name, smiles, build, reason)

        if issue:
            data['reps'][name] = rebuild_molecular(issue)
            continue
        if before is None or other.is_symlink() or other.samefile(linked):
            if older:
                if not rebuild:
                    raise ValueError(f'No independent sample order for earlier view at {linked}')
                data['reps'][name] = rebuild_molecular('no independent ordered SMILES copy')
            else:
                unavailable.append(name)
            continue
        try:
            stored = np.lib.format.open_memmap(other, mode='r')
            check_vector(other, stored, len(smiles))
        except (ValueError, EOFError, OverflowError) as exc:
            if not rebuild:
                raise
            data['reps'][name] = rebuild_molecular(f'invalid ordered copy at {other} ({exc})')
            continue
        batch = max(1, (4 * 1024 * 1024) // max(1, stored.nbytes // len(stored)))
        difference = None
        if values.shape != stored.shape:
            difference = 'widths'
        else:
            for start in range(0, len(stored), batch):
                block = slice(start, start + batch)
                if not np.array_equal(values[block], as_rep_dtype(stored[block]), equal_nan=True):
                    difference = 'feature values'
                    break
        if before != _stamp(other):
            raise ValueError(f'View changed during verification at {other}')
        if difference:
            if not rebuild:
                raise ValueError(f'Different {difference} in {linked} and {other}')
            data['reps'][name] = rebuild_molecular(f'different {difference} in ordered copy')
            continue
        matched.append(name)
    print(f'  Ordered SMILES cache matches {len(matched)} linked view' +
          ('s.' if len(matched) != 1 else '.'))
    if unavailable:
        print(f'  No independent ordered SMILES cache for {", ".join(unavailable)}.')


def link_verified(cache, shared, names):
    """Give new runs a writable directory, preserving all of the earlier files."""
    from experiments.papers.plan import dataset_info

    reps = Path(cache) / 'rep_cache'
    if reps.is_symlink():
        raise ValueError(f'Expected a new representation directory at {reps}')
    reps.mkdir(parents=True, exist_ok=True)
    if not shared:
        return reps
    for task in sorted({folder_name(ds) for ds in names}):
        folder = Path(shared) / 'rep_cache' / task
        dest = reps / task
        if dest.exists() or dest.is_symlink():
            continue
        try:
            order = build_order(folder)
        except (ValueError, OSError) as exc:
            print(f'{exc}. Build the views in {dest} before searching.')
            continue
        if order is None:
            continue
        domain = dataset_info(task)[0]
        if domain == 'antibody':
            from kirby.representations.mutation import MUTATION_REPS
        record = folder / '_identity.json'
        original = _stamp(record)
        if original is None:
            raise ValueError(f'Missing source sample order at {record}')
        sources = {}
        for file in arrays(folder):
            if not file.is_file():
                continue
            # Older pdv files in both caches could contain whole-dataset
            # scaling. The original order record omits reaction components
            # and mutation annotations. Build these views privately.
            if (file.stem == 'pdv' or file.stem in PRIVATE_BUILDERS or file.stem in COMPONENT_VIEWS
                    or (task, file.stem) in MOLECULAR_INPUTS
                    or (domain == 'antibody' and file.stem in MUTATION_REPS)):
                continue
            # Only molecules and antibodies have a second array keyed by the
            # complete ordered inputs. Verify those after loading the samples.
            if (domain not in ('molecular', 'antibody') and file.stat().st_mtime_ns < original[3]):
                print(f'  {file} predates the order record. Build a private copy.')
                continue
            try:
                before = _source_record(file)
                check_arrays(folder, [file.stem])
                if not before or before != _source_record(file):
                    raise ValueError('Changed during the original build check')
            except (ValueError, OSError, EOFError, OverflowError) as exc:
                print(f'{file} failed the view check ({exc}). Build the view in {dest}.')
                continue
            dest.mkdir(exist_ok=True)
            (dest / file.name).symlink_to(file.absolute())
            sources[file.name] = before
        if not dest.exists():
            continue
        _write_record(dest / '_linked_views.json', json.dumps(sources, sort_keys=True).encode())
        _write_record(dest / '_identity.json', record.read_bytes())
        if build_order(dest) != order or _stamp(record) != original:
            raise ValueError(f'Sample order changed while linking {folder}')
    return reps
