"""Check ordered SMILES copies on an allocated CPU before the first view builds.

Read only cached OpenADMET and hERG Ki inputs. Only --record saves routing
information and holds unfinished checks. No view is built or approved here.
"""
import argparse
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import sys
from unittest.mock import patch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import ledger, molecular_cache, plan, resources
from experiments.papers import representation_cache as views
from experiments.papers.check_antibody_views import (
    _begin_order_check, _check_run, _finish_order_check, _pending,
)


def _smiles(task, cache):
    """Use the worker's endpoint filters and deduplication with local CSV readers."""
    import find_best_hybrid_molecular as loader
    import requests

    frame = loader.pd.read_csv(cache / molecular_cache.SOURCES[task])
    if not any(column.upper() == 'SMILES' for column in frame.columns):
        raise ValueError(f'Missing cached SMILES for {task}')
    # Replace both fetch functions before loading. Do not let measurement
    # groups or matched pairs left by a previous task change deduplication.
    with redirect_stdout(io.StringIO()), patch.object(
            requests.Session, 'request', side_effect=ValueError('Missing cached molecular inputs')
    ) as request, patch.multiple(
            loader, _download_openadmet=lambda: frame,
            _fetch_chembl_herg_ki=lambda: (frame['SMILES'].tolist(), frame['pKi'].values),
            _LAST_REPLICATE_GROUPS=None, _LAST_RECORD_DOCUMENTS=None, _LAST_RECORD_ASSAYS=None,
            _LAST_MMP_PAIRS=None, _LAST_MMP_PAIRS_DROPPED=0):
        smiles = loader.load_dataset(task)[0]
        if request.called:
            raise ValueError('Missing cached molecular inputs')
    return smiles


def _check_task(current, settings, task, record):
    token = _begin_order_check(current, settings, task) if record else None
    from experiments._shared import _rep_identity

    cache = Path(settings['cache_dir'])
    folder = cache / 'rep_cache' / task
    _, linked = resources.check_view_files(settings, task, checking_order=True)
    candidates = [name for name in linked if name in resources.CUDA_VIEWS
                  and views._source(folder / f'{name}.npy')[1]]
    order = None
    before = molecular_cache.source_record(settings, task, allow_absent=not linked)
    if before:
        smiles = _smiles(task, cache)
        key = molecular_cache.survey_key(smiles)
    if linked:
        order = views.build_order(folder, _rep_identity(smiles))
        if order is None:
            raise ValueError(f'Missing order record for {task}')
    if candidates:
        evidence = molecular_cache.survey_record(settings, task, key, order)
        absent = molecular_cache.missing_survey_copies(
            settings, task, folder, candidates, record=evidence)
    if before != molecular_cache.source_record(settings, task, allow_absent=not linked):
        raise ValueError(f'Molecular inputs changed during the check of {task}')
    if record:
        # Read the CSV outside the lock. Recheck the claim, request, source
        # stamps and ordered copies before publishing in the private folder.
        with _finish_order_check(current, settings, task, token, linked, order):
            if before != molecular_cache.source_record(settings, task, allow_absent=not linked):
                raise ValueError(f'Molecular inputs changed during the check of {task}')
            if candidates:
                if absent != molecular_cache.missing_survey_copies(
                        settings, task, folder, candidates, record=evidence):
                    raise ValueError(f'Ordered copies changed during the check of {task}')
                views._write_record(folder / molecular_cache.SURVEY_RECORD, json.dumps(evidence).encode())
    if not candidates:
        print(f'{task} | no older linked GPU views', flush=True)
        return False
    print(f'{task} | {order[0]} samples | older GPU views {len(candidates)} | '
          f'missing independent copies {len(absent)} | {", ".join(absent) or "none"}', flush=True)
    return True


def check(root, *, task=None, record=False):
    if not str(root).strip() or Path(root).is_symlink():
        raise ValueError('Expected a new Papers run')
    current = ledger.PapersLedger(Path(root).resolve())
    current.load()
    settings = _check_run(current)
    tasks = [name for name in plan.PAPER2_DATASETS if name in molecular_cache.SOURCES
             and (task is None or task == name) and _pending(current, name)]
    if task and task not in tasks:
        raise ValueError('Expected an unclaimed first build for OpenADMET or hERG Ki')
    checked = 0
    failed = False
    for name in tasks:
        try:
            checked += _check_task(current, settings, name, record)
        except (OSError, ValueError, ImportError, KeyError, RuntimeError) as exc:
            print(f'{name} | check required | {exc}', flush=True)
            failed = True
    print(f'Ordered SMILES keys saved for scheduling only | {checked} prediction tasks'
          if record else 'Read-only check. No files changed.')
    return int(failed)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--dataset', choices=sorted(molecular_cache.SOURCES))
    parser.add_argument('--record', action='store_true', help='Save a scheduling hint in the private run')
    args = parser.parse_args()
    try:
        sys.exit(check(args.run, task=args.dataset, record=args.record))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
