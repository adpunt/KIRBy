"""Check the ordered antibody survey on an allocated CPU before the first builds.

Only --record saves the survey key and holds a task with an unfinished
sample order check. The worker still verifies every linked array.
"""
import argparse
from contextlib import contextmanager, redirect_stdout
from copy import deepcopy
import io
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.papers import antibody_cache, ledger, plan, resources
from experiments.papers import representation_cache as views


def _sequences(task, cache):
    """Use the workers' samples. Never download data or build a representation."""
    import requests
    import antibody_baseline_survey as survey

    cdr = {'cdr_flexibility_h3': 'CDRH3', 'cdr_flexibility_l3': 'CDRL3'}
    sources = {
        'flab': ('flab',), 'abcov': ('flab',), 'ginkgo': ('ginkgo_dev',),
        'trastuzumab': ('trastuzumab',), 'trastuzumab_3class': ('trastuzumab',),
        'humanness_therapeutic': ('humanness',), 'abagym': ('abagym', 'pdb'),
        'ddg': ('ddg_combined', 'abbind', 'pdb'), 'cdr': ('itsflexible',),
    }
    family = 'cdr' if task in cdr else survey.DATASET_REGISTRY[task][0]
    for dirname in sources[family]:
        if not (cache / dirname).is_dir():
            raise ValueError(f'Missing cached antibody inputs in {cache / dirname}')

    # Named jobs clear inherited cache overrides. Some sources catch missing
    # structures and continue, so check for blocked requests after loading too.
    env = {'KIRBY_CACHE_DIR': str(cache), 'KIRBY_DATA_DIR': str(cache),
           'KIRBY_PAPERS_RUN': str(cache.parent)}
    with patch.dict(os.environ, env), redirect_stdout(io.StringIO()), patch.object(
            requests.Session, 'request', side_effect=ValueError('Missing cached antibody inputs')) as request:
        if task in cdr:
            from kirby.datasets.itsflexible import load_itsflexible
            data = load_itsflexible(mode='cdr', cdr_types=[cdr[task]])
        else:
            data = survey.load_dataset(task)
        if request.called:
            raise ValueError('Missing cached antibody inputs')
    return data['heavy_seqs'], data['light_seqs']


def _check_run(current, *, view_retry=False):
    root = current.root
    settings = current.settings()
    cache = root / 'cache'
    shared = settings.get('shared_cache')
    isolated = settings.get('worker_smoke') is True
    if (current.state.get('kind') != 'papers' or current.state.get('root') != str(root)
            or not shared or not Path(shared).is_dir() or Path(settings['cache_dir']) != cache
            or settings.get('paper3_smoke') or settings.get('n_outer_folds') != 5
            or (not isolated and not isinstance(settings.get('open_search_tasks'), list))
            or set(ledger.fill_missing_settings(deepcopy(settings))).difference(
                {'open.reduced_check'} if view_retry else set())
            or root.is_relative_to(Path(shared).resolve()) or Path(shared).resolve().is_relative_to(root)
            or not (cache / 'rep_cache').is_dir()):
        raise ValueError('Use an explicit new Papers run or isolated worker check with private views')
    for path in (current.path, root / ledger.SETTINGS_NAME, current.lock_path, cache, cache / 'rep_cache'):
        if path.is_symlink() or (path.exists() and not path.is_dir()
                                 and (not path.is_file() or path.stat().st_nlink != 1)):
            raise ValueError(f'Expected a private path at {path}')
    return settings


def _pending(current, task):
    row = current.state['rows'].get(task)
    return (row and row.get('kind') == 'dataset' and row.get('dataset') == task
            and row.get('claim') is None
            and views.first_build_pending(current.stage_of(row, 'reps')))


def _begin_order_check(current, settings, task):
    """A timeout or an exception leaves this task held, even with an older survey."""
    with current.locked(write=False):
        if _check_run(current) != settings or not _pending(current, task):
            raise ValueError(f'First build changed before the check of {task}')
        token = os.urandom(16).hex().encode()
        views._write_record(resources.order_check_path(settings, task), token)
        return token


@contextmanager
def _finish_order_check(current, settings, task, token, linked, order):
    """Publish evidence and release the same request together under the claim lock."""
    with current.locked(write=False):
        if _check_run(current) != settings or not _pending(current, task):
            raise ValueError(f'First build changed during the check of {task}')
        marker = resources.order_check_path(settings, task)
        if (marker.is_symlink() or not marker.is_file() or marker.stat().st_nlink != 1
                or marker.stat().st_size != len(token) or marker.read_bytes() != token):
            raise ValueError(f'Another sample order check superseded the check of {task}')
        if (resources.check_view_files(settings, task, checking_order=True)[1] != linked
                or (linked and views.build_order(marker.parent / task) != order)):
            raise ValueError(f'Linked views changed during the check of {task}')
        yield
        marker.unlink()


def _check_task(current, settings, task, record, *, compare_values=False):
    token = _begin_order_check(current, settings, task) if record else None
    from experiments._shared import _ab_row_identity, _rep_identity

    cache = Path(settings['cache_dir'])
    folder = cache / 'rep_cache' / task
    to_build, linked = resources.check_view_files(settings, task, checking_order=True)
    candidates = [name for name in linked if name in resources.CUDA_VIEWS
                  and views._source(folder / f'{name}.npy')[1]]
    order = None
    different = {}
    if linked:
        heavy, light = _sequences(task, cache)
        order = views.build_order(folder, _rep_identity(_ab_row_identity(heavy, light)))
        if order is None:
            raise ValueError(f'Missing order record for {task}')
    if candidates:
        survey = antibody_cache.survey_path(settings['shared_cache'], heavy, light, candidates[0])
        evidence = antibody_cache.survey_record(settings, task, survey.parent.name, order)
        missing = antibody_cache.missing_survey_copies(settings, task, folder, candidates, record=evidence)
        if compare_values:
            present = [name for name in candidates if name not in missing]
            different = antibody_cache.different_copies(settings, folder, present, evidence, order[0])
            if different:
                evidence['different_copies'] = different
    if record:
        # Load the samples outside the lock. Refuse a changed request or any
        # intervening claim without modifying a unit or its attempt count.
        with _finish_order_check(current, settings, task, token, linked, order):
            if candidates:
                required = tuple(name for name in candidates if name in missing or name in different)
                if required != antibody_cache.missing_survey_copies(
                        settings, task, folder, candidates, record=evidence):
                    raise ValueError(f'Survey files changed during the check of {task}')
                views._write_record(folder / antibody_cache.SURVEY_RECORD, json.dumps(evidence).encode())
    if views.ENTROPY_VIEW in to_build:
        print(f'{task} | ESM-2 residue vectors need a private build', flush=True)
    if not candidates:
        print(f'{task} | no older linked GPU views', flush=True)
        return False
    print(f'{task} | {order[0]} samples | older GPU views {len(candidates)} | '
          f'missing ordered copies {len(missing)} | {", ".join(missing) or "none"}', flush=True)
    if compare_values:
        print(f'{task} | different ordered copies {len(different)} | {", ".join(different) or "none"}',
              flush=True)
    return True


def check(root, *, task=None, record=False, compare_values=False):
    if not str(root).strip() or Path(root).is_symlink():
        raise ValueError('Expected a new Papers run')
    if compare_values and not task:
        raise ValueError('Use --dataset to compare saved values for one prediction task')
    current = ledger.PapersLedger(Path(root).resolve())
    current.load()
    settings = _check_run(current)
    tasks = [name for name in plan.PAPER2_DATASETS if (task is None or task == name)
             and _pending(current, name) and plan.dataset_info(name)[0] == 'antibody']
    if task and task not in tasks:
        raise ValueError('Expected an unclaimed first build for a Papers antibody prediction task')
    failed = checked = 0
    for name in tasks:
        try:
            if _check_task(current, settings, name, record, compare_values=compare_values):
                checked += 1
        except (OSError, ValueError, ImportError, KeyError, RuntimeError) as exc:
            print(f'{name} | check required | {exc}', flush=True)
            failed += 1
    print(f'Survey names saved for scheduling only | {checked} prediction tasks' if record
          else 'Read-only check. No files changed.')
    return int(bool(failed))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', required=True)
    parser.add_argument('--dataset', help='Check one unclaimed first build')
    parser.add_argument('--compare-values', action='store_true',
                        help='Compare older GPU views with ordered survey copies for --dataset')
    parser.add_argument('--record', action='store_true', help='Save the survey name in the private view folder')
    args = parser.parse_args()
    try:
        sys.exit(check(args.run, task=args.dataset, record=args.record,
                       compare_values=args.compare_values))
    except (OSError, ValueError, KeyError) as exc:
        sys.exit(str(exc))
