"""Take one open C04 or S01 calculation in an interactive ARC session.

The production worker still starts the attempt under the normal ledger lock.
No new search, timeout retry, setting change or submission is requested.
"""
from argparse import Namespace
from pathlib import Path
import os
import re

from experiments.orchestrate import ledger as base
from experiments.papers import audit, cache_history, early_experiments, ledger, plan, worker_queue

DISTANCES = {'c04': 'paper2', 's01': 'paper3'}


class DistanceLedger(ledger.PapersLedger):
    """Restrict the ordinary worker to a new calculation in the reviewed plan."""

    def __init__(self, root, settings):
        super().__init__(root)
        self.reviewed = settings

    def check_ended_workers(self, listed):
        # Only a fresh request can start here. Leave all earlier attempts,
        # including exhausted claims on unrelated tasks, to the usual queue.
        return

    def unit_runnable(self, unit):
        return (unit['status'] == 'pending' and unit.get('attempts') == 0
                and not unit.get('previous_failures') and not unit.get('job')
                and super().unit_runnable(unit))

    def work_stage(self, row, mem_gb=None, stage_name=None, only_unit=None):
        if (only_unit not in DISTANCES or DISTANCES[only_unit] != stage_name
                or row['kind'] != 'dataset' or row['dataset'] not in plan.PAPER2_DATASETS):
            return None, []
        if self.settings() != self.reviewed:
            raise ValueError('Papers settings changed. Check the open experiments again.')
        step, units = super().work_stage(row, mem_gb, stage_name, only_unit)
        if units:
            output = plan.result_file(self.root, stage_name, row['dataset'], only_unit)
            if output is None or output.resolve() != output or output.is_symlink() or output.exists():
                print(f'Check saved results for {row["dataset"]} {only_unit.upper()} before starting.')
                return step, []
        return step, units


def available(settings):
    if (settings.get('worker_smoke') or settings.get('paper3_smoke')
            or settings.get('experiments_search') != 'pruned'):
        raise ValueError('Expected the production Papers run with Pruned searches')
    return [key for key, paper in DISTANCES.items() if settings['open'].get(paper) is True
            or key in early_experiments.chosen(settings, paper)]


def candidates(current, selected, memory):
    """One calculation per experiment and prediction task, using the usual eligibility checks."""
    rows = sorted(current.state['rows'].values(), key=lambda row: (row['priority'], row['dataset']))
    for row in rows:
        for key in selected:
            step = DISTANCES[key]
            _, ready = current.work_stage(row, memory, step, key)
            if ready == [key]:
                yield row['dataset'], step, key


def ready(current, memory, selected, remaining):
    if remaining is None or remaining <= worker_queue.SETUP_SECONDS:
        raise ValueError('Check the remaining wall time. No new calculation requested.')
    current.load()
    current.set_remaining_wall(remaining)
    return list(candidates(current, selected, memory))


def verified_inputs(root, selected, repo):
    from slurm_scripts import papers_early_checks, papers_install, papers_tonight

    if not papers_tonight._worker_code(repo, root):
        raise ValueError('Check the installed worker and preserved ARC changes before starting.')
    revision = papers_install.head(repo)
    # An unchanged private checkout can match itself. Only the production
    # branch and the reviewed local edits can start work in the live run.
    papers_install.verify(repo, root, revision)
    private = papers_early_checks.prepare(root, existing=True, read_only=True)
    papers_early_checks.checked_examples(root, private, selected)
    return revision


def record_launch(root, job, revision):
    """Use the header that identifies batch workers in the queue and search reports."""
    match = cache_history._JOB.fullmatch(job)
    if not (match and match[3] and re.fullmatch(r'[a-f0-9]{40}', revision)):
        raise ValueError('Check the ARC job and worker revision')
    cluster, number, node = match.groups()
    path = cache_history.interactive_log(root, cluster, number)
    if path.parent.resolve() != path.parent:
        raise ValueError(f'Check the interactive worker directory. {path.parent}')
    path.parent.mkdir(parents=True, exist_ok=True)
    header = (f'papers job {number} cluster {cluster} node {node} interactive\n'
              f'commit {revision}  run {root}\n')
    try:
        with path.open('x') as dest:
            dest.write(header)
    except FileExistsError:
        if (path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1
                or path.stat().st_size != len(header.encode()) or path.read_text() != header):
            raise ValueError(f'Keep the earlier job record and check the worker revision. {path}')



def run(args, root, execute):
    """Preview by default from the command printed in the runbook. Start only by explicit request."""
    from slurm_scripts import papers_interactive as sessions, queue_ledgers

    if (not args.run or args.dataset or args.stage or args.unit or args.max_units is not None
            or args.no_sync or args.sleep or args.mem_gb is not None or args.require_paper3_smoke
            or args.expected_smoke_retry or args.unit_timeout is not None or args.dry_run
            or any(k in os.environ for k in ('SLURM_ARRAY_TASK_ID', 'SLURM_ARRAY_JOB_ID',
                                            'KIRBY_VIEW_REQUEST', 'KW_RUNNER_CMD'))):
        raise ValueError('Supply just --run and --interactive-distances preview or start')
    if (root.is_symlink() or (root / ledger.SETTINGS_NAME).is_symlink()
            or (root / 'ledger.json').is_symlink()):
        raise ValueError('Expected the production run and its own settings and ledger')
    root = root.resolve(strict=True)
    snapshot = queue_ledgers.papers_available(root, view_snapshot=True)
    settings = snapshot.settings(False)
    if Path(snapshot.state['root']).resolve() != root:
        raise ValueError('Wrong Papers run')
    selected = available(settings)
    if not selected:
        print('C04 and S01 are closed. No calculation started.')
        return 0
    allocation_gb = sessions.allocation(root)
    memory = base.this_mem_gb()
    if allocation_gb is not None:
        memory = min(memory, allocation_gb) if memory is not None else allocation_gb
    if memory is None or memory < 64:
        raise ValueError('Check the memory of the ARC interactive allocation')
    current = DistanceLedger(root, settings)
    current.worker_device = 'cpu'
    remaining = sessions.early.remaining_wall_s
    examples = ready(current, memory, selected, remaining())
    for key in selected:
        print(f'{key.upper()} | {sum(x[2] == key for x in examples)} fresh calculations ready')
    if not examples:
        print('No eligible first attempt. No change.')
        return 0
    print('Completion within the session is unmeasured. Check remaining time.')
    if args.interactive_distances == 'preview':
        print('Preview only. No claims, settings or results changed.')
        return 0
    if args.interactive_distances != 'start':
        raise ValueError('Expected preview or start')
    job = base.this_job()
    with sessions.reservation(root, 'interactive_' + os.environ['SLURM_JOB_ID']) as free:
        if not free:
            print('This ARC allocation already has a Papers calculation. No new attempt.')
            return 0
        revision = verified_inputs(root, selected, ledger.REPO)
        return take_one(args, current, execute, memory, selected, remaining, job, revision)


def take_one(args, current, execute, memory, selected, remaining, job, revision):
    from slurm_scripts import papers_interactive as sessions

    root = current.root
    # Reserve just one name between the choice and the ordinary worker claim.
    # A batch job may get there first. work_stage rechecks before start_unit.
    for name, step, key in ready(current, memory, selected, remaining()):
        with sessions.reservation(root, f'{name}_{key}') as reserved:
            if not reserved:
                continue
            record_launch(root, job, revision)
            request = Namespace(**vars(args))
            request.stage, request.dataset, request.unit = step, name, key
            request.max_units, request.no_sync = 1, True
            request.mem_gb = memory
            print(f'Checking {name} {key.upper()} again under the ledger lock', flush=True)
            rc = execute(request, root, current)
            if rc:
                return rc
            current.load()
            item = current.stage_of(current.row(name), step)['units'][key]
            if item['status'] == 'ok' and item.get('job') == job:
                audit.checked_result(current, name, step, key)
                print(f'Verified {name} {key.upper()} | {item["seconds"]:.1f} seconds | '
                      f'{plan.result_file(root, step, name, key)}')
                return 0
            if item.get('job') == job:
                raise ValueError(f'Check {name} {key.upper()} | {item["status"]} | {item.get("log")}')
            left = remaining()
            if left is None or left <= worker_queue.SETUP_SECONDS:
                break
    print('No new calculation taken. Check the latest queue and remaining time.')
    return 0
