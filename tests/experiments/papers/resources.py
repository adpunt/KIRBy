"""Choose Papers work from the actual allocation. No model or grid changes."""
import hashlib
import os
from pathlib import Path


# The builders for these views explicitly select CUDA when available. Do not
# assume an external library uses a GPU because a dependency imports torch.
CUDA_VIEWS = frozenset("""
    grover molformer chembert chemberta selformer graphmvp molclr
    reactant_grover reactiont5
    nt_v2_250m nt_v2_500m mistral_dna grover_dna hyenadna dnabert2
    ablang2 igt5 esmc esmc_cdr esm3 esm3_cdr saprot saprot_cdr
    esm2 esm2_early esm2_concat esm2_layer24 esm2_midlayers esm2_per_cdr
    esm2_cdr esm2_entropy_top20 esm2_llr esm2_mutsite esm2_wt_delta
    abroberta abroberta_cdr antiberty_llr prot_t5 prot_t5_cdr
""".split())


def view_job_name(root, task):
    identity = f'{Path(root).resolve()}\0reps\0{task}'
    return 'kpv_' + hashlib.sha256(identity.encode()).hexdigest()[:12]


def missing_cuda_views(settings, task):
    """Only missing views can use a GPU. Comparing even a large cache is CPU work."""
    from experiments.papers.representation_cache import folder_name, required_views

    folder = Path(settings['cache_dir']) / 'rep_cache' / folder_name(task)
    return tuple(name for name in required_views(task)
                 if name in CUDA_VIEWS and not (folder / f'{name}.npy').is_file())


def allocation(env, cuda_ready=None):
    """Check Slurm's GPU reservation and the worker environment before any claim."""
    requested = env.get('KIRBY_PAPERS_GPU') == '1'
    if not env.get('SLURM_JOB_ID'):
        if requested:
            raise ValueError('A Papers GPU worker needs a Slurm allocation')
        return None
    # SLURM_JOB_GPUS and SLURM_STEP_GPUS are device IDs. GPU 0 is a device.
    identifiers = any(env.get(k, '').strip().lower() not in
                      ('', '-1', '(null)', 'none', 'n/a', 'nodevfiles')
                      for k in ('SLURM_JOB_GPUS', 'SLURM_STEP_GPUS'))
    count = any(env.get(k, '').rsplit(':', 1)[-1].isdigit()
                and int(env[k].rsplit(':', 1)[-1]) > 0
                for k in ('SLURM_GPUS_ON_NODE', 'SLURM_GPUS', 'SLURM_GPUS_PER_NODE'))
    if not identifiers and not count:
        if requested:
            raise ValueError('Slurm did not confirm a GPU for this Papers job')
        return 'cpu'
    if env.get('SLURM_CLUSTER_NAME') != 'htc':
        raise ValueError('A Papers GPU allocation must be on HTC')
    if cuda_ready is None:
        import torch
        cuda_ready = torch.cuda.is_available
    if not cuda_ready():
        raise ValueError('PyTorch cannot use the allocated GPU')
    return 'gpu'


def start_worker(ledger, env):
    """Keep searches and retries on CPU. A GPU worker takes only view builds."""
    ledger.worker_device = allocation(env)
    if ledger.worker_device == 'cpu':
        env['CUDA_VISIBLE_DEVICES'] = ''
        env['KIRBY_DNN_DEVICE'] = 'cpu'
    if ledger.worker_device:
        print(f'Papers worker | {env.get("SLURM_CLUSTER_NAME", "Slurm")} | '
              f'{ledger.worker_device.upper()}', flush=True)


def worker_allows(ledger, row, step, settings, occupied):
    """Called by the worker under the lock. Audits can still inspect every step."""
    if step != 'reps':
        return ledger.worker_device != 'gpu'
    task = row['dataset']
    if (occupied and not os.environ.get('KIRBY_VIEW_REQUEST')
            and view_job_name(ledger.root, task) in occupied):
        return False
    if ledger.worker_device == 'gpu':
        return row['kind'] == 'dataset' and bool(missing_cuda_views(settings, task))
    return True
