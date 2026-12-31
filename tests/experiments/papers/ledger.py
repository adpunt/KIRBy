#!/usr/bin/env python3
"""The Papers 2 and 3 ledger: which dataset is at which step, what ran where,
and how long each unit took. The plan is plan.py; the code is the
experiments' ledger (tests/experiments/orchestrate/ledger.py), subclassed the
way the screening ledger is, so the lock, claims, liveness check, retries,
heartbeats, reset and release-claim are the ones already in use.

Files under the run root:
    ledger.json  ledger.lock  events.jsonl  PAPERS.md  logs/
    RUN_SETTINGS.json   every setting the run depends on, and the gate.
                        Written once by init; after that only Adelaide edits
                        it. Read at every claim and by every unit.
    cache/              this run's own KIRBY_CACHE_DIR. Search results,
                        baselines, fold scores and checkpoints start empty.
                        New runs can link individual views and downloaded
                        data. View builds write only to the new run.
    complexity/ similarity/ noise/   the experiments' result files

`tests/results/CURRENT_PAPERS` (one line, untracked) names the live run. The
old `CURRENT_RUN` and the screen's `CURRENT_SCREEN` are never touched.

    python tests/experiments/papers/ledger.py init --run NEW_FOLDER --no-pointer
    python tests/experiments/papers/ledger.py --run NEW_FOLDER progress
    python tests/experiments/papers/ledger.py progress          one line per dataset
    python tests/experiments/papers/ledger.py audit --verify
    python tests/experiments/papers/ledger.py status
    python tests/experiments/papers/ledger.py show herg_ki
    python tests/experiments/papers/ledger.py settings          the settings file as the ledger reads it
    python tests/experiments/papers/ledger.py reset herg_ki search_f2 --stage search_pruned
    python tests/experiments/papers/ledger.py worker-smoke --source SOURCE --run NEW_FOLDER
    python tests/experiments/papers/ledger.py release-claim herg_ki
    python tests/experiments/papers/ledger.py extend --datasets <name>
    python tests/experiments/papers/ledger.py set-priority herg_ki 0
    python tests/experiments/papers/ledger.py sync
"""
import argparse
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.orchestrate import ledger as L_mod   # noqa: E402
from experiments.noise.noise_identity import hybrid_roles  # noqa: E402
from experiments.papers import plan as P              # noqa: E402
from experiments.papers import model_sweep, paper2, pretraining_inputs, sections  # noqa: E402

CURRENT_PAPERS_FILE = TESTS / 'results' / 'CURRENT_PAPERS'
SETTINGS_NAME = 'RUN_SETTINGS.json'
now = L_mod.now
CLOSED = ('done', 'done_with_failures', 'empty')

# Search results start empty in the run's own cache. The run has a private
# representation folder with links for individual views. Structures, 3Di
# tokens and CDR indices stay private too.
FRESH_CACHE_ENTRIES = (
    'result_db', 'searches', 'baselines', 'fold_scores', 'folds',
    'hybrid_evals', 'hybrid_fold_cache', 'hybrid_search',
    'create_hybrid_cache', 'hybrid_registry.json', 'noise_cache',
    'fed_autoresearch', 'reduced_search', 'papers_inputs', 'ft_embeddings', 'finetuned_reps',
)
# Never linked at all: patient data (CLAUDE.md), and leftovers no search reads
# (old checkpoints at the top of the cache, stale or trashed copies, one-off
# experiment folders, the old precompute gate). Seen on the server 2026-11-04.
NEVER_LINK_PREFIXES = ('tcga', 'annitia', 'nhanes')
NEVER_LINK_SUFFIXES = ('.ckpt.pkl', '.TRASH', '_stale_20260918')
# The token builder can write a placeholder after a failed prediction.
# New view builds must never write these files through a link to the source.
NEVER_LINK_NAMES = ('c31_weighted_global', 'c32_allocation_cross', 'validity',
                    'precompute_gate.txt', 'prostt5_3di', 'structures', 'cdr_indices')


def default_settings(cache_dir, shared_cache):
    return {
        '_what': ('Every setting the Papers 2 and 3 run depends on. Edit by hand; '
                  'the ledger reads it at every claim and every unit reads it at start.'),
        'searches': {
            'pruned': {'space': 'full', 'pruning': 'calibrated'},
            'fast': {'space': 'fast', 'pruning': None},
            'full': {'space': 'full', 'pruning': None},
            # The search with three representations left out of the candidate
            # list. The three names are Adelaide's (2026-12-15), and so are the
            # space and the pruning (2026-12-16): the full space with no
            # pruning, the same two values 'full' above runs, so the only
            # difference between the two searches is those three names.
            P.REPS_EXCLUDED_SEARCH: {
                'space': 'full',
                'pruning': None,
                P.REPS_EXCLUDED_KEY: list(P.REPS_EXCLUDED_REPS),
            },
        },
        'experiments_search': None,
        model_sweep.STEP: {},
        'paper2': paper2.defaults(),
        'paper3': dict.fromkeys(('cliff_experiments', 'cliff_settings', 'hybrid_roles',
                                 'metric_folds', 'metric_repetitions', 's05_selection',
                                 'cutoff_sweep', 'variant_cleanups',
                                 's05_options', 'importance_exponent', 'weight_convention')),
        'aug_conditions': ['none'],
        'n_outer_folds': 5,
        'cache_dir': str(cache_dir),
        'shared_cache': str(shared_cache) if shared_cache else None,
        'open': {k: False for k in P.GATED_STEPS},
        'future_work': [],
        # Paper 2's meta-learner over models with their own hybrids. Its units in
        # the paper2 step hold until the dataset list is filled in; she names
        # datasets from results and runtime. Every value here is hers, 2026-11-05:
        # candidate_models, net_sizes (dnn_small is 64, 32; dnn_wide is 512, 256,
        # 128), inner_folds 5, min_rows 500.
        'meta_learner': {'datasets': [], **paper2.meta_decisions()},
        # The pretraining step beside paper2 (plan.PRETRAINING_STEP). Hers,
        # 2026-12-16: the fractions of features hidden are 0.15, 0.30 and 0.60,
        # the model is the DNN at its default settings with hidden sizes 256,
        # 128 and 64, and both carried-weight scenarios run (the pretrained
        # network with no further training, and the same network trained
        # further on her dataset).
        'pretraining': {
            **pretraining_inputs.defaults(),
            'fractions_hidden': [0.15, 0.30, 0.60],
            'model': 'dnn',
            'hidden_sizes': [256, 128, 64],
        },
        'notes': [],
    }


def meta_learner_hold(settings, dataset):
    """Why the meta-learner's units may not start on this dataset, or None."""
    why = paper2.meta_settings_hold(settings)
    if why:
        return why
    tasks = settings['meta_learner'].get('datasets')
    if not isinstance(tasks, list) or dataset not in tasks:
        return 'not named in meta_learner.datasets in RUN_SETTINGS.json'
    return None


def excluded_search_hold(settings):
    if type(settings.get('n_outer_folds')) is not int or settings['n_outer_folds'] != 5:
        return 'pretraining requires 5 outer folds'
    if settings.get('aug_conditions') != ['none']:
        return 'pretraining requires the unaugmented search'
    searches = settings.get('searches')
    cfg = searches.get(P.REPS_EXCLUDED_SEARCH) if isinstance(searches, dict) else None
    if (not isinstance(cfg, dict) or cfg.get('space') != 'full' or 'pruning' not in cfg
            or cfg['pruning'] is not None
            or not isinstance(cfg.get(P.REPS_EXCLUDED_KEY), list)
            or any(not isinstance(k, str) for k in cfg[P.REPS_EXCLUDED_KEY])
            or sorted(cfg[P.REPS_EXCLUDED_KEY]) != sorted(P.REPS_EXCLUDED_REPS)):
        return 'pretraining requires the full search without pruning and the three specified exclusions'
    return None


def search_settings_hold(settings, search):
    """A hand-cut grid must never be filed under the full search name."""
    if search == P.REPS_EXCLUDED_SEARCH:
        return excluded_search_hold(settings)
    if search in ('pruned', 'fast'):
        from experiments.papers import main_augmentation
        try:
            if search == 'fast':
                main_augmentation.fast_uncapped(settings)
            else:
                main_augmentation.choices(settings)
        except (ValueError, KeyError, TypeError, AttributeError):
            return f'Check searches.{search}.augmentation in RUN_SETTINGS.json'
    searches = settings.get('searches')
    cfg = searches.get(search) if isinstance(searches, dict) else None
    expected = {'pruned': ('full', 'calibrated'), 'fast': ('fast', None), 'full': ('full', None)}
    if (search not in expected or not isinstance(cfg, dict) or 'pruning' not in cfg
            or (cfg.get('space'), cfg['pruning']) != expected[search]
            or cfg.get(P.REPS_EXCLUDED_KEY)):
        return f'Check searches.{search} in {SETTINGS_NAME} before using this search'
    return None


def experiment_search_hold(settings):
    """The fast search is a separate comparison. Production reads the pruned folds."""
    chosen = settings.get('experiments_search')
    if not chosen:
        return 'experiments_search is not set in RUN_SETTINGS.json'
    if chosen in ('pruned', 'fast', 'full'):
        reason = search_settings_hold(settings, chosen)
        if reason:
            return reason
    if chosen == 'full':
        return 'The November full searches are for inspection only'
    isolated = settings.get('worker_smoke') is True or settings.get('paper3_smoke') is True
    if chosen != 'pruned' and not (isolated and chosen == 'fast'):
        return 'Papers experiments require experiments_search=pruned in RUN_SETTINGS.json'
    return None


def resolve_run(run=None):
    # An unset shell variable in a named smoke command must never select
    # CURRENT_PAPERS. Omitting --run still selects the normal live run.
    if run is not None and not str(run).strip():
        raise SystemExit('The supplied Papers run path is empty. Check --run or --source.')
    cand = run or os.environ.get('KIRBY_PAPERS_RUN')
    if not cand and CURRENT_PAPERS_FILE.exists():
        cand = CURRENT_PAPERS_FILE.read_text().strip() or None
    if not cand:
        return None
    p = Path(cand)
    return p if p.is_absolute() else REPO / p


def read_settings(root):
    return json.loads((Path(root) / SETTINGS_NAME).read_text())


def backfill_settings(root, *, expected=None):
    """Add to an older run's settings file the blocks a newer plan.py needs.

    `extend` adds a step's units to a run that was started before that step
    existed. The settings file is not rewritten by extend, so a run started
    before the fourth search has no `searches.reps_excluded` block and no
    `pretraining` block, and the fourth search's units would reach
    `settings_env` and fail on a missing key instead of being held by a name.

    Only keys the file does not have are written. A value already in the
    file is never changed, because the values are Adelaide's. Returns the list
    of keys written, written as they appear in the file.
    """
    sp = Path(root) / SETTINGS_NAME
    st = json.loads(sp.read_text())
    if expected is not None and st != expected:
        raise ValueError('RUN_SETTINGS.json changed during extension. Check the preview again.')
    wrote = fill_missing_settings(st)
    if wrote:
        temp = sp.with_suffix(f'.json.tmp.{os.getpid()}')
        temp.write_text(json.dumps(st, indent=1) + '\n')
        os.replace(temp, sp)
    return wrote


def fill_missing_settings(st):
    """Use the same additions for an in-memory preview and a live extension."""
    want = default_settings(st.get('cache_dir') or '', st.get('shared_cache'))
    wrote = []
    for block in ('searches', 'open', 'paper2', 'paper3', 'pretraining'):
        st.setdefault(block, {})
        for key, value in want[block].items():
            if key not in st[block]:
                st[block][key] = value
                wrote.append(f'{block}.{key}')
    for key in ('meta_learner', model_sweep.STEP):
        if key not in st:
            st[key] = want[key]
            wrote.append(key)
    return wrote


def search_cache(settings, search):
    """Each search's own cache: <cache_dir>_<search>."""
    return f"{settings['cache_dir']}_{search}"


def independent_of_search(settings, row, step, key):
    """Only calculations that never read a main search can start without it."""
    if step == 'paper2' and row['kind'] == 'dataset':
        from experiments.papers import paper2_inputs as inputs
    elif step == 'paper3':
        from experiments.papers import paper3_inputs as inputs
    else:
        return False
    return not inputs.needs_search(settings, row['dataset'], key)


def can_start_before_augmented_search(settings, row, step, key):
    if step == 'paper2' and key == 'c21':
        from experiments.papers import paper2_inputs
        if paper2_inputs.original_only(settings, row['dataset'], key):
            return True
    return independent_of_search(settings, row, step, key)


def uses_reduced_search(stage, key, dataset=None):
    from experiments.papers.additional_search import mode
    return mode(stage, key, dataset) is not None


def reduction_request(settings, row, *, comparison=False, paper3=False):
    """Use the agreed rule. No per-run numerical score gap is required."""
    from experiments.reduction_record import RULE
    if not comparison and settings.get('experiments_search') != 'pruned':
        raise ValueError('reduced search requires experiments_search=pruned')
    cfg = settings['searches']['pruned']
    if (cfg.get('space') != 'full' or cfg.get('pruning') != 'calibrated'
            or cfg.get(P.REPS_EXCLUDED_KEY)):
        raise ValueError('reduced search requires the standard pruned search')
    n = settings['n_outer_folds']
    if type(n) is not int or n < 2:
        raise ValueError('invalid number of outer folds for reduced search')
    from experiments.papers import main_augmentation as aug
    tasks = row.get('datasets') or [row['dataset']]
    request = dict(cache=search_cache(settings, 'pruned'), rule=RULE,
                   smoke=bool(settings.get('paper3_smoke')),
                   n=n, folds=[0] if settings.get('paper3_smoke') else list(range(n)),
                   datasets=tasks)
    conditions = {ds: list(aug.methods(settings, ds)[1:]) for ds in tasks
                  if aug.choices(settings) and aug.donors(ds)}
    if conditions:
        request['augmentation'] = conditions
    if paper3 and not comparison:
        from experiments.papers import full_winners
        if full_winners.enabled(settings):
            request[full_winners.SETTING] = True
    return request


def settings_env(settings, search=None):
    """The environment a unit runs with. search names one of the searches in
    plan.SEARCHES; None is the reps step, which only needs the shared files.

    A search setting Adelaide has not given a value (plan.
    SEARCH_SETTINGS_UNDECIDED) stops the unit here, by its own name: the unit
    cannot run at a value nobody has written."""
    env = {'KIRBY_CACHE_DIR': settings['cache_dir'],
           'KIRBY_SEARCH_AUG': ','.join(settings.get('aug_conditions') or ['none'])}
    if search:
        cfg = settings['searches'][search]
        for key in P.SEARCH_SETTINGS_UNDECIDED.get(search, ()):
            if cfg.get(key) is None:
                raise ValueError(f'searches.{search}.{key} has no value in '
                                 f'{SETTINGS_NAME}: write one, then run this unit')
        why = search_settings_hold(settings, search)
        if why:
            raise ValueError(why)
        env.update(KIRBY_CACHE_DIR=search_cache(settings, search),
                   KIRBY_SEARCH_SPACE=cfg['space'],
                   KIRBY_SEARCH_PRUNING=cfg.get('pruning') or 'none')
        excluded = cfg.get(P.REPS_EXCLUDED_KEY)
        if excluded:
            # The names left out of this search's candidate list. Read by the
            # search itself, not by anything in this file.
            env['KIRBY_SEARCH_REPS_EXCLUDE'] = ','.join(excluded)
    # The CSV readers and the checks of ordered samples must use the same
    # directory even when the interactive shell was set up for a different run.
    env['KIRBY_DATA_DIR'] = env['KIRBY_CACHE_DIR']
    return env


def check_cache(cache_dir, shared_cache):
    """Check an extension destination before changing the run or creating links."""
    dest = Path(cache_dir)
    if dest.is_symlink() or (dest.exists() and not dest.is_dir()):
        raise ValueError(f'Expected a dedicated cache directory at {dest}')
    for key in FRESH_CACHE_ENTRIES:
        if (dest / key).is_symlink():
            raise ValueError(f'Linked search output at {dest / key}')
    if shared_cache:
        source = Path(shared_cache)
        if not source.is_dir():
            raise SystemExit(f'shared cache {source} is not a folder')
        if source.resolve() == dest.resolve():
            raise SystemExit('the run cache must not be the shared cache')


def check_new_paths(root, settings):
    """Validate every new destination before making the first directory or link."""
    shared = settings.get('shared_cache')
    source = Path(shared).resolve() if shared else None
    cache = Path(settings['cache_dir'])
    targets = [cache, *(Path(search_cache(settings, key)) for key in P.SEARCHES)]
    for path in (root, *targets):
        if path.is_symlink() or (path.exists() and (
                not path.is_dir() or next(path.iterdir(), None) is not None)):
            raise FileExistsError(f'Use an empty folder for the new Papers run and caches. Check {path}')
        dest = path.resolve()
        if source and (dest.is_relative_to(source) or source.is_relative_to(dest)):
            raise ValueError(f'The new run and caches must be separate from {source}')
        if path != root and root.resolve().is_relative_to(dest):
            raise ValueError(f'The run folder cannot be inside the cache at {path}')
        for parent in dest.parents:
            if (parent / SETTINGS_NAME).is_file() or (parent / 'ledger.json').is_file():
                raise ValueError(f'Use a folder outside the earlier run at {parent}')


def check_extension_caches(settings):
    if not settings.get('cache_dir'):
        raise ValueError('Missing cache_dir in RUN_SETTINGS.json')
    from experiments.papers import main_augmentation
    extra = ['pruned_' + method for method in main_augmentation.choices(settings)]
    for search in (*P.SEARCHES, *extra):
        check_cache(search_cache(settings, search), settings.get('shared_cache'))
        _search_reps(settings, search, create=False)


def _search_reps(settings, search, *, create):
    """Searches in a new run use the same verified views as its build step."""
    reps = Path(settings['cache_dir']) / 'rep_cache'
    dest = Path(search_cache(settings, search)) / 'rep_cache'
    if dest.is_symlink() or dest.exists():
        if reps.is_dir() and dest.resolve() != reps.resolve():
            raise ValueError(f'Search and build use different representation directories at {dest}')
    elif create and reps.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(reps.absolute(), target_is_directory=True)


def prepare_cache(cache_dir, shared_cache):
    """Link allowed shared entries after setting up the representation folder.

    Leave existing entries untouched. Search folders are created on first use.
    Return (linked, left_fresh).
    """
    cache_dir = Path(cache_dir)
    check_cache(cache_dir, shared_cache)
    cache_dir.mkdir(parents=True, exist_ok=True)
    linked, fresh = [], []
    if not shared_cache:
        return linked, fresh
    shared = Path(shared_cache)
    for entry in sorted(shared.iterdir()):
        dest = cache_dir / entry.name
        if entry.name in FRESH_CACHE_ENTRIES:
            fresh.append(entry.name)
            continue
        low = entry.name.lower()
        if (low.startswith(NEVER_LINK_PREFIXES + ('_stale_input_kind_',))
                or entry.name.endswith(NEVER_LINK_SUFFIXES)
                or entry.name in NEVER_LINK_NAMES):
            continue
        if dest.exists() or dest.is_symlink():
            continue
        dest.symlink_to(entry.absolute())
        linked.append(entry.name)
    return linked, fresh


class PapersLedger(L_mod.Ledger):
    def __init__(self, run_root):
        super().__init__(run_root)
        self.md = self.root / 'PAPERS.md'
        self._settings = None
        self._wall_end = None
        self.unit_timeout = None
        self.smoke_retry_id = None
        self.worker_device = None
        # Fit keys bind the task, implementation version and exact settings.
        self._sweep_devices = {}
        self._sweep_limits = {}
        # These last only for the current process. A later worker retains
        # the recorded attempt count and can retry after a log check.
        self.worker_failures = set()
        # Checked once for this worker before taking an N43 attempt.
        self.n43_checks = {}
        self._previous_build_seconds = 0
        self._ended_workers = {}
        self._timeout_seconds = {}
        self._deferred_retries = set()
        self._shorter_wall = None

    def check_ended_workers(self, listed):
        """Query accounting before taking the lock. First builds never retry."""
        if self.worker_device and 'KIRBY_VIEW_REQUEST' not in os.environ:
            from experiments.papers import job_status
            self._timeout_seconds.clear()
            self._ended_workers = job_status.ended_workers(self.state, listed, elapsed=self._timeout_seconds)

    def _confirmed_end(self, unit):
        # The lock reloads the ledger. Another worker may already have
        # started a replacement since the accounting check.
        for name, step, key, saved, reason in self._ended_workers.get(unit.get('job'), ()):
            row = self.state['rows'].get(name)
            stage = self.stage_of(row, step) if row else None
            if stage and stage['units'].get(key) is unit and saved == unit:
                return reason
        return None

    def unit_runnable(self, unit):
        # A fit that used its entire allowance needs a Step 5 review. A lost
        # allocation remains subject to the normal interrupted-job checks.
        if unit['status'] == 'failed' and unit.get('fit_limit_reached'):
            return False
        if unit['status'] == 'failed' and 'reviewed_antibody_retry' in unit:
            from experiments.papers.retry_failed_searches import approved
            return approved(unit)
        if self.worker_device and unit['status'] == 'running':
            attempts = unit.get('attempts')
            if (type(attempts) is not int or not 0 < attempts < L_mod.MAX_ATTEMPTS_STALE
                    or self._confirmed_end(unit) != 'TIMEOUT'):
                return False
        return super().unit_runnable(unit)

    def _check_smoke_retry(self, name, step, key, *, job=None):
        """Check again under the ledger lock, before claiming and before using an attempt."""
        from experiments.papers import smoke_retry
        row = self.row(name)
        claim = row['claim']
        claimed_by = None if claim is None else claim['job']
        if (claimed_by != job or any(u['status'] == 'running'
                                     for s in row['stages'] for u in s['units'].values())):
            raise ValueError(f'Changed claim for isolated search on {name}')
        work = self.stage_of(row, step)['units'][key]
        current = smoke_retry.attempt_id(self.root, self.settings(), name, step, key, work)
        smoke_retry.check(self.smoke_retry_id, current)

    def start_unit(self, name, stage_name, unit_key, job, host, log=None):
        if self.smoke_retry_id is not None:
            self._check_smoke_retry(name, stage_name, unit_key, job=job)
        stage = self.stage_of(self.row(name), stage_name)
        unit = stage and stage['units'].get(unit_key)
        if unit and unit['status'] == 'failed' and unit.get('fit_limit_reached'):
            return False
        if unit and 'reviewed_antibody_retry' in unit:
            from experiments.papers.retry_failed_searches import hold
            if hold(self.root, self.settings(), name, stage_name, unit_key, unit):
                return False
        if self.worker_device or name in self.n43_checks:
            from experiments.papers import n43_search
            if n43_search.is_n43(stage_name, unit_key):
                if name in self.n43_checks:
                    if self.n43_checks[name][1]:
                        return False
                elif n43_search.required(name, stage_name, unit_key):
                    # The last required search finished after the worker checked the task.
                    self.n43_checks[name] = (None, f'Check the extra N43 DNN search on {name}')
                    return False
        if self.worker_device:
            if (name, stage_name, unit_key) in self.worker_failures:
                return False
            if not unit or not self.unit_runnable(unit):
                return False
            # Listing the other units can consume time inside the lock.
            if not self.fits_wall(stage_name, unit_key, row=self.row(name)):
                return False
        # A private rebuild already saved its failure when it returned to pending.
        # A replacement for a dead worker still says running here. Only matching
        # Slurm accounting can identify a timeout or supply its elapsed seconds.
        previous = None
        if unit and unit['status'] in ('failed', 'running'):
            previous = {k: v for k, v in unit.items() if k != 'previous_failures'}
            if unit['status'] == 'running':
                timed_out = self._confirmed_end(unit) == 'TIMEOUT'
                duration = self._timeout_seconds.get((unit.get('job'), stage_name, unit_key))
                previous.update(status='timeout' if timed_out else 'interrupted',
                                seconds=duration if timed_out else None)
        if not super().start_unit(name, stage_name, unit_key, job, host, log):
            return False
        current = stage['units'][unit_key]
        # Keep the approval with the exact earlier failure. It cannot authorise another attempt.
        current.pop('reviewed_antibody_retry', None)
        current.pop('fit_limit_reached', None)
        current['seconds'] = None
        if previous is not None:
            current.setdefault('previous_failures', []).append(previous)
        return True

    def set_remaining_wall(self, seconds):
        # A missing Slurm reply cannot extend a known deadline.
        if seconds is not None:
            self._wall_end = time.monotonic() + seconds
        return self._wall_end is not None

    def job_end_time(self):
        """Unix time for checkpointing, including when only squeue gave the time left."""
        if self._wall_end is None:
            return None
        return time.time() + (self._wall_end - time.monotonic())

    def fit_limit(self, row, step, unit):
        """A private timed check can end earlier than a full initial fit."""
        if step != model_sweep.STEP:
            return None
        st = self.settings(False)
        if model_sweep.SMOKE in st:
            return None
        if unit not in self._sweep_limits:
            # A queue preview may inspect a running fit before listing ready fits.
            # The fit key binds every setting, including the limit.
            task = row['dataset']
            from experiments.papers import sweep_inventory
            if task not in sweep_inventory.required(st):
                return None
            self._remember_limits(model_sweep.units(task, st))
        if unit not in self._sweep_limits:
            raise ValueError(f"Missing initial fit limit for {row['dataset']} {unit}")
        return self._sweep_limits[unit]

    def _remember_limits(self, fits):
        self._sweep_limits.update((key, spec['fit_limit_seconds']) for key, spec in fits.items())

    def required_wall(self, row, step, unit):
        """Seconds required by the existing worker rule for this task and unit."""
        import math

        from experiments.papers.worker_queue import fold_group

        def measurement(key):
            group = fold_group(key)
            if group is not None:
                return group
            return self.unit_exp(key) if step in ('paper3', P.NOISE_REST_STEP) else key

        # The first build has no sibling folds. Use this worker's measured
        # time for another build, without limiting a fresh allocation.
        longest = self._previous_build_seconds if step == 'reps' else 0
        wanted = measurement(unit)
        if row:
            units = self.stage_of(row, step)['units']
            # Each initial fit has its own key. A different key cannot supply
            # its runtime, even if two fits use the same model and fold.
            if step == model_sweep.STEP and wanted == unit:
                candidates = ((unit, units[unit]),) if unit in units else ()
            else:
                candidates = units.items()
            for key, work in candidates:
                seconds = work.get('seconds')
                if (work['status'] != 'ok' or type(seconds) not in (float, int)
                        or not math.isfinite(seconds) or seconds <= longest or measurement(key) != wanted):
                    continue
                if (step == 'paper3' and self.unit_exp(key) in P.PAPER3_FULL_GRID_NOISE
                        and not work.get('verified_fold0')):
                    continue
                longest = seconds
        limit = self.fit_limit(row, step, unit) if row else None
        return max(self.unit_timeout or 0, longest * 1.2, limit or 0)

    def fits_wall(self, step, unit, *, row=None):
        """Use the worker's timing rule without starting a known overrun."""
        if self._wall_end is None:
            return True
        required = self.required_wall(row, step, unit)
        if row and step == model_sweep.STEP and self.fit_limit(row, step, unit) is not None:
            from experiments.papers.worker_queue import SETUP_SECONDS
            required += SETUP_SECONDS
        if self.worker_device and not required:
            # Without a matching duration, at least leave the existing allowance
            # for setup and verification. Never borrow a different task's timing.
            from experiments.papers.worker_queue import SETUP_SECONDS
            required = SETUP_SECONDS
        return required < self._wall_end - time.monotonic()

    def reset_unit(self, name, unit_key, stage_name=None):
        matches = [s for s in self.row(name)['stages'] if unit_key in s['units']
                   and (stage_name is None or stage_name == s['name'])]
        if len(matches) > 1:
            raise ValueError(f'{unit_key} occurs in several steps. Name one with --stage.')
        if matches:
            step = matches[0]
            u = step['units'][unit_key]
            if u['status'] == 'running' and L_mod.job_alive(u.get('job'), u.get('heartbeat')):
                raise ValueError(f'{name} {unit_key} is still running')
        super().reset_unit(name, unit_key, stage_name)
        if not self.checkpoint_ready():
            self.state.pop('checkpoint', None)

    # ── settings and holds ────────────────────────────────────────────────

    def settings(self, reload=True):
        if reload or self._settings is None:
            self._settings = read_settings(self.root)
        return self._settings

    def hold_reason(self, row, stage):
        """Why this step of this dataset may not start now, or None."""
        st = self.settings(reload=False)
        name = stage['name']
        if name not in (*P.STEPS, P.LEGACY_FULL_STEP, model_sweep.STEP):
            return f'Unknown Papers step {name}. Use the code that added this step.'
        if row['kind'] == 'dataset' and row['dataset'] not in P.PAPER2_DATASETS:
            return 'prediction task outside the Papers run list'
        if name == 'reps' and stage['status'] == 'pending' and row['kind'] == 'dataset':
            from experiments.papers.resources import order_check_hold
            why = order_check_hold(st, row['dataset'])
            if why:
                return why
        if name in (P.PRETRAINING_COMPARISON, P.PRETRAINING_STEP, f'search_{P.REPS_EXCLUDED_SEARCH}') and (
                row['dataset'] not in P.PRETRAINING_DATASETS):
            return 'outside the pretraining prediction tasks'
        if row['dataset'] in (st.get('future_work') or []):
            return 'moved to future work (RUN_SETTINGS.json)'
        reps = self.stage_of(row, 'reps')
        if name != 'reps' and reps and reps['status'] == 'done_with_failures':
            return 'its representation files failed to build (see Failed units)'
        if name in P.GATED_STEPS and (not isinstance(st.get('open'), dict)
                                      or st['open'].get(name) is not True):
            from experiments.papers import budget_schedule
            allowed = budget_schedule.allowed(st, name, row['dataset'])
            if not allowed or not set(allowed).intersection(stage['units']):
                return f'step {name} is not open in RUN_SETTINGS.json'
        if model_sweep.SMOKE in st:
            try:
                expected, key = model_sweep.check_smoke(self, st)
                if name == model_sweep.STEP and row == self.row(expected) and key in stage['units']:
                    return None
            except (KeyError, TypeError, ValueError, OSError) as exc:
                return str(exc)
            return 'Only the selected model fit belongs in this isolated check'
        why = model_sweep.decision_hold(self, row, name, st)
        if why:
            return why
        if row['kind'] == 'dataset':
            from experiments.papers import search_start
            why = search_start.hold(st, row['dataset'], name)
            if why:
                return why
        if row['kind'] == 'dataset' and name != P.LEGACY_FULL_STEP:
            from experiments.papers.representation_cache import build_order, folder_name
            try:
                folder = folder_name(row['dataset'])
                build_order(Path(st['cache_dir']) / 'rep_cache' / folder)
                if name in P.ACTIVE_SEARCH_STEPS or name in P.COMPARISON_STEPS:
                    search = 'pruned' if name in P.COMPARISON_STEPS else name[len('search_'):]
                    _search_reps(st, search, create=False)
            except (ValueError, OSError, KeyError, EOFError, OverflowError) as exc:
                return str(exc)
        if row['kind'] == 'dataset' and name not in ('reps', P.LEGACY_FULL_STEP):
            why = sections.sweep_hold(self, row['dataset'], st)
            if why:
                return why
        if name == model_sweep.STEP:
            if row['kind'] != name or st.get('worker_smoke') or st.get('paper3_smoke'):
                return 'Initial model sweep outside the approved run'
            try:
                fits = model_sweep.units(row['dataset'], st)
            except ValueError as exc:
                return str(exc)
            if not fits or set(fits) != stage['units'].keys():
                return 'Initial model sweep changed. Check the settings before extend --all.'
            from experiments.papers import sweep_inventory, sweep_resources
            why = sweep_inventory.hold(self, st, row['dataset'], fits)
            if why:
                return why
            if row['dataset'] in sweep_inventory.required(st):
                self._remember_limits(fits)
            self._sweep_devices.update(sweep_resources.worker_requirements(
                fits, task=row['dataset'], isolated=model_sweep.SMOKE in st, allocated=self.worker_device))
            source = self.state['rows'].get(row['dataset'])
            if source:
                views = self.stage_of(source, 'reps')
                if not views or views['units'].get('reps', {}).get('status') != 'ok':
                    return 'Waiting for initial views before the model sweep'
                from experiments.papers.representation_cache import check_complete
                try:
                    check_complete(st['cache_dir'], row['dataset'])
                except (ValueError, OSError, KeyError, EOFError, OverflowError) as exc:
                    return f'Check initial views. {exc}'
            return None
        if name == P.PRETRAINING_COMPARISON:
            why = excluded_search_hold(st)
            if why:
                return why
            if st.get('paper3_smoke'):
                return 'Pretraining comparisons require five outer folds'
            if reps and reps['status'] == 'done':
                from experiments.papers.representation_cache import check_complete
                try:
                    check_complete(st['cache_dir'], row['dataset'])
                except (ValueError, OSError, KeyError, EOFError, OverflowError) as exc:
                    return str(exc)
        if name == P.PRETRAINING_STEP:
            try:
                P.blueprint_search(st)
            except ValueError as exc:
                return str(exc)
        if name in P.SEARCH_STEPS or name == P.PRETRAINING_STEP:
            search = P.REPS_EXCLUDED_SEARCH if name == P.PRETRAINING_STEP else name[len('search_'):]
            why = search_settings_hold(st, search)
            if why:
                return why
        if name == P.LEGACY_FULL_STEP:
            return 'November full searches are for inspection only. Use full_check for the best budget.'
        if name in P.COMPARISON_STEPS:
            first = bool(st.get('paper3_smoke'))
            if row['kind'] != 'dataset' or (first and not (
                    name == P.FULL_CHECK_STEP and st.get('use_full_winners') is True)):
                return 'Comparison requires a main prediction task'
            if st.get('n_outer_folds') != 5 or st.get('aug_conditions') != ['none']:
                return 'Comparison requires the standard 5 outer folds without augmentation'
            why = search_settings_hold(st, 'pruned')
            if why:
                return why
            try:
                planned = P.comparison_units(name, row['dataset'], 1 if first else 5)
            except ValueError as exc:
                return str(exc)
            if set(planned) != stage['units'].keys():
                return 'Comparison models changed. Review extend --all before starting.'
        if name in P.EXPERIMENT_STEPS:
            why = experiment_search_hold(st)
            if why:
                return why
        if any(ds in (st.get('future_work') or []) for ds in row.get('datasets', ())):
            return 'a required prediction task is in future_work'
        if row['kind'] != 'dataset':
            if name == 'paper2':
                from experiments.papers import paper2_comparisons
                return paper2_comparisons.hold(self.root, st, self.state['rows'], row, row['dataset'])
            if row['dataset'] in P.MOLECULEACE_CHECKS:
                for key, step in stage['after']:
                    if self.stage_of(self.row(key), step)['status'] != 'done':
                        return f'waiting for {key}'
            return None
        if name == P.NOISE_REST_STEP and (st.get('open') or {}).get('paper3') is not True:
            return 'paper3 is closed'
        if name != 'reps':
            why = P.model_hold(row['dataset'])
            if why:
                return why
        if reps and reps['status'] == 'done' and (
                name in P.ACTIVE_SEARCH_STEPS or name in P.COMPARISON_STEPS):
            from experiments.papers.representation_cache import check_complete
            search = 'pruned' if name in P.COMPARISON_STEPS else name[len('search_'):]
            try:
                check_complete(st['cache_dir'], row['dataset'], search_cache(st, search))
            except (ValueError, OSError, KeyError, EOFError, OverflowError) as exc:
                return f'Check representations for {row["dataset"]}. {exc}'
        if name in ('paper2', 'paper3'):
            # A single step mixes experiments using the winner with experiments
            # that use the training views directly. Check each one below.
            if reps and reps['status'] == 'done':
                from experiments.papers.representation_cache import check_complete
                try:
                    check_complete(st['cache_dir'], row['dataset'],
                                   search_cache(st, st['experiments_search']))
                except (ValueError, OSError, KeyError, EOFError, OverflowError) as exc:
                    return f'Check representations for {row["dataset"]}. {exc}'
            return None
        if name in P.BACK_OF_QUEUE and self.front_of_queue_left():
            return ('back of the queue: other work is still queued '
                    '(noise grid folds 1-4, the search with representations '
                    'left out, and the pretraining)')
        return None

    def front_of_queue_left(self):
        """True while any dataset has a unit a job could start now in a step
        other than paper3_noise_rest. Folds 1-4 of the noise grid wait behind
        all of it (Adelaide, 2026-12-14: "just after fold 0 the queue gets
        shifted")."""
        from experiments.orchestrate.ledger import Ledger as _Base
        for row in self.state['rows'].values():
            reps = self.stage_of(row, 'reps')
            for s in row['stages']:
                if s['name'] in P.BACK_OF_QUEUE or s['status'] in CLOSED:
                    continue
                if self.hold_reason(row, s):
                    continue
                if s['name'] != 'reps' and reps and reps['status'] not in CLOSED:
                    continue
                if self.waiting_on_search(row, s):
                    continue
                units = _Base.runnable_units(self, row, s)
                if units and s['name'] == 'reps' and row['kind'] == 'dataset':
                    # A broken link or an unverifiable older view cannot be
                    # claimed by either device. Keep the unit for repair
                    # without blocking all other tasks behind an unusable build.
                    from experiments.papers.resources import check_view_files
                    try:
                        check_view_files(self.settings(reload=False), row['dataset'])
                    except (OSError, ValueError):
                        continue
                if any(not self.unit_hold_reason(row, s, k) for k in units):
                    return True
        return False

    # ── what differs from the experiments' ledger ─────────────────────────

    def init(self, rows, settings, run_name=None, force=False, pointer=True):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not force:
            raise FileExistsError(f'{self.path} exists; use extend to add datasets')
        sp = self.root / SETTINGS_NAME
        # A partially initialised folder can still point to earlier searches.
        # Never inherit its settings or gates, including during concurrent init.
        with sp.open('x') as output:
            output.write(json.dumps(settings, indent=1) + '\n')
        self.state = {'run': run_name or self.root.name, 'root': str(self.root),
                      'created': now(), 'kind': 'papers', 'rows': rows}
        for sub in ('logs',) + tuple(P.CATEGORY_DIR.values()):
            (self.root / sub).mkdir(exist_ok=True)
        self.save()
        self.event(what='init', rows=list(rows))
        if pointer:
            CURRENT_PAPERS_FILE.parent.mkdir(parents=True, exist_ok=True)
            CURRENT_PAPERS_FILE.write_text(str(self.root) + '\n')

    def save(self):
        tmp = self.path.with_suffix('.json.tmp.%d' % os.getpid())
        tmp.write_text(json.dumps(self.state, separators=(',', ':')))
        os.replace(tmp, self.path)
        try:
            self.md.write_text(render_md(self.state, self))
        except Exception as exc:          # the document must never block a run
            print(f'papers ledger: PAPERS.md not rendered: {exc}', file=sys.stderr)

    def searches_ready(self, row, stage_name=None):
        """Every fold of the search this step reads is ok on this row.

        Which search that is comes from plan.STEP_SEARCH: paper2, paper3 and
        paper3_noise_rest read the one experiments_search names, and
        pretraining reads its selected comparison or the earlier
        search across all budgets independently of experiments_search. With no step named, the search
        experiments_search names, as before."""
        chosen = P.STEP_SEARCH.get(stage_name)
        if chosen is None:
            chosen = self.settings(reload=False).get('experiments_search')
        if row['kind'] != 'dataset':
            return all(self.searches_ready(self.row(ds), stage_name) for ds in row['datasets'])
        st = self.settings(reload=False)
        step = f'search_{chosen}'
        if stage_name == P.PRETRAINING_STEP:
            try:
                if P.blueprint_search(st) in P.BLUEPRINT_SEARCHES:
                    step = P.PRETRAINING_COMPARISON
            except ValueError:
                return False
        s = self.stage_of(row, step) if chosen else None
        if s is None:
            return False
        folds = [0] if st.get('paper3_smoke') else range(st['n_outer_folds'])
        if step == 'search_pruned':
            from experiments.papers import main_augmentation
            return all(s['units'].get(k, {}).get('status') == 'ok'
                       for k in main_augmentation.keys(st, row['dataset'], folds))
        return all(s['units'].get(P.SEARCH_UNIT.format(fold=i), {}).get('status') == 'ok'
                   for i in folds)

    def waiting_on_search(self, row, stage):
        """A mixed step can offer work while its hybrid comparisons wait."""
        name = stage['name']
        if name not in P.STEP_SEARCH or self.searches_ready(row, name):
            return False
        return not any(can_start_before_augmented_search(self._settings, row, name, key)
                       for key, unit in stage['units'].items()
                       if unit['status'] in ('pending', 'running', 'failed'))

    def checkpoint_ready(self):
        return self._verified_first_folds(P.PAPER3_FULL_GRID_NOISE)

    @staticmethod
    def first_noise(step, key):
        return step == 'paper3' and (PapersLedger.unit_exp(key) in P.PAPER3_FULL_GRID_NOISE
                                     or key.startswith('n44_variant_cleanups__'))

    def first_files_current(self, task, key, unit):
        from experiments.papers.check_noise import files_current
        return files_current(P.result_file(self.root, 'paper3', task, key), unit.get('noise_files'))

    def _verified_first_folds(self, experiments):
        """Use the matching standard results on all four representative tasks."""
        recorded = {}
        training = {}
        completed = []
        options = self.settings(reload=False).get('paper3')
        for ds in P.CHECKPOINT:
            row = self.state['rows'].get(ds)
            stage = self.stage_of(row, 'paper3') if row else None
            if not stage:
                return False
            try:
                roles = hybrid_roles(ds, options)
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                return False
            for key in P._paper3_noise_units(ds, experiments):
                unit = stage['units'].get(key, {})
                saved_id = unit.get('reduced_search_id')
                data = unit.get('noise_training')
                if (unit.get('status') != 'ok' or not unit.get('verified_fold0') or not saved_id
                        or unit.get('noise_hybrid_roles') != roles
                        or not isinstance(data, list) or len(data) != 3 or data[0] is None or data[2] != 5
                        or training.setdefault(ds, data) != data
                        or recorded.setdefault(ds, saved_id) != saved_id):
                    return False
                completed.append((ds, key, unit))
        try:
            return (all(self.reduced_search_ids(ds) == {ds: recorded[ds]} for ds in P.CHECKPOINT)
                    and all(self.first_files_current(*item) for item in completed))
        except (OSError, ValueError, TypeError, KeyError, RuntimeError):
            return False

    def _shorter_arc_limit(self, job):
        """Prefer work that cannot fit the shorter requests on this run.

        The job names give requested seconds. Only fits_wall, with this
        allocation's remaining time, can allow a calculation to start.
        """
        if os.environ.get('SLURM_JOB_PARTITION') != 'long' or not job.startswith('arc:'):
            return None
        from experiments.papers import worker_queue

        name = worker_queue.prefix(self.root)
        jid = job.split(':')[1]
        requests = {}
        for number, state, label in L_mod.arc_papers_workers() or ():
            if not label.startswith(name):
                continue
            seconds = label[len(name):]
            if not seconds.isdecimal() or number in requests:
                return None
            requests[number] = (state, int(seconds))
        state, own = requests.get(jid, (None, 0))
        if state != 'RUNNING':
            return None
        shorter = max((s for _, s in requests.values() if 0 < s < own), default=0)
        threshold = worker_queue.usable_seconds(shorter)
        return threshold if 0 < threshold < self._wall_end - time.monotonic() else None

    def claim(self, job, host, dataset=None, mem_gb=None, stage_name=None, only_unit=None):
        # A short general job should try other available work before using
        # another attempt on a calculation that already ran longer. The last
        # attempt's elapsed time says nothing about how much work was saved.
        # Keep this preference until work_row selects the actual unit.
        self._deferred_retries.clear()
        self._shorter_wall = None
        if (not dataset and not stage_name and not only_unit and self._wall_end is not None
                and self.worker_device == 'cpu' and mem_gb is not None and mem_gb < P.OP.MEM_GB['big']
                and not os.environ.get('KIRBY_VIEW_REQUEST')):
            self._shorter_wall = self._shorter_arc_limit(job)
            if self._shorter_wall is not None:
                chosen = self._claim_ready(job, host, dataset, mem_gb, stage_name, only_unit)
                if chosen is not None:
                    return chosen
                # No eligible work needs the longer limit. Try the normal order.
                self._shorter_wall = None
        if (not dataset and not stage_name and not only_unit and self._wall_end is not None
                and self.worker_device == 'cpu' and self._timeout_seconds):
            left = self._wall_end - time.monotonic()
            self._deferred_retries = {key for key, seconds in self._timeout_seconds.items()
                                      if seconds >= left}
        if self._deferred_retries:
            chosen = self._claim_ready(job, host, dataset, mem_gb, stage_name, only_unit)
            if chosen is not None:
                return chosen
            # Never leave a usable allocation idle solely because a previous
            # attempt reached the time limit. A saved fit can be almost done.
            self._deferred_retries.clear()
        return self._claim_ready(job, host, dataset, mem_gb, stage_name, only_unit)

    def _claim_ready(self, job, host, dataset, mem_gb, stage_name, only_unit):
        st = self.settings()
        if self.smoke_retry_id is not None:
            self._check_smoke_retry(dataset, stage_name, only_unit)
            if not self.work_stage(self.row(dataset), mem_gb, stage_name, only_unit)[1]:
                return None
            return super().claim(job, host, dataset, mem_gb)
        if 'KIRBY_VIEW_REQUEST' in os.environ:
            # Allocation checks can be followed by a wait for the lock. Check
            # again here and leave every unrelated job and attempt untouched.
            if (not dataset or (stage_name, only_unit) != ('reps', 'reps')
                    or dataset not in self.state['rows'] or self.row(dataset)['claim'] is not None
                    or not self.work_stage(self.row(dataset), mem_gb, stage_name, only_unit)[1]):
                return None
            return super().claim(job, host, dataset, mem_gb)
        # Once a job has exhausted all attempts, a dead worker must no longer
        # appear to be fitting forever. Keep the original attempt count.
        for name, row in self.state['rows'].items():
            for step in row['stages']:
                for key, work in step['units'].items():
                    if (work['status'] == 'running' and work['attempts'] >= L_mod.MAX_ATTEMPTS_STALE
                            and (not self.worker_device or self._confirmed_end(work))
                            and not L_mod.job_alive(work.get('job'), work.get('heartbeat'))):
                        self.finish_unit(name, step['name'], key, 'failed',
                                         error='worker ended before completion, attempts exhausted')
        if dataset:
            if not self.work_stage(self.row(dataset), mem_gb, stage_name, only_unit)[1]:
                return None
            return super().claim(job, host, dataset, mem_gb)
        # A general job with enough memory gets first choice of work the
        # regular ARC jobs cannot run. Fall back to the normal order after it.
        if mem_gb is not None and mem_gb >= P.OP.MEM_GB['big']:
            large = sorted((r['priority'], name) for name, r in self.state['rows'].items()
                           if r['mem'] == 'big')
            for _, name in large:
                if self.work_stage(self.row(name), mem_gb, stage_name, only_unit)[1]:
                    return super().claim(job, host, name, mem_gb)
        paper3 = st['open'].get('paper3') and st.get('experiments_search')
        if not paper3 and not stage_name and not only_unit:
            return super().claim(job, host, dataset, mem_gb)
        ready = paper3 and self.checkpoint_ready()
        def priority(name):
            row = self.row(name)
            step = self.stage_of(row, 'paper3')
            work = step['units'] if step else {}
            noise = [u for k, u in work.items() if self.unit_exp(k) in P.PAPER3_FULL_GRID_NOISE]
            first = paper3 and name in P.CHECKPOINT and any(self.unit_runnable(u) for u in noise)
            completed = sum(u['status'] == 'ok' for u in work.values())
            return (not first, completed / len(work) if ready and work else 1,
                    row['priority'], name)
        for name in sorted(self.state['rows'], key=priority):
            if self.work_stage(self.row(name), mem_gb, stage_name, only_unit)[1]:
                return super().claim(job, host, name, mem_gb)
        return None

    def open_stages(self, row):
        """Return open steps. Each calculation checks its own search inputs."""
        self.settings()
        out = []
        reps = self.stage_of(row, 'reps')
        for s in row['stages']:
            if s['status'] in CLOSED:
                continue
            if self.hold_reason(row, s):
                continue
            if s['name'] != 'reps' and reps and reps['status'] not in CLOSED:
                continue
            if self.waiting_on_search(row, s):
                continue
            out.append(s)
        if row['dataset'] in P.CHECKPOINT:
            search = 'search_' + str(self._settings.get('experiments_search'))
            out.sort(key=lambda s: s['name'] not in ('reps', search, 'paper3'))
        return out

    def runnable_units(self, row, stage, mem_gb=None, only_unit=None):
        """The parent's rule, except that a held step has nothing runnable,
        even for a unit named by hand: the gate cannot be passed from the
        command line, only from RUN_SETTINGS.json. One unit can be held on its
        own too (unit_hold_reason)."""
        settings = self.settings()
        if self.worker_device:
            from experiments.papers.resources import worker_allows
            reserved = L_mod.queued_view_jobs() if stage['name'] == 'reps' else {}
            if not worker_allows(self, row, stage['name'], settings, reserved):
                return []
        if 'KIRBY_VIEW_REQUEST' in os.environ:
            from experiments.papers.representation_cache import first_build_pending, first_build_request
            if (row['kind'] != 'dataset' or not first_build_pending(stage)
                    or os.environ['KIRBY_VIEW_REQUEST'] != first_build_request(
                        self.root, settings, row['dataset'])):
                return []
        if stage['status'] in CLOSED or self.hold_reason(row, stage):
            return []
        # A worker naming a step bypasses open_stages. A worker naming a unit
        # must still meet the same prerequisites and memory requirement.
        reps = self.stage_of(row, 'reps')
        if (row['kind'] == 'dataset' and stage['name'] != 'reps'
                and (not reps or reps['status'] != 'done')):
            return []
        if self.waiting_on_search(row, stage):
            return []
        units = super().runnable_units(row, stage, mem_gb)
        if self.worker_failures:
            failed = {key for name, step, key in self.worker_failures
                      if step == stage['name'] and self.state['rows'].get(name) is row}
            units = [key for key in units if key not in failed]
        if only_unit:
            units = [only_unit] if only_unit in units else []
        # Verify the shared search once. Missing scores hold only calculations
        # that use them, including when one calculation is requested by name.
        name = stage['name']
        checked = self.needs_clean_folds(row, name)
        if units and (checked or name in P.EXPERIMENT_STEPS):
            early = [k for k in units if can_start_before_augmented_search(self._settings, row, name, k)]
            if len(early) < len(units):
                if name in P.STEP_SEARCH and not self.searches_ready(row, name):
                    units = early
                elif checked:
                    try:
                        if self.reduction_hold(reduction_request(
                                self._settings, row, comparison=name == P.REDUCED_STEP)):
                            units = early
                    except (KeyError, TypeError, ValueError):
                        units = early
        later_id = None
        if units and stage['name'] == P.NOISE_REST_STEP:
            if not self.checkpoint_ready():
                return []
            try:
                later_id = self.reduced_search_ids(row['dataset'])[row['dataset']]
            except (OSError, ValueError, TypeError, KeyError, RuntimeError):
                return []
        units = [k for k in units if not self.unit_hold_reason(
            row, stage, k, clean_checked=checked, later_id=later_id)]
        units = [k for k in units if self.fits_wall(stage['name'], k, row=row)]
        if self._deferred_retries and not only_unit:
            units = [k for k in units if stage['units'][k]['status'] != 'running'
                     or (stage['units'][k].get('job'), stage['name'], k) not in self._deferred_retries]
        if stage['name'] == 'paper3' and row['dataset'] in P.CHECKPOINT:
            first = [k for k in units if self.unit_exp(k) in P.PAPER3_FULL_GRID_NOISE]
            units = first or units
        if self._shorter_wall is not None and not only_unit:
            units = [key for key in units
                     if self.required_wall(row, name, key) >= self._shorter_wall]
        return units

    def needs_clean_folds(self, row, step):
        return step == P.REDUCED_STEP or (step in P.EXPERIMENT_STEPS and self.settings(False).get('experiments_search') == 'pruned'
                and (row['kind'] == 'dataset' or bool(row.get('datasets'))))

    def reduction_hold(self, request):
        """Only the named standard searches can release a reduced unit."""
        return self.check_pruned_inputs(request)

    def original_search_hold(self, settings, row):
        request = reduction_request(settings, row)
        request.pop('augmentation', None)
        return self.check_pruned_inputs(request, original_only=True)

    def full_winner_hold(self, tasks):
        """Check completion without opening score databases while assigning work."""
        from experiments.papers import full_winners

        settings = self.settings(False)
        if not full_winners.enabled(settings):
            return None
        for ds in tasks:
            work = self.stage_of(self.row(ds), P.FULL_CHECK_STEP)
            keys = P.full_check_units(ds, 1 if settings.get('paper3_smoke') else settings['n_outer_folds'])
            verified = sum(work['units'].get(k, {}).get('status') == 'ok' for k in keys) if work else 0
            if not keys or verified != len(keys):
                return f'waiting for full searches on {ds}, {verified} of {len(keys)} complete'
        return None

    def check_pruned_inputs(self, request, *, original_only=False):
        from experiments.papers import pruned_winners
        from experiments.reduction_record import source_path
        if request.get('use_full_winners'):
            reason = self.full_winner_hold(request['datasets'])
            if reason:
                return reason
        for ds in request['datasets']:
            step = self.stage_of(self.row(ds), 'search_pruned')
            from experiments.papers import main_augmentation
            required = ([P.SEARCH_UNIT.format(fold=i) for i in request['folds']] if original_only
                        else main_augmentation.keys(self.settings(False), ds, request['folds']))
            if not step or any(step['units'].get(k, {}).get('status') != 'ok' for k in required):
                if original_only:
                    return f'waiting for the original pruned searches on {ds}'
                return f'waiting for all standard pruned searches on {ds}'
            identity = None
            for i in request['folds']:
                path = source_path(request['cache'], ds, request['n'], i)
                if not path.is_file():
                    return f'waiting for standard pruned scores on {ds}, fold {i}'
                try:
                    fingerprint = pruned_winners.bound_inputs(
                        self.root, self.settings(False), ds, i, **({'method': 'none'} if original_only else {}))
                except (OSError, KeyError, TypeError, ValueError, RecursionError) as exc:
                    return f'Unverified standard pruned inputs for {ds} fold {i}. {exc}'
                if identity is not None and fingerprint != identity:
                    return f'Different labels, groups or views across standard pruned folds for {ds}'
                identity = fingerprint
        return None

    def moleculeace_inputs(self):
        """Check production files on every claim. A preview can check its private copy."""
        return (self.root / 'comparisons' / 'moleculeace_benchmark',
                self.settings(False).get('moleculeace_check'))

    def unit_hold_reason(self, row, stage, unit_key, *, clean_checked=False, later_id=None):
        """Why this ONE unit may not start now, or None.

        Added 2026-11-04 for the activity-cliff units. Two of their settings
        are not in RUN_SETTINGS.json but in
        tests/experiments/cliffs/CLIFF_SETTINGS.json, and one of them --
        Adelaide's M and her L -- comes out of the noise experiments' own
        results, so the unit that reads them cannot run until she writes them.
        The check is made at every claim, so writing the file releases the unit
        with no ledger command, the same way rebuilding decided_grid.json
        releases a dataset.
        """
        if stage['name'] == model_sweep.STEP:
            from experiments.papers import sweep_resources
            return sweep_resources.hold(self.settings(False), row['dataset'], unit_key,
                                        self.worker_device, self._sweep_devices)
        options = self.settings(reload=False).get('paper3', {})
        if stage['name'] in ('paper2', 'paper3'):
            from experiments.papers import budget_schedule
            allowed = budget_schedule.allowed(self._settings, stage['name'], row['dataset'])
            if not allowed and budget_schedule.restricted(self._settings, stage['name']):
                return f"no experiment is open in {stage['name']} for {row['dataset']}"
            if allowed and unit_key not in allowed:
                return 'only these experiments are open in this paper: ' + ', '.join(allowed)
            why = budget_schedule.hold(self, row, stage['name'], unit_key)
            if why:
                return why
        if stage['name'] in P.ACTIVE_SEARCH_STEPS:
            from experiments.papers import main_augmentation, search_inputs
            try:
                fold, method = main_augmentation.parse(self._settings, row['dataset'], stage['name'], unit_key)
            except ValueError as exc:
                return str(exc)
            work = stage['units'][unit_key]
            if (stage['name'] == 'search_pruned' and method == 'none'
                    and work['status'] == 'failed' and not self._settings.get('worker_smoke')
                    and not self._settings.get('paper3_smoke')):
                from experiments.papers.recover_search_summary import pending
                if pending(self.root, row['dataset'], fold, work):
                    return 'Check the saved result with recover_search_summary.py before repeating this fold'
            if 'reviewed_antibody_retry' in work:
                from experiments.papers.retry_failed_searches import hold
                return hold(self.root, self._settings, row['dataset'], stage['name'], unit_key, work)
            return search_inputs.resume_hold(self._settings, row['dataset'],
                                             stage['name'][len('search_'):], fold, method=method)
        if stage['name'] == P.FULL_CHECK_STEP:
            from experiments.papers import full_check
            why = self.comparison_wait(row, unit_key)
            return why or full_check.hold(self.root, self._settings, row['dataset'], unit_key)
        if stage['name'] in ('paper3', P.NOISE_REST_STEP):
            reason = P.noise_condition_hold(row['dataset'], unit_key)
            if reason:
                return reason
            if unit_key.startswith('n43__') and row['dataset'] in self.n43_checks:
                reason = self.n43_checks[row['dataset']][1]
                if reason:
                    return reason
            if (stage['name'] == P.NOISE_REST_STEP or self.unit_exp(unit_key) in P.PAPER3_FULL_GRID_NOISE
                    or unit_key.startswith('n44_')):
                try:
                    roles = hybrid_roles(row['dataset'], options)
                except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                    return f'Cannot verify the requested hybrid roles. {exc}'
            if unit_key.startswith('n44_') and not unit_key.startswith('n44__'):
                try:
                    if unit_key not in P.cleanup_requests(row['dataset'], self._settings):
                        return 'Cleanup settings changed. Use extend --all.'
                except (KeyError, TypeError, ValueError, OSError) as exc:
                    return f'Check cleanup settings. {exc}'
            if stage['name'] == P.NOISE_REST_STEP:
                first = self.stage_of(row, 'paper3')['units'].get(unit_key)
                if not first or first['status'] != 'ok' or not first.get('verified_fold0'):
                    return 'waiting for fold 0'
                if later_id is None:
                    if not self.checkpoint_ready():
                        return 'waiting for fold 0 on the representative prediction tasks'
                    try:
                        later_id = self.reduced_search_ids(row['dataset'])[row['dataset']]
                    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                        return f'Cannot verify the reduced search from fold 0. {exc}'
                if first.get('reduced_search_id') != later_id:
                    return 'waiting for fold 0 with the current reduced search'
                if first.get('noise_hybrid_roles') != roles:
                    return 'waiting for fold 0 with the current hybrid roles'
                issue = self._classification_issue(row['dataset'], first)
                if issue:
                    return f'waiting for fold 0 with {issue}'
                if not self.first_files_current(row['dataset'], unit_key, first):
                    return 'waiting for the verified fold 0 score files'
            if unit_key.startswith('n44_variant_cleanups__'):
                key = 'n44__' + unit_key.split('__')[1]
                standard = stage['units'].get(key, {})
                if standard.get('status') != 'ok':
                    return f'waiting for the standard cleanup run on {key}'
                if stage['name'] == 'paper3':
                    if (not standard.get('verified_fold0') or not self._verified_first_folds(('n44',))
                            or not self.first_files_current(row['dataset'], key, standard)):
                        return 'waiting for verified standard cleanups on fold 0 of the representative prediction tasks'
                    try:
                        later_id = self.reduced_search_ids(row['dataset'])[row['dataset']]
                    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
                        return f'Cannot verify the standard cleanup search. {exc}'
                if not later_id or standard.get('reduced_search_id') != later_id:
                    return f'waiting for the standard cleanup run on {key} with the current reduced search'
                if standard.get('noise_hybrid_roles') != roles:
                    return f'waiting for the standard cleanup run on {key} with the current hybrid roles'
                issue = self._classification_issue(row['dataset'], standard)
                if issue:
                    return f'waiting for {key} with {issue}'
            if unit_key == 'opig_moleculeace_cliff_check' and not self._settings.get('paper3_smoke'):
                from experiments.papers.moleculeace_check import checked_sources
                try:
                    checked_sources(*self.moleculeace_inputs())
                except (OSError, ValueError) as exc:
                    return str(exc)
            if unit_key == P.RECOVERY:
                why = self.recovery_wait()
                if why:
                    return why
            from experiments.papers import similarity_settings
            problems = similarity_settings.issues(options, row['dataset'], unit_key)
            if problems:
                return problems[0]
            if unit_key in P.CLIFF_EXPERIMENTS and not self._settings.get('paper3_smoke'):
                selected = options.get('cliff_experiments') or []
                if unit_key not in selected and not (unit_key == 'cliff_sets' and 'definition_agreement' in selected):
                    return 'not selected in paper3.cliff_experiments'
        if stage['name'] == 'paper2':
            if row['kind'] != 'dataset':
                from experiments.papers import paper2_comparisons
                why = paper2_comparisons.hold(self.root, self._settings, self.state['rows'], row, unit_key)
            else:
                why = paper2.hold(self._settings, row, stage, unit_key)
            if why:
                return why
            if unit_key == 'c21':
                from experiments.papers import paper2_inputs
                if paper2_inputs.original_only(self._settings, row['dataset'], unit_key):
                    return self.original_search_hold(self._settings, row)
            if P.META_UNIT_RE.fullmatch(unit_key):
                why = meta_learner_hold(self._settings, row['dataset'])
                if why:
                    return why
        independent = independent_of_search(self._settings, row, stage['name'], unit_key)
        if (not clean_checked and not independent and stage['name'] in P.EXPERIMENT_STEPS
                and not self.searches_ready(row, stage['name'])):
            return 'waiting for required search folds'
        if not clean_checked and not independent and (
                self.needs_clean_folds(row, stage['name'])
                or uses_reduced_search(stage['name'], unit_key, row['dataset'])):
            try:
                request = reduction_request(self._settings, row, comparison=stage['name'] == P.REDUCED_STEP)
            except ValueError as exc:
                return str(exc)
            why = self.reduction_hold(request)
            if why:
                return why
        if stage['name'] in P.EXPERIMENT_STEPS and not independent and self._settings.get('use_full_winners'):
            from experiments.papers import selected_features
            if (selected_features.uses_main(stage['name'], unit_key)
                    or (stage['name'] != 'paper2' and uses_reduced_search(stage['name'], unit_key, row['dataset']))):
                why = self.full_winner_hold(row.get('datasets') or [row['dataset']])
                if why:
                    return why
        if stage['name'] == P.REDUCED_STEP:
            from experiments.papers import reduced_check
            return reduced_check.hold(self, row['dataset'], unit_key)
        if stage['name'] == 'paper2' and P.META_UNIT_RE.fullmatch(unit_key):
            task = row['dataset']
            if stage['units'].get('c02', {}).get('status') != 'ok':
                return f'waiting for c02 scores and times on {task}'
            path = P.result_file(self.root, 'paper2', task, 'c02')
            try:
                scores = self.read_result(path, task, 'paper2', 'c02')
                if scores.get('skipped') or scores.get('result_status') != 'ok':
                    return f'waiting for complete c02 scores on {task}'
                fold = int(P.META_UNIT_RE.fullmatch(unit_key)[1])
                why = paper2.meta_fold_hold(self._settings, scores, fold)
                if why:
                    return why
            except (OSError, ValueError, TypeError, KeyError, RuntimeError, AttributeError,
                    OverflowError, RecursionError) as exc:
                return f'Cannot verify c02 on {task}. {exc}'
        if stage['name'] == P.PRETRAINING_STEP:
            from experiments.papers import pretraining_ready
            m = P.PRETRAINING_UNIT_RE.fullmatch(unit_key)
            if (not m or m[1] not in P.PRETRAINING_OBJECTIVES or
                    unit_key not in P.pretraining_units(row['dataset'])):
                return 'earlier pretraining unit, use extend --all'
            settings = self.settings(reload=False)
            if settings.get('worker_smoke') or 'pretraining_check_sha256' in settings:
                from experiments.papers.pretraining_smoke import recorded_source
                try:
                    recorded_source(settings, self.root, row['dataset'])
                except pretraining_ready.ERRORS as exc:
                    return f'Check the copied pretraining inputs. {exc}'
            return pretraining_ready.hold(self, row, m[1], int(m[2]))
        if stage['name'] in ('paper3', P.NOISE_REST_STEP):
            from experiments.papers import cliff_settings
            smoke = self._settings.get('paper3_smoke')
            problems = cliff_settings.issues(options, row['dataset'], unit_key, smoke=smoke)
            if problems:
                return problems[0]
            if unit_key == 'cliff_aware_cleanup':
                if smoke and cliff_settings.read(options, row['dataset']).get('five_test_configurations'):
                    return None
                if not self._verified_first_folds(('n44',)):
                    return 'waiting for verified standard cleanups on fold 0 of the representative prediction tasks'
        return None

    def recovery_wait(self):
        """The comparison metrics can finish before the choice of cleanup."""
        from experiments.papers import metric_source

        name = f'cross:{P.METRICS}'
        base = self.state['rows'].get(name)
        step = self.stage_of(base, 'paper3') if base else None
        if (not step or base.get('claim') or step['status'] != 'done'
                or step['units'].get(P.METRICS, {}).get('status') != 'ok'):
            return 'waiting for the similarity comparison scores'
        if not self._verified_first_folds(('n44',)):
            return 'waiting for verified standard cleanups on fold 0 of the representative prediction tasks'
        saved = step['units'][P.METRICS].get('metric_source')
        if not saved:
            return 'waiting for verified comparison inputs'
        try:
            path = P.result_file(self.root, 'paper3', name, P.METRICS)
            st = self.settings(False)
            if metric_source.revision(path, st, self.reduced_search_ids(name)) != saved:
                return 'waiting for the current comparison scores, settings and reduced searches'
            metric_source.check_choices(st['paper3'])
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
            return f'Cannot verify the comparison scores. {exc}'
        return None

    def comparison_wait(self, row, key):
        match = P.FULL_CHECK_UNIT_RE.fullmatch(key)
        if not match or int(match[2]) not in range(5):
            return f'Invalid model comparison {key}'
        step = self.stage_of(row, 'search_pruned')
        from experiments.papers import main_augmentation
        required = main_augmentation.keys(self.settings(False), row['dataset'], [int(match[2])])
        if not step or any(step['units'].get(k, {}).get('status') != 'ok' for k in required):
            return f'waiting for the standard pruned search on fold {match[2]}'
        return None

    def deps_state(self, row, stage, unit_key):
        state = 'ok'
        for d in P.unit_deps(stage['name'], unit_key):
            matches = [u for k, u in stage['units'].items() if k == d or self.unit_exp(k) == d]
            if not matches:
                return 'waiting'
            for u in matches:
                if u['status'] == 'ok':
                    continue
                if u['status'] == 'skipped' or (u['status'] == 'failed' and not self.unit_runnable(u)):
                    return 'blocked'
                state = 'waiting'
        return state

    def reduced_search_ids(self, name, *, paper3=True):
        """Verify the saved reduction against the same clean folds used at dispatch."""
        from experiments.reduction_record import reduced_record
        import sqlite3
        request = reduction_request(self.settings(False), self.row(name), paper3=paper3)
        why = self.reduction_hold(request)
        if why:
            raise ValueError(why)
        try:
            return {task: reduced_record(task, request, verify_only=True)['id']
                    for task in request['datasets']}
        except (sqlite3.Error, RecursionError, OverflowError, SyntaxError) as exc:
            raise ValueError(f'Cannot verify reduced search for {name}. {exc}') from exc

    @staticmethod
    def _classification_issue(name, unit):
        from experiments.papers.additional_search import IMPORTANCE_FIELD, importance_identity
        for key, value in importance_identity(name).items():
            if unit.get(key) != value:
                return ('classification feature importance' if key == IMPORTANCE_FIELD
                        else 'verified AUROC predictions')
        return None

    def validate_result(self, path, name, step, key, data, *, first_files=None):
        """Apply the same prediction task and fold checks at finish and on restart."""
        settings = self.settings(reload=False)
        if step == model_sweep.STEP:
            if not name.startswith(model_sweep.PREFIX):
                raise ValueError('Expected an initial model sweep')
            return model_sweep.validate(data, name[len(model_sweep.PREFIX):], key, settings, root=self.root)
        if key in P.METRIC_UNITS:
            from experiments.papers import metric_source, paper3_results
            ids = self.reduced_search_ids(name)
            source = P.result_file(self.root, 'paper3', f'cross:{P.METRICS}', P.METRICS)
            before = metric_source.revision(source, settings, ids)
            paper3_results.validate_result(path, name, key, None, settings, reduced_search_ids=ids)
            if metric_source.revision(source, settings, ids) != before:
                raise ValueError(f'Comparison scores changed during verification of {key}')
            if key == P.METRICS and isinstance(data, dict):
                data['metric_source'] = before
            return
        if not isinstance(data, dict):
            raise ValueError('Expected a result object')
        if step == 'paper2' and name.startswith(('opig:', 'cross:')):
            from experiments.papers import paper2_comparisons
            if name != paper2_comparisons.name(key):
                raise ValueError('Different Paper 2 comparison')
            return paper2_comparisons.validate(data, self.root, key, settings)
        if 'prediction_task' in data and data['prediction_task'] != name:
            raise ValueError(f'Expected prediction task {name}')
        reduced_ids = None
        if (not data.get('skipped') and data.get('result_status') != 'skipped'
                and uses_reduced_search(step, key, name)):
            reduced_ids = (self.reduced_search_ids(name, paper3=False)
                           if step == 'paper2' and settings.get('use_full_winners')
                           else self.reduced_search_ids(name))
            if step == 'paper2' or key in P.PAPER3_EXPERIMENTS['similarity']:
                if data.get('reduced_search_id') != reduced_ids[name]:
                    raise ValueError(f'{name} {key} has missing or changed reduced search settings')
        if step == P.PRETRAINING_COMPARISON:
            from experiments.papers import pretraining_searches
            pretraining_searches.validate(self.root, settings, name, key, data)
        elif step == P.REDUCED_STEP:
            from experiments.papers import reduced_check
            reduced_check.validate(self, name, key, data)
        elif step == P.FULL_CHECK_STEP:
            from experiments.papers import full_check
            why = self.comparison_wait(self.row(name), key)
            if why:
                raise ValueError(why)
            full_check.validate(self.root, settings, name, key, data)
        elif step == 'paper2':
            paper2.validate(data, name, key, settings, complexity_dir=self.root / 'complexity')
            if key == 'c33':
                from experiments.papers import budget_prediction
                budget_prediction.check_source(settings, name, data)
        elif step == P.PRETRAINING_STEP:
            from experiments.papers import pretraining_ready
            from experiments.papers.pretraining_files import ledger_settings
            m = P.PRETRAINING_UNIT_RE.fullmatch(key)
            if not m or m[1] not in P.PRETRAINING_OBJECTIVES:
                raise ValueError(f'Unknown pretraining unit {key}')
            pretraining_inputs.validate_result(
                data, ledger_settings(settings['pretraining'], m[1]), name, m[1], int(m[2]),
                settings['n_outer_folds'], result_path=path)
            pretraining_ready.verify_result(self, name, m[1], int(m[2]), data)
        elif self.unit_exp(key) in P.PAPER3_FULL_GRID_NOISE or key.startswith('n44_'):
            from experiments.papers.check_noise import validate_result
            folds = (P.NOISE_FIRST_FOLDS if step == 'paper3'
                     else P.noise_rest_folds(settings['n_outer_folds']))
            options = settings.get('paper3') or {}
            if key.startswith(('n44_cutoff_sweep__', 'n44_variant_cleanups__')):
                if key not in P.cleanup_requests(name, settings):
                    raise ValueError('The requested cleanup settings changed')
                if key.startswith('n44_cutoff_sweep__'):
                    folds = [options['cutoff_sweep']['fold']]
            validate_result(path, name, key, folds, data, options=options, reduced_search_ids=reduced_ids,
                            first_files=first_files)
        elif step == 'paper3':
            from experiments.papers import paper3_results
            paper3_results.validate_result(path, name, key, data, settings, reduced_search_ids=reduced_ids)
        else:
            raise ValueError(f'Unknown result for {step} {key}')
        if ((step, key) in (('paper2', 'c01'), ('paper2', 'c04'), ('paper3', 's01'))
                and not data.get('skipped') and data.get('result_status') != 'skipped'):
            from experiments.papers import training_views
            training_views.check_saved_inputs(self, name, key, data, settings)

    def read_result(self, path, name, step, key, *, first_files=None):
        if self.first_noise(step, key):
            from experiments.papers import check_noise
            if first_files is None:
                first_files = {}
            check_noise._record(first_files, path)
            data = json.loads(path.read_text())
            self.validate_result(path, name, step, key, data, first_files=first_files)
            if not check_noise.files_current(path, first_files):
                raise ValueError(f'{path}: fold 0 files changed during verification')
            return data
        data = {} if key in P.METRIC_UNITS else json.loads(path.read_text())
        self.validate_result(path, name, step, key, data)
        return data

    def finish_unit(self, name, stage_name, unit_key, status, seconds=None,
                    rc=None, error=None, log=None, fit_limit_reached=None):
        row = self.row(name)
        first = self.first_noise(stage_name, unit_key)
        files = {}
        if status == 'ok':
            why = model_sweep.decision_hold(self, row, stage_name, self.settings(False))
            if why:
                status, error = 'failed', why
        if status == 'ok' and stage_name in P.RESULT_STEPS:
            f = P.result_file(self.root, stage_name, name, unit_key)
            if f is None or not f.exists():
                status, error = 'failed', f'exited 0 but wrote no result file {f}'
            else:
                try:
                    if first:
                        d = self.read_result(f, name, stage_name, unit_key, first_files=files)
                    else:
                        d = self.read_result(f, name, stage_name, unit_key)
                    rs = d.get('result_status')
                    if rs == 'ok' and d.get('skipped'):
                        raise ValueError(f'Conflicting completion and skip markers in {f}')
                    if rs == 'skipped' or (rs is None and d.get('skipped')):
                        status, error = 'skipped', d.get('reason') or 'the experiment skipped itself'
                    elif rs not in (None, 'ok'):
                        status, error = 'failed', f'result_status {rs!r} in {f}'
                except Exception as exc:
                    status, error = 'failed', f'unreadable result file {f}: {exc}'
        # Skip the parent's file check (it reads orchestrate's layout).
        stage = self.stage_of(row, stage_name)
        u = stage['units'][unit_key]
        if status != 'ok' and self.experiment_skipped(unit_key):
            status, error = 'skipped', f'experiment skipped: {self.experiment_skipped(unit_key)}'
        if (stage_name == model_sweep.STEP and status == 'failed' and fit_limit_reached
                and fit_limit_reached == self.fit_limit(row, stage_name, unit_key)):
            u['fit_limit_reached'] = fit_limit_reached
            error = f'Initial fit reached its {fit_limit_reached:g} s limit. Review at Step 5.'
        u.update(status=status, ended=now(), rc=rc, error=error)
        if unit_key == P.METRICS:
            u.pop('metric_source', None)
            if status == 'ok':
                u['metric_source'] = d['metric_source']
        if self.worker_device and stage_name == 'reps' and seconds:
            self._previous_build_seconds = max(self._previous_build_seconds, float(seconds))
        if first or (stage_name == P.NOISE_REST_STEP and unit_key.startswith('n44__')):
            from experiments.papers.additional_search import IMPORTANCE_FIELD
            from kirby import _ranking
            u.pop(IMPORTANCE_FIELD, None)
            u.pop(_ranking.FIELD, None)
            if status == 'ok':
                u['reduced_search_id'] = d['input_fingerprint']['reduced_search_ids'][name]
                u['noise_hybrid_roles'] = d['input_fingerprint']['noise_hybrid_roles']
                for field in (IMPORTANCE_FIELD, _ranking.FIELD):
                    if field in d['input_fingerprint']:
                        u[field] = d['input_fingerprint'][field]
            else:
                u.pop('reduced_search_id', None)
                u.pop('noise_hybrid_roles', None)
        if first:
            u['verified_fold0'] = status == 'ok'
            if status == 'ok':
                from experiments.papers.check_noise import training_identity
                u['noise_files'] = files
                u['noise_training'] = training_identity(d)
            else:
                u.pop('noise_files', None)
                u.pop('noise_training', None)
            if name in P.CHECKPOINT and status != 'ok' and not self.checkpoint_ready():
                self.state.pop('checkpoint', None)
        if seconds is not None:
            u['seconds'] = round(float(seconds), 1)
        if log:
            u['log'] = log
        self.event(what='finish', row=name, stage=stage_name, unit=unit_key,
                   status=status, seconds=u['seconds'], rc=rc)
        self.close_stage_if_done(name, stage)
        # Re-verifying a reset pruned fold can restore the exact sources of
        # all the completed noise units without another paper3 finish.
        if (stage_name in ('paper3', 'search_pruned') and name in P.CHECKPOINT
                and not self.state.get('checkpoint')
                and not self.settings(reload=False).get('paper3_smoke')
                and not self._settings.get('worker_smoke') and self.checkpoint_ready()):
            self.state['checkpoint'] = now()
            self.event(what='paper3_checkpoint')
            print('Fold 0 is ready for the noise grid cuts.', flush=True)

    def scan_disk(self):
        self.settings()
        found = {}
        for name, row in self.state['rows'].items():
            for stage in row['stages']:
                if stage['name'] not in P.RESULT_STEPS:
                    continue
                if stage['name'] == model_sweep.STEP and self.hold_reason(row, stage):
                    continue
                if model_sweep.decision_hold(self, row, stage['name'], self._settings):
                    continue
                for k, u in stage['units'].items():
                    if u['status'] in ('ok', 'skipped', 'running'):
                        continue
                    if k in P.METRIC_UNITS:
                        # Only the worker records verified inputs after checking the
                        # current searches, the comparison and the cleanup choices.
                        continue
                    if self.unit_exp(k) in P.PAPER3_FULL_GRID_NOISE or k.startswith('n44_'):
                        # Only a current worker can verify the noise settings and fold selection.
                        continue
                    if stage['name'] == 'paper2' and k in paper2.SCRIPTS:
                        # These comparisons key saved folds by the loaded arrays,
                        # labels and split. Recover in the worker after rechecking
                        # those inputs, never from an unclaimed final JSON alone.
                        continue
                    f = P.result_file(self.root, stage['name'], name, k)
                    if f is None or not f.exists():
                        continue
                    try:
                        d = self.read_result(f, name, stage['name'], k)
                    except Exception:
                        continue
                    st = d.get('result_status')
                    if st is None and d.get('skipped'):
                        st = 'skipped'
                    if st is None and (k in P.COMPARISONS or k in P.MOLECULEACE_CHECKS
                                       or k in P.CLIFF_EXPERIMENTS or k in paper2.SCRIPTS):
                        st = 'ok'
                    if st in ('ok', 'skipped'):
                        found[(name, stage['name'], k)] = (
                            st, d.get('timestamp'),
                            None if st == 'ok' else d.get('reason'), d.get('seconds'))
        return found

    def replan(self):
        """Rebuild every row from plan.py, keeping the units that still exist
        (status, attempts, times) and the row's claim and priority. Steps the
        plan no longer has are dropped. Call inside locked(), with no worker
        running. Returns the count of rows."""
        for name, old in list(self.state['rows'].items()):
            new = P.build_row(name)
            new.update(priority=old['priority'], claim=old['claim'], mem=old['mem'])
            have = {s['name']: s for s in old['stages']}
            for i, st in enumerate(new['stages']):
                if st['name'] in have:
                    new['stages'][i] = have[st['name']]
            self.state['rows'][name] = new
        self.event(what='replan', rows=len(self.state['rows']))
        return len(self.state['rows'])

    @staticmethod
    def _stage_position(stages, name):
        """Where a step the plan has and the row lacks goes: its own place in
        plan.STEPS, before the first step of the row that comes after it
        there. Appended at the end it would be worked in after paper2 and
        paper3, open_stages reading the stored order. A step the plan no
        longer has keeps its place."""
        steps = list(P.STEPS)
        if name not in steps:
            return len(stages)
        i = steps.index(name)
        for pos, s in enumerate(stages):
            if s['name'] in steps and steps.index(s['name']) > i:
                return pos
        return len(stages)

    def extend(self, names, *, preview=False, include_sweeps=False):
        added = {}
        settings = self.settings(reload=not preview)
        sweeps = dict(P.sweep_rows(settings)) if include_sweeps else {}
        names = [n for n in names if not n.startswith(('opig:', 'cross:', model_sweep.PREFIX))]
        names.extend(sweeps)
        for name in names:
            fresh = sweeps[name] if name in sweeps else P.build_row(name, settings=settings)
            if name in self.state['rows']:
                row = self.state['rows'][name]
                if name in sweeps:
                    if row['kind'] != model_sweep.STEP or row['dataset'] != fresh['dataset']:
                        raise ValueError(f'Wrong task for {name}')
                else:
                    row.update({k: fresh[k] for k in ('domain', 'task_type', 'papers')})
                n = 0
                for fs in fresh['stages']:
                    s = self.stage_of(row, fs['name'])
                    if s is None:
                        row['stages'].insert(
                            self._stage_position(row['stages'], fs['name']), fs)
                        n += len(fs['units'])
                        continue
                    if fs['name'] in P.COMPARISON_STEPS and s['units'] and not fs['units']:
                        raise ValueError(f'Missing model list for {name}. Cannot retire every '
                                         f'comparison in {fs["name"]} without a model list.')
                    for k in list(s['units']):
                        if k in fs['units'] or s['units'][k]['status'] == 'running':
                            continue
                        earlier = row.setdefault('retired', {}).setdefault(fs['name'], {})
                        item = s['units'].pop(k)
                        if k in earlier:
                            row.setdefault('retired_history', []).append(
                                dict(step=fs['name'], unit=k, work=earlier[k]))
                        earlier[k] = item
                    for k, u in fs['units'].items():
                        if k not in s['units']:
                            s['units'][k] = u
                            n += 1
                            if s['status'] in CLOSED:
                                s['status'], s['ended'] = 'running', None
                    if not s['units']:
                        s['status'] = 'empty'
                if n:
                    added[name] = f'{n} new unit(s)'
                continue
            self.state['rows'][name] = fresh
            added[name] = 'new row'
        from experiments.papers import paper2_comparisons
        comparisons = dict(P.comparison_rows(self.state['rows']))
        comparisons.update(paper2_comparisons.rows(self.state['rows'], settings))
        for key, row in comparisons.items():
            if key in self.state['rows'] and row['papers'] == [2]:
                previous = self.row(key)
                if (any(previous.get(k) != row[k] for k in ('dataset', 'datasets', 'kind', 'papers'))
                        or previous['stages'][0]['after'] != row['stages'][0]['after']):
                    raise ValueError(f'Changed inputs for {key}. Keep the existing comparison separate.')
            if key not in self.state['rows']:
                self.state['rows'][key] = row
                added[key] = 'new comparison'
        if not self.checkpoint_ready():
            self.state.pop('checkpoint', None)
        if not preview:
            self.event(what='extend', added=added)
        return added


def make_sweep_smoke(source, root, task, unit):
    """Check one planned fit without requiring the production sweep to be open."""
    st = _smoke_settings(source, root)
    original = PapersLedger(source)
    original.load()
    name = model_sweep.PREFIX + task
    row = original.state['rows'].get(name)
    step = original.stage_of(row, model_sweep.STEP) if row else None
    if (model_sweep.SMOKE in st or original.state.get('kind') != 'papers'
            or Path(original.state['root']).resolve() != source.resolve()
            or not step or row['kind'] != model_sweep.STEP or row['dataset'] != task
            or step['units'].keys() != model_sweep.units(task, st).keys()
            or unit not in step['units'] or task in st.get('future_work', ())):
        raise ValueError('Choose a planned initial model fit from sweep-report')
    fill_missing_settings(st)
    options = st[model_sweep.STEP][task]
    options.pop('selection', None)
    st[model_sweep.STEP] = {task: options}
    st[model_sweep.SMOKE] = dict(task=task, unit=unit)
    st.update(worker_smoke=True, experiments_search=None)
    st['open'] = {key: key == model_sweep.STEP for key in st['open']}
    rows = dict(P.sweep_rows(st))
    rows[name]['priority'] = row['priority']
    rows[name]['mem'] = row['mem']
    _smoke_caches(st, root, (), P.SEARCHES)
    current = PapersLedger(root)
    current.init(rows, st, pointer=False)
    return current


def _smoke_settings(source, root):
    """Copy the source settings without copying any completed work."""
    if root.exists() or root.is_symlink():
        raise FileExistsError(root)
    st = read_settings(source)
    if st.get('worker_smoke') or st.get('paper3_smoke'):
        raise ValueError('Supply the original Papers run as --source')
    if st.get('n_outer_folds') != 5:
        raise ValueError('The Papers run requires 5 outer folds')
    if CURRENT_PAPERS_FILE.exists():
        current = CURRENT_PAPERS_FILE.read_text().strip()
        if current and resolve_run(current).resolve() == root.resolve():
            raise ValueError('Use a different folder from CURRENT_PAPERS')
    for path in (source, Path(st['cache_dir']), st.get('shared_cache'),
                 *(search_cache(st, name) for name in P.SEARCHES)):
        if path and root.resolve().is_relative_to(Path(path).resolve()):
            raise ValueError('The smoke run needs a folder outside the original run and caches')
    st.pop('early_experiments', None)
    st.pop('c33_before_prediction', None)
    st.update(cache_dir=str(root / 'cache'))
    return st


def _smoke_caches(st, root, names, searches):
    """Share existing representation arrays. Keep new arrays and identity files local."""
    from experiments.papers.representation_cache import link_verified

    shared = st.get('shared_cache')
    if shared and not Path(shared).is_dir():
        raise ValueError(f'Missing shared cache {shared}')
    root.mkdir(parents=True, exist_ok=False)
    cache = Path(st['cache_dir'])
    link_verified(cache, shared, names)
    prepare_cache(cache, shared)
    for name in searches:
        _search_reps(st, name, create=True)
        prepare_cache(search_cache(st, name), shared)
    if 'pruned' in searches:
        from experiments.papers import main_augmentation
        for method in main_augmentation.choices(st):
            main_augmentation.prepare(st, method)


SMOKE_SEARCH_STEPS = (*P.ACTIVE_SEARCH_STEPS, *P.COMPARISON_STEPS, P.PRETRAINING_COMPARISON)


def make_worker_smoke(source, root, datasets=None, *, check_searches=None, check_papers=None):
    """Use all folds and a separate cache. A caller can name the isolated search steps."""
    st = _smoke_settings(source, root)
    original = PapersLedger(source)
    original.load()
    if original.state.get('kind') != 'papers':
        raise ValueError('Expected a Papers ledger')
    tasks = {k: r for k, r in original.state['rows'].items() if r['kind'] == 'dataset'}
    names = list(tasks if datasets is None else datasets)
    if not names or len(set(names)) != len(names) or set(names).difference(tasks):
        raise ValueError('Supply distinct prediction tasks from the source run')
    if set(names).difference(P.PAPER2_DATASETS):
        raise ValueError('Use registered Papers prediction tasks for the worker checks')
    if check_searches is not None:
        requested = set(check_searches)
        if not requested or requested.difference(SMOKE_SEARCH_STEPS):
            raise ValueError('Name the search steps for this isolated check')
        if requested.intersection(P.COMPARISON_STEPS):
            requested.add('search_pruned')
        # An older source can predate a search. Complete the schema only in
        # memory, preserving the actual scientific settings on the source.
        fill_missing_settings(st)
        if st.get('aug_conditions') != ['none']:
            raise ValueError('Check the source search settings before using the worker')
        for step in sorted(requested.difference(P.COMPARISON_STEPS)):
            if step == P.PRETRAINING_COMPARISON:
                if set(names).difference(P.PRETRAINING_DATASETS):
                    raise ValueError('Use --datasets with registered pretraining tasks')
                why = excluded_search_hold(st)
            else:
                why = search_settings_hold(st, step[len('search_'):])
            if why:
                raise ValueError(why)
        st['open'] = {step: step in requested for step in st['open']}
    if check_papers is not None:
        papers = set(check_papers)
        if not papers or papers.difference(('paper2', 'paper3')) or check_searches is not None:
            raise ValueError('Choose either paper checks or search checks for this isolated run')
        fill_missing_settings(st)
        if st.get('experiments_search') != 'pruned':
            raise ValueError('Select pruned in the source run before checking the papers')
        why = experiment_search_hold(st)
        if why:
            raise ValueError(why)
        # With every search closed, this copy can start only calculations
        # that genuinely use the views alone. No scores are copied in.
        st['open'] = {step: step in papers for step in st['open']}
    st['worker_smoke'] = True
    rows = {ds: P.build_row(ds, settings=st) for ds in names}
    rows.update(P.comparison_rows(names))
    if check_papers and 'paper2' in check_papers:
        from experiments.papers import paper2_comparisons
        rows.update(paper2_comparisons.rows(names, st))
    for key, row in rows.items():
        if key in original.state['rows']:
            row['priority'] = original.row(key)['priority']
    _smoke_caches(st, root, names, P.SEARCHES)
    ledger = PapersLedger(root)
    ledger.init(rows, st, pointer=False)
    return ledger


def _paper3_smoke_plan(st, names):
    """Only the first fold of the selected search and the Paper 3 checks."""
    search = 'search_' + st['experiments_search']
    rows = {ds: P.build_row(ds, settings=st) for ds in names}
    rows.update(P.comparison_rows(names))
    wanted = {'reps', search, 'paper3'}
    if st.get('use_full_winners') is True:
        wanted.add(P.FULL_CHECK_STEP)
    for row in rows.values():
        row['stages'] = [s for s in row['stages'] if s['name'] in wanted]
        for step in row['stages']:
            if step['name'] == P.FULL_CHECK_STEP:
                first = P.full_check_units(row['dataset'], 1)
                step['units'] = {key: step['units'][key] for key in first}
            if step['name'] == search:
                step['units'] = {k: u for k, u in step['units'].items()
                                 if k.split('__')[0] == P.SEARCH_UNIT.format(fold=0)}
    if 'opig:opig_moleculeace_cliff_check' in rows:
        for exp in P.MOLECULEACE_CHECKS:
            dependency = ('opig:opig_moleculeace_cliff_check' if exp == 'build_moleculeace'
                          else 'cross:build_moleculeace')
            rows['cross:' + exp] = dict(
                kind='cross', dataset=exp, datasets=[], papers=[3], mem='small',
                priority=600, claim=None, stages=[P.OP._stage(
                    'paper3', [exp], after=[[dependency, 'paper3']])])
    return rows


def make_smoke(source, root, datasets=None, *, search=None):
    st = _smoke_settings(source, root)
    if search is not None:
        st['experiments_search'] = search
    chosen = st.get('experiments_search')
    if chosen not in ('pruned', 'fast'):
        raise ValueError('Use smoke --search pruned to select the search in the isolated run')
    fill_missing_settings(st)
    why = search_settings_hold(st, chosen)
    if why:
        raise ValueError(why)
    st.update(paper3_smoke=True)
    search = f'search_{chosen}'
    st['open'] = {k: k in (search, 'paper3') for k in P.GATED_STEPS}
    from experiments.papers import full_winners
    if full_winners.enabled(st):
        st['open'][P.FULL_CHECK_STEP] = True
    names = datasets or P.PAPER3_DATASETS
    rows = _paper3_smoke_plan(st, names)
    _smoke_caches(st, root, names, (chosen,))
    ledger = PapersLedger(root)
    ledger.init(rows, st, pointer=False)
    return ledger


def check_paper3_smoke(root):
    """Recheck the isolated fold 0 plan before submission and again on allocation."""
    from experiments.papers import audit

    root = Path(root).resolve(strict=True)
    if CURRENT_PAPERS_FILE.is_file():
        live = CURRENT_PAPERS_FILE.read_text().strip()
        if live and resolve_run(live).resolve() == root:
            raise ValueError('CURRENT_PAPERS names the live run')
    current = audit.Snapshot(root)
    for path in (current.path, root / SETTINGS_NAME, current.events, current.lock_path,
                 current.md, root / 'logs', root / 'noise', root / 'cliffs',
                 root / 'similarity', root / 'comparisons'):
        if path.is_symlink() or (path.is_file() and path.stat().st_nlink != 1):
            raise ValueError(f'Linked Paper 3 smoke output at {path}')
    state = current.load()
    st = current.settings()
    chosen = st.get('experiments_search')
    if (st.get('paper3_smoke') is not True or st.get('worker_smoke')
            or state.get('kind') != 'papers' or Path(state['root']).resolve() != root
            or st.get('n_outer_folds') != 5 or chosen not in ('fast', 'pruned')
            or st.get('aug_conditions') != ['none'] or search_settings_hold(st, chosen)):
        raise ValueError('Expected a separate Paper 3 fold 0 smoke run')
    opened = st['open']
    if (not all(type(v) is bool for v in opened.values())
            or {k for k, v in opened.items() if v} != {'paper3', f'search_{chosen}'}):
        raise ValueError('Unexpected open steps in the Paper 3 smoke run')
    cache = root / 'cache'
    reps = cache / 'rep_cache'
    search = Path(search_cache(st, chosen))
    if (Path(st['cache_dir']) != cache or not reps.is_dir() or reps.is_symlink()
            or not (search / 'rep_cache').is_dir() or (search / 'rep_cache').resolve() != reps):
        raise ValueError('Expected isolated Paper 3 representation and search caches')
    for directory in (cache, search):
        check_cache(directory, st.get('shared_cache'))
    rows = state['rows']
    names = [k for k, row in rows.items() if row['kind'] == 'dataset']
    if not names or set(names).difference(P.PAPER3_DATASETS):
        raise ValueError('Unexpected Paper 3 prediction tasks')
    expected = _paper3_smoke_plan(st, names)

    def shape(row):
        return [(s['name'], set(s['units']), s.get('after', [])) for s in row['stages']]

    if set(expected) != set(rows):
        raise ValueError('Check Paper 3 comparisons')
    for name, wanted in expected.items():
        row = rows[name]
        if (any(wanted.get(k) != row.get(k) for k in ('kind', 'dataset', 'datasets'))
                or shape(row) != shape(wanted)):
            raise ValueError(f'Unexpected Paper 3 fold 0 plan for {name}')
    return current


# ── The document ───────────────────────────────────────────────────────────

def _h(seconds):
    if not seconds:
        return ''
    return f'{seconds / 3600:.1f} h' if seconds >= 600 else f'{int(seconds)} s'


def _cell(stage, hold):
    units = list(stage['units'].values())
    if not units:
        return '–'
    c = Counter(u['status'] for u in units)
    secs = sum(u.get('seconds') or 0 for u in units)
    cell = f"{c['ok']}/{len(units)}"
    for k in ('running', 'failed', 'skipped'):
        if c[k]:
            cell += f', {c[k]} {k}'
    if secs:
        cell += f', {_h(secs)}'
    if hold and stage['status'] not in CLOSED:
        cell += ' (held)'
    return cell


def report_steps(rows):
    present = {s['name'] for row in rows.values() for s in row['stages']}
    steps = list(P.STEPS) + [model_sweep.STEP]
    steps.insert(steps.index(P.FULL_CHECK_STEP), P.LEGACY_FULL_STEP)
    return tuple(step for step in steps if step in present)


def render_progress(state):
    """Show successful units out of planned units. Count skips separately."""
    rows = state['rows']
    steps = report_steps(rows)
    head = ['dataset'] + list(steps) + ['running', 'failed', 'skipped', 'hours']
    table = [head]
    for name in sorted(rows, key=lambda k: (rows[k]['priority'], k)):
        r = rows[name]
        cells, all_units = [], []
        for sn in steps:
            s = L_mod.Ledger.stage_of(r, sn)
            us = list(s['units'].values()) if s else []
            all_units += us
            cells.append(f"{sum(u['status'] == 'ok' for u in us)}/{len(us)}")
        count = Counter(u['status'] for u in all_units)
        secs = sum(u.get('seconds') or 0 for u in all_units)
        table.append([name] + cells + [str(count['running']), str(count['failed']),
                                       str(count['skipped']), f'{secs / 3600:.1f}'])
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    return '\n'.join('  '.join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in table)


def render_md(state, L=None):
    rows = state['rows']
    steps = report_steps(rows)
    try:
        st = L.settings() if L else None
    except Exception:
        st = None
    tasks = sum(r['kind'] == 'dataset' for r in rows.values())
    out = [f"# Papers 2 and 3 ledger · {state['run']}", '',
           f"{tasks} prediction tasks and {len(rows) - tasks} comparisons.",
           f"Run folder `{state['root']}`. Created {state['created']}.",
           'See `tests/slurm_scripts/runbook/PAPERS.md`.', '']
    if st and (st.get('worker_smoke') or st.get('paper3_smoke')):
        out += ['**Isolated smoke check.** The scores are for debugging only.', '']
    elif state.get('checkpoint') and (L is None or L.checkpoint_ready()):
        out += ['Fold 0 is ready for the noise grid cuts.', '']
    if st:
        # Only this report uses the same answer for every step waiting
        # behind the front of the queue. The next claim checks afresh.
        from copy import copy
        from functools import cache
        front = L.front_of_queue_left
        L = copy(L)
        L.front_of_queue_left = cache(front)
        opened = ', '.join(k for k, v in (st.get('open') or {}).items() if v is True) or 'none'
        out += [f"## Settings in `{SETTINGS_NAME}`", '',
                f"- {st.get('n_outer_folds')} outer folds",
                f"- Augmentation · {', '.join(st.get('aug_conditions') or [])}",
                f"- Open steps · {opened}",
                f"- Search for the experiments · {st.get('experiments_search') or 'not chosen'}",
                f"- Future work · {', '.join(st.get('future_work') or []) or 'none'}", '']
    out += ['## Progress by section', '', '```', *sections.report(state), '```', '']
    out += ['## Progress by prediction task', '',
            'Each step shows successful units out of planned units and the recorded time. '
            'The counts for running, failed and skipped units appear separately.', '',
            '| Prediction task or comparison | Papers | ' + ' | '.join(steps) + ' | Job | Reason for hold |',
            '|---|---|' + '---|' * len(steps) + '---|---|']
    order = sorted(rows, key=lambda k: (rows[k]['priority'], k))
    for name in order:
        r = rows[name]
        cells, whys = [], []
        for sn in steps:
            s = L_mod.Ledger.stage_of(r, sn)
            if s is None:       # a run started before this step existed: extend --all
                cells.append('–')
                continue
            # Completed steps show their counts only. Rechecking their
            # representations on every heartbeat holds the shared lock.
            why = L.hold_reason(r, s) if st and s['status'] not in CLOSED and s['units'] else None
            if why:
                whys.append(f"{s['name']}: {why}")
            cells.append(_cell(s, why))
        c = r['claim']
        held = c['job'].split(':')[1] if c and ':' in c['job'] else (c['job'] if c else '')
        gated = [w.split(': ', 1)[0] for w in whys if 'not open' in w]
        other = sorted(set(w.split(': ', 1)[1] for w in whys if 'not open' not in w))
        why = ' · '.join(([f"Closed steps include {', '.join(gated)}"] if gated else []) + other)
        papers = ', '.join(str(x) for x in r.get('papers', []))
        out.append(f"| {name} | {papers} | {' | '.join(cells)} | {held} | {why} |")
    out.append('')
    failed = [(n, s['name'], k, u) for n in order for s in rows[n]['stages']
              for k, u in s['units'].items() if u['status'] == 'failed']
    if failed:
        out += ['## Failed units', '',
                'An ordinary failure allows up to 2 attempts. A lost worker allows up to 4 attempts. '
                'Read the log before resetting any unit.', '',
                '| Prediction task or comparison | Step | Unit | Attempts | Exit | Job | First error | Log |',
                '|---|---|---|---|---|---|---|---|']
        for n, sn, k, u in failed:
            err = (u.get('error') or '').strip().splitlines()
            err = (err[0] if err else '')[:160].replace('|', '/')
            job = (u.get('job') or '').split(':')
            out.append(f"| {n} | {sn} | {k} | {u.get('attempts')} | {u.get('rc')} | "
                       f"{job[1] if len(job) > 1 else ''} | {err} | `{u.get('log') or ''}` |")
        out.append('')
    return '\n'.join(out) + '\n'


# ── Command line ───────────────────────────────────────────────────────────

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', default=None)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--run', default=argparse.SUPPRESS)
    sub = ap.add_subparsers(dest='cmd', required=True)
    _add = sub.add_parser
    sub.add_parser = lambda *x, **k: _add(*x, parents=[common], **k)
    p = sub.add_parser('init')
    p.add_argument('--datasets', nargs='+', default=None)
    p.add_argument('--cache-dir', default=None,
                   help='the run cache (default <run>/cache)')
    p.add_argument('--shared-cache', default=os.environ.get('KIRBY_CACHE_DIR'),
                   help='the thesis cache whose representation files are linked '
                        '(default $KIRBY_CACHE_DIR)')
    p.add_argument('--force', action='store_true')
    p.add_argument('--no-pointer', action='store_true',
                   help='leave tests/results/CURRENT_PAPERS alone, so a run made '
                        'to try something out does not become the live run')
    p = sub.add_parser('smoke', help='make a separate Paper 3 fold 0 run')
    p.add_argument('--source', required=True)
    p.add_argument('--search', choices=('pruned',), help='select pruned in the isolated run only')
    from experiments.papers import budget_start
    budget_start.arguments(sub.add_parser('c33-start', help='review named C33 tasks alongside Pruned'))
    for paper in ('paper2', 'paper3'):
        p = sub.add_parser(f'{paper}-start', help=f'preview the independent Paper {paper[-1]} start')
        p.add_argument('--apply', action='store_true', help=f'select pruned and open Paper {paper[-1]}')
        from experiments.papers import early_experiments
        p.add_argument('--only', nargs='+', choices=early_experiments.AVAILABLE[paper],
                       help='add just these experiments while the rest of this paper stays closed')
        if paper == 'paper3':
            p.add_argument('--moleculeace-check', type=Path,
                           help='use the 30 inputs from a verified isolated MoleculeACE check')
    p = sub.add_parser('worker-smoke', help='copy settings to a separate run with all 5 folds')
    p.add_argument('--source', required=True)
    p.add_argument('--datasets', nargs='+', default=None)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--check-searches', nargs='+', choices=SMOKE_SEARCH_STEPS,
                       help='open only the named search steps in this isolated run. both comparisons include search_pruned')
    group.add_argument('--check-papers', nargs='+', choices=('paper2', 'paper3'),
                       help='check experiments with the searches closed in the separate run')
    p = sub.add_parser('sweep-smoke', help='check one initial model fit in a separate run')
    p.add_argument('--source', required=True)
    p.add_argument('--task', required=True)
    p.add_argument('--unit', required=True)
    p = sub.add_parser('extend', help='add datasets, or new units and steps to existing ones; '
                                      'changes no setting and no finished unit')
    p.add_argument('--datasets', nargs='+', default=None)
    p.add_argument('--all', action='store_true', help='every dataset already in the run')
    p.add_argument('--dry-run', action='store_true',
                   help='show new and retired units without changing any files')
    sub.add_parser('replan', help='rebuild rows and settings from the current code; no worker may be running')
    progress = sub.add_parser('progress')
    progress.add_argument('--details', action='store_true', help='show all running units and their counts')
    progress.add_argument('--track', action='store_true', help='save current counts under logs/progress')
    sub.add_parser('sections', help='show recorded progress in sections 0 to 4')
    p = sub.add_parser('paper-results', help='show each comparison in the outline against the saved plan')
    p.add_argument('paper', type=int, choices=(2, 3))
    checks = p.add_mutually_exclusive_group()
    checks.add_argument('--verify', action='store_true', help='check completed results against the current inputs')
    checks.add_argument('--needs', nargs='?', const='', metavar='RESULT',
                        help='show the first unmet requirements, optionally for one result such as c21')
    p = sub.add_parser('search-report', help='check pruned budgets and unpruned comparisons')
    p.add_argument('task', nargs='?', help='one prediction task, with scores for every budget')
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument('--matched', action='store_true',
                            help='compare scores, feature counts and scoring times at the same budget')
    comparison.add_argument('--summary', action='store_true',
                            help='summarize verified differences from full and compare capped with uncapped')
    p = sub.add_parser('pretraining-report', help='show verified held-out scores at both learning rates')
    p.add_argument('task', choices=P.PRETRAINING_DATASETS, help='one pretraining prediction task')
    p = sub.add_parser('sweep-preview', help='show all initial fits that the shared switch would release')
    p.add_argument('--expected', nargs='+', type=Path, metavar='FILE',
                   help='match all planned fit keys and settings to supplied JSON Lines inventories')
    p.add_argument('--inventory', type=Path, metavar='FILE',
                   help='check a separate review of compatible views, models, splits and additions')
    p.add_argument('--details', action='store_true', help='list the device and status of every fit')
    p = sub.add_parser('sweep-report', help='show the initial model comparison for a prediction task')
    p.add_argument('task', help='prediction task name without the sweep prefix')
    sweep_report = p.add_mutually_exclusive_group()
    sweep_report.add_argument('--pairs', action='store_true',
                              help='compare each augmented fit with its exact starting fit')
    sweep_report.add_argument('--selection', action='store_true',
                              help='compare the registered search models, views and settings with the reviewed fits')
    sweep_report.add_argument('--needs', action='store_true',
                              help='show missing fits, attempts, failures and saved files that need review')
    p = sub.add_parser('audit', help='read counts, holds and failures without changing the run')
    checks = p.add_mutually_exclusive_group()
    checks.add_argument('--verify', action='store_true', help='also verify the saved outputs')
    checks.add_argument('--jobs', action='store_true',
                        help='compare running units with Slurm allocations and wall timeouts')
    checks.add_argument('--representations', action='store_true',
                        help='check original build records and array headers without loading datasets')
    checks.add_argument('--cache-history', action='store_true',
                        help='compare saved worker revisions, view dates and initial build logs without loading arrays')
    checks.add_argument('--pretraining', action='store_true',
                        help='check pretraining coverage, inputs and completed search folds')
    checks.add_argument('--pretraining-lists', nargs=2, metavar=('CHEMBL', 'CHEMBL_ZINC15'),
                        help='check both candidate molecule lists and activity labels without changing settings')
    checks.add_argument('--full-searches', action='store_true',
                        help='check completed full searches for missing configurations and provenance')
    p.add_argument('--full-search-archive', type=Path, metavar='DIR',
                   help='also check named databases in this archive separately from current files')
    checks.add_argument('--verify-reduced', action='store_true',
                        help='check the reduced search after all standard pruned folds finish')
    checks.add_argument('--verify-paper3-task', choices=P.PAPER3_DATASETS,
                        help='verify one prediction task after its five standard pruned folds')
    sub.add_parser('status')
    sub.add_parser('settings')
    p = sub.add_parser('show')
    p.add_argument('dataset')
    p.add_argument('--step', help='print only the named step and its units')
    p = sub.add_parser('reset')
    p.add_argument('dataset')
    p.add_argument('unit')
    p.add_argument('--stage', default=None)
    p = sub.add_parser('release-claim')
    p.add_argument('dataset')
    sub.add_parser('sync')
    p = sub.add_parser('set-priority')
    p.add_argument('dataset')
    p.add_argument('priority', type=int)
    a = ap.parse_args(argv)

    if a.cmd == 'audit' and a.full_search_archive is not None and not a.full_searches:
        sys.exit('--full-search-archive requires --full-searches')
    if a.cmd == 'audit' and a.pretraining_lists:
        from experiments.papers.pretraining_files import report_lists
        raise SystemExit(report_lists(*a.pretraining_lists))
    if a.cmd == 'sweep-smoke':
        if not a.run:
            sys.exit('sweep-smoke needs a new --run directory')
        made = make_sweep_smoke(resolve_run(a.source), resolve_run(a.run), a.task, a.unit)
        name, key = model_sweep.check_smoke(made, made.settings())
        print(f'Isolated model check {made.root}. CURRENT_PAPERS unchanged.')
        print(f'Use --dataset {name} --unit {key} for the isolated check.')
        return
    if a.cmd in ('smoke', 'worker-smoke'):
        if not a.run:
            sys.exit(f'{a.cmd} requires a new --run directory')
        if a.cmd == 'worker-smoke':
            made = make_worker_smoke(resolve_run(a.source), resolve_run(a.run), a.datasets,
                                     check_searches=a.check_searches, check_papers=a.check_papers)
        else:
            made = make_smoke(resolve_run(a.source), resolve_run(a.run), search=a.search)
        print(f'Isolated Papers run {made.root}. CURRENT_PAPERS unchanged.')
        return
    if a.cmd == 'init':
        from experiments.papers.representation_cache import link_verified

        if not a.run:
            sys.exit('init needs --run PATH')
        root = resolve_run(a.run)
        L = PapersLedger(root)
        if L.path.exists() and not a.force:
            raise FileExistsError(f'{L.path} exists. Use extend to add prediction tasks.')
        cache = Path(os.path.abspath(a.cache_dir)) if a.cache_dir else root / 'cache'
        shared = Path(a.shared_cache).resolve() if a.shared_cache else None
        settings = default_settings(cache, shared)
        check_new_paths(root, settings)
        rows = P.build_rows(a.datasets)
        from experiments.papers import search_start
        settings[search_start.TASKS] = search_start.eligible(rows, new_run=True)
        check_cache(cache, shared)
        check_extension_caches(settings)
        link_verified(cache, shared, [name for name, row in rows.items() if row['kind'] == 'dataset'])
        linked, fresh = prepare_cache(cache, shared)
        for t in P.SEARCHES:
            _search_reps(settings, t, create=True)
            prepare_cache(search_cache(settings, t), shared)
        L.init(rows, settings, force=a.force, pointer=not a.no_pointer)
        tasks = sum(r['kind'] == 'dataset' for r in rows.values())
        print(f'Papers run {root} with {tasks} prediction tasks and {len(rows) - tasks} comparisons')
        print(f'cache {cache}: {len(linked)} entries linked from {a.shared_cache}; '
              f'starting empty: {", ".join(fresh) or "none"}')
        print(f'settings {root / SETTINGS_NAME}: no step past reps is open until you set it')
        print(f'CURRENT_PAPERS -> {root}' if not a.no_pointer else
              f'CURRENT_PAPERS left alone: name this run with --run {root}')
        return

    root = resolve_run(a.run)
    if root is None:
        sys.exit('no papers run: pass --run, set KIRBY_PAPERS_RUN, or run init')
    if a.cmd == 'sections':
        current = PapersLedger(root)
        current.load()
        print(*sections.report(current.state), sep='\n')
        return
    if a.cmd == 'c33-start':
        try:
            budget_start.start(root, a)
        except (OSError, ValueError, TypeError, KeyError, TimeoutError) as exc:
            sys.exit(f'Cannot start C33. {exc}')
        return
    if a.cmd in ('paper2-start', 'paper3-start'):
        from experiments.papers.paper_start import start
        paper = a.cmd.removesuffix('-start')
        try:
            start(root, paper=paper, apply=a.apply, only=a.only,
                  moleculeace=getattr(a, 'moleculeace_check', None))
        except (OSError, ValueError, TypeError, KeyError, TimeoutError) as exc:
            sys.exit(f'Cannot start Paper {paper[-1]}. {exc}')
        return
    if a.cmd == 'paper-results':
        from experiments.papers import paper_results
        raise SystemExit(paper_results.run(root, a.paper, a.verify, needs=a.needs))
    if a.cmd == 'search-report':
        from experiments.papers import search_report
        raise SystemExit(search_report.run(root, a.task, matched=a.matched, summary=a.summary))
    if a.cmd == 'pretraining-report':
        from experiments.papers import pretraining_ready
        try:
            raise SystemExit(pretraining_ready.score_report(root, a.task))
        except pretraining_ready.ERRORS as exc:
            sys.exit(str(exc))
    if a.cmd == 'audit':
        if a.cache_history:
            from experiments.papers.cache_history import report
            raise SystemExit(report(root))
        if a.representations:
            from experiments.papers.representation_cache import report
            raise SystemExit(report(root))
        if a.pretraining:
            from experiments.papers.pretraining_ready import report
            raise SystemExit(report(root))
        if a.jobs:
            from experiments.papers.job_status import report
            state = PapersLedger(root).load()
            if state.get('kind') != 'papers':
                sys.exit('Expected a Papers ledger')
            raise SystemExit(report(state))
        if a.full_searches:
            from experiments.papers.full_search_audit import run
            raise SystemExit(run(root, archive=a.full_search_archive))
        if a.verify_paper3_task:
            from experiments.papers.verify_reduced import verify_task
            raise SystemExit(verify_task(root, a.verify_paper3_task))
        if a.verify_reduced:
            from experiments.papers.verify_reduced import run
            raise SystemExit(run(root))
        from experiments.papers.audit import run
        raise SystemExit(run(root, verify=a.verify))
    L = PapersLedger(root)
    if a.cmd == 'progress':
        L.load()
        from experiments.papers import job_progress
        if a.track and not a.run:
            sys.exit('Name the run with --run before saving progress.')
        print(render_progress(L.state))
        job_progress.report(L.root, L.state, record=a.track, details=a.details)
    elif a.cmd == 'sweep-preview':
        from experiments.papers import sweep_preview
        try:
            sweep_preview.preview(root, expected=a.expected or (), details=a.details, inventory=a.inventory)
        except (OSError, ValueError, TypeError, KeyError, RuntimeError, ImportError, OverflowError) as exc:
            sys.exit(f'Cannot verify the initial fits. {exc}')
    elif a.cmd == 'sweep-report':
        L.load()
        name = model_sweep.PREFIX + a.task
        if name not in L.state['rows'] or L.row(name)['kind'] != model_sweep.STEP:
            sys.exit(f'No initial model sweep in this run for {a.task}')
        step = L.stage_of(L.row(name), model_sweep.STEP)
        results = model_sweep.comparison(root, a.task, L.settings())
        if not results or set(step['units']) != {r['unit'] for r in results}:
            sys.exit('Sweep settings differ from the ledger. Check extend --all --dry-run.')
        review = (None if L.settings(False).get('worker_smoke') else
                  model_sweep.review_id(a.task, step, results))
        if a.pairs:
            from experiments.papers import sweep_pairs
            if L.settings(False).get('worker_smoke'):
                sys.exit('Use the two isolated fit results with the dataset comparison reader.')
            try:
                for line in sweep_pairs.report(a.task, step, results):
                    print(line)
            except ValueError as exc:
                sys.exit(str(exc))
            return
        from experiments.papers import sweep_inventory
        waiting = sweep_inventory.selection_hold(root, L.settings(False), a.task,
                                                  {r['unit']: r['spec'] for r in results})
        if waiting:
            review = None
        if a.needs:
            for line in model_sweep.remaining(a.task, step, results, selection_hold=waiting,
                                              diagnostic=L.settings(False).get('worker_smoke')):
                print(line)
            return
        if a.selection:
            from experiments.papers import sweep_selection
            try:
                selection = sweep_selection.proposal(a.task, step, results, L.settings(False), root=root)
            except (ValueError, TypeError, KeyError, OSError, ImportError, AttributeError,
                    RuntimeError, OverflowError) as exc:
                sys.exit(f'Cannot verify the selection for {a.task}. {exc}')
            print(json.dumps(dict(task=a.task, selection=selection), sort_keys=True, allow_nan=False))
            return
        if waiting:
            print(waiting, file=sys.stderr)
        for item in results:
            unit = step['units'][item['unit']]
            print(json.dumps(dict(item, ledger_status=unit['status'], log=unit.get('log'), review_id=review,
                                  attempts=unit.get('attempts'), ledger_error=unit.get('error'),
                                  attempt_seconds=unit.get('seconds')),
                             sort_keys=True, allow_nan=False))
    elif a.cmd == 'status':
        L.load()
        print(render_md(L.state, L))
    elif a.cmd == 'settings':
        print(json.dumps(L.settings(), indent=1))
        for t in P.SEARCHES:
            try:
                print(f'search_{t} environment:', settings_env(L.settings(), t))
            except ValueError as exc:      # a setting with no value from her
                print(f'search_{t} environment: {exc}')
    elif a.cmd == 'show':
        from experiments.papers.job_status import attempt_summary, earlier_attempts

        L.load()
        r = L.row(a.dataset)
        steps = [s for s in r['stages'] if a.step is None or s['name'] == a.step]
        if not steps:
            sys.exit(f'{a.dataset} has no step named {a.step}')
        lines = []
        for s in steps:
            why = L.hold_reason(r, s)
            lines.append(f"== {s['name']}: {s['status']}" + (f'  (held: {why})' if why else ''))
            for k, u in s['units'].items():
                extra = f" {u['error'][:120]}" if u.get('error') else ''
                lines.append(f"   {k:32s} {u['status']:8s} att {u['attempts']} {_h(u.get('seconds'))}{extra}")
                records, missing = earlier_attempts(u)
                lines.extend('       ' + attempt_summary(a) for a in records)
                if missing:
                    lines.append(f'       Earlier attempts without details | {missing}')
        try:
            print('\n'.join(lines), flush=True)
        except BrokenPipeError:
            # A reader such as head has already received the requested lines.
            # Avoid another flush to the closed pipe at interpreter shutdown.
            with open(os.devnull, 'w') as sink:
                os.dup2(sink.fileno(), sys.stdout.fileno())
    elif a.cmd == 'replan':
        L_mod.refresh_live_jobs(force=True)
        with L.locked():
            busy = [f"{n}/{s['name']}/{k}" for n, r in L.state['rows'].items() for s in r['stages']
                    for k, u in s['units'].items()
                    if u['status'] == 'running' and L_mod.job_alive(u.get('job'), u.get('heartbeat'))]
            if busy:
                sys.exit(f'a worker is still running, stop it first: {busy[:5]}')
            old = read_settings(root)
            new = default_settings(old['cache_dir'], old.get('shared_cache'))
            new['future_work'] = old.get('future_work') or []
            new['meta_learner'] = old.get('meta_learner') or new['meta_learner']
            new['pretraining'] = old.get('pretraining') or new['pretraining']
            new['notes'] = old.get('notes') or []
            (root / SETTINGS_NAME).write_text(json.dumps(new, indent=1) + '\n')
            n = L.replan()
        for t in P.SEARCHES:
            prepare_cache(search_cache(new, t), new.get('shared_cache'))
        print(f'{n} rows replanned; steps now {", ".join(P.STEPS)}; every step past reps is closed')
    elif a.cmd == 'extend':
        if L.settings().get('paper3_smoke') or L.settings(False).get('worker_smoke'):
            sys.exit('An isolated smoke run cannot be extended into a production run')
        if bool(a.datasets) == a.all:
            sys.exit('Choose exactly one of --datasets NAME ... and --all')
        if a.datasets and set(a.datasets).difference(P.PAPER2_DATASETS):
            sys.exit('Expected a registered Papers prediction task')
        if a.dry_run:
            from experiments.papers.preview_extend import preview
            print(preview(root, a.datasets))
            check_extension_caches(L.settings())
            return
        from experiments.papers.preview_extend import project
        with L.locked():
            original = L.settings()
            projected, _ = project(L, a.datasets)
            settings = projected.settings(False)
            check_extension_caches(settings)
            for search in P.SEARCHES:
                _search_reps(settings, search, create=True)
                prepare_cache(search_cache(settings, search), settings.get('shared_cache'))
            (root / P.META_DIR).mkdir(exist_ok=True)
            wrote = backfill_settings(root, expected=original)
            L._settings = settings
            L.state = projected.state
            L.event(what='extend', added=projected.extension_added)
        print(f'added: {projected.extension_added or "nothing"}')
        print(f'{SETTINGS_NAME}: ' + (f'added {", ".join(wrote)}' if wrote
              else 'already holds every block this plan needs'))
    elif a.cmd == 'reset':
        with L.locked():
            L.reset_unit(a.dataset, a.unit, a.stage)
        print(f'{a.dataset} {a.unit}: pending')
    elif a.cmd == 'release-claim':
        with L.locked():
            L.release(a.dataset)
        print(f'{a.dataset}: released')
    elif a.cmd == 'sync':
        L.load()
        found = L.scan_disk()
        with L.locked():
            n = L.apply_scan(found)
        print(f'{n} unit(s) marked ok from files on disk')
    elif a.cmd == 'set-priority':
        with L.locked():
            L.row(a.dataset)['priority'] = a.priority
        print(f'{a.dataset}: priority {a.priority}')


if __name__ == '__main__':
    main()
