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
                        baselines, fold scores and checkpoints start empty
                        here; the representation files and downloaded data
                        are links into the thesis cache, which is never
                        written to except by a representation build adding a
                        file that was missing.
    complexity/ similarity/ noise/   the experiments' result files

`tests/results/CURRENT_PAPERS` (one line, untracked) names the live run. The
old `CURRENT_RUN` and the screen's `CURRENT_SCREEN` are never touched.

    python tests/experiments/papers/ledger.py init --run /data/stat-ecr/scat9264/papers/run_2026_11_03
    python tests/experiments/papers/ledger.py progress          one line per dataset
    python tests/experiments/papers/ledger.py status
    python tests/experiments/papers/ledger.py show herg_ki
    python tests/experiments/papers/ledger.py settings          the settings file as the ledger reads it
    python tests/experiments/papers/ledger.py reset herg_ki search_f2
    python tests/experiments/papers/ledger.py release-claim herg_ki
    python tests/experiments/papers/ledger.py extend --datasets <name>
    python tests/experiments/papers/ledger.py set-priority herg_ki 0
    python tests/experiments/papers/ledger.py sync
"""
import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
TESTS = HERE.parent.parent
REPO = TESTS.parent
for p in (REPO / 'src', TESTS, TESTS / 'experiments'):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from experiments.orchestrate import ledger as L_mod   # noqa: E402
from experiments.papers import plan as P              # noqa: E402
from experiments.papers import paper2, pretraining_inputs  # noqa: E402

CURRENT_PAPERS_FILE = TESTS / 'results' / 'CURRENT_PAPERS'
SETTINGS_NAME = 'RUN_SETTINGS.json'
now = L_mod.now
CLOSED = ('done', 'done_with_failures', 'empty')

# Top-level entries of the thesis cache that hold search results or anything
# computed from a search. They start empty in the run's own cache; every
# other entry (representation files, downloaded data, structures, model
# outputs that do not depend on a search) is linked.
FRESH_CACHE_ENTRIES = (
    'result_db', 'searches', 'baselines', 'fold_scores', 'folds',
    'hybrid_evals', 'hybrid_fold_cache', 'hybrid_search',
    'create_hybrid_cache', 'hybrid_registry.json', 'noise_cache',
    'fed_autoresearch',
)
# Never linked at all: patient data (CLAUDE.md), and leftovers no search reads
# (old checkpoints at the top of the cache, stale or trashed copies, one-off
# experiment folders, the old precompute gate). Seen on the server 2026-11-04.
NEVER_LINK_PREFIXES = ('tcga', 'annitia', 'nhanes')
NEVER_LINK_SUFFIXES = ('.ckpt.pkl', '.TRASH', '_stale_20260918')
NEVER_LINK_NAMES = ('c31_weighted_global', 'c32_allocation_cross', 'validity',
                    'precompute_gate.txt')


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
        'meta_learner': {
            'datasets': [],
            'candidate_models': ['rf', 'dnn', 'lightgbm', 'svm', 'gp', 'xgboost', 'ngboost'],
            'net_sizes': ['dnn_small', 'dnn_wide'],
            'inner_folds': 5,
            'min_rows': 500,
        },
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
    m = settings.get('meta_learner') or {}
    for key in ('net_sizes', 'inner_folds', 'min_rows'):
        if m.get(key) is None:
            return f'meta_learner.{key} is not set in RUN_SETTINGS.json'
    if not m.get('candidate_models'):
        return 'meta_learner.candidate_models is empty in RUN_SETTINGS.json'
    if dataset not in (m.get('datasets') or []):
        return 'not named in meta_learner.datasets in RUN_SETTINGS.json'
    return None


def excluded_search_hold(settings):
    cfg = settings.get('searches', {}).get(P.REPS_EXCLUDED_SEARCH) or {}
    if (cfg.get('space') != 'full' or 'pruning' not in cfg
            or cfg['pruning'] is not None
            or set(cfg.get(P.REPS_EXCLUDED_KEY) or ()) != set(P.REPS_EXCLUDED_REPS)):
        return 'pretraining requires the full search without pruning and the three specified exclusions'
    return None


def resolve_run(run=None):
    cand = run or os.environ.get('KIRBY_PAPERS_RUN')
    if not cand and CURRENT_PAPERS_FILE.exists():
        cand = CURRENT_PAPERS_FILE.read_text().strip() or None
    if not cand:
        return None
    p = Path(cand)
    return p if p.is_absolute() else REPO / p


def read_settings(root):
    return json.loads((Path(root) / SETTINGS_NAME).read_text())


def backfill_settings(root):
    """Add to an older run's settings file the blocks a newer plan.py needs.

    `extend` adds a step's units to a run that was started before that step
    existed. The settings file is not rewritten by extend, so a run started
    before the fourth search has no `searches.reps_excluded` block and no
    `pretraining` block, and the fourth search's units would reach
    `settings_env` and fail on a missing key instead of being held by a name.

    Only keys the file does not have are written, and only inside the three
    blocks that hold one entry per step or per search. A value already in the
    file is never changed, because the values are Adelaide's. Returns the list
    of keys written, written as they appear in the file.
    """
    sp = Path(root) / SETTINGS_NAME
    st = json.loads(sp.read_text())
    want = default_settings(st.get('cache_dir') or '', st.get('shared_cache'))
    wrote = []
    for block in ('searches', 'open', 'paper2', 'paper3', 'pretraining'):
        st.setdefault(block, {})
        for key, value in want[block].items():
            if key not in st[block]:
                st[block][key] = value
                wrote.append(f'{block}.{key}')
    for key in ('meta_learner',):
        if key not in st:
            st[key] = want[key]
            wrote.append(key)
    if wrote:
        temp = sp.with_suffix(f'.json.tmp.{os.getpid()}')
        temp.write_text(json.dumps(st, indent=1) + '\n')
        os.replace(temp, sp)
    return wrote


def search_cache(settings, search):
    """Each search's own cache: <cache_dir>_<search>."""
    return f"{settings['cache_dir']}_{search}"


def uses_reduced_search(stage, key):
    if stage not in ('paper3', P.NOISE_REST_STEP):
        return False
    return (key.split('__', 1)[0] in P.PAPER3_FULL_GRID_NOISE
            or key.startswith('n44_') or key in P.CLIFF_EXPERIMENTS
            or key == 'hybrid_metric_scores')


def reduction_request(settings, row):
    from experiments.reduced_search import validate_cutoff
    if settings.get('experiments_search') != 'pruned':
        raise ValueError('reduced search requires experiments_search=pruned')
    cfg = settings['searches']['pruned']
    if (cfg.get('space') != 'full' or cfg.get('pruning') != 'calibrated'
            or cfg.get(P.REPS_EXCLUDED_KEY)):
        raise ValueError('reduced search requires the standard pruned search')
    cutoff = validate_cutoff(settings.get('reduced_search_cutoff'))
    n = settings['n_outer_folds']
    return dict(cache=search_cache(settings, 'pruned'), cutoff=cutoff,
                n=n, folds=[0] if settings.get('paper3_smoke') else list(range(n)),
                datasets=row.get('datasets') or [row['dataset']])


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
        if search == P.REPS_EXCLUDED_SEARCH:
            why = excluded_search_hold(settings)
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
    return env


def prepare_cache(cache_dir, shared_cache):
    """Make the run's cache: an empty folder per FRESH_CACHE_ENTRIES name
    (created by the code when first written), a link for every other entry
    of the shared cache. Never removes or overwrites anything. Returns
    (linked, left_fresh)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    linked, fresh = [], []
    if not shared_cache:
        return linked, fresh
    shared = Path(shared_cache)
    if not shared.is_dir():
        raise SystemExit(f'shared cache {shared} is not a folder')
    if shared.resolve() == cache_dir.resolve():
        raise SystemExit('the run cache must not be the shared cache')
    for entry in sorted(shared.iterdir()):
        dest = cache_dir / entry.name
        if entry.name in FRESH_CACHE_ENTRIES:
            fresh.append(entry.name)
            continue
        low = entry.name.lower()
        if (low.startswith(NEVER_LINK_PREFIXES) or entry.name.endswith(NEVER_LINK_SUFFIXES)
                or entry.name in NEVER_LINK_NAMES):
            continue
        if dest.exists() or dest.is_symlink():
            continue
        dest.symlink_to(entry)
        linked.append(entry.name)
    return linked, fresh


class PapersLedger(L_mod.Ledger):
    def __init__(self, run_root):
        super().__init__(run_root)
        self.md = self.root / 'PAPERS.md'
        self._settings = None

    # ── settings and holds ────────────────────────────────────────────────

    def settings(self, reload=True):
        if reload or self._settings is None:
            self._settings = read_settings(self.root)
        return self._settings

    def hold_reason(self, row, stage):
        """Why this step of this dataset may not start now, or None."""
        st = self.settings(reload=False)
        name = stage['name']
        if row['kind'] == 'dataset' and row['dataset'] not in P.PAPER2_DATASETS:
            return 'prediction task outside the Papers run list'
        if name in (P.PRETRAINING_STEP, f'search_{P.REPS_EXCLUDED_SEARCH}') and (
                row['dataset'] not in P.PRETRAINING_DATASETS):
            return 'outside the pretraining prediction tasks'
        if row['dataset'] in (st.get('future_work') or []):
            return 'moved to future work (RUN_SETTINGS.json)'
        reps = self.stage_of(row, 'reps')
        if name != 'reps' and reps and reps['status'] == 'done_with_failures':
            return 'its representation files failed to build (see Failed units)'
        if name in P.GATED_STEPS and not (st.get('open') or {}).get(name):
            return f'step {name} is not open in RUN_SETTINGS.json'
        if name in (P.PRETRAINING_STEP, f'search_{P.REPS_EXCLUDED_SEARCH}'):
            why = excluded_search_hold(st)
            if why:
                return why
        if name in P.EXPERIMENT_STEPS and not st.get('experiments_search'):
            return 'experiments_search is not set in RUN_SETTINGS.json'
        if name in P.EXPERIMENT_STEPS and st['experiments_search'] not in (
                'pruned', 'fast', 'full'):
            return 'experiments_search must name pruned, fast or full'
        if any(ds in (st.get('future_work') or []) for ds in row.get('datasets', ())):
            return 'a required prediction task is in future_work'
        if row['kind'] != 'dataset':
            if row['dataset'] in P.MOLECULEACE_CHECKS:
                for key, step in stage['after']:
                    if self.stage_of(self.row(key), step)['status'] != 'done':
                        return f'waiting for {key}'
            return None
        if name == P.NOISE_REST_STEP and not st['open'].get('paper3'):
            return 'paper3 is closed'
        if name != 'reps' and not P.models_recorded(row['dataset']):
            return 'models not recorded in decided_grid.json'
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
                if s['name'] in P.STEP_SEARCH and not self.searches_ready(row, s['name']):
                    continue
                units = _Base.runnable_units(self, row, s)
                if any(not self.unit_hold_reason(row, s, k) for k in units):
                    return True
        return False

    # ── what differs from the experiments' ledger ─────────────────────────

    def init(self, rows, settings, run_name=None, force=False, pointer=True):
        self.root.mkdir(parents=True, exist_ok=True)
        if self.path.exists() and not force:
            raise FileExistsError(f'{self.path} exists; use extend to add datasets')
        sp = self.root / SETTINGS_NAME
        if not sp.exists():
            sp.write_text(json.dumps(settings, indent=1) + '\n')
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
        pretraining reads search_reps_excluded whatever
        experiments_search says. With no step named, the search
        experiments_search names, as before."""
        chosen = P.STEP_SEARCH.get(stage_name)
        if chosen is None:
            chosen = self.settings(reload=False).get('experiments_search')
        if row['kind'] != 'dataset':
            return all(self.searches_ready(self.row(ds), stage_name) for ds in row['datasets'])
        s = self.stage_of(row, f'search_{chosen}') if chosen else None
        if s is None:
            return False
        st = self.settings(reload=False)
        folds = [0] if st.get('paper3_smoke') else range(st['n_outer_folds'])
        return all(s['units'].get(P.SEARCH_UNIT.format(fold=i), {}).get('status') == 'ok'
                   for i in folds)

    def checkpoint_ready(self):
        for ds in P.CHECKPOINT:
            row = self.state['rows'].get(ds)
            stage = self.stage_of(row, 'paper3') if row else None
            if not stage:
                return False
            for key in P._paper3_noise_units(ds, P.PAPER3_FULL_GRID_NOISE):
                unit = stage['units'].get(key, {})
                if unit.get('status') != 'ok' or not unit.get('verified_fold0'):
                    return False
        return True

    def claim(self, job, host, dataset=None, mem_gb=None, stage_name=None, only_unit=None):
        st = self.settings()
        # Once a job has exhausted all attempts, a dead worker must no longer
        # appear to be fitting forever. Keep the original attempt count.
        for name, row in self.state['rows'].items():
            for step in row['stages']:
                for key, work in step['units'].items():
                    if (work['status'] == 'running' and work['attempts'] >= L_mod.MAX_ATTEMPTS_STALE
                            and not L_mod.job_alive(work.get('job'), work.get('heartbeat'))):
                        self.finish_unit(name, step['name'], key, 'failed',
                                         error='worker ended before completion, attempts exhausted')
        if dataset:
            if not self.work_stage(self.row(dataset), mem_gb, stage_name, only_unit)[1]:
                return None
            return super().claim(job, host, dataset, mem_gb)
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
        """Steps a job may work in: reps first; the searches once reps is
        closed; paper2 and paper3 once the chosen search's folds are ok, and
        pretraining once search_reps_excluded's folds are ok
        (plan.STEP_SEARCH). A held step is left out (hold_reason)."""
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
            if s['name'] in P.STEP_SEARCH and not self.searches_ready(row, s['name']):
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
        self.settings()
        if stage['status'] in CLOSED or self.hold_reason(row, stage):
            return []
        # A worker naming a step bypasses open_stages. A worker naming a unit
        # must still meet the same prerequisites and memory requirement.
        reps = self.stage_of(row, 'reps')
        if stage['name'] != 'reps' and reps and reps['status'] != 'done':
            return []
        if stage['name'] in P.STEP_SEARCH and not self.searches_ready(row, stage['name']):
            return []
        units = super().runnable_units(row, stage, mem_gb)
        if only_unit:
            units = [only_unit] if only_unit in units else []
        units = [k for k in units if not self.unit_hold_reason(row, stage, k)]
        if stage['name'] == 'paper3' and row['dataset'] in P.CHECKPOINT:
            first = [k for k in units if self.unit_exp(k) in P.PAPER3_FULL_GRID_NOISE]
            return first or units
        return units

    def unit_hold_reason(self, row, stage, unit_key):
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
        options = self.settings(reload=False).get('paper3', {})
        if stage['name'] in ('paper3', P.NOISE_REST_STEP):
            if stage['name'] == P.NOISE_REST_STEP:
                first = self.stage_of(row, 'paper3')['units'].get(unit_key)
                if not first or first['status'] != 'ok':
                    return 'waiting for fold 0'
                if not self.checkpoint_ready():
                    return 'waiting for fold 0 on the representative prediction tasks'
            if unit_key.startswith('n44_variant_cleanups__'):
                key = 'n44__' + unit_key.split('__')[1]
                if stage['units'].get(key, {}).get('status') != 'ok':
                    return f'waiting for the standard cleanup run on {key}'
            required = {'hybrid_metric_scores': ('metric_folds', 'metric_repetitions'),
                        's05': ('s05_selection',), 's10': ('importance_exponent', 'weight_convention')}
            for key in required.get(unit_key, ()):
                value = options.get(key)
                if isinstance(value, dict):
                    value = value.get(row['dataset'])
                if value is None:
                    return f'paper3.{key} is unset'
            selection, choices = options.get('s05_selection'), options.get('s05_options')
            if isinstance(selection, dict):
                selection = selection.get(row['dataset'])
            if isinstance(choices, dict):
                choices = choices.get(row['dataset'])
            if unit_key == 's05' and selection == 'equal' and not choices:
                return 'paper3.s05_options is unset'
            if unit_key in P.CLIFF_EXPERIMENTS and not self._settings.get('paper3_smoke'):
                selected = options.get('cliff_experiments') or []
                if unit_key not in selected and not (unit_key == 'cliff_sets' and 'definition_agreement' in selected):
                    return 'not selected in paper3.cliff_experiments'
        if uses_reduced_search(stage['name'], unit_key):
            try:
                request = reduction_request(self._settings, row)
            except ValueError as exc:
                return str(exc)
            for ds in request['datasets']:
                step = self.stage_of(self.row(ds), 'search_pruned')
                if not step or any(step['units'].get(P.SEARCH_UNIT.format(fold=i), {}).get(
                        'status') != 'ok' for i in request['folds']):
                    return f'waiting for all standard pruned searches on {ds}'
        if stage['name'] == 'paper2':
            why = paper2.hold(self._settings, row, stage, unit_key)
            if why:
                return why
        if P.META_UNIT_RE.match(unit_key):
            return meta_learner_hold(self.settings(reload=False), row['dataset'])
        if stage['name'] == P.PRETRAINING_STEP:
            m = P.PRETRAINING_UNIT_RE.fullmatch(unit_key)
            if not m or m[1] not in P.PRETRAINING_OBJECTIVES:
                return 'earlier pretraining unit, use extend --all'
            return pretraining_inputs.hold(self._settings.get('pretraining') or {}, m[1])
        # By the unit's own name, not by its category: unit_category reads
        # the first letter for the older suites and raises on 'reps'.
        from experiments.cliffs.settings import read
        from experiments.cliffs.required import REQUIRED_SETTINGS
        need = REQUIRED_SETTINGS.get(unit_key.split('__', 1)[0], ())
        if unit_key in ('moleculeace_agreement', 'moleculeace_cliff_model'):
            need = ('moleculeace_models', 'coefficients')
        if unit_key == 'hybrid_metric_scores':
            need = ('coefficients',)
        if not need:
            return None
        cfg = read(options.get('cliff_settings'))
        if unit_key == 'cliff_aware_cleanup' and cfg.get('five_test_configurations'):
            if not self._settings.get('paper3_smoke'):
                return 'five_test_configurations is for checks only'
            if row['dataset'] not in ('herg_ki', 'qm9', 'logd'):
                return 'outside the five test configurations'
            need = ('coefficients',)
        missing = [n for n in need if cfg.get(n) is None]
        if missing:
            return (f'{", ".join(missing)} has no value in '
                    f'cliffs/CLIFF_SETTINGS.json')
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

    def validate_result(self, path, name, step, key, data):
        """Apply the same prediction task and fold checks at finish and on restart."""
        if not isinstance(data, dict):
            raise ValueError('Expected a result object')
        settings = self.settings(reload=False)
        if 'prediction_task' in data and data['prediction_task'] != name:
            raise ValueError(f'Expected prediction task {name}')
        if step == 'paper2':
            paper2.validate(data, name, key, settings)
        elif step == P.PRETRAINING_STEP:
            m = P.PRETRAINING_UNIT_RE.fullmatch(key)
            if not m or m[1] not in P.PRETRAINING_OBJECTIVES:
                raise ValueError(f'Unknown pretraining unit {key}')
            pretraining_inputs.validate_result(
                data, settings['pretraining'], name, m[1], int(m[2]), settings['n_outer_folds'])
        elif self.unit_exp(key) in P.PAPER3_FULL_GRID_NOISE:
            from experiments.papers.check_noise import validate_result
            folds = (P.NOISE_FIRST_FOLDS if step == 'paper3'
                     else P.noise_rest_folds(settings['n_outer_folds']))
            validate_result(path, name, key, folds, data)
        elif key in P.PAPER3_EXPERIMENTS['similarity'] or key in P.CLIFF_EXPERIMENTS:
            identity = data.get('prediction_task') or data.get('dataset') or (
                data.get('meta') or {}).get('dataset')
            if key == 's09' and name in (data.get('per_dataset') or {}):
                identity = identity or name
            if identity != name:
                raise ValueError(f'Expected prediction task {name}')
            if (data.get('meta') or {}).get('refused') or data.get('refused'):
                raise ValueError('Experiment refused the prediction task')

    def finish_unit(self, name, stage_name, unit_key, status, seconds=None,
                    rc=None, error=None, log=None):
        row = self.row(name)
        if status == 'ok' and stage_name in P.RESULT_STEPS:
            f = P.result_file(self.root, stage_name, name, unit_key)
            if f is None or not f.exists():
                status, error = 'failed', f'exited 0 but wrote no result file {f}'
            else:
                try:
                    if f.suffix == '.jsonl':
                        seen = set()
                        with f.open() as stream:
                            for line in stream:
                                if line.strip():
                                    score = json.loads(line)
                                    seen.add((score['dataset'], score['fold']))
                        settings = self.settings()
                        n = 1 if settings.get('paper3_smoke') else settings['paper3']['metric_folds']
                        missing = [(ds, i) for ds in row['datasets'] for i in range(n)
                                   if (ds, i) not in seen]
                        if missing:
                            raise ValueError(f'missing scores for {missing}')
                        d = {}
                    else:
                        d = json.loads(f.read_text())
                        self.validate_result(f, name, stage_name, unit_key, d)
                    if unit_key in P.MOLECULEACE_CHECKS:
                        if d.get('n_targets') != 30 or d.get('targets_that_failed'):
                            raise ValueError('Expected all 30 MoleculeACE datasets')
                        for target in d.get('per_target', []):
                            if target.get('refused'):
                                raise ValueError(str(target['refused']))
                            if unit_key == 'moleculeace_cliff_model' and target.get('errors'):
                                raise ValueError(str(target['errors']))
                            if unit_key == 'moleculeace_agreement':
                                folds = target.get('per_fold', [])
                                if [fold.get('fold') for fold in folds] != [0]:
                                    raise ValueError('Expected MoleculeACE fold 0')
                                if folds[0].get('hybrids_refused') or not any(
                                        r.startswith('hybrid') for r in folds[0].get('representations', [])):
                                    raise ValueError(f"Missing MoleculeACE hybrid for {target['target']}")
                    if unit_key == 'opig_moleculeace_cliff_check':
                        if d.get('n_targets') != 30 or d.get('targets_failed'):
                            raise ValueError('MoleculeACE needs 30 completed datasets')
                    if unit_key == 'opig_activity_cliff_qsar':
                        if not {'d2', 'fxa', 'mpro'}.issubset(d):
                            raise ValueError('Missing ChEMBL target')
                    if unit_key == 'cliff_sets' and not d.get('skipped'):
                        for suffix in ('molecule_flags', 'cliff_pairs'):
                            if not f.with_name(f'{name}__{suffix}.npz').is_file():
                                raise ValueError(f'Missing {suffix}')
                    rs = d.get('result_status')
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
        u.update(status=status, ended=now(), rc=rc, error=error)
        if stage_name == 'paper3' and self.unit_exp(unit_key) in P.PAPER3_FULL_GRID_NOISE:
            u['verified_fold0'] = status == 'ok'
        if seconds is not None:
            u['seconds'] = round(float(seconds), 1)
        if log:
            u['log'] = log
        self.event(what='finish', row=name, stage=stage_name, unit=unit_key,
                   status=status, seconds=u['seconds'], rc=rc)
        self.close_stage_if_done(name, stage)
        if (stage_name == 'paper3' and name in P.CHECKPOINT and not self.state.get('checkpoint')
                and not self.settings(reload=False).get('paper3_smoke') and self.checkpoint_ready()):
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
                for k, u in stage['units'].items():
                    if u['status'] in ('ok', 'skipped', 'running'):
                        continue
                    if k in P.COMPARISONS or k in P.CLIFF_EXPERIMENTS or k in P.MOLECULEACE_CHECKS:
                        continue
                    if self.unit_exp(k) in P.PAPER3_FULL_GRID_NOISE or k.startswith('n44_'):
                        # Only a current worker can verify the noise settings and fold selection.
                        continue
                    f = P.result_file(self.root, stage['name'], name, k)
                    if f is None or not f.exists():
                        continue
                    try:
                        d = json.loads(f.read_text())
                        self.validate_result(f, name, stage['name'], k, d)
                    except Exception:
                        continue
                    st = d.get('result_status')
                    if st is None and d.get('skipped'):
                        st = 'skipped'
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

    def extend(self, names):
        added = {}
        settings = self.settings()
        names = [n for n in names if not n.startswith(('opig:', 'cross:'))]
        for name in names:
            if name in self.state['rows']:
                fresh = P.build_row(name, settings=settings)
                row = self.state['rows'][name]
                row.update({k: fresh[k] for k in ('domain', 'task_type', 'papers')})
                n = 0
                for fs in fresh['stages']:
                    s = self.stage_of(row, fs['name'])
                    if s is None:
                        row['stages'].insert(
                            self._stage_position(row['stages'], fs['name']), fs)
                        n += len(fs['units'])
                        continue
                    if fs['name'] in ('paper3', P.NOISE_REST_STEP):
                        for k in list(s['units']):
                            if k not in fs['units'] and s['units'][k]['status'] != 'running':
                                row.setdefault('retired', {}).setdefault(fs['name'], {})[k] = s['units'].pop(k)
                    for k, u in fs['units'].items():
                        if k not in s['units']:
                            s['units'][k] = u
                            n += 1
                            if s['status'] in CLOSED:
                                s['status'], s['ended'] = 'running', None
                if n:
                    added[name] = f'{n} new unit(s)'
                continue
            self.state['rows'][name] = P.build_row(name, settings=settings)
            added[name] = 'new row'
        for key, row in P.comparison_rows(self.state['rows']):
            if key not in self.state['rows']:
                self.state['rows'][key] = row
                added[key] = 'new comparison'
        self.event(what='extend', added=added)
        return added


def make_smoke(source, root, datasets=None):
    st = read_settings(source)
    if root.exists():
        raise FileExistsError(root)
    chosen = st['experiments_search']
    if not chosen:
        raise ValueError('Set experiments_search in the source run')
    st.update(cache_dir=str(root / 'cache'), paper3_smoke=True)
    search = f'search_{chosen}'
    st['open'] = {k: k in (search, 'paper3') for k in P.GATED_STEPS}
    names = datasets or P.PAPER3_DATASETS
    rows = {ds: P.build_row(ds, settings=st) for ds in names}
    rows.update(P.comparison_rows(names))
    for row in rows.values():
        row['stages'] = [s for s in row['stages'] if s['name'] in ('reps', search, 'paper3')]
        for step in row['stages']:
            if step['name'] == search:
                step['units'] = {k: u for k, u in step['units'].items()
                                 if k == P.SEARCH_UNIT.format(fold=0)}
    if 'opig:opig_moleculeace_cliff_check' in rows:
        for exp in P.MOLECULEACE_CHECKS:
            dependency = ('opig:opig_moleculeace_cliff_check' if exp == 'build_moleculeace'
                          else 'cross:build_moleculeace')
            rows['cross:' + exp] = dict(
                kind='cross', dataset=exp, datasets=[], papers=[3], mem='small',
                priority=600, claim=None, stages=[P.OP._stage(
                    'paper3', [exp], after=[[dependency, 'paper3']])])
    for path in (st['cache_dir'], search_cache(st, chosen)):
        prepare_cache(path, st.get('shared_cache'))
    ledger = PapersLedger(root)
    ledger.init(rows, st, pointer=False)
    return ledger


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
    for k in ('running', 'failed'):
        if c[k]:
            cell += f', {c[k]} {k}'
    if secs:
        cell += f', {_h(secs)}'
    if hold and stage['status'] not in CLOSED:
        cell += ' (held)'
    return cell


def render_progress(state):
    """One plain-text table, one row per dataset: `ledger.py progress`. Each
    step is units finished / units planned; a skipped unit counts as finished
    and is also counted in its own column."""
    rows = state['rows']
    head = ['dataset'] + list(P.STEPS) + ['running', 'failed', 'skipped', 'hours']
    table = [head]
    for name in sorted(rows, key=lambda k: (rows[k]['priority'], k)):
        r = rows[name]
        cells, all_units = [], []
        for sn in P.STEPS:
            s = L_mod.Ledger.stage_of(r, sn)
            us = list(s['units'].values()) if s else []
            all_units += us
            cells.append(f"{sum(u['status'] in ('ok', 'skipped') for u in us)}/{len(us)}")
        count = Counter(u['status'] for u in all_units)
        secs = sum(u.get('seconds') or 0 for u in all_units)
        table.append([name] + cells + [str(count['running']), str(count['failed']),
                                       str(count['skipped']), f'{secs / 3600:.1f}'])
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    return '\n'.join('  '.join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in table)


def render_md(state, L=None):
    rows = state['rows']
    try:
        st = L.settings() if L else None
    except Exception:
        st = None
    out = [f"# Papers 2 and 3 ledger: {state['run']}", '',
           f"Root `{state['root']}`. Created {state['created']}. Rewritten after every change. "
           'Runbook: `tests/slurm_scripts/runbook/PAPERS.md`.', '']
    if state.get('checkpoint'):
        out += ['Fold 0 is ready for the noise grid cuts.', '']
    if st:
        opened = ', '.join(k for k, v in (st.get('open') or {}).items() if v) or 'none'
        out += [f"Settings (`{SETTINGS_NAME}`): augmentation {', '.join(st.get('aug_conditions') or [])}, "
                f"{st.get('n_outer_folds')} outer folds. Steps open: {opened}. "
                f"Search the experiments read: {st.get('experiments_search') or 'not chosen'}. "
                f"Future work: {', '.join(st.get('future_work') or []) or 'none'}.", '']
    out += ['One row is one dataset. A cell is units finished out of units planned, then '
            'the hours they took. "held" means the step may not start yet; the reason '
            'is in the last column.', '',
            '| dataset | papers | ' + ' | '.join(P.STEPS) + ' | held by job | why held |',
            '|---|---|' + '---|' * len(P.STEPS) + '---|---|']
    order = sorted(rows, key=lambda k: (rows[k]['priority'], k))
    for name in order:
        r = rows[name]
        cells, whys = [], []
        for sn in P.STEPS:
            s = L_mod.Ledger.stage_of(r, sn)
            if s is None:       # a run started before this step existed: extend --all
                cells.append('–')
                continue
            why = L.hold_reason(r, s) if (L and st) else None
            if why and s['status'] not in CLOSED and s['units']:
                whys.append(f"{s['name']}: {why}")
            cells.append(_cell(s, why))
        c = r['claim']
        held = c['job'].split(':')[1] if c and ':' in c['job'] else (c['job'] if c else '')
        gated = [w.split(': ', 1)[0] for w in whys if 'not open' in w]
        other = sorted(set(w.split(': ', 1)[1] for w in whys if 'not open' not in w))
        why = '; '.join(([f"not open: {', '.join(gated)}"] if gated else []) + other)
        papers = ', '.join(str(x) for x in r.get('papers', []))
        out.append(f"| {name} | {papers} | {' | '.join(cells)} | {held} | {why} |")
    out.append('')
    failed = [(n, s['name'], k, u) for n in order for s in rows[n]['stages']
              for k, u in s['units'].items() if u['status'] == 'failed']
    if failed:
        out += ['## Failed units', '',
                'A unit that exited non-zero runs once more; then it stays failed until '
                '`ledger.py reset DATASET UNIT`.', '',
                '| dataset | step | unit | attempts | exit | job | first error line | log |',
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
    p = sub.add_parser('extend', help='add datasets, or new units and steps to existing ones; '
                                      'changes no setting and no finished unit')
    p.add_argument('--datasets', nargs='+', default=None)
    p.add_argument('--all', action='store_true', help='every dataset already in the run')
    sub.add_parser('replan', help='rebuild rows and settings from the current code; no worker may be running')
    sub.add_parser('progress')
    sub.add_parser('status')
    sub.add_parser('settings')
    p = sub.add_parser('show')
    p.add_argument('dataset')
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

    if a.cmd == 'smoke':
        if not a.run:
            sys.exit('smoke requires a new --run directory')
        make_smoke(resolve_run(a.source), resolve_run(a.run))
        return
    if a.cmd == 'init':
        if not a.run:
            sys.exit('init needs --run PATH')
        root = resolve_run(a.run)
        cache = Path(a.cache_dir) if a.cache_dir else root / 'cache'
        settings = default_settings(cache, a.shared_cache)
        linked, fresh = prepare_cache(cache, a.shared_cache)
        for t in P.SEARCHES:
            prepare_cache(search_cache(settings, t), a.shared_cache)
        rows = P.build_rows(a.datasets)
        L = PapersLedger(root)
        L.init(rows, settings, force=a.force, pointer=not a.no_pointer)
        print(f'papers run {root}: {len(rows)} dataset(s)')
        print(f'cache {cache}: {len(linked)} entries linked from {a.shared_cache}; '
              f'starting empty: {", ".join(fresh) or "none"}')
        print(f'settings {root / SETTINGS_NAME}: no step past reps is open until you set it')
        print(f'CURRENT_PAPERS -> {root}' if not a.no_pointer else
              f'CURRENT_PAPERS left alone: name this run with --run {root}')
        return

    root = resolve_run(a.run)
    if root is None:
        sys.exit('no papers run: pass --run, set KIRBY_PAPERS_RUN, or run init')
    L = PapersLedger(root)
    if a.cmd == 'progress':
        L.load()
        print(render_progress(L.state))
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
        L.load()
        r = L.row(a.dataset)
        for s in r['stages']:
            why = L.hold_reason(r, s)
            print(f"== {s['name']}: {s['status']}" + (f'  (held: {why})' if why else ''))
            for k, u in s['units'].items():
                extra = f" {u['error'][:120]}" if u.get('error') else ''
                print(f"   {k:32s} {u['status']:8s} att {u['attempts']} {_h(u.get('seconds'))}{extra}")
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
        if L.settings().get('paper3_smoke'):
            sys.exit('A fold 0 smoke run cannot be extended into a full run')
        if not a.datasets and not a.all:
            sys.exit('extend needs --datasets NAME ... or --all')
        with L.locked():
            names = a.datasets or list(L.state['rows'])
            print(f'added: {L.extend(names) or "nothing"}')
        wrote = backfill_settings(root)
        print(f'{SETTINGS_NAME}: ' + (f'added {", ".join(wrote)} (every value '
              'the new blocks need from you is null)' if wrote
              else 'already holds every block this plan needs'))
        (root / P.META_DIR).mkdir(exist_ok=True)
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
