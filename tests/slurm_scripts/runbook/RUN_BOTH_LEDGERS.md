# Running both ledgers: copy and paste

There are two ledgers, and each has its own jobs, progress table and run folder:

- **Screening sweep (`screen/`)**: scores each candidate dataset's views under its models. Its jobs are named `ks`.
- The **Papers 2 and 3 ledger** builds representations and runs searches, comparisons and experiments. Papers job names start with `kp`.

Every job or interactive session does the same thing: it takes the next dataset with work,
runs its units one at a time and records each one in the ledger. Queued jobs and interactive
sessions can run at once without repeating work. If one dies, its unfinished unit runs again
in the next job or session that takes that dataset.

## Check the server copy and saved results

Run these read-only commands on the login node before changing the checkout.
An older copy of the cliff progress script rejected `--pairs-only`.
The first block checks support before requesting a report.

```bash
cd /data/stat-ecr/scat9264/KIRBy
git rev-parse --short HEAD
df -h /data/stat-ecr
quota -s
ls -lh /data/stat-ecr/scat9264/results/cliff_pair_sweep | head -15
ls -lh /data/stat-ecr/scat9264/grid_out/grid_per_time_step_scores | head -25
if python3 tests/experiments/cliffs/cliff_run_progress.py --help | grep -q -- '--pairs-only'
then
    python3 tests/experiments/cliffs/cliff_run_progress.py --pairs-only --root /data/stat-ecr/scat9264/results
fi
squeue -M arc,htc -u "$USER" -o '%i %j %P %T %M %l %R'
```

Read any finished results before starting new work.
The new commands require the corresponding files on the server.
Local uncommitted changes do not transfer through Git.

## Every login
Use the current checkout and load the Python environment.
`KIRBY_SKIP_INSTALLS=1` stops `setup.sh` installing packages.
```
cd /data/stat-ecr/scat9264/KIRBy
git pull
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
```

Check the current settings and saved scores before running isolated worker tests.
The audit reports failed units even when the saved files for completed units pass verification.
Keep every search database, including databases with an older set of fields.
If the audit reports a missing `input_kind`, check compatibility before running a worker against the existing database.

```bash
python3 tests/experiments/papers/ledger.py settings
python3 tests/experiments/papers/ledger.py audit --verify
```

After all 195 standard pruned folds finish, use the [ARC reduced search check](PAPERS.md#verify-the-reduced-search-on-arc).
The check uses the approved conditional expansion up to 3 configurations.

## Check the queues

Use the login node for the read-only checks.
The first command compares start times and lists waiting jobs by partition.
The second estimates remaining work by step.
The third checks current node capacity for 8 CPUs and 64 GB.

```bash
python3 tests/slurm_scripts/queue_ledgers.py check
python3 tests/slurm_scripts/queue_ledgers.py estimate
bash tests/slurm_scripts/where_to_submit.sh --fits 8 64G
```

Wait for the [worker checks](#check-the-ledger-and-worker-before-submission) and Adelaide’s approval before any submission.
Check the starts again immediately before submission.
The shared worker takes runnable work from both ledgers.
CPU workers use ARC by default.
The queue picks the longest eligible wall within 6 hours of the earliest estimated start on ARC.
The HTC CPU times provide a comparison.
Missing ARC start estimates stop automatic CPU submissions.
A job killed at the wall uses one of the unit’s 4 attempts.

Use `--dry-run` to inspect a proposed submission.
Replace `COUNT` with the requested number of jobs.

```bash
python3 tests/slurm_scripts/queue_ledgers.py submit COUNT --dry-run
```

For Papers jobs alone, use the option below after the server checks.
The submission records the selected Papers run folder for each worker.
Name the new run explicitly while `CURRENT_PAPERS` points to November.
The short check groups jobs by their existing billing account, partition, state and reason.
Slurm still selects the default account for new jobs.
Check the folder in the preview against the intended live run before submitting.
The estimate uses successful comparison times from the same prediction task and model.
Unmeasured units contribute no hours to the estimate.
The Papers worker keeps a 20% margin on the longest matching successful time for the prediction task.
The submission preview lists how many eligible units fit each proposed wall and how many have no matching time.
An unknown time cannot establish whether a unit will finish before the wall.
For a unit still marked running, the preview requires a matching Slurm timeout with fewer than 4 attempts.
The worker checks job status again before claiming a unit.
The preview leaves all claims and attempts intact.
The earlier full searches stay closed.

The preview matches each short wall to a separate eligible unit.
When too few units fit the short wall, the remaining jobs need a longer wall with a verified start.
The same cluster can supply both walls.
Insufficient verified walls stop the submission before the first job.
An explicit request exceeding the number of eligible units still produces a warning.
The extra jobs need a wall covering the longest measured requirement among the eligible units.
These checks leave prediction task priorities unchanged.

```bash
python3 tests/slurm_scripts/queue_ledgers.py check --summary --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}"
python3 tests/slurm_scripts/queue_ledgers.py submit COUNT --papers-only --run "$NEW_RUN" --dry-run
```

### Choose workers for the first view builds

Use a new run with private representation and search caches.
Keep the November run and `CURRENT_PAPERS` unchanged.
On an allocated CPU, check the older antibody, Caco-2, LogD and hERG Ki views before reserving GPU jobs.
Both optional checks read cached inputs and save the evidence for scheduling in each applicable private folder.
The molecular check uses the existing CSV files without downloading replacements.
Omit `--record` for a read-only check.

```bash
timeout 180s python3 -Bu tests/experiments/papers/check_antibody_views.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" --record
timeout 180s python3 -Bu tests/experiments/papers/check_molecular_views.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" --record
```

The queue checks the ordered survey again when a GPU job starts.
The worker still checks sample order and feature values before reuse.
Run both queue checks from the repository after setup.

```bash
python3 tests/slurm_scripts/queue_ledgers.py check --summary --views --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}"
python3 tests/slurm_scripts/queue_ledgers.py check --summary --gpu --run "$NEW_RUN"
```

Every available build has a CPU path.
The GPU count is a subset of the CPU count.
The GPU list includes missing views and confirmed private rebuilds whose builders explicitly select CUDA.
Checking cached values uses a CPU.
An earlier file may still need a fresh calculation after the ordered input check.

For a GPU batch, use the measured HTC wall and preview the GPU jobs first.
For a CPU batch, use the measured ARC wall.
The following examples only print proposed commands.

```bash
python3 tests/slurm_scripts/queue_ledgers.py submit "${GPU_JOBS:?Set the number of GPU jobs}" --papers-only --run "${NEW_RUN:?Set the new run}" --step reps --gpu --time "${HTC_WALL:?Set the measured HTC wall}" --dry-run
python3 tests/slurm_scripts/queue_ledgers.py submit "${CPU_JOBS:?Set the number of CPU jobs}" --papers-only --run "${NEW_RUN:?Set the new run}" --step reps --time "${ARC_WALL:?Set the measured ARC wall}" --dry-run
```

Previews reserve no work.
After the server checks pass, use the printed command ending in `--preview-id` and the preview's ID.
If a repeated count would select different tasks, the ID prevents the submission.
The queue also verifies the wall, partition and view requests again.
Repeat the first check after each batch before choosing the next job count.
Each job requests a single first build in the existing priority order.
The queue checks both clusters for waiting builds for the same run and prediction task.
The worker rechecks the requested views and prior attempts under the ledger lock.
The first build command never retries a failed unit.
Use the run's `logs/` folder to check failures.

An isolated GPU check uses `queue_ledgers.py smoke` with `--step reps --unit reps --gpu`.
Use the existing CPU checks for cached views, searches and scoring.
The GPU worker leaves search units for ARC even when a DNN can run on CUDA.
Retries of interrupted builds also stay on CPU.

For general Papers batches, new job names use `kpw_`, a run identifier and the requested wall in seconds.
Each waiting ARC worker counts against one eligible unit when choosing walls for another batch.
Earlier jobs named `kp` have no run identifier.
The calculation excludes held jobs and workers on other runs.
These estimates do not assign tasks or change the priority order.
The worker checks the saved order and remaining wall when claiming a unit.

`--long` compares 47 hours and 59 minutes on medium and long.
The standard requests use 8 CPUs and 64 GB.
Check disk capacity separately for pretraining.

## Old held jobs
Jobs named `x_*`, `opig_*` or `pc_*` now run the same two ledgers as a `kl` job, with their
queue position kept. They never write to the old experiments' run. Release 5:
```
python3 tests/slurm_scripts/queue_ledgers.py release 5
```
Or all of them:
```
python3 tests/slurm_scripts/queue_ledgers.py release all
```
This also lowers each job from 128G to 64G, and removes any wait on its twin job. Where Slurm
refuses a change, the line says FAILED and the job keeps its old setting.

## Memory actually used
Peak memory of finished jobs on both clusters. `MaxRSS` is on the `.batch` lines.
```
sacct --clusters=arc,htc -u $USER -S 2026-11-01 -o JobID%20,JobName%20,ReqMem,MaxRSS,Elapsed,State%15 | grep -E "batch|JobID"
```

## Track queued jobs
All your jobs on both clusters. In the `ST` column, `R` is running and `PD` is waiting.
```
squeue --clusters=all -u $USER -o "%.12i %.9P %.16j %.2t %.10M %.10l %.5C %.6m %R"
```
How many jobs of each name are running and waiting:
```
squeue --clusters=all -u $USER -h -o "%j %t" | grep -E "^(k[spl]|x_|opig_|pc_)" | sort | uniq -c
```
When Slurm estimates waiting jobs will start:
```
squeue --clusters=all -u $USER --start
```
One job's output. Replace JOBID with the number from `squeue`.
```
tail -30 logs/ledger_workers/kl_JOBID.out
```
For an old-named job, this prints where its output goes:
```
scontrol -M arc show job JOBID | grep StdOut
```

## Progress
One row per dataset. Each step shows units finished out of units planned. `hours` adds up the
recorded time of that dataset's units. A unit from a dead job still counts as `running` until
another job picks it up.

Screening sweep:
```
python tests/experiments/screen/ledger.py progress
```
Papers 2 and 3:
```
python tests/experiments/papers/ledger.py progress
```
The longer version, with each failed unit's error and log. For Papers 2 and 3 it also says why
a step is held. Screening sweep:
```
python tests/experiments/screen/ledger.py status
```
Papers 2 and 3:
```
python tests/experiments/papers/ledger.py status
python tests/experiments/papers/ledger.py audit --verify
python tests/experiments/papers/ledger.py search-report
```

Use `search-report qm9` to see all budgets and the unpruned comparisons for QM9 HLG.
Read [the comparison instructions](PAPERS.md#verify-the-best-budget-per-model) before comparing times.

## Interactive session

Check the requested CPU session from the login node.

```bash
bash tests/slurm_scripts/where_to_submit.sh --interactive 8 64G 04:00:00
```

For a GPU session, check the same request with 1 GPU on htc.

```bash
python3 tests/slurm_scripts/queue_ledgers.py check --gpu --interactive --cpus 8 --mem 64G --time 04:00:00
```

Use the single session command printed after a verified start estimate.
Wait for the shell prompt.
For a check before submission, load the environment and use the isolated commands below.
The following worker commands are for approved live work.

At the new prompt, for the screening sweep. The third line loads the file of interpreter paths, if the run has one.
```
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
[ -f tests/results/SCREEN_ENV ] && . tests/results/SCREEN_ENV
python tests/experiments/screen/worker.py
```
Or for Papers 2 and 3:
```
cd /data/stat-ecr/scat9264/KIRBy
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
python tests/experiments/papers/worker.py
```
To stay on one dataset, add `--dataset NAME` to the worker line.

Use a batch partition for long worker sessions.
Check the partition and wall against the latest estimates.

## Check the ledger and worker before submission

Use the [server environment](SERVER_ENVIRONMENT.md) to choose the session from fresh start estimates.
The following commands run inside the session after setup.
The screening sweep still uses `CURRENT_SCREEN`.

```bash
python tests/slurm_scripts/see_every_kind.py screen
```

Papers checks require an isolated folder.
The source ledger supplies the settings and open steps.
Check the copy for missing settings before the worker runs.
An older source may lack `full_check` or the pretraining search.
Every search starts with an empty results database.
The commands leave `CURRENT_PAPERS`, the source settings and completed searches unchanged.

```bash
SOURCE=$(cat tests/results/CURRENT_PAPERS)
SMOKE=/data/stat-ecr/scat9264/papers/worker_smoke_$(date +%Y%m%d_%H%M%S)
python tests/experiments/papers/ledger.py worker-smoke --source "$SOURCE" --run "$SMOKE"
python tests/experiments/papers/ledger.py audit --run "$SMOKE"
```

### Search checks from the November run

The November settings predate the comparison at the best budget and the pretraining search.
Use a fresh folder for each check below.
`--check-searches` opens only the named searches in the copy.
The comparison also opens the standard pruned search in the copy.
The original settings, search results and current run stay unchanged.

For example, the Caco-2 check uses all budgets and outer folds in the plan.
Read each report before starting the next command.

```bash
SOURCE=/data/stat-ecr/scat9264/papers/run_2026_11_03
COMPARE=/data/stat-ecr/scat9264/papers/check_caco2_$(date +%Y%m%d_%H%M%S)
python tests/experiments/papers/ledger.py worker-smoke --source "$SOURCE" --run "$COMPARE" --datasets caco2 --check-searches full_check search_fast
python tests/experiments/papers/ledger.py audit --run "$COMPARE"
python tests/slurm_scripts/see_every_kind.py reps --run "$COMPARE" --dataset caco2
python tests/slurm_scripts/see_every_kind.py searches --search pruned --run "$COMPARE" --dataset caco2 --unit search_f0
```

Only a finished pruned fold can supply the best budget for each model.
If fold 0 finishes, check both Caco-2 comparisons on fold 0.

```bash
python tests/slurm_scripts/see_every_kind.py full_check --run "$COMPARE" --dataset caco2 --unit full__dnn__f0
python tests/slurm_scripts/see_every_kind.py full_check --run "$COMPARE" --dataset caco2 --unit full__svm__f0
python tests/experiments/papers/ledger.py search-report caco2 --run "$COMPARE"
```

The fast search has no dependency on the pruned fold.

```bash
python tests/slurm_scripts/see_every_kind.py searches --search fast --run "$COMPARE" --dataset caco2 --unit search_f0
```

The pretraining search normally waits behind other runnable searches.
Use a separate folder to test the search with exclusions.

```bash
EXCLUDED=/data/stat-ecr/scat9264/papers/check_exclusions_$(date +%Y%m%d_%H%M%S)
python tests/experiments/papers/ledger.py worker-smoke --source "$SOURCE" --run "$EXCLUDED" --datasets caco2 --check-searches search_reps_excluded
python tests/slurm_scripts/see_every_kind.py reps --run "$EXCLUDED" --dataset caco2
python tests/slurm_scripts/see_every_kind.py searches --search reps_excluded --run "$EXCLUDED" --dataset caco2 --unit search_f0
```

### Batch check of one worker unit

Use a fresh isolated folder for a batch check of representations.
If the interactive check already verified the representations, keep the existing folder and proceed to the search check below.
The following commands preview one check on the batch partitions without submitting a job.
The second command also verifies eligibility and the exact batch script.
The 600 seconds apply to the worker check only.
The preliminary batch wall includes a further 300 seconds for setup and verification.

```bash
SOURCE=/data/stat-ecr/scat9264/papers/run_2026_11_03
COMPARE=/data/stat-ecr/scat9264/papers/batch_caco2_$(date +%Y%m%d_%H%M%S)
python3 tests/experiments/papers/ledger.py worker-smoke --source "$SOURCE" --run "$COMPARE" --datasets caco2 --check-searches full_check search_fast
python3 tests/slurm_scripts/queue_ledgers.py check
python3 tests/slurm_scripts/queue_ledgers.py smoke --run "${COMPARE:?Set COMPARE to the isolated run}" --dataset caco2 --step reps --unit reps --timeout 600
```

The command selects the earliest verified start with enough time for the check.
Use `--time HH:MM:SS` to check a specific wall.
The check rejects live ledgers, existing attempts and claimed tasks.
Only one check for a prediction task in the same run may wait in the queue.
The [batch script](../papers_smoke.sh) runs [the same check](../see_every_kind.py) as an interactive session.

After reviewing the preview, add `--submit` to the same check.
The command checks starts, memory and prerequisites again.
The normal Slurm output is `slurm-<jobid>.out` in the repository.
Check the saved result and both logs before another request.

```bash
python3 tests/experiments/papers/ledger.py --run "${COMPARE:?Set COMPARE to the isolated run}" audit --representations
tail -n 25 "$COMPARE/logs/caco2__reps__reps.log"
tail -n 25 "$COMPARE/logs/see_every_kind/caco2__reps__reps.log"
```

Use `--step search_pruned --unit search_f0` for the main search after the representation check finishes.
Allow time for all models and budgets.
The worker timeout stops the check and costs an attempt in the isolated run.
A timed-out search cannot release the comparison.
Read the log before any retry.
The earlier comparison instructions give the two model names for Caco-2.

### Checks from a run with the required steps open

Run the required checks separately.
Read the report and unit logs after each command.
The default Papers check allows 10 minutes per unit and runs one prediction task at a time.

```bash
python tests/slurm_scripts/see_every_kind.py reps --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py searches --search pruned --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py searches --search fast --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py full_check --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py searches --search reps_excluded --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py paper2 --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py pretraining --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py paper3 --run "$SMOKE"
python tests/experiments/papers/ledger.py audit --verify --run "$SMOKE"
```

Use `--dataset NAME` for one prediction task and `--unit NAME` for one planned unit.
Only `searches` takes `--search`.
Each `full_check` needs a completed standard pruned fold in the same isolated folder.
The comparison unit name includes the model and the outer fold.
If the pruned search times out, the dependent comparison remains untested.
Inspect the unit log before allocating more time.
For example, the Caco-2 comparison uses this log for the first pruned fold.

```bash
tail -n 60 "$COMPARE/logs/caco2__search_pruned__search_f0.log"
```

The crash check reports a previous timeout again without starting another attempt.
If the time limit was the only problem, use the same isolated folder to retain the cached work.
Check the [available walls and start estimates](SERVER_ENVIRONMENT.md#checking-partitions-and-start-times) before requesting a longer session.
Use `--retry-timeout` only after reading the search log.
The retry requires an isolated worker check, a previous timeout and a remaining attempt.
The retry preserves the earlier attempts and uses the same search cache.
The following command needs an allocated session with enough remaining time for the fold.
Set `COMPARE` to the original isolated folder again if the session changed.
Set `RETRY_SECONDS` to the worker time limit in seconds after checking the measured fold times.

```bash
python3 tests/slurm_scripts/see_every_kind.py searches --search pruned --run "${COMPARE:?Set COMPARE to the isolated folder}" --dataset caco2 --unit search_f0 --retry-timeout --unit-timeout "${RETRY_SECONDS:?Set the retry time limit in seconds}"
```

Use a batch job for a retry longer than the available session.
A failed search has 2 attempts in total.
A Slurm wall timeout uses the separate limit of 4 attempts.
The command below previews a retry after checking both queues.
Set `RETRY_SECONDS` from the measured fold times.

```bash
python3 tests/slurm_scripts/queue_ledgers.py check --summary
python3 tests/slurm_scripts/queue_ledgers.py smoke --run "${COMPARE:?Set COMPARE to the isolated folder}" --dataset caco2 --step search_pruned --unit search_f0 --retry-timeout --timeout "${RETRY_SECONDS:?Set the retry time limit in seconds}"
```

Read the wall and estimated start before adding `--submit` to the second command.
The retry requires the original unit log to end with the recorded worker timeout.
A program exit with code 124 alone cannot authorize the retry.
The worker checks the failed attempt and saved search inputs again before starting.
A changed log, claim, setting or search record stops the retry.
Use a fresh isolated folder for checks predating the saved view order and distance metric.
Keep the original folder unchanged.

Paper 2 checks include the meta-learner.
Paper 3 checks include comparisons.
A separate `ledger.py smoke --source "$SOURCE" --run "$NEW_FOLDER"` creates the Paper 3 fold 0 checks in a new folder.
The separate `submit --paper3-smoke` option checks the isolated plan and cache before probing the queue.
The worker repeats the check on allocation.
The check accepts only representation building, fold 0 of the selected search and the planned Paper 3 checks.
Use `queue_ledgers.py smoke` for a single named search check.

Only `FINISHED` passes.
A timeout uses an attempt in the isolated ledger.
The report stays in `$SMOKE/seen_<command>.jsonl`.
Unit logs appear under `$SMOKE/logs/` and worker logs under `$SMOKE/logs/see_every_kind/`.
Repeating a command checks completed outputs again.
Each failed check keeps the failure and log until the cause has been addressed.

## Papers 2 and 3 only: open the next steps
Representation builds always run. Every later step is closed until you open it, and a closed
step never starts. A queued job ends when nothing is left that it may run, so open a step before
queueing jobs for it. Opening a step does not need a restart: running jobs see it at their next claim.

Open each search only after the corresponding checks pass.
Each prediction task still waits for successful representation builds.
Use this block only on the verified live plan with all the listed steps.
The historical `search_full` step stays closed to new claims regardless of the earlier setting.
The `full_check` step compares one budget per model and fold.
The separate search for pretraining covers all budgets with 3 representations excluded.

Preview the initial searches in the new run. The preview changes no files.

```bash
python3 tests/experiments/papers/search_start.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}"
```

The preview names the prediction tasks still waiting for settings.
View builds stay available on those tasks.
The ledger and worker both check `open_search_tasks` before the standard searches.
The task list leaves isolated checks and the separate pretraining search unchanged.

After both server checks pass, open only the standard pruned search and the full comparison.
If only the pruned search has passed, use `--steps search_pruned` on the same command.

```bash
python3 tests/experiments/papers/search_start.py --run "${NEW_RUN:?Set NEW_RUN first}" --steps search_pruned full_check --apply
```

The command preserves other switches and submits no jobs.
Repeat the preview after adding prediction tasks or recording choices.
Use the matching `--apply` command to include newly eligible tasks.
Check current queue times before each submission.

The chosen search for Paper 2 and Paper 3 is `pruned`.
Check all settings and the server smoke results before opening Paper 2.
Each prediction task waits for all 5 pruned search folds.

```
python - "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" <<'EOF'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]).resolve() / 'RUN_SETTINGS.json'
if p.parent.name == 'run_2026_11_03' or p.is_symlink():
    raise SystemExit('Use the new Papers run and its own settings')
s = json.loads(p.read_text())
s['experiments_search'] = 'pruned'
s['open'].update(paper2=True)
p.write_text(json.dumps(s, indent=1))
print(s['experiments_search'], s['open'])
EOF
```

For the meta-learner, first read each c02 score and the hours per prediction task.

```bash
python tests/experiments/papers/meta_learner_summary.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" --c02
```

Adelaide chooses the prediction tasks and meta-learners.
Check both `meta_learner.datasets` and `paper2.meta_learners` in the settings.
Preserve earlier selections when adding a prediction task.
See [the meta-learner settings](PAPERS.md#meta-learner-over-models-with-their-own-hybrids).

Open Paper 3. It also needs `experiments_search` set, as in the Paper 2 block above. Each
dataset's experiments then wait for that search's folds on that dataset. Some activity-cliff units
also wait until the settings they need have a value in `tests/experiments/cliffs/CLIFF_SETTINGS.json`.
```
python - "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" <<'EOF'
import json, pathlib, sys
p = pathlib.Path(sys.argv[1]).resolve() / 'RUN_SETTINGS.json'
if p.parent.name == 'run_2026_11_03' or p.is_symlink():
    raise SystemExit('Use the new Papers run and its own settings')
s = json.loads(p.read_text())
s['open'].update(paper3=True)
p.write_text(json.dumps(s, indent=1))
print(s['experiments_search'], s['open'])
EOF
```

## When a unit failed
A unit that fails runs once more by itself, then stays failed. A unit whose job died (wall time,
memory) runs again, and resumes from its checkpoint where it has one. For Papers 2 and 3, `<run>/PAPERS.md` has a
"Failed units" table: attempts, exit code, job, first error line and log. Read its error in `status`. Once
the code is fixed and pulled, clear the unit's record so the next job runs it. Replace DATASET
and UNIT with the names `status` shows. Screening sweep:
```
python tests/experiments/screen/ledger.py reset DATASET UNIT
```
Papers 2 and 3:
```
python tests/experiments/papers/ledger.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" reset DATASET UNIT --stage STEP
```
Always name the step for a unit shared by several steps.
Naming a unit in the worker preserves earlier attempts.
The ledger refuses an ambiguous reset or a reset of a running unit.

## Pretraining

Each of the 11 prediction tasks has 4 objectives and 5 outer folds.
All 220 units wait for the corresponding search without the 3 excluded representations.
The [Papers runbook](PAPERS.md) lists both molecule lists, losses, scaling and further training.
The old `objective` and `molecule_list` fields cannot release the units.

## Additional Papers commands

The November run remains available for inspection.
Use the [November checks](PAPERS.md#check-the-november-run) before creating the new run.
The following command creates an independent run with the settings closed and leaves the current run unchanged.
The new run reuses [verified views](PAPERS.md#the-caches) and starts with empty search caches.

```
NEW_RUN=/data/stat-ecr/scat9264/papers/run_$(date +%Y%m%d_%H%M%S)
python tests/experiments/papers/ledger.py init --run "$NEW_RUN" --shared-cache /data/stat-ecr/scat9264/.cache/kirby --no-pointer
```
The following commands inspect the new run.
```
python tests/experiments/papers/ledger.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" show herg_ki
python tests/experiments/papers/ledger.py --run "$NEW_RUN" settings
python tests/experiments/papers/worker.py --run "$NEW_RUN" --dry-run
```
For a Papers-only submission, check the proposed cluster, partition and wall with `queue_ledgers.py check`.
`DRY=1` before `bash tests/slurm_scripts/submit_papers_workers.sh` prints the commands without submitting.
The script accepts a job count, worker arguments and then Slurm arguments after `--`.
HTC jobs exclude `htc-g011`. ARC jobs omit the HTC node name.

Use `queue_ledgers.py submit` with `--papers-only --run "$NEW_RUN" --step reps` and the measured wall for first builds.
Add `--gpu` for missing neural views on HTC.
The separate launcher accepts one GPU job per named prediction task.
The launcher checks both clusters for existing jobs and checks the view files again after the start estimate.
The ledger supplies the job name for the reservation.
Arrays and custom job names cannot identify one reserved build.
The separate launcher's `DRY=1` command shows the resource request without reading the ledger.
Only a real request through the separate launcher assigns the reservation name.

For one unit, name the prediction task, step and unit inside the session.
The same prerequisites apply to every worker.

```bash
python tests/experiments/papers/worker.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" --dataset logd --stage search_pruned --unit search_f0
```
Free a dataset a dead job still holds. Mark units ok from result files written outside the
ledger. Add a dataset once its loader and `DATASET_REPS` entry exist:
```
python tests/experiments/papers/ledger.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" release-claim herg_ki
python tests/experiments/papers/ledger.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" sync
python tests/experiments/papers/ledger.py --run "${NEW_RUN:?Set NEW_RUN to the new Papers folder}" extend --datasets NAME
```
