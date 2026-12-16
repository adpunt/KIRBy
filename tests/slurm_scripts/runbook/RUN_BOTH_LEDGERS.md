# Running both ledgers: copy and paste

There are two ledgers, and each has its own jobs, progress table and run folder:

- **Screening sweep (`screen/`)**: scores each candidate dataset's views under its models. Its jobs are named `ks`.
- **Papers 2 and 3 (`papers/`)**: builds representations, runs the four searches, then runs the experiments. Its jobs are named `kp`.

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
The submit command divides jobs between clusters with verified start estimates.
Each cluster gets the longest eligible wall within 6 hours of the earliest estimated start.
A job killed at the wall uses one of the unit’s 4 attempts.

Use `--dry-run` to inspect a proposed submission.
Replace `COUNT` with the requested number of jobs.

```bash
python3 tests/slurm_scripts/queue_ledgers.py submit COUNT --dry-run
```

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
```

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
Every search starts with an empty results database.
The commands leave `CURRENT_PAPERS`, the source settings and completed searches unchanged.

```bash
SOURCE=$(cat tests/results/CURRENT_PAPERS)
SMOKE=/data/stat-ecr/scat9264/papers/worker_smoke_$(date +%Y%m%d_%H%M%S)
python tests/experiments/papers/ledger.py worker-smoke --source "$SOURCE" --run "$SMOKE"
python tests/experiments/papers/ledger.py audit --run "$SMOKE"
```

Run the required checks separately.
Read the report and unit logs after each command.
The default Papers check allows 10 minutes per unit and runs one prediction task at a time.

```bash
python tests/slurm_scripts/see_every_kind.py reps --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py searches --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py paper2 --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py pretraining --run "$SMOKE"
python tests/slurm_scripts/see_every_kind.py paper3 --run "$SMOKE"
python tests/experiments/papers/ledger.py audit --verify --run "$SMOKE"
```

Use `--dataset NAME` for one prediction task and `--unit NAME` for one planned unit.
Only `searches` takes `--search`.
Paper 2 checks include the meta-learner.
Paper 3 checks include comparisons.
A separate `ledger.py smoke --source "$SOURCE" --run "$NEW_FOLDER"` creates the Paper 3 fold 0 checks in a new folder.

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

Open the searches. A dataset still waits until its representations have built without failure.
The fourth search, `search_reps_excluded`, runs the full search space with no pruning
(Adelaide, 2026-12-16), the same two values `search_full` runs, so the only difference between the
two searches is the three representations left out of its candidate list.
```
python - <<'EOF'
import json, pathlib
p = pathlib.Path(open('tests/results/CURRENT_PAPERS').read().strip()) / 'RUN_SETTINGS.json'
s = json.loads(p.read_text())
s['open'].update(search_pruned=True, search_fast=True, search_full=True,
                 search_reps_excluded=True)
p.write_text(json.dumps(s, indent=1))
print(s['open'])
EOF
```
The chosen search for Paper 2 and Paper 3 is `pruned`.
Check all settings and the server smoke results before opening Paper 2.
Each prediction task waits for all 5 pruned search folds.

```
python - <<'EOF'
import json, pathlib
p = pathlib.Path(open('tests/results/CURRENT_PAPERS').read().strip()) / 'RUN_SETTINGS.json'
s = json.loads(p.read_text())
s['experiments_search'] = 'pruned'
s['open'].update(paper2=True)
p.write_text(json.dumps(s, indent=1))
print(s['experiments_search'], s['open'])
EOF
```

For the meta-learner, first read each c02 score and the hours per prediction task.

```bash
python tests/experiments/papers/meta_learner_summary.py --c02
```

Adelaide chooses the prediction tasks and meta-learners.
Check both `meta_learner.datasets` and `paper2.meta_learners` in the settings.
Preserve earlier selections when adding a prediction task.
See [the meta-learner settings](PAPERS.md#meta-learner-over-models-with-their-own-hybrids).

Open Paper 3. It also needs `experiments_search` set, as in the Paper 2 block above. Each
dataset's experiments then wait for that search's folds on that dataset. Some activity-cliff units
also wait until the settings they need have a value in `tests/experiments/cliffs/CLIFF_SETTINGS.json`.
```
python - <<'EOF'
import json, pathlib
p = pathlib.Path(open('tests/results/CURRENT_PAPERS').read().strip()) / 'RUN_SETTINGS.json'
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
python tests/experiments/papers/ledger.py reset DATASET UNIT --stage STEP
```
Always name the step for a unit shared by several steps.
Naming a unit in the worker preserves earlier attempts.
The ledger refuses an ambiguous reset or a reset of a running unit.

## Pretraining

Each of the 11 prediction tasks has 4 objectives and 5 outer folds.
All 220 units wait for the corresponding search without the 3 excluded representations.
The [Papers runbook](PAPERS.md) lists both molecule lists, losses, scaling and further training.
The old `objective` and `molecule_list` fields cannot release the units.

## Papers 2 and 3 only: other commands
Start the run. This was done once, on the login node, for run_2026_11_03:
```
python tests/experiments/papers/ledger.py init --run /data/stat-ecr/scat9264/papers/run_2026_11_03
```
One dataset's steps and units, the run's settings, and what a worker would run next:
```
python tests/experiments/papers/ledger.py show herg_ki
python tests/experiments/papers/ledger.py settings
python tests/experiments/papers/worker.py --dry-run
```
For a Papers-only submission, check the proposed cluster, partition and wall with `queue_ledgers.py check`.
`DRY=1` before `bash tests/slurm_scripts/submit_papers_workers.sh` prints the commands without submitting.
The script accepts a job count, worker arguments and then Slurm arguments after `--`.
Every job excludes `htc-g011`.

For one unit, name the prediction task, step and unit inside the session.
The same prerequisites apply to every worker.

```bash
python tests/experiments/papers/worker.py --dataset herg_ki --stage search_pruned --unit search_f2
```
Free a dataset a dead job still holds. Mark units ok from result files written outside the
ledger. Add a dataset once its loader and `DATASET_REPS` entry exist:
```
python tests/experiments/papers/ledger.py release-claim herg_ki
python tests/experiments/papers/ledger.py sync
python tests/experiments/papers/ledger.py extend --datasets NAME
```
