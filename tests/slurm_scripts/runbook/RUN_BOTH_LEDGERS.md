# Running both ledgers: copy and paste

There are two ledgers, and each has its own jobs, progress table and run folder:

- **Screening sweep (`screen/`)**: scores each candidate dataset's views under its models. Its jobs are named `ks`.
- **Papers 2 and 3 (`papers/`)**: builds representations, runs the four searches, then runs the experiments. Its jobs are named `kp`.

Every job or interactive session does the same thing: it takes the next dataset with work,
runs its units one at a time and records each one in the ledger. Queued jobs and interactive
sessions can run at once without repeating work. If one dies, its unfinished unit runs again
in the next job or session that takes that dataset.

## Every login
Go to the repo, get the latest code and load the Python environment. `KIRBY_SKIP_INSTALLS=1`
stops `setup.sh` installing packages. Every command below assumes you did this.
```
cd /data/stat-ecr/scat9264/KIRBy
git pull
export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
```

## Queue more jobs
Every job serves both ledgers and names no dataset. It takes whatever work is runnable, and
ends by itself when nothing is left, so a job queued too many costs nothing. Jobs are named `kl`.

See when a job would start on arc and htc, in each partition. This submits nothing. It also
lists your jobs and any Papers steps still closed.
```
python3 tests/slurm_scripts/queue_ledgers.py check
```
Queue 20 jobs. They are split evenly between arc and htc. On each cluster they take the
earliest start. A wall under 47:59:00 is taken only if it starts more than 6 hours sooner,
because a job killed at its wall uses up one of the 4 attempts its unit gets.
```
python3 tests/slurm_scripts/queue_ledgers.py submit 20
```
Queue 60 jobs at 47:59:00 on `medium,long`, split evenly between arc and htc. Use this for
units longer than the 12 hours `short` allows.
```
python3 tests/slurm_scripts/queue_ledgers.py submit 60 --long
```
How many jobs the remaining units need, per step. It reads the ledgers and changes nothing.
```
python3 tests/slurm_scripts/queue_ledgers.py estimate
```
Each job gets 8 CPUs and 64G. On arc, 64G is exactly what 8 CPUs come with, so it does not
slow the job's start. No dataset in either ledger is in the memory class that needs 128G.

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
python tests/experiments/screen/ledger.py status | less
```
Papers 2 and 3:
```
python tests/experiments/papers/ledger.py status | less
```

## Interactive session
This runs the same worker as a queued job, in a shell you can watch. Start the session from
the login node. It ends after 4 hours; whatever was unfinished runs again later.
```
srun --clusters=htc --exclude=htc-g011 -p interactive --cpus-per-task=8 --mem=64G --time=04:00:00 --pty /bin/bash
```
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

ARC's guide says the interactive partition is for pre- and post-processing and building
software, so long worker sessions fall outside that. The same shell on `short` runs for up to
12 hours but can wait in the queue:
```
srun --clusters=htc --exclude=htc-g011 -p short --cpus-per-task=8 --mem=64G --time=11:59:00 --pty /bin/bash
```

## Watch one unit of every kind run
In an interactive session. Time box 10 minutes per unit, 4 at a time. A unit still going at
the box counts as running and goes back in the ledger with no attempt used. Restart the same
command to go on with the rest.
```
python tests/slurm_scripts/see_every_kind.py screen
python tests/slurm_scripts/see_every_kind.py searches --dataset humanness_therapeutic
python tests/slurm_scripts/see_every_kind.py paper2 --dataset humanness_therapeutic --search fast
```
Each time the command reaches a unit or Paper 2 experiment, it adds one line to a file. The line holds `kind`, `word`, `detail`, `host` and `time`. The file is `seen_running.jsonl` for `screen` and `searches`, and `seen_paper2.jsonl` for `paper2`. `screen` keeps it in the Screening sweep run folder, named in `tests/results/CURRENT_SCREEN`. `searches` and `paper2` keep it in the Papers 2 and 3 run folder, named in `tests/results/CURRENT_PAPERS`. Below, `<run>` is that Papers 2 and 3 run folder. Each unit or experiment the command starts writes its whole output to a log: `logs/see_every_kind/` in its run folder for `screen` and `searches`, `<run>/see_paper2/logs/` for `paper2`.

The `paper2` line runs each complexity and similarity experiment outside the ledger, with results in `<run>/see_paper2`. It does not run the `meta_f0` to `meta_f4` units (`meta_learner_own_hybrids.py`, one per outer fold).
The ledger records nothing. A Paper 2 experiment already seen is not run again. To run named
ones again from scratch, list them after `--again`, separated by commas:
```
python tests/slurm_scripts/see_every_kind.py paper2 --dataset humanness_therapeutic --search fast --again c04,c06,c17
```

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
Open Paper 2 once you have chosen the search the experiments read. Replace CHOSEN with `pruned`,
`fast` or `full`. Each dataset's experiments then wait for that search's folds on that dataset.
```
python - <<'EOF'
import json, pathlib
p = pathlib.Path(open('tests/results/CURRENT_PAPERS').read().strip()) / 'RUN_SETTINGS.json'
s = json.loads(p.read_text())
s['experiments_search'] = 'CHOSEN'
s['open'].update(paper2=True)
p.write_text(json.dumps(s, indent=1))
print(s['experiments_search'], s['open'])
EOF
```

Opening Paper 2 does not start its meta-learner over models with their own hybrids. Its units run
only on datasets you name. Replace DATASET below. Add to `datasets` at any time; the next job picks
it up. Details are in `PAPERS.md`.
```
python - <<'EOF'
import json, pathlib
p = pathlib.Path(open('tests/results/CURRENT_PAPERS').read().strip()) / 'RUN_SETTINGS.json'
s = json.loads(p.read_text())
s['meta_learner'].update(datasets=['DATASET'])
p.write_text(json.dumps(s, indent=1))
print(s['meta_learner'])
EOF
```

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
python tests/experiments/papers/ledger.py reset DATASET UNIT
```
A search unit such as `search_f2` is in all four search steps, and this resets it in all four.
To reset it in one step only, add `--stage search_pruned`, `--stage search_fast`,
`--stage search_full` or `--stage search_reps_excluded`.

## Papers 2 and 3 only: open the pretraining step
The `pretraining` step beside paper2 runs one unit per outer fold: that fold's blueprint from
`search_reps_excluded`, the same features built on the pretraining molecules, one DNN pretrained
per fraction of features hidden, and two held-out scores. Opening the step is not enough: each unit
is held while `pretraining.objective` or `pretraining.molecule_list` is null. Replace OBJECTIVE
with `chembl_activity`, `rdkit_descriptors`, `rdkit_functional_groups` or `hidden_features`, and
PATH with the molecule list written by `scripts/build_pretraining_molecule_list.py`. Details are in
`PAPERS.md`.
```
python - <<'EOF'
import json, pathlib
p = pathlib.Path(open('tests/results/CURRENT_PAPERS').read().strip()) / 'RUN_SETTINGS.json'
s = json.loads(p.read_text())
s['pretraining'].update(objective='OBJECTIVE', molecule_list='PATH')
s['open'].update(pretraining=True)
p.write_text(json.dumps(s, indent=1))
print(s['pretraining'], s['open'])
EOF
```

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
Queue jobs for this ledger only, or for one dataset. The first argument is how many. After `--`
come the sbatch flags. Left out, they default to 47:59:00, 8 CPUs, 64G, and `--exclude=htc-g011`
on htc. `DRY=1` before `bash` prints the lines and submits nothing. Jobs are named `kp` or
`kp_<dataset>`, which `setup.sh` never redirects.
```
bash tests/slurm_scripts/submit_papers_workers.sh 10 -- --clusters=htc -p medium,long
bash tests/slurm_scripts/submit_papers_workers.sh 2 --dataset qm9 -- --clusters=htc -p medium,long
```
Run one unit by hand, in an interactive session. Without `--stage`, a search unit runs in the
first open search step where it can still run. Add `--stage search_full` to choose the step.
```
python tests/experiments/papers/worker.py --dataset herg_ki --unit search_f2
```
Free a dataset a dead job still holds. Mark units ok from result files written outside the
ledger. Add a dataset once its loader and `DATASET_REPS` entry exist:
```
python tests/experiments/papers/ledger.py release-claim herg_ki
python tests/experiments/papers/ledger.py sync
python tests/experiments/papers/ledger.py extend --datasets NAME
```
