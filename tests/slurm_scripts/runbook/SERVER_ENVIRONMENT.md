# Adelaide's server: what a chat needs to know before touching it

Written 2026-12-16 for any Codex or Claude chat that writes server commands. Each fact says where
it was read. A fact marked "dated" was true on that date and moves with the cluster; check it live
before relying on it.

## Who runs the commands

- **You never touch the server. She runs every server command.** Her words, 2026-12-16: "codex
  has the same permissions as claude, I willnever run it direcctly on the server".
- Never run or write `ssh` or `scp` for yourself. ssh from the Mac is publickey only, and the key
  is hers.
- Give her the exact command, then wait for her to paste the output.
- Never claim to have seen server state you did not see. The local repo is the server's code only
  after she commits, pushes and runs `git pull` on the server.

## The two clusters: arc and htc

Oxford ARC runs two separate Slurm clusters. They have separate nodes, separate queues and
separate fair share.

- **The login node picks the cluster, not the partition.** She logs in to
  `scat9264@arc-login.arc.ox.ac.uk`, so every job goes to arc unless the command says
  `--clusters=htc`.
- `-p short|medium|long` only picks a time limit inside a cluster. A partition name never moves a
  job from arc to htc.
- **arc**: CPU work. Both node types have 8 GB per core (arc-c046: 48 cores, 384 GB; arc-c312:
  288 cores, about 2,266 GB). Source: `where_to_submit.sh` header, measured 2026-09-02.
- **htc**: GPUs, high memory, and small CPU jobs. About 10 GB per core (dated 2026-10-06).
- **A GPU job sent to arc fails with `Invalid feature specification`.** The message names neither
  the GPU nor the cluster, so it looks like a partition problem. It is not; add `--clusters=htc`.
- **Never use node htc-g011.** Every htc job and srun carries `--exclude=htc-g011`. Jobs on that
  node are stopped and restarted about every four hours. Two antibody searches never finished in
  36 hours there. `queue_ledgers.py` adds the flag on htc; an srun line needs it by hand.
- Jobs cannot be chained across clusters: an `afterany` dependency on arc cannot wait for an htc job.

## Partitions and time limits

- **htc** (her `sinfo`, 2026-12-09, dated): short 12 hours, medium 2 days, long 30 days.
  - medium has the same GPU nodes as long. On 2026-12-09 medium had fewer jobs waiting (224
    against 330).
  - short has extra GPU nodes for jobs under 12 hours.
- **arc**: limits not checked here. Read them with `sinfo --clusters=arc -o "%P %l %a"`.
- On arc, long and medium share the same nodes, and short is separate and usually crowded
  (`where_to_submit.sh` header).
- Interactive sessions: `interactive` allows 4 hours. `devel` allows 10 minutes and is for a quick
  compile only. A partition whose nodes are all in maintenance takes no job at all.
- **Name the partition in every job.** With no `-p`, a job goes to the default (long on htc). On
  2026-12-09 56 GPU jobs went there with no partition named, while medium was emptier.
- **A partition cannot be changed on a pending job.** `scontrol update partition=` is rejected on
  ARC; only cancel and resubmit changes it, and she does not cancel queued jobs.

## Wall time, backfill, and why a job waits

- A shorter wall starts sooner, because Slurm fits short jobs into gaps between big ones
  (backfill). A 7-day job cannot backfill into a gap of a few hours.
- A longer wall banks more compute per job. Her words, 2026-12-16: "you need to do more research
  into long partition and queue times. Don't limit yourself here." So the wall is chosen from
  measured start times, not fixed.
- In the ledgers, a unit killed at its wall uses up one of the 4 attempts it gets.
- **Pending on `(Priority)` while CPUs sit idle** means one of two things:
  - the requested wall is too long to backfill into the idle gap, or
  - the memory: no free node has enough memory for the job (see below).
- When fair share is used up, moving pending jobs to the `priority` QOS started them in place and
  kept their queue age:
  ```
  scontrol update jobid=<id> qos=priority
  ```
  Measured 2026-07-07, not checked since. Her account had `basic,priority,standard` then.

## Memory: the cluster's currency is GB per core

- A job asking for more memory per core than a node has reserves cores it never uses.
- On arc, 16 cores with 256 GB is 33 cores' worth of memory, so one such job takes a whole
  384 GB node.
- **Idle CPUs are not free capacity for a memory-heavy job.** f28 job 12923011 (16 cores,
  256 GB, 48 hours) waited a week while the old script reported "69 free 32-cpu slots".
- On arc, 8 cores with 64G sets aside nothing extra. 8 cores with 128G sets aside 16 cores' worth
  (`queue_ledgers.py` docstring).
- Check a shape before submitting it:
  ```
  bash tests/slurm_scripts/where_to_submit.sh --fits <cores> <mem>
  ```

## Accounts and fair share

- **Never pass `--account`.** This is her standing rule. Slurm picks her default association, and
  61 of 63 job scripts omitted it on 2026-07-11.
  - On 2026-07-11, adding `--account` and switching it between stat-cadd and stat-ecr broke a
    submission three times.
- Her two accounts are stat-cadd and stat-ecr. The account is billing only. The `/data/stat-ecr`
  paths are a filesystem, and every job reads them whichever account pays.
- Fair share is kept per cluster and per account. On 2026-09-24 (dated) both htc accounts stood
  higher than both arc accounts: htc stat-cadd 0.0491, htc stat-ecr 0.0360, arc stat-cadd 0.0326
  and arc stat-ecr 0.0195. Higher starts sooner.
- **Two things here disagree.**
  - `where_to_submit.sh` sections 2 and `--emit` print an account to bill.
  - `submit_papers_workers.sh` lines 14-15 say to pass `--account=`.
  - Her rule says never. Use those outputs only to choose the cluster, and never add `--account`.

## where_to_submit.sh: what it answers and what it does not

`bash tests/slurm_scripts/where_to_submit.sh` is read-only and touches no jobs. Its six sections
are:
1. the allowed accounts, partitions and QOS;
2. fair share per account;
3. partitions, with wall limit, idle CPUs and GB per core;
4. her jobs, summarised by state, reason, requested wall, requested memory and partition;
5. everyone's pending jobs, by partition;
6. where an interactive session can start, with a ready command.

What it does not answer:
- **It reports on the login node's cluster only.** From arc-login it never sees htc, where her fair
  share was higher. For both clusters, run
  ```
  bash tests/slurm_scripts/where_to_submit.sh --best-cluster-account
  ```
  and for htc's partitions
  ```
  sinfo --clusters=htc
  squeue --clusters=htc -u scat9264
  ```
- **It says nothing about htc GPUs.** On 2026-12-09 her `where_to_submit.sh` and `sinfo` output
  were both pasted, and 56 GPU jobs still went to the wrong partition.
  - For GPU work, read `sinfo --clusters=htc` for idle and mixed GPU nodes per partition, and
    pending jobs per partition.
- **`--emit` ignores memory.** It prints an account and partition (medium by default) from fair
  share alone. Run `--fits` by hand for any memory-heavy job.
- **It counts reserved nodes (state ending in `$`) and nodes in maintenance as not free.** An older
  version counted them and offered sessions that could never start.
- **`queue_ledgers.py` does not call `where_to_submit.sh`** (grepped 2026-12-15). The `--fits`
  check is a separate step.

## Before every submission or srun line: the check

Her words, 2026-12-09: "make it a rule going forward to verify evert single script submission with
parititon queues and logic".

1. Cluster: `--clusters=htc` for any GPU job.
2. Wall: against the limit of each partition named, and named explicitly.
3. Partition: chosen from her latest `sinfo` and `squeue` output. Look at idle and mixed nodes and
   pending jobs per partition, and say in one line why that partition.
4. GPU: the type and count in `--gres`. Cores times memory against GB per core.
5. Outputs: the paths exist, and file names do not collide with test runs or other jobs.
6. If her latest output is missing or old, ask her to run it again first.

## The experiments ledgers (Papers 2 and 3, and the screen)

- Day-to-day commands: `tests/slurm_scripts/runbook/RUN_BOTH_LEDGERS.md`.
- The Papers ledger: `tests/slurm_scripts/runbook/PAPERS.md`.
- The screening ledger: `tests/slurm_scripts/runbook/SCREEN.md`.
- The live Papers run is named in `tests/results/CURRENT_PAPERS`.
- Jobs are queued with sbatch through `queue_ledgers.py`. Her words, 2026-12-16: "rely mainly on
  sbatch, but if I want to manually speed things up i'll use srun".
  ```
  python3 tests/slurm_scripts/queue_ledgers.py check        # read-only: start times per cluster and partition
  python3 tests/slurm_scripts/queue_ledgers.py estimate     # read-only: jobs the remaining units need
  python3 tests/slurm_scripts/queue_ledgers.py submit 20
  python3 tests/slurm_scripts/queue_ledgers.py submit 60 --long
  ```
- `check` asks each cluster, with `sbatch --test-only`, when a job would start, and submits nothing.
- `submit` splits jobs evenly between arc and htc. Among the starts within 6 hours of the earliest,
  it takes the longest wall.
- A ledger job is 8 CPUs and 64G. It takes any runnable work and ends by itself when nothing is
  left, so an extra queued job costs nothing.
- **She keeps queued jobs for their place in the queue.** Never propose cancelling one.
  - Old jobs with names starting `x_`, `opig_` or `pc_` are redirected by `setup.sh` into the
    ledger worker.
  - She releases held ones with `queue_ledgers.py release`.
- Never run `replan` on a ledger; it rewrites `RUN_SETTINGS.json`. Use `extend --all`.

## Paths and environment

- Repo: `/data/stat-ecr/scat9264/KIRBy`. Code reaches it only through git.
- Every session starts with:
  ```
  cd /data/stat-ecr/scat9264/KIRBy
  git pull
  export KIRBY_SKIP_INSTALLS=1 && . ./setup.sh
  ```
- `setup.sh`, read 2026-12-16:
  - It activates the venv `/data/stat-cadd/scat9264/py311-kirby` (Python 3.11).
  - It sets `KIRBY_CACHE_DIR=/data/stat-ecr/scat9264/.cache/kirby`. Searches, baselines and
    folds are written there.
  - It keeps `HF_HOME`, `TORCH_HOME`, `PIP_CACHE_DIR` and `KIRBY_MODELS_DIR` on `/data/stat-cadd`.
    That share is full, so those are read-only.
  - It sets the threads from `SLURM_CPUS_PER_TASK` for OpenMP, and to 1 for BLAS, MKL and numba.
  - It sets `NUMBA_DISABLE_CUDA=1`. Without that, stumpy, through tsfresh, crashed on the htc
    L40S nodes.
- The shares are nearly full (dated 2026-12-03): stat-cadd 100%, stat-ecr 96%, and the home folder
  over its soft quota. A new download into `HF_HOME` can fail for that reason.
- Slurm logs keep the default name, `slurm-<jobid>.out`, in the submit folder. Never add
  `#SBATCH --output` or `--error`. She does not need old slurm outputs (2026-12-03).

## How commands are written for her

- **An interactive session is one line, then plain commands inside it.**
  - Give the srun line, tell her to wait for the prompt, then give one command per line to type.
  - No shell variables holding commands, no `bash -c` wrappers, no loops around srun.
  - Lines in use:
    ```
    srun --clusters=htc --exclude=htc-g011 -p interactive --cpus-per-task=8 --mem=64G --time=04:00:00 --pty /bin/bash
    srun --clusters=htc --exclude=htc-g011 -p short --cpus-per-task=8 --mem=64G --time=11:59:00 --pty /bin/bash
    ```
  - A GPU session adds `--gres=gpu:1`.
- **Never put `rm` in a block she will paste.** She re-pastes blocks; a `rm` in one cost 120 f38
  tasks on 2026-10-05. A deletion goes in its own message, as one exact command, after she agrees.
- Never delete cache files by pattern, date or name. A deletion opens each file and confirms it is
  broken, prints the list first, and waits for her approval.
- Never `du` on `/data`; it hangs her session. Use `df -h /data/stat-ecr`, `quota -s`, or `ls -lh`
  on one file or folder.
- Never `find` on a broad path. Use `ls -lt` on one folder. `find` is allowed only on one folder
  she names, with `-maxdepth`.
- Never `scancel`, and never suggest cancelling her jobs.
- Pull results back as JSON only, onto the Seagate drive, never the whole results folder:
  ```
  rsync -avz --include='*/' --include='*.json' --exclude='*' scat9264@arc-login.arc.ox.ac.uk:<server path> /Volumes/seagate/<folder>
  ```
- A smoke test runs at normal settings, with a time limit. Never shrink a setting to make it fit,
  and never wait for it to finish. Record what failed, what ran and what was slow, and where the
  slow one spent its time.
- `tests/slurm_scripts/` holds about 130 scripts, most stale. Before editing a job script, confirm
  it is the one she runs. The ledgers go through `queue_ledgers.py` and `ledgers_worker.sh`.

## Patient data

Never open, load, count or name the patient datasets listed in `CLAUDE.md`, on the server or anywhere else.
