# KIRBy — agent instructions

Read these two files in full before doing anything in this repository. They are the project's
rules and they are not optional.

- `CLAUDE.md` — how to write to Adelaide, what counts as a decision, what is hers to decide.
- `VOCABULARY.md` — every word for a thing in this project. A word in its "Rejected words" list
  is never used.

They are kept in those files rather than copied here because together they are over the 32 KiB
instruction cap.

## The three rules that cost real work when broken

- **Adelaide decides every setting.** A setting is decided only if she wrote the value. A default,
  a published number, a value already in `src/`, or "a document says so" is not a decision. Propose
  candidate values with their numbers and stop. Never move a setting from open to decided.
- **Never cut an axis, dataset, condition, level or budget for compute.** A cut needs a stated
  reason: degenerate, broken, or undefined.
- **A finished result is read and reported before anything else is started.**

## Hard limits on what you may run

- Large files, logs and temporary files go on `/Volumes/seagate`, never `/tmp`.
- One heavy local job at a time. A local run is a crash check, time-boxed to a few minutes; work
  that takes hours goes to the server.
- You have no server credentials, so you never run a server command yourself. You write any server
  command out for her to paste, `ssh`, `scp`, `srun` and `sbatch` included. Interactive server work
  is one `srun ... --pty /bin/bash` line and then plain commands inside it. Never `rm` in anything
  she pastes, because she re-pastes them.
- Never run `replan` in the experiments ledger; it rewrites `RUN_SETTINGS.json`. `extend --all` is
  the correct command.
- Never open `vim`, any other editor, or a pager.
- Commit only when she asks.
- Never open or count the patient datasets named in `CLAUDE.md`.

## Current work

The Paper 3 implementation brief is `PAPER3_IMPLEMENTATION/09_brief_for_codex.md`. It is the
task. Read it and do what it says.
