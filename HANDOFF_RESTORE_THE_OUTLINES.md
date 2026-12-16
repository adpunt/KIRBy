# Handoff: return `PAPER_3_OUTLINE.md` and `PAPER_2_OUTLINE.md` to being outlines

Written 2026-12-16 at Adelaide's instruction. The job is restructuring, not rewriting. Her words
for what she wants out of it: "Give me a handoff prompt to return it to its original state / NO
deleting things without saying, but potentially shifting some stuff to another documentation piece
if it's just internal notes / Then I need to individually go through what content belongs there".

She will go through the outline herself, piece by piece, once it is restructured. Your job is to
make that possible: put each piece where it belongs and show her the choices you made. You do not
decide what stays in the paper.

---

## 1. What an outline bullet is supposed to be

Read the first committed version before anything else:

    git show 8e1613a4:PAPER_3_OUTLINE.md

A bullet there says what the paragraph should say and roughly how much space it gets. "Short: six
tables and the paragraphs beside them." "Small, one entry." "One or two sentences beside the
allocation method." "One short table and one sentence." That is the form. A bullet is a
specification for a paragraph, so it is shorter than the paragraph it specifies.

## 2. What it has become, measured

`PAPER_3_OUTLINE.md`, the first committed version against 2026-12-16:

| | original | now |
|---|---|---|
| words | 3,793 | 7,123 |
| file paths in backticks | 3 | 19 |
| code names in backticks | 5 | 25 |
| dates | 16 | 54 |
| blocks over 120 words | 8 | 19 |

Nineteen blocks run longer than the paragraph they are meant to specify.

## 3. Why it happened, and where the content used to live

One commit:

    git show --stat a929a144

2026-11-17, "Papers 2 and 3 documents: 30 handoffs and notes removed, their live content folded
into the outlines, the two decision files, the noise and cliff plans and the runbooks."

Two of the deleted files were the outline's own companions, named in its original header:

- `PAPER_OUTLINE_NOTES.md`, 2,027 lines. "Sources behind every number here are recorded in
  PAPER_OUTLINE_NOTES.md." The provenance home.
- `PAPER_EXPERIMENT_TABLES.md`, 143 lines. "the per-experiment inventory is in
  PAPER_EXPERIMENT_TABLES.md". The inventory home.

That header was deleted with them. `PAPER_3_OUTLINE.md` now carries an "Experiment inventory"
section, which is the second file's content inlined.

Read both before moving anything, so a piece goes back to the kind of home it had:

    git show a929a144^:PAPER_OUTLINE_NOTES.md
    git show a929a144^:PAPER_EXPERIMENT_TABLES.md

## 4. Her four categories. Sort every piece of information into one.

Her words, verbatim:

> - It's good -> it is clear, human readable, and designates an appropriate amount of space to that
>   piece of information
> - It's good but it needs to be modified -> likely too long or verbose, you may be blabbing on
>   about some small thing that only needs 1-2 sentences in a real paper
> - It doesn't belong in the outline -> likely some internal note that belongs in another piece of
>   existing documentation (or new documentation, I really dont care)
> - Somewhere inbetween -> some pieces belong in the outline, some need more definition of how much
>   space is dedicated to it, some needs to be transferred to new documentation

## 5. ⛔ Nothing is deleted without saying so

Every piece that leaves the outline is written down somewhere else first and the move is reported,
with where it went. A piece she decides against is still recorded, marked as cut and dated. "NO
deleting things without saying" is the rule; a silent trim is the failure.

## 6. Where things go

Restore the two homes rather than inventing new ones. Recreating a deleted file is fine; its
content is in git.

| what it is | where it goes |
|---|---|
| a number, its date, and how it was measured | `PAPER_OUTLINE_NOTES.md` |
| what an experiment reads, writes and fits; its dataset list | `PAPER_EXPERIMENT_TABLES.md` |
| a file path, a function name, a constant, a commit hash | `PAPER_OUTLINE_NOTES.md` |
| "Checked in the code on <date>, X is at Y" | `PAPER_OUTLINE_NOTES.md` |
| a noise-grid decision or cut | `PAPER_3_NOISE_EXPERIMENTS.md` |
| an activity-cliff setting, candidate or TBD | `AC_GRID_TEST_PLAN.md` |
| a dataset's provenance or screening verdict | `NEW_DATASETS.md` |
| what the implementation must do | `PAPER3_IMPLEMENTATION/10_check_these_against_the_code.md` |
| a literature search | `thesis_provenance/` |

Restore the header that points at the first two.

What stays in the outline when a number moves out: the finding in words, and one pointer. "In the
thesis run the hybrid was ahead on 16 of the 17 datasets that ran" is a finding and stays. The
Spearman pair, the distance it was measured under and the table label are provenance and move.

## 7. Rules while you work

- **Read git history.** Every bullet that looks bloated has a shorter ancestor. Find it with
  `git log -p --follow -- PAPER_3_OUTLINE.md` and use it instead of inventing a trim.
- **Her sentence or it does not appear.** A bullet that quotes her keeps the quote. One that
  asserts something she never said is flagged, not rewritten.
- **Never write a verdict of your own into either outline.** Later it is indistinguishable from a
  measured result.
- **Report, do not finish.** Produce the restructured outline plus one list: every piece moved,
  where it went, and which of her four categories it fell in. She reads that list and decides.
- Both outlines, not just Paper 3. `PAPER_2_OUTLINE.md` has the same problem in its
  search-setting section, which holds a provisional table and a long caveat added 2026-12-16.
- Do not touch `PAPER3_IMPLEMENTATION/`. That is the implementation's own handoff.

## 8. ⛔ For the Codex implementation chat

The two outlines are being restructured while implementation runs. Content will move between the
outlines and the documents in section 6 without its meaning changing.

So: **cite the finding, never the line number.** If an implementation note needs something an
outline says, copy the sentence into
`PAPER3_IMPLEMENTATION/10_check_these_against_the_code.md` rather than pointing at
`PAPER_3_OUTLINE.md:213`. Any line reference written before this restructure is stale.

The outline remains the source of truth for what runs. Her standing rule, 2026-12-16: "many
experiments were cut - if they're not mentioned in the outline DO NOT run them", and "HOW MANY
TIMES MUST I SAY THE OUTLINE IS THE SOURCE OF TRUTH IN MOST CASES". Restructuring does not change
that list; if a restructure appears to add or remove an experiment, that is a fault to report, not
a decision.
