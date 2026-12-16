"""The three gap rules that say which time steps a per-time-step window holds.

One sample is one entity at one time step. The sample's input is that entity's
last N time steps. A panel is stored as (entities, time steps, features) and an
entity has no state at some time steps, so "the last N time steps" needs a rule
for the gaps.

The arithmetic below is copied from framework experiment f41, read in the
working tree on 2026-12-16:
`tests/experiments/framework/f41_per_time_step_model_scores.py`, lines 466-507
(`Panel._present_index` and `Panel.window_index`). Only the shape of the call
is different here: free functions taking arrays, where f41 reads `self`. The f41
scripts are not edited.

The three rules, by name:

- 'present': the last N present states of the entity. A window may cross a day
  boundary. A sample whose entity has fewer than N present states up to and
  including the sample's own time step has no full window.
- 'session_present': the same, and the oldest state of the window must sit in
  the same session as the sample's own time step.
- 'calendar_ffill_bfill': the last N time steps of the calendar. A time step
  where the entity has no state takes that entity's previous present time step
  inside the window, and where there is no previous one, the next present time
  step inside the window.

Every rule returns `(idx, valid)`. `idx` is (n_selected, N) time-step indices,
oldest first, with the sample's own time step in the last column. `valid` is
(n_selected,) and is False where the rule cannot build the window.
"""
from typing import Callable, Dict, Optional, Tuple

import numpy as np

PRESENT = 'present'
SESSION_PRESENT = 'session_present'
CALENDAR_FFILL_BFILL = 'calendar_ffill_bfill'

WINDOW_RULE_NAMES = (PRESENT, SESSION_PRESENT, CALENDAR_FFILL_BFILL)

__all__ = [
    'PRESENT',
    'SESSION_PRESENT',
    'CALENDAR_FFILL_BFILL',
    'WINDOW_RULE_NAMES',
    'present_cells',
    'present_index',
    'window_index_present',
    'window_index_session_present',
    'window_index_calendar_ffill_bfill',
    'window_rule',
    'window_index',
]


def present_cells(panel, chunk_entities: int = 64) -> np.ndarray:
    """Which (entity, time step) cells of a panel hold a state.

    A cell is present when any of its feature values is finite, which is f41's
    rule (`Panel._present`, line 446). The panel is read in chunks of entities
    so a memory-mapped panel is never pulled in whole.

    Returns a (entities, time steps) array of bool.
    """
    n_entities, n_time_steps = int(panel.shape[0]), int(panel.shape[1])
    out = np.zeros((n_entities, n_time_steps), dtype=bool)
    step = max(1, int(chunk_entities))
    for start in range(0, n_entities, step):
        block = np.asarray(panel[start:start + step])
        out[start:start + step] = np.isfinite(block).any(2)
    return out


def present_index(present: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The three arrays the two state-counting rules need.

    `present` is the (entities, time steps) array of bool from `present_cells`.

    Returns (flat, offset, rank), f41's `Panel._present_index` (line 467):
    `flat` holds every present time step of entity 0, then of entity 1, and so
    on; `offset[e]` is where entity e starts in `flat`; `rank[e, t]` is how many
    present states of entity e come before time step t, and -1 where the cell is
    absent.
    """
    present = np.asarray(present, dtype=bool)
    n_entities = present.shape[0]
    flat, off = [], [0]
    rank = np.full(present.shape, -1, np.int64)
    for e in range(n_entities):
        p = np.flatnonzero(present[e])
        rank[e, p] = np.arange(len(p))
        flat.append(p)
        off.append(off[-1] + len(p))
    return (np.concatenate(flat).astype(np.int64) if flat
            else np.zeros(0, np.int64)), np.asarray(off, np.int64), rank


def window_index_present(
    entity: np.ndarray,
    time_step: np.ndarray,
    n_steps: int,
    *,
    present: Optional[np.ndarray] = None,
    present_idx: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    session: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rule 'present': the last N present states of the entity (FI-2010).

    `present_idx` is `present_index(present)`; pass it to reuse the arrays
    across batches. `session` is not read by this rule.
    """
    del session
    if present_idx is None:
        if present is None:
            raise ValueError(
                "rule 'present' needs present cells or a present index")
        present_idx = present_index(present)
    flat, off, rank = present_idx
    entity = np.asarray(entity, dtype=np.int64)
    time_step = np.asarray(time_step, dtype=np.int64)
    n_steps = int(n_steps)
    ar = np.arange(n_steps)
    p = rank[entity, time_step]
    start = p - n_steps + 1
    valid = (p >= 0) & (start >= 0)
    base = off[entity] + np.maximum(start, 0)
    idx = flat[np.minimum(base[:, None] + ar, len(flat) - 1)]
    return idx, valid


def window_index_session_present(
    entity: np.ndarray,
    time_step: np.ndarray,
    n_steps: int,
    *,
    present: Optional[np.ndarray] = None,
    present_idx: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    session: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rule 'session_present': rule 'present' inside one session (LOBench).

    `session` holds one session number per time step of the panel.
    """
    if session is None:
        raise ValueError("rule 'session_present' needs a session per time step")
    idx, valid = window_index_present(
        entity, time_step, n_steps, present=present, present_idx=present_idx)
    session = np.asarray(session)
    time_step = np.asarray(time_step, dtype=np.int64)
    valid = valid & (session[idx[:, 0]] == session[time_step])
    return idx, valid


def window_index_calendar_ffill_bfill(
    entity: np.ndarray,
    time_step: np.ndarray,
    n_steps: int,
    *,
    present: Optional[np.ndarray] = None,
    present_idx: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    session: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Rule 'calendar_ffill_bfill': the last N calendar steps, gaps filled.

    An absent cell takes the entity's previous present cell inside the window,
    and where there is none, the next present cell inside the window. Time steps
    before the start of the panel are filled the same way. Qlib, MASTER,
    corporate bonds and the option panel use this rule.
    """
    del present_idx, session
    if present is None:
        raise ValueError("rule 'calendar_ffill_bfill' needs present cells")
    present = np.asarray(present, dtype=bool)
    entity = np.asarray(entity, dtype=np.int64)
    time_step = np.asarray(time_step, dtype=np.int64)
    n_steps = int(n_steps)
    ar = np.arange(n_steps)
    idx = time_step[:, None] - n_steps + 1 + ar
    inr = idx >= 0
    idc = np.maximum(idx, 0)
    pm = present[entity[:, None], idc] & inr
    last = np.maximum.accumulate(np.where(pm, ar, -1), axis=1)
    first = np.argmax(pm, axis=1)
    j = np.where(last >= 0, last, first[:, None])
    return np.take_along_axis(idc, j, 1), pm.any(1)


_RULES: Dict[str, Callable[..., Tuple[np.ndarray, np.ndarray]]] = {
    PRESENT: window_index_present,
    SESSION_PRESENT: window_index_session_present,
    CALENDAR_FFILL_BFILL: window_index_calendar_ffill_bfill,
}


def window_rule(name: str) -> Callable[..., Tuple[np.ndarray, np.ndarray]]:
    """The window function of one rule name.

    The three names are in `WINDOW_RULE_NAMES`. Every function takes
    `(entity, time_step, n_steps)` and the keyword arguments `present`,
    `present_idx` and `session`, and returns `(idx, valid)`.
    """
    try:
        return _RULES[name]
    except KeyError:
        raise ValueError(
            f'unknown window rule {name!r}; the rules are '
            f'{", ".join(WINDOW_RULE_NAMES)}') from None


def window_index(
    name: str,
    entity: np.ndarray,
    time_step: np.ndarray,
    n_steps: int,
    *,
    present: Optional[np.ndarray] = None,
    present_idx: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    session: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """`(idx, valid)` of one batch of samples under the rule called `name`."""
    return window_rule(name)(
        entity, time_step, n_steps,
        present=present, present_idx=present_idx, session=session)
