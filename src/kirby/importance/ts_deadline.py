"""The 20-minute limit on one importance method, and the memory of what failed.

Brief section 7:

    "Timeout: 20 minutes per method per fold. A method that times out gets no
    score, nothing partial is saved, and it is not retried for the rest of that
    search (03 section 12 shows failed methods are currently recomputed in every
    configuration). Boruta is not used."

Her number: "20 mins for the general one" (02 line 247).

Two pieces here:

- `Deadline`, a clock the attribution code asks before every batch, and inside
  TIMING before every sub-batch. It raises `ImportanceTimeout`, the caller
  discards whatever has been accumulated, and nothing partial is written. A
  clock check cannot interrupt one long call inside a C library, so the
  measured overrun is one batch: a 3-second limit stopped at 4.0 s on the local
  machine when the batch itself took about a second.
- `FailedMethodMemory`, the record of which (method, network, view) pairs have
  already failed or timed out in this search. 03 section 12 is why it exists:
  today an importance method that fails leaves nothing behind
  (`find_best_hybrid.py:6698-6702` prints FAILED and stores nothing), and
  `create_hybrid` then recomputes it inside every configuration
  (`hybrid.py:6346-6350, 6388-6392`), so a 20-minute timeout costs 20 minutes
  again in every configuration that asks for that method.

Network training: one network serves every method on it, so training is not
itself one of her methods and the brief gives it no limit. Training here gets
its own limit of the same length, its seconds are recorded apart from any
method's, and a network whose training runs out of time makes every method on
that network a failure with that one reason. That is a choice this code makes,
not one of her decisions.
"""
import time
from typing import Dict, Optional, Tuple

__all__ = [
    'IMPORTANCE_TIMEOUT_SECONDS', 'TRAINING_TIMEOUT_SECONDS',
    'ImportanceTimeout', 'Deadline', 'FailedMethodMemory', 'failure_record',
]

# Her 20 minutes, per method per fold.
IMPORTANCE_TIMEOUT_SECONDS = 20 * 60

# The separate limit on training one network, see the docstring above.
TRAINING_TIMEOUT_SECONDS = 20 * 60


class ImportanceTimeout(Exception):
    """One importance method, or one network's training, ran out of time."""


class Deadline:
    """A clock an importance method asks before every batch.

    `seconds=None` means no limit, which is what a test that must finish uses.
    """

    def __init__(self, seconds: Optional[float] = IMPORTANCE_TIMEOUT_SECONDS,
                 what: str = 'this importance method'):
        self.seconds = None if seconds is None else float(seconds)
        self.what = what
        self.started = time.perf_counter()
        self.at = (float('inf') if self.seconds is None
                   else self.started + self.seconds)

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def remaining(self) -> float:
        return self.at - time.perf_counter()

    def expired(self) -> bool:
        return time.perf_counter() > self.at

    def check(self) -> None:
        """Raise `ImportanceTimeout` when the limit has passed."""
        if self.expired():
            raise ImportanceTimeout(
                f'{self.what} passed its limit of {self.seconds:.0f} s; it '
                f'had run {self.elapsed:.1f} s. No score is kept and nothing '
                f'partial is saved.')

    def child(self, what: str) -> 'Deadline':
        """A clock for a piece of this one's work, ending when this one ends."""
        out = Deadline(None, what)
        out.started = self.started
        out.seconds = self.seconds
        out.at = self.at
        return out

    def __repr__(self) -> str:
        limit = 'no limit' if self.seconds is None else f'{self.seconds:.0f} s'
        return f'Deadline({self.what!r}, {limit}, run {self.elapsed:.1f} s)'


def failure_record(method: str, network: Optional[str], error: BaseException,
                   seconds: float) -> Dict[str, object]:
    """One line of the report: what failed, on which network, and why."""
    return {
        'method': method,
        'network': network,
        'error_type': type(error).__name__,
        'error': str(error),
        'timed_out': isinstance(error, ImportanceTimeout),
        'seconds': round(float(seconds), 2),
    }


class FailedMethodMemory:
    """What has already failed in this search, so it is not run again.

    One instance belongs to one search. The key is
    (view name, method, network): a method that fails on one of the two
    networks keeps its scores from the other ("If a method cannot run on one
    network, record it as failed for that network with its error, and keep its
    scores from the other network"), and a method that fails on one view says
    nothing about another view of the same dataset.
    """

    def __init__(self):
        self._failed: Dict[Tuple[str, str, Optional[str]], Dict] = {}

    def __len__(self) -> int:
        return len(self._failed)

    def _key(self, view: str, method: str, network: Optional[str]):
        return (str(view), str(method), network)

    def has_failed(self, view: str, method: str,
                   network: Optional[str] = None) -> bool:
        return self._key(view, method, network) in self._failed

    def why(self, view: str, method: str,
            network: Optional[str] = None) -> Optional[Dict[str, object]]:
        """The record of an earlier failure, or None if it has not failed."""
        return self._failed.get(self._key(view, method, network))

    def record(self, view: str, method: str, network: Optional[str],
               error: BaseException, seconds: float) -> Dict[str, object]:
        """Keep a failure, and answer the record that was kept.

        The first failure is the one kept: a method is not retried, so a second
        record for the same key would mean the caller ignored `has_failed`.
        """
        key = self._key(view, method, network)
        record = failure_record(method, network, error, seconds)
        record['view'] = str(view)
        self._failed.setdefault(key, record)
        return self._failed[key]

    def records(self):
        """Every failure kept, oldest first, for the run's report."""
        return list(self._failed.values())

    def timed_out(self):
        """Only the failures that were the 20-minute limit."""
        return [r for r in self._failed.values() if r['timed_out']]
