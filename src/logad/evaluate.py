"""Score a detector the way an operator would use it.

Every detector gives each block a score; higher means more suspicious. From the scores and the labels:

- at_budget: recall and precision when the top k blocks are flagged, k set per 1,000 blocks. When tied
  scores straddle the cut, the result is the expected one with ties broken at random, so the budget is
  exact and table order can't change the number. That matters for yes/no rules like grep.
- average_precision: area under the precision-recall curve, step-wise, with tied scores as one step.
- best_threshold and at_threshold: pick the F1-best threshold on validation, then apply it unchanged.
- interval: a bootstrap interval over blocks for any of the above.

Scores may be infinite (a never-seen pattern can fairly score +inf) but not NaN.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

SEED = 20081111  # the log's last day; any fixed number would do
ROUNDS = 1000

Scores = npt.NDArray[np.float64]
Labels = npt.NDArray[np.bool_]


class MetricError(ValueError):
    pass


@dataclass(frozen=True)
class Point:
    """What one operating point flags. caught can be fractional when a tie was broken at random."""

    alerts: int
    caught: float
    failing: int

    @property
    def recall(self) -> float:
        return self.caught / self.failing

    @property
    def precision(self) -> float:
        return self.caught / self.alerts if self.alerts else 0.0

    @property
    def f1(self) -> float:
        return 2 * self.caught / (self.alerts + self.failing)


def at_budget(scores: npt.ArrayLike, labels: npt.ArrayLike, per_1000: float) -> Point:
    s, y = _check(scores, labels)
    if not 0 < per_1000 <= 1000:
        raise MetricError(f"budget must be more than 0 and at most 1,000 per 1,000 blocks, not {per_1000}")
    k = int(len(s) * per_1000 / 1000)
    if k == 0:
        raise MetricError(f"{per_1000} per 1,000 of {len(s)} blocks is less than one alert")
    kth = np.partition(s, len(s) - k)[len(s) - k]  # the k-th highest score
    above, tied = s > kth, s == kth
    left = k - int(above.sum())
    caught = float(y[above].sum()) + left * float(y[tied].sum()) / float(tied.sum())
    return Point(k, caught, int(y.sum()))


def average_precision(scores: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    caught, alerts, _, failing = _curve(scores, labels)
    recall = caught / failing
    return float(np.sum(np.diff(recall, prepend=0.0) * caught / alerts))


def best_threshold(scores: npt.ArrayLike, labels: npt.ArrayLike) -> float:
    """The score at which flagging everything at or above it gives the best F1; the higher one on a tie."""
    caught, alerts, values, failing = _curve(scores, labels)
    return float(values[np.argmax(2 * caught / (alerts + failing))])


def at_threshold(scores: npt.ArrayLike, labels: npt.ArrayLike, threshold: float) -> Point:
    s, y = _check(scores, labels)
    flagged = s >= threshold
    return Point(int(flagged.sum()), float(y[flagged].sum()), int(y.sum()))


def interval(
    metric: Callable[[Scores, Labels], float],
    scores: npt.ArrayLike,
    labels: npt.ArrayLike,
    *,
    rounds: int = ROUNDS,
    seed: int = SEED,
) -> tuple[float, float]:
    """95% percentile bootstrap: resample blocks with replacement, score each sample, keep the middle 95%."""
    s, y = _check(scores, labels)
    if rounds < 2:
        raise MetricError(f"need at least 2 bootstrap rounds, not {rounds}")
    rng = np.random.default_rng(seed)
    values = np.empty(rounds)
    for i in range(rounds):
        pick = rng.integers(0, len(s), len(s))
        values[i] = metric(s[pick], y[pick])
    low, high = np.quantile(values, [0.025, 0.975])
    return float(low), float(high)


def _curve(scores: npt.ArrayLike, labels: npt.ArrayLike) -> tuple[Scores, Scores, Scores, int]:
    """Catches and alerts at each distinct score, highest first, flagging everything at or above it."""
    s, y = _check(scores, labels)
    order = np.argsort(-s, kind="stable")
    s, y = s[order], y[order]
    # The last position of each run of equal scores: a threshold flags the whole run or none of it.
    ends = np.flatnonzero(np.append(s[1:] != s[:-1], True))
    caught = np.cumsum(y)[ends].astype(np.float64)
    return caught, (ends + 1).astype(np.float64), s[ends], int(y.sum())


def _check(scores: npt.ArrayLike, labels: npt.ArrayLike) -> tuple[Scores, Labels]:
    s, y = np.asarray(scores), np.asarray(labels)
    if s.ndim != 1 or y.ndim != 1 or len(s) != len(y):
        raise MetricError(f"scores and labels must be two columns of the same length, not {s.shape} and {y.shape}")
    if y.dtype != np.bool_:
        raise MetricError(f"labels must be True (failing) or False, not {y.dtype}")
    if s.dtype.kind not in "iuf":
        raise MetricError(f"scores must be numbers, not {s.dtype}")
    s = s.astype(np.float64)
    if np.isnan(s).any():
        raise MetricError(f"{int(np.isnan(s).sum())} scores are NaN")
    if not y.any():
        raise MetricError("no failing blocks, so recall is undefined")
    return s, y
