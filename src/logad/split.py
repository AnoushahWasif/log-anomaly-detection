"""Split blocks into train, validation and test.

The main split orders blocks by the time of their first line and cuts by block count: the first 60% train,
the next 20% choose thresholds, the last 20% are scored once at the end. Blocks that start in the same
second stay on one side of a cut, so every validation block starts strictly after every training block and
every test block strictly after every validation block.

The random split shuffles blocks before cutting. It exists only to measure how much that flatters scores.

Splitting by first line still lets a training block run on into the validation period. `cut_off` keeps only
each block's events from before a moment, which is what a model trained at that moment could have seen.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from logad.dataset import Blocks, Times

FRACTIONS = (0.6, 0.2, 0.2)
SEED = 20081109  # the log's first day; any fixed number would do

Index = npt.NDArray[np.intp]


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class Split:
    """Positions into the blocks table, one array per part."""

    train: Index
    valid: Index
    test: Index

    def parts(self) -> tuple[tuple[str, Index], ...]:
        return ("train", self.train), ("valid", self.valid), ("test", self.test)


def by_time(first: npt.ArrayLike, fractions: Sequence[float] = FRACTIONS) -> Split:
    times = _times(first)
    cuts = _cuts(len(times), fractions)
    # Stable, so blocks that start in the same second keep table order and the split repeats exactly.
    order = np.argsort(times, kind="stable")
    ordered = times[order]
    # Move each cut forward past blocks that start in the same second as the last block before it.
    moved = [int(np.searchsorted(ordered, ordered[cut - 1], side="right")) for cut in cuts]
    train, valid, test = np.split(order, moved)
    if not len(valid) or not len(test):
        raise SplitError("too many blocks start in the same second to cut there; use other fractions")
    return Split(train, valid, test)


def by_random(n: int, fractions: Sequence[float] = FRACTIONS, seed: int = SEED) -> Split:
    cuts = _cuts(n, fractions)
    order = np.random.default_rng(seed).permutation(n)
    train, valid, test = (np.sort(part) for part in np.split(order, cuts))
    return Split(train, valid, test)


def cut_off(blocks: Blocks, times: Times, cut: int) -> tuple[Blocks, npt.NDArray[np.bool_]]:
    """Each block's events before the cut (ms), and which blocks had already ended by then.

    A block keeps its events up to its first one at or after the cut, so an out-of-order time can't leave a
    gap in the middle of a sequence."""
    if len(times) != len(blocks.ids):
        raise SplitError(f"{len(times)} event times for {len(blocks.ids)} events")
    if not len(blocks):
        return blocks, np.zeros(0, dtype=np.bool_)
    ends = blocks.starts[1:]
    # Positions of late events, with one past the end so every block finds one.
    late = np.append(np.flatnonzero(np.asarray(times) >= cut), len(blocks.ids))
    first_late = np.minimum(late[np.searchsorted(late, blocks.starts[:-1])], ends)
    lengths = first_late - blocks.starts[:-1]
    if (lengths == 0).any():
        raise SplitError(f"{int((lengths == 0).sum())} blocks start after the cut")
    keep = np.arange(len(blocks.ids)) < np.repeat(first_late, ends - blocks.starts[:-1])
    starts = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    return Blocks(blocks.ids[keep], starts), first_late == ends


def describe(split: Split, first: npt.NDArray[np.datetime64], label: npt.NDArray[np.bool_]) -> str:
    rows = ["part    blocks    failing   share  first block starts   last block starts"]
    for name, part in split.parts():
        failing = int(label[part].sum())
        start, end = (str(t.astype("datetime64[s]")).replace("T", " ") for t in (first[part].min(), first[part].max()))
        rows.append(f"{name:<6}{len(part):>8,}{failing:>11,}{failing / len(part):>8.2%}  {start}  {end}")
    return "\n".join(rows) + "\n"


def _times(first: npt.ArrayLike) -> npt.NDArray[np.int64]:
    times = np.asarray(first)
    if times.ndim != 1:
        raise SplitError(f"first-seen times must be one column, not shape {times.shape}")
    if times.dtype.kind == "M":
        if np.isnat(times).any():
            raise SplitError(f"{int(np.isnat(times).sum())} blocks have no first-seen time")
        return times.astype(np.int64)
    if times.dtype.kind not in "iu":
        raise SplitError(f"first-seen times must be timestamps or integers, not {times.dtype}")
    return times.astype(np.int64)


def _cuts(n: int, fractions: Sequence[float]) -> list[int]:
    if len(fractions) != 3:
        raise SplitError(f"need three fractions (train, valid, test), not {len(fractions)}")
    if not all(f > 0 for f in fractions) or not math.isclose(sum(fractions), 1.0):
        raise SplitError(f"fractions must be positive and add up to 1, not {tuple(fractions)}")
    cuts = [round(n * fractions[0]), round(n * (fractions[0] + fractions[1]))]
    if not 0 < cuts[0] < cuts[1] < n:
        raise SplitError(f"{n} blocks are too few to split {tuple(fractions)}")
    return cuts
