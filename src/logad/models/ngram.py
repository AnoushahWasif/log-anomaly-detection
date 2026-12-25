"""n-gram next-event model: the counting version of DeepLog (Du et al., CCS 2017).

Trained on normal blocks only. For every context (the n-1 events before a position) it counts which event
came next. A start marker pads the front, and an end marker is the event after the last line, so a block
that stops early (a write that never finished) is a surprise too. An unseen context backs off to its
longest seen suffix; the empty context is always seen.

Two scores per block, both the worst over its events:
- rank: where the actual next event ranks among the context's continuations, most common first (ties by
  event id). An event never seen after that context ranks last, at V + 1, V being the number of distinct
  next events. DeepLog's rule "flag a block with any event outside the top k" is the threshold rank > k.
- surprise: -log P(event | context), smoothed by adding ALPHA to every count so a never-seen event gets a
  large but finite score.

Counts for the longest n also hold every shorter n, so one fit serves every n up to it (`shorter`).
"""

import math
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt

from logad import store
from logad.dataset import Blocks, Scores

START, END, PAD = -1, -2, -3
ALPHA = 0.1
K = 9  # DeepLog's g for HDFS: the label-free choice of k

Context = tuple[int, ...]


class ModelError(ValueError):
    pass


@dataclass(frozen=True)
class Step:
    """A block's most surprising step: event came after previous, and the context it was judged in had been
    followed by it count times out of total in normal training."""

    surprise: float
    event: int
    previous: int
    count: int
    total: int
    context: int  # events of context it was judged in, after backing off; 0 means none at all


class NGram:
    def __init__(self, n: int, counts: dict[Context, Counter[int]]) -> None:
        if n < 1:
            raise ModelError(f"n must be at least 1, not {n}")
        if () not in counts:
            raise ModelError("no training events")
        self.n = n
        self.counts = counts
        self.events = len(counts[()])  # V: distinct next events seen, the end marker included
        self._ranks = {
            ctx: {e: r for r, (e, _) in enumerate(sorted(c.items(), key=lambda x: (-x[1], x[0])), start=1)}
            for ctx, c in counts.items()
        }
        self._totals = {ctx: sum(c.values()) for ctx, c in counts.items()}

    @classmethod
    def fit(cls, blocks: Blocks, n: int, ended: npt.NDArray[np.bool_] | None = None) -> Self:
        """ended marks blocks that really finished; the rest (cut off mid-way) get no end marker."""
        if n < 1:
            raise ModelError(f"n must be at least 1, not {n}")
        if ended is None:
            ended = np.ones(len(blocks), dtype=np.bool_)
        if len(ended) != len(blocks):
            raise ModelError(f"{len(ended)} ended flags for {len(blocks)} blocks")
        # Many blocks log exactly the same events, so each distinct sequence is counted once, by its weight.
        # A Counter keeps first-seen order, so the counts and the saved file match a block-by-block pass.
        distinct = Counter(zip(_sequences(blocks), ended.tolist(), strict=True))
        counts: defaultdict[Context, Counter[int]] = defaultdict(Counter)
        for (events, done), weight in distinct.items():
            padded = (START,) * (n - 1) + events + ((END,) if done else ())
            for i in range(n - 1, len(padded)):
                event = padded[i]
                for length in range(n):
                    counts[padded[i - length : i]][event] += weight
        return cls(n, dict(counts))

    def shorter(self, n: int) -> Self:
        """The same model with contexts cut to n - 1 events: identical to fitting with n."""
        if not 1 <= n <= self.n:
            raise ModelError(f"n must be between 1 and {self.n}, not {n}")
        # Contexts start with START padding up to the fitted n; for a smaller n, drop the extra padding.
        kept = {ctx: c for ctx, c in self.counts.items() if len(ctx) < n}
        return type(self)(n, kept)

    def plus(self, other: Self) -> Self:
        """The model fitted on both training sets together."""
        if other.n != self.n:
            raise ModelError(f"can't add an n = {other.n} model to an n = {self.n} one")
        counts = {ctx: c.copy() for ctx, c in self.counts.items()}
        for ctx, c in other.counts.items():
            counts.setdefault(ctx, Counter()).update(c)
        return type(self)(self.n, counts)

    def score(self, blocks: Blocks) -> tuple[Scores, Scores]:
        """Worst rank and worst surprise in each block."""
        row: dict[Context, int] = {}
        rows = np.array([row.setdefault(events, len(row)) for events in _sequences(blocks)], dtype=np.intp)
        worst_rank, worst_surprise = np.empty(len(row)), np.empty(len(row))
        for b, events in enumerate(row):
            padded = (START,) * (self.n - 1) + events + (END,)
            rank, surprise = 0, 0.0
            for i in range(self.n - 1, len(padded)):
                r, s = self._event(padded[i - self.n + 1 : i], padded[i])
                rank, surprise = max(rank, r), max(surprise, s)
            worst_rank[b], worst_surprise[b] = rank, surprise
        return worst_rank[rows], worst_surprise[rows]

    def opening(self) -> set[int]:
        """Events that begin a normal training block. Empty for n = 1, which keeps no start context."""
        return set(self.counts.get((START,) * (self.n - 1), {})) if self.n > 1 else set()

    def worst(self, blocks: Blocks, partial: npt.NDArray[np.bool_] | None = None) -> list[Step]:
        """Each block's most surprising step (the first one on a tie), to explain its surprise score.

        A partial block began before the log did, so it gets no start marker and its first n - 1 events serve
        only as context: what it opens with says nothing about it."""
        if partial is None:
            partial = np.zeros(len(blocks), dtype=np.bool_)
        if len(partial) != len(blocks):
            raise ModelError(f"{len(partial)} partial flags for {len(blocks)} blocks")
        found = []
        ids = blocks.ids.tolist()
        bounds = zip(blocks.starts[:-1].tolist(), blocks.starts[1:].tolist(), partial.tolist(), strict=True)
        for start, end, cut in bounds:
            events = ids[start:end]
            padded = ([] if cut else [START] * (self.n - 1)) + events + [END]
            best: Step | None = None
            for i in range(min(self.n - 1, len(events)) if cut else self.n - 1, len(padded)):
                context = self._known(tuple(padded[max(i - self.n + 1, 0) : i]))
                count, total = self.counts[context].get(padded[i], 0), self._totals[context]
                surprise = self._surprise(count, total)
                if best is None or surprise > best.surprise:
                    previous = padded[i - 1] if i else START
                    best = Step(surprise, padded[i], previous, count, total, len(context))
            if best is None:  # pragma: no cover - every block has at least its end marker
                raise ModelError("a block with no steps")
            found.append(best)
        return found

    def _event(self, context: Context, event: int) -> tuple[int, float]:
        context = self._known(context)
        rank = self._ranks[context].get(event, self.events + 1)
        return rank, self._surprise(self.counts[context].get(event, 0), self._totals[context])

    def _known(self, context: Context) -> Context:
        """The longest seen suffix of a context; the empty one is always seen."""
        while context not in self.counts:
            context = context[1:]
        return context

    def _surprise(self, count: int, total: int) -> float:
        return -math.log((count + ALPHA) / (total + ALPHA * (self.events + 1)))

    def save(self, path: Path) -> str:
        width = max(self.n - 1, 1)
        rows = [(ctx, e, c) for ctx, counter in self.counts.items() for e, c in counter.items()]
        contexts = np.full((len(rows), width), PAD, dtype=np.int32)
        for i, (ctx, _, _) in enumerate(rows):
            contexts[i, : len(ctx)] = ctx
        return store.save_arrays(
            path,
            {
                "n": np.array(self.n),
                "contexts": contexts,
                "lengths": np.array([len(ctx) for ctx, _, _ in rows], dtype=np.int32),
                "events": np.array([e for _, e, _ in rows], dtype=np.int32),
                "counts": np.array([c for _, _, c in rows], dtype=np.int64),
            },
        )

    @classmethod
    def load(cls, path: Path, sha256: str) -> Self:
        saved = store.load_arrays(path, sha256)
        counts: dict[Context, Counter[int]] = {}
        for row, length, event, count in zip(
            saved["contexts"].tolist(),
            saved["lengths"].tolist(),
            saved["events"].tolist(),
            saved["counts"].tolist(),
            strict=True,
        ):
            counts.setdefault(tuple(row[:length]), Counter())[event] = count
        return cls(int(saved["n"]), counts)


def _sequences(blocks: Blocks) -> Iterator[Context]:
    ids = blocks.ids.tolist()
    for start, end in pairwise(blocks.starts.tolist()):
        yield tuple(ids[start:end])
