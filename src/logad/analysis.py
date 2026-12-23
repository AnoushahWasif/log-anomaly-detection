"""Error analysis: which failures are missed, and could anything have caught them?

- misses: failing blocks a detector leaves below its threshold (a block is flagged at score >= threshold,
  as in evaluate.at_threshold).
- twins: whether a block has a normal twin in a reference set, one with exactly the same event counts or
  exactly the same event sequence. A failure with a count twin looks normal to every count-based model; one
  with a sequence twin looks normal to every model that only sees which events happened and in what order.
- signatures: the most common template sets in a group of blocks, with how many normal blocks share each.
"""

from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from logad.dataset import Blocks, Labels, Scores

Mask = npt.NDArray[np.bool_]


class AnalysisError(ValueError):
    pass


def misses(scores: Scores, labels: Labels, threshold: float) -> Mask:
    if len(scores) != len(labels):
        raise AnalysisError(f"{len(scores)} scores for {len(labels)} labels")
    return np.asarray(labels & (scores < threshold), dtype=np.bool_)


def missed_by_all(missed: Mapping[str, Mask]) -> Mask:
    if not missed:
        raise AnalysisError("no detectors to compare")
    lengths = {len(m) for m in missed.values()}
    if len(lengths) != 1:
        raise AnalysisError(f"detectors scored different numbers of blocks: {sorted(lengths)}")
    return np.asarray(np.logical_and.reduce(list(missed.values())), dtype=np.bool_)


@dataclass(frozen=True)
class Twins:
    counts: Mask  # an identical count vector exists among the reference blocks
    sequence: Mask  # an identical event sequence exists among the reference blocks


def twins(blocks: Blocks, which: Mask, reference: Blocks) -> Twins:
    """For each block where `which` is set, look for an identical normal block in `reference`."""
    if len(which) != len(blocks):
        raise AnalysisError(f"{len(which)} flags for {len(blocks)} blocks")
    sequences = set(_sequences(reference))
    counts = {_counts(s) for s in sequences}
    same_counts, same_sequence = np.zeros(len(blocks), bool), np.zeros(len(blocks), bool)
    for i, seq in enumerate(_sequences(blocks)):
        if which[i]:
            same_sequence[i] = seq in sequences
            same_counts[i] = _counts(seq) in counts
    return Twins(same_counts, same_sequence)


@dataclass(frozen=True)
class Signature:
    templates: tuple[int, ...]
    blocks: int  # how many blocks in the group have exactly this set of templates
    normal: int  # how many normal reference blocks have it too


def signatures(blocks: Blocks, which: Mask, normal: Blocks, top: int = 10) -> list[Signature]:
    if len(which) != len(blocks):
        raise AnalysisError(f"{len(which)} flags for {len(blocks)} blocks")
    group = Counter(tuple(sorted(set(s))) for i, s in enumerate(_sequences(blocks)) if which[i])
    known = Counter(tuple(sorted(set(s))) for s in _sequences(normal))
    return [Signature(t, n, known[t]) for t, n in group.most_common(top)]


def _sequences(blocks: Blocks) -> Iterator[tuple[int, ...]]:
    ids = blocks.ids.tolist()
    for start, end in zip(blocks.starts[:-1].tolist(), blocks.starts[1:].tolist(), strict=True):
        yield tuple(ids[start:end])


def _counts(sequence: Sequence[int]) -> tuple[tuple[int, int], ...]:
    return tuple(sorted(Counter(sequence).items()))
