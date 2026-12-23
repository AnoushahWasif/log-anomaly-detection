import numpy as np
import pytest

from logad.analysis import AnalysisError, Signature, missed_by_all, misses, signatures, twins
from logad.dataset import Blocks

NORMAL = Blocks.from_lists([[1, 2, 2, 2, 5], [1, 2, 2, 2, 5, 5], [1, 2, 2, 2, 5]])


def test_misses_use_the_same_cut_as_at_threshold() -> None:
    scores = np.array([0.9, 0.5, 0.2, 0.5])
    labels = np.array([True, True, True, False])
    # 0.5 is flagged (score >= threshold), so only the 0.2 failure is missed; normal blocks never count.
    assert misses(scores, labels, 0.5).tolist() == [False, False, True, False]


def test_missed_by_all() -> None:
    found = missed_by_all({"a": np.array([True, True, False]), "b": np.array([True, False, False])})
    assert found.tolist() == [True, False, False]


def test_twins_by_counts_and_by_sequence() -> None:
    blocks = Blocks.from_lists([[1, 2, 2, 2, 5], [2, 1, 2, 5, 2], [1, 2, 9], [1, 2, 2, 2, 5]])
    which = np.array([True, True, True, False])
    found = twins(blocks, which, NORMAL)
    # Same sequence; same counts in another order; neither; not asked about.
    assert found.sequence.tolist() == [True, False, False, False]
    assert found.counts.tolist() == [True, True, False, False]


def test_signatures_count_the_group_and_the_normal_blocks() -> None:
    blocks = Blocks.from_lists([[1, 2, 5], [5, 2, 1, 1], [1, 9], [3]])
    rows = signatures(blocks, np.array([True, True, True, False]), NORMAL, top=5)
    assert rows == [Signature((1, 2, 5), 2, 3), Signature((1, 9), 1, 0)]


def test_empty_groups() -> None:
    assert twins(NORMAL, np.zeros(3, bool), NORMAL).counts.tolist() == [False] * 3
    assert signatures(NORMAL, np.zeros(3, bool), NORMAL) == []


def test_mismatched_lengths_are_refused() -> None:
    with pytest.raises(AnalysisError, match="2 scores for 3 labels"):
        misses(np.zeros(2), np.zeros(3, bool), 0.5)
    with pytest.raises(AnalysisError, match="different numbers of blocks"):
        missed_by_all({"a": np.zeros(2, bool), "b": np.zeros(3, bool)})
    with pytest.raises(AnalysisError, match="no detectors"):
        missed_by_all({})
    with pytest.raises(AnalysisError, match="2 flags for 3 blocks"):
        twins(NORMAL, np.zeros(2, bool), NORMAL)
    with pytest.raises(AnalysisError, match="2 flags for 3 blocks"):
        signatures(NORMAL, np.zeros(2, bool), NORMAL)
