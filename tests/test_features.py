import math

import numpy as np
import pytest

from logad.dataset import Blocks, DatasetError
from logad.features import Vocabulary

# Template 3 is in every training block, 5 in one of three, 8 in two.
TRAIN = Blocks.from_lists([[3, 3, 8], [3, 5], [8, 3, 3, 3]])


def test_vocabulary_columns_and_idf() -> None:
    vocab = Vocabulary.fit(TRAIN)
    assert vocab.templates.tolist() == [3, 5, 8]
    assert vocab.width == 4
    expected = [math.log(4 / (1 + df)) + 1 for df in (3, 1, 2, 0)]
    assert vocab.idf == pytest.approx(expected)


def test_counts_by_hand() -> None:
    counts = Vocabulary.fit(TRAIN).counts(TRAIN)
    assert counts.dtype == np.float32
    assert counts.tolist() == [[2, 0, 1, 0], [1, 1, 0, 0], [3, 0, 1, 0]]


def test_templates_first_seen_later_go_to_the_last_column() -> None:
    vocab = Vocabulary.fit(TRAIN)
    # 4 sits between known ids, 0 below them, 99 past the end.
    counts = vocab.counts(Blocks.from_lists([[4, 3], [0, 99, 99], [5]]))
    assert counts.tolist() == [[1, 0, 0, 1], [0, 0, 0, 3], [0, 1, 0, 0]]


def test_tfidf_weights_counts() -> None:
    vocab = Vocabulary.fit(TRAIN)
    blocks = Blocks.from_lists([[3, 3, 5, 77]])
    assert vocab.tfidf(blocks)[0] == pytest.approx(vocab.counts(blocks)[0] * vocab.idf)
    # The rarer template outweighs the common one even at half the count.
    weights = vocab.tfidf(blocks)[0]
    assert weights[1] > weights[0] / 2


def test_transforming_learns_nothing() -> None:
    vocab = Vocabulary.fit(TRAIN)
    before = (vocab.templates.copy(), vocab.idf.copy())
    vocab.counts(Blocks.from_lists([[1, 2, 3], [9]]))
    assert np.array_equal(vocab.templates, before[0])
    assert np.array_equal(vocab.idf, before[1])


def test_no_blocks_to_transform() -> None:
    assert Vocabulary.fit(TRAIN).counts(Blocks.from_lists([])).shape == (0, 4)


def test_no_training_blocks() -> None:
    with pytest.raises(DatasetError, match="no training blocks"):
        Vocabulary.fit(Blocks.from_lists([]))


def test_size_on_a_realistic_shape() -> None:
    rng = np.random.default_rng(0)
    lengths = rng.integers(2, 40, 20_000)
    ids = rng.integers(0, 46, int(lengths.sum())).astype(np.int32)
    blocks = Blocks(ids, np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))
    counts = Vocabulary.fit(blocks).counts(blocks)
    assert counts.shape == (20_000, 47)
    assert counts.sum() == lengths.sum()
    assert counts.nbytes == 20_000 * 47 * 4
