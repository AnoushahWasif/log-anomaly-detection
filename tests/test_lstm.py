from pathlib import Path

import numpy as np
import pytest

from logad import store
from logad.dataset import Blocks
from logad.models.lstm import LSTM, ModelError

# Normal blocks: allocate (1), receive (2) three times, then delete (5), sometimes twice.
NORMAL = Blocks.from_lists([[1, 2, 2, 2, 5]] * 30 + [[1, 2, 2, 2, 5, 5]] * 10)


@pytest.fixture(scope="module")
def model() -> LSTM:
    return LSTM.fit(NORMAL, epochs=60)


def test_normal_blocks_score_low_and_broken_ones_high(model: LSTM) -> None:
    rank, surprise = model.score(Blocks.from_lists([[1, 2, 2, 2, 5], [1, 5, 2, 2, 2], [1]]))
    assert rank[0] <= 2
    # Out of order, and a block that stops after its first line, are both far more surprising.
    assert surprise[1] > surprise[0] + 2
    assert surprise[2] > surprise[0] + 2


def test_an_event_never_seen_next_ranks_last_with_infinite_surprise(model: LSTM) -> None:
    rank, surprise = model.score(Blocks.from_lists([[1, 9, 5]]))
    assert rank[0] == model.events + 1
    assert surprise[0] == np.inf


def test_a_template_never_seen_still_feeds_the_window(model: LSTM) -> None:
    # 9 is unknown as input too; the step after it is scored, not refused.
    assert model._encode((9, 1, 2))[0] == 1
    assert len(model.score(Blocks.from_lists([[9, 9]]))[0]) == 1


def test_the_end_marker_and_events_are_the_outputs(model: LSTM) -> None:
    assert sorted(model.outputs.tolist()) == [-2, 1, 2, 5]
    assert model.inputs.tolist() == [1, 2, 5]


def test_the_same_seed_repeats() -> None:
    blocks = Blocks.from_lists([[1, 2, 5], [1, 2, 2, 2, 5]])
    first = LSTM.fit(NORMAL, epochs=3).score(blocks)[1]
    again = LSTM.fit(NORMAL, epochs=3).score(blocks)[1]
    assert np.allclose(first, again)
    assert not np.allclose(first, LSTM.fit(NORMAL, epochs=3, seed=1).score(blocks)[1])


def test_save_and_load(model: LSTM, tmp_path: Path) -> None:
    digest = model.save(tmp_path / "lstm.npz")
    loaded = LSTM.load(tmp_path / "lstm.npz", digest)
    blocks = Blocks.from_lists([[1, 2, 2, 2, 5], [1, 5]])
    for a, b in zip(model.score(blocks), loaded.score(blocks), strict=True):
        assert np.array_equal(a, b)


def test_weights_of_another_shape_are_refused(tmp_path: Path) -> None:
    digest = store.save_arrays(
        tmp_path / "bad.npz", {"weight:out.bias": np.zeros(3), "inputs": np.arange(2), "outputs": np.arange(4)}
    )
    with pytest.raises(ModelError, match="doesn't hold this network's weights"):
        LSTM.load(tmp_path / "bad.npz", digest)


def test_scoring_no_blocks(model: LSTM) -> None:
    rank, surprise = model.score(Blocks.from_lists([]))
    assert (len(rank), len(surprise)) == (0, 0)


def test_bad_settings_are_refused() -> None:
    with pytest.raises(ModelError, match="epochs"):
        LSTM.fit(NORMAL, epochs=0)
    with pytest.raises(ModelError, match="no training events"):
        LSTM.fit(Blocks.from_lists([]))
