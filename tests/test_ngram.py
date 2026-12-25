import math
from pathlib import Path

import numpy as np
import pytest

from logad.dataset import Blocks
from logad.models.ngram import ALPHA, END, START, ModelError, NGram
from logad.store import StoreError

# Normal blocks: allocate (1), receive (2) three times, then delete (5).
NORMAL = Blocks.from_lists([[1, 2, 2, 2, 5]] * 8 + [[1, 2, 2, 2, 5, 5]] * 2)


def test_counts_by_hand() -> None:
    model = NGram.fit(NORMAL, n=2)
    assert model.counts[(START,)] == {1: 10}
    assert model.counts[(2,)] == {2: 20, 5: 10}
    assert model.counts[(5,)] == {END: 10, 5: 2}
    assert model.events == 4  # 1, 2, 5 and the end marker


def test_a_normal_block_ranks_inside_the_top_two() -> None:
    rank, _ = NGram.fit(NORMAL, n=2).score(Blocks.from_lists([[1, 2, 2, 2, 5]]))
    assert rank.tolist() == [2.0]  # after a 2, another 2 is first and 5 second


def test_a_block_that_stops_early_is_caught_by_the_end_marker() -> None:
    model = NGram.fit(NORMAL, n=3)
    rank, surprise = model.score(Blocks.from_lists([[1, 2, 2, 2, 5], [1]]))
    # After (START, 1) the only continuation ever seen is 2, so the end marker ranks last.
    assert rank[1] == model.events + 1
    assert surprise[1] > surprise[0]


def test_surprise_by_hand() -> None:
    model = NGram.fit(NORMAL, n=1)  # no context: plain event frequencies
    _, surprise = model.score(Blocks.from_lists([[1]]))
    total = sum(model.counts[()].values())
    expected = max(
        -math.log((model.counts[()][1] + ALPHA) / (total + ALPHA * 5)),
        -math.log((model.counts[()][END] + ALPHA) / (total + ALPHA * 5)),
    )
    assert surprise[0] == pytest.approx(expected)


def test_an_unseen_event_ranks_last_and_scores_finite() -> None:
    model = NGram.fit(NORMAL, n=2)
    rank, surprise = model.score(Blocks.from_lists([[1, 9, 5]]))
    assert rank[0] == model.events + 1
    assert np.isfinite(surprise[0])


def test_an_unseen_context_backs_off() -> None:
    model = NGram.fit(NORMAL, n=3)
    # (9, 2) was never seen; it backs off to (2,), after which 5 is a usual next event.
    assert model._event((9, 2), 5)[0] == 2
    # Down to the empty context: 2 (30), 5 (12), then 1 and the end marker tied at 10, the end marker's id first.
    assert model._event((7, 8), 1)[0] == 4


def test_shorter_equals_fitting_with_that_n() -> None:
    rng = np.random.default_rng(0)
    blocks = Blocks.from_lists([rng.integers(0, 6, rng.integers(1, 12)).tolist() for _ in range(300)])
    big = NGram.fit(blocks, n=5)
    probe = Blocks.from_lists([rng.integers(0, 7, 8).tolist() for _ in range(50)])
    for n in (1, 2, 3, 4):
        direct = NGram.fit(blocks, n=n)
        assert big.shorter(n).counts == direct.counts
        for a, b in zip(big.shorter(n).score(probe), direct.score(probe), strict=True):
            assert np.array_equal(a, b)


def test_ties_rank_by_event_id() -> None:
    model = NGram.fit(Blocks.from_lists([[3], [4]]), n=2)
    assert model._ranks[(START,)] == {3: 1, 4: 2}


def test_save_and_load(tmp_path: Path) -> None:
    model = NGram.fit(NORMAL, n=3)
    digest = model.save(tmp_path / "ngram.npz")
    loaded = NGram.load(tmp_path / "ngram.npz", digest)
    assert loaded.n == 3
    assert loaded.counts == model.counts
    with pytest.raises(StoreError):
        NGram.load(tmp_path / "ngram.npz", "f" * 64)


def test_save_and_load_with_n_of_one(tmp_path: Path) -> None:
    model = NGram.fit(NORMAL, n=1)
    loaded = NGram.load(tmp_path / "u.npz", model.save(tmp_path / "u.npz"))
    assert loaded.counts == model.counts


@pytest.mark.parametrize("n", [0, -1])
def test_n_must_be_positive(n: int) -> None:
    with pytest.raises(ModelError, match="at least 1"):
        NGram.fit(NORMAL, n=n)


@pytest.mark.parametrize("n", [0, 4])
def test_shorter_stays_in_range(n: int) -> None:
    with pytest.raises(ModelError, match="between 1 and 3"):
        NGram.fit(NORMAL, n=3).shorter(n)


def test_no_training_blocks() -> None:
    with pytest.raises(ModelError, match="no training events"):
        NGram.fit(Blocks.from_lists([]), n=2)


def test_a_cut_off_block_teaches_no_end() -> None:
    # The second block was cut off after "allocate": it didn't end there, so it adds no end marker.
    model = NGram.fit(Blocks.from_lists([[1, 2, 5], [1]]), n=2, ended=np.array([True, False]))
    assert model.counts[(1,)] == {2: 1}
    assert model.counts[(5,)] == {END: 1}
    assert model.counts[()][END] == 1


def test_ended_flags_must_match_the_blocks() -> None:
    with pytest.raises(ModelError, match="1 ended flags for 2 blocks"):
        NGram.fit(Blocks.from_lists([[1], [2]]), n=2, ended=np.array([True]))


def test_worst_step_explains_the_surprise_score() -> None:
    model = NGram.fit(NORMAL, n=2)
    blocks = Blocks.from_lists([[1, 2, 2, 2, 5], [1, 2, 9], [1]])
    steps = model.worst(blocks)
    assert [s.surprise for s in steps] == model.score(blocks)[1].tolist()
    # 9 was never seen after 2; 2 was followed by something 30 times.
    assert (steps[1].event, steps[1].previous, steps[1].count, steps[1].total) == (9, 2, 0, 30)
    # A block that stops after allocate: the end marker never followed 1.
    assert (steps[2].event, steps[2].previous, steps[2].count) == (END, 1, 0)


def test_worst_step_reports_the_start_marker_for_a_first_event() -> None:
    step = NGram.fit(NORMAL, n=3).worst(Blocks.from_lists([[7, 2, 2, 2, 5]]))[0]
    assert (step.event, step.previous, step.count) == (7, START, 0)


def test_opening_events() -> None:
    assert NGram.fit(NORMAL, n=3).opening() == {1}
    assert NGram.fit(NORMAL, n=1).opening() == set()


def test_a_partial_block_is_not_judged_on_how_it_opens() -> None:
    model = NGram.fit(NORMAL, n=2)
    tail = Blocks.from_lists([[2, 2, 5]])  # a normal block whose allocate line came before the log
    whole = model.worst(tail)[0]
    assert (whole.event, whole.previous, whole.count) == (2, START, 0)
    cut = model.worst(tail, partial=np.array([True]))[0]
    assert cut.surprise < whole.surprise
    assert cut.count > 0


def test_a_partial_block_shorter_than_its_context_is_judged_on_its_end() -> None:
    model = NGram.fit(NORMAL, n=4)
    step = model.worst(Blocks.from_lists([[5]]), partial=np.array([True]))[0]
    assert (step.event, step.previous, step.context) == (END, 5, 1)


def test_the_context_length_shows_a_back_off() -> None:
    model = NGram.fit(NORMAL, n=2)
    # 9 was never logged, so the step after it backs off to no context at all.
    step = model.worst(Blocks.from_lists([[1, 9, 2, 2, 2, 5]]))[0]
    assert (step.event, step.context) == (9, 1)
    after = model.worst(Blocks.from_lists([[9]]), partial=np.array([True]))[0]
    assert (after.event, after.previous, after.context) == (END, 9, 0)


def test_partial_flags_must_match_the_blocks() -> None:
    with pytest.raises(ModelError, match="1 partial flags for 2 blocks"):
        NGram.fit(NORMAL, n=2).worst(Blocks.from_lists([[1], [2]]), partial=np.array([True]))


def test_repeated_blocks_count_once_each() -> None:
    """Distinct sequences are fitted and scored once; the counts and row order must not show it."""
    blocks = Blocks.from_lists([[1, 2], [3], [1, 2], [1, 2], [3]])
    ended = np.array([True, True, False, True, True])
    model = NGram.fit(blocks, 2, ended)
    assert model.counts[()] == {1: 3, 2: 3, END: 4, 3: 2}
    assert model.counts[(2,)] == {END: 2}  # the cut-off copy teaches no end
    _, surprise = model.score(blocks)
    one_by_one = [model.score(Blocks.from_lists([b]))[1][0] for b in ([1, 2], [3], [1, 2], [1, 2], [3])]
    assert surprise.tolist() == one_by_one


def test_scoring_no_blocks() -> None:
    model = NGram.fit(Blocks.from_lists([[1]]), 2)
    rank, surprise = model.score(Blocks.from_lists([]))
    assert len(rank) == len(surprise) == 0


def test_plus_equals_fitting_on_both() -> None:
    more = [[1, 2, 5], [9]]
    both = NGram.fit(Blocks.from_lists([[1, 2, 2, 2, 5]] * 8 + [[1, 2, 2, 2, 5, 5]] * 2 + more), 3)
    model = NGram.fit(NORMAL, 3)
    before = {ctx: dict(c) for ctx, c in model.counts.items()}
    assert model.plus(NGram.fit(Blocks.from_lists(more), 3)).counts == both.counts
    assert model.counts == before  # adding leaves the first model alone


def test_plus_needs_the_same_n() -> None:
    with pytest.raises(ModelError, match="can't add an n = 2 model to an n = 3 one"):
        NGram.fit(NORMAL, 3).plus(NGram.fit(NORMAL, 2))
