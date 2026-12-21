import numpy as np
import pytest

from logad.split import FRACTIONS, Split, SplitError, by_random, by_time, describe


def assert_partition(split: Split, n: int) -> None:
    joined = np.concatenate([split.train, split.valid, split.test])
    assert len(joined) == n
    assert np.array_equal(np.sort(joined), np.arange(n))


def assert_ordered(split: Split, times: np.ndarray) -> None:
    assert times[split.train].max() < times[split.valid].min()
    assert times[split.valid].max() < times[split.test].min()


def test_time_split_sizes_and_order() -> None:
    times = np.arange(100, dtype=np.int64)
    split = by_time(times)
    assert (len(split.train), len(split.valid), len(split.test)) == (60, 20, 20)
    assert_partition(split, 100)
    assert_ordered(split, times)


def test_time_split_returns_positions_in_the_original_order() -> None:
    times = np.array([50, 10, 40, 0, 30, 20, 90, 70, 60, 80])
    split = by_time(times)
    assert sorted(times[split.train]) == [0, 10, 20, 30, 40, 50]
    assert sorted(times[split.valid]) == [60, 70]
    assert sorted(times[split.test]) == [80, 90]
    assert_ordered(split, times)


def test_blocks_starting_in_the_same_second_stay_together() -> None:
    # A plain 60% cut (12 of 20) would fall between the four blocks at second 10.
    times = np.array([*range(10), 10, 10, 10, 10, *range(14, 20)])
    split = by_time(times)
    assert sorted(times[split.train]) == [*range(10), 10, 10, 10, 10]
    assert sorted(times[split.valid]) == [14, 15]
    assert sorted(times[split.test]) == [16, 17, 18, 19]
    assert_ordered(split, times)


def test_ties_never_cross_a_cut_on_random_data() -> None:
    rng = np.random.default_rng(0)
    for _ in range(50):
        times = rng.integers(0, 200, size=1000)
        split = by_time(times)
        assert_partition(split, 1000)
        assert_ordered(split, times)


def test_time_split_takes_timestamps() -> None:
    times = np.datetime64("2008-11-09T20:35:18", "ms") + np.arange(20)[::-1] * np.timedelta64(1, "s")
    split = by_time(times)
    assert_partition(split, 20)
    assert_ordered(split, times)


def test_time_split_repeats_exactly() -> None:
    times = np.random.default_rng(1).integers(0, 50, size=500)
    first, again = by_time(times), by_time(times)
    for (_, a), (_, b) in zip(first.parts(), again.parts(), strict=True):
        assert np.array_equal(a, b)


@pytest.mark.parametrize("times", [np.zeros(100, dtype=np.int64), np.array([1, 2, 3, 4, 5, 5, 5, 5, 8, 9])])
def test_a_cut_that_would_leave_a_part_empty_is_refused(times: np.ndarray) -> None:
    with pytest.raises(SplitError, match="same second"):
        by_time(times)


def test_missing_times_are_refused() -> None:
    times = np.array(["2008-11-09T20:35:18", "NaT", "2008-11-10T00:00:00"] * 4, dtype="datetime64[ms]")
    with pytest.raises(SplitError, match="4 blocks have no first-seen time"):
        by_time(times)


@pytest.mark.parametrize(
    ("times", "message"),
    [
        (np.array([[1, 2], [3, 4]]), "one column"),
        (np.array([1.5, 2.5, 3.5]), "timestamps or integers"),
        (np.array(["a", "b", "c"]), "timestamps or integers"),
    ],
)
def test_bad_time_columns_are_refused(times: np.ndarray, message: str) -> None:
    with pytest.raises(SplitError, match=message):
        by_time(times)


@pytest.mark.parametrize(
    "fractions", [(0.5, 0.5), (0.6, 0.2, 0.1), (0.6, 0.5, -0.1), (1.0, 0.0, 0.0), (0.4, 0.2, 0.2, 0.2)]
)
def test_bad_fractions_are_refused(fractions: tuple[float, ...]) -> None:
    with pytest.raises(SplitError, match="fractions"):
        by_time(np.arange(100), fractions)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_too_few_blocks_are_refused(n: int) -> None:
    with pytest.raises(SplitError, match="too few"):
        by_time(np.arange(n))


def test_random_split_sizes_and_seed() -> None:
    split = by_random(1000)
    assert (len(split.train), len(split.valid), len(split.test)) == (600, 200, 200)
    assert_partition(split, 1000)
    assert np.array_equal(split.test, by_random(1000).test)
    assert not np.array_equal(split.test, by_random(1000, seed=1).test)


def test_random_split_mixes_time() -> None:
    # Positions stand in for time order here: a random split puts late blocks in training.
    split = by_random(1000, FRACTIONS)
    assert split.train.max() > split.test.min()


def test_describe() -> None:
    first = np.array(["2008-11-09T20:35:18"] * 6 + ["2008-11-10T08:00:00"] * 2 + ["2008-11-11T11:16:28"] * 2)
    label = np.array([False, True, False, False, False, False, True, True, False, False])
    split = by_time(first.astype("datetime64[ms]"))
    lines = describe(split, first.astype("datetime64[ms]"), label).splitlines()
    assert lines[1].split() == ["train", "6", "1", "16.67%", "2008-11-09", "20:35:18", "2008-11-09", "20:35:18"]
    assert lines[2].split()[:4] == ["valid", "2", "2", "100.00%"]
    assert lines[3].split()[:4] == ["test", "2", "0", "0.00%"]
