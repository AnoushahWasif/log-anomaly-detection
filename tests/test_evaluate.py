import numpy as np
import pytest

from logad.evaluate import MetricError, Point, at_budget, at_threshold, average_precision, best_threshold, interval

# Ten blocks, best score first; three fail, at ranks 1, 3 and 6.
SCORES = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0])
LABELS = np.array([True, False, True, False, False, True, False, False, False, False])

# Same three failures, but a yes/no rule: four blocks flagged, two of them failing.
FLAGGED = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=float)
FLAGGED_LABELS = np.array([True, True, False, False, True, False, False, False, False, False])


def test_point() -> None:
    point = Point(alerts=4, caught=2, failing=3)
    assert (point.recall, point.precision, point.f1) == (2 / 3, 0.5, 4 / 7)
    assert Point(alerts=0, caught=0, failing=3).precision == 0.0


def test_at_budget_by_hand() -> None:
    point = at_budget(SCORES, LABELS, per_1000=300)
    assert (point.alerts, point.caught, point.failing) == (3, 2, 3)
    assert at_budget(SCORES, LABELS, per_1000=1000).recall == 1.0
    assert at_budget(SCORES, LABELS, per_1000=1000).precision == 0.3


def test_at_budget_takes_the_expected_share_of_a_tie() -> None:
    # Two alerts, four tied blocks at the top with two failures among them: one failure expected.
    point = at_budget(FLAGGED, FLAGGED_LABELS, per_1000=200)
    assert (point.alerts, point.caught) == (2, 1.0)


def test_at_budget_ignores_table_order() -> None:
    rng = np.random.default_rng(0)
    scores = rng.integers(0, 5, 1000).astype(float)
    labels = rng.random(1000) < 0.1
    first = at_budget(scores, labels, per_1000=37)
    for _ in range(5):
        order = rng.permutation(1000)
        assert at_budget(scores[order], labels[order], per_1000=37) == pytest.approx(first)


def test_at_budget_when_every_score_is_equal() -> None:
    point = at_budget(np.zeros(10), LABELS, per_1000=200)
    assert point.caught == pytest.approx(0.6)  # two alerts at the 30% failure share


@pytest.mark.parametrize("per_1000", [0, -5, 1000.5, 2000])
def test_at_budget_refuses_a_budget_out_of_range(per_1000: float) -> None:
    with pytest.raises(MetricError, match="budget must be"):
        at_budget(SCORES, LABELS, per_1000)


def test_at_budget_refuses_less_than_one_alert() -> None:
    with pytest.raises(MetricError, match="less than one alert"):
        at_budget(SCORES, LABELS, per_1000=50)


def test_average_precision_by_hand() -> None:
    # Precision at each failure found: 1/1, 2/3, 3/6.
    assert average_precision(SCORES, LABELS) == pytest.approx((1 + 2 / 3 + 3 / 6) / 3)


def test_average_precision_treats_a_tie_as_one_step() -> None:
    # Four flagged (2 of 3 failures, precision 1/2), then all ten (the last one, precision 3/10).
    assert average_precision(FLAGGED, FLAGGED_LABELS) == pytest.approx(2 / 3 * 1 / 2 + 1 / 3 * 3 / 10)
    assert average_precision(np.zeros(10), LABELS) == pytest.approx(0.3)


def test_average_precision_ignores_table_order() -> None:
    order = np.random.default_rng(1).permutation(10)
    assert average_precision(FLAGGED[order], FLAGGED_LABELS[order]) == pytest.approx(
        average_precision(FLAGGED, FLAGGED_LABELS)
    )


def test_average_precision_bounds() -> None:
    assert average_precision(LABELS.astype(float), LABELS) == 1.0
    rng = np.random.default_rng(2)
    labels = rng.random(100_000) < 0.03
    assert average_precision(rng.random(100_000), labels) == pytest.approx(labels.mean(), abs=0.005)


def test_infinite_scores_sort_first_and_last() -> None:
    scores = np.array([np.inf, 1.0, 0.0, -np.inf])
    labels = np.array([True, False, False, False])
    assert average_precision(scores, labels) == 1.0
    assert at_budget(scores, labels, per_1000=250).recall == 1.0
    assert best_threshold(scores, labels) == np.inf


def test_best_threshold_prefers_fewer_alerts_on_a_tie() -> None:
    # Flagging the top 3 and the top 6 both give F1 2/3; the top 3 is fewer alerts.
    assert best_threshold(SCORES, LABELS) == 0.7


def test_at_threshold() -> None:
    point = at_threshold(SCORES, LABELS, 0.7)
    assert (point.alerts, point.caught, point.failing) == (3, 2, 3)
    assert at_threshold(SCORES, LABELS, 2.0).alerts == 0


def test_interval_brackets_the_estimate_and_repeats() -> None:
    rng = np.random.default_rng(3)
    labels = rng.random(2000) < 0.1
    scores = labels + rng.normal(0, 1, 2000)
    low, high = interval(average_precision, scores, labels, rounds=200)
    assert low < average_precision(scores, labels) < high
    assert (low, high) == interval(average_precision, scores, labels, rounds=200)
    assert (low, high) != interval(average_precision, scores, labels, rounds=200, seed=1)


def test_interval_narrows_with_more_blocks() -> None:
    rng = np.random.default_rng(4)
    labels = rng.random(20_000) < 0.1
    scores = labels + rng.normal(0, 1, 20_000)
    small = interval(average_precision, scores[:1000], labels[:1000], rounds=200)
    large = interval(average_precision, scores, labels, rounds=200)
    assert large[1] - large[0] < small[1] - small[0]


@pytest.mark.parametrize("rounds", [-1, 0, 1])
def test_interval_refuses_too_few_rounds(rounds: int) -> None:
    with pytest.raises(MetricError, match="rounds"):
        interval(average_precision, SCORES, LABELS, rounds=rounds)


@pytest.mark.parametrize(
    ("scores", "labels", "message"),
    [
        (SCORES[:5], LABELS, "same length"),
        (SCORES.reshape(2, 5), LABELS.reshape(2, 5), "same length"),
        (SCORES, LABELS.astype(int), "True .failing. or False"),
        (SCORES.astype(str), LABELS, "must be numbers"),
        (np.array([0.1, np.nan, np.nan]), np.array([True, False, False]), "2 scores are NaN"),
        (SCORES, np.zeros(10, dtype=bool), "no failing blocks"),
        (np.array([]), np.array([], dtype=bool), "no failing blocks"),
    ],
)
def test_bad_input_is_refused(scores: np.ndarray, labels: np.ndarray, message: str) -> None:
    for metric in (average_precision, best_threshold):
        with pytest.raises(MetricError, match=message):
            metric(scores, labels)
    with pytest.raises(MetricError, match=message):
        at_budget(scores, labels, per_1000=500)
    with pytest.raises(MetricError, match=message):
        at_threshold(scores, labels, 0.5)


def test_integer_scores_are_fine() -> None:
    assert average_precision(FLAGGED.astype(int), FLAGGED_LABELS) == pytest.approx(
        average_precision(FLAGGED, FLAGGED_LABELS)
    )
