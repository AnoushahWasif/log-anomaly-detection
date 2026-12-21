from pathlib import Path

import numpy as np
import pytest

from logad.models.pca import PCA, ModelError, q_statistic
from logad.store import StoreError

rng = np.random.default_rng(0)
BASIS = rng.normal(0, 1, (2, 6))


def plane(n: int) -> np.ndarray:
    """Points near a 2-D plane in 6-D: big spread along two directions, small noise elsewhere."""
    return rng.normal(0, 10, (n, 2)) @ BASIS + rng.normal(0, 0.1, (n, 6))


TRAIN = plane(5000)


def test_a_block_off_the_normal_subspace_scores_highest() -> None:
    model = PCA.fit(TRAIN)
    assert model.components.shape == (2, 6)
    blocks = np.vstack([plane(100), TRAIN[:1] + np.array([0, 0, 0, 0, 0, 5.0])])
    scores = model.score(blocks)
    assert scores.argmax() == 100
    assert scores[100] > model.threshold > np.median(scores[:100])


def test_q_threshold_matches_its_false_alarm_rate() -> None:
    # Two strong directions, four of pure noise: fresh normal blocks should exceed the threshold at about alpha.
    def sample(n: int) -> np.ndarray:
        return np.hstack([rng.normal(0, 10, (n, 2)), rng.normal(0, 1, (n, 4))])

    model = PCA.fit(sample(20_000), variance=0.9, alpha=0.05)
    assert model.components.shape[0] == 2
    rate = (model.score(sample(20_000)) > model.threshold).mean()
    assert 0.04 < rate < 0.06


def test_one_discarded_direction_gives_the_chi_squared_quantile() -> None:
    # SPE = lambda * chi2(1); its 99.9% point is 10.83 * lambda.
    assert q_statistic(np.array([2.0]), 0.001) == pytest.approx(2 * 10.828, rel=0.05)


def test_an_uneven_spectrum_falls_back_and_stays_sensible() -> None:
    discarded = np.array([1.0, *[0.001] * 1000])  # Jackson-Mudholkar's h0 goes negative here
    threshold = q_statistic(discarded, 0.001)
    assert np.isfinite(threshold)
    assert threshold > discarded.sum()  # above the mean SPE


def test_no_variance_left_means_any_residual_is_unusual() -> None:
    assert q_statistic(np.zeros(3), 0.001) == 0.0


def test_a_residual_subspace_is_always_kept() -> None:
    model = PCA.fit(TRAIN, variance=0.999999)
    assert model.components.shape[0] == 5


def test_save_and_load(tmp_path: Path) -> None:
    model = PCA.fit(TRAIN)
    digest = model.save(tmp_path / "pca.npz")
    loaded = PCA.load(tmp_path / "pca.npz", digest)
    assert loaded.threshold == model.threshold
    assert np.array_equal(loaded.score(TRAIN[:10]), model.score(TRAIN[:10]))
    with pytest.raises(StoreError):
        PCA.load(tmp_path / "pca.npz", "0" * 64)


@pytest.mark.parametrize(
    ("train", "message"),
    [
        (np.zeros(6), "at least 2 blocks"),
        (np.zeros((1, 6)), "at least 2 blocks"),
        (np.zeros((10, 1)), "at least 2 blocks"),
        (np.ones((10, 6)), "same vector"),
        (np.where(np.eye(6, dtype=bool), np.nan, 1.0), "NaN or infinity"),
    ],
)
def test_bad_training_data_is_refused(train: np.ndarray, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        PCA.fit(train)


@pytest.mark.parametrize(("variance", "alpha"), [(0, 0.01), (1, 0.01), (0.9, 0), (0.9, 1)])
def test_bad_settings_are_refused(variance: float, alpha: float) -> None:
    with pytest.raises(ModelError, match="between 0 and 1"):
        PCA.fit(TRAIN, variance, alpha)


def test_scoring_the_wrong_width_is_refused() -> None:
    with pytest.raises(ModelError, match="expected 6 columns"):
        PCA.fit(TRAIN).score(np.zeros((3, 5)))
