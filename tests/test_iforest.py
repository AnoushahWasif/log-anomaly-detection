from pathlib import Path

import numpy as np
import pytest

from logad import store
from logad.models.iforest import Forest, ModelError
from logad.store import StoreError

rng = np.random.default_rng(0)
TRAIN = rng.normal(0, 1, (2000, 5))


def test_a_planted_outlier_scores_highest() -> None:
    forest = Forest.fit(TRAIN)
    blocks = np.vstack([rng.normal(0, 1, (200, 5)), np.full((1, 5), 8.0)])
    scores = forest.score(blocks)
    assert scores.argmax() == 200
    assert scores[200] > forest.threshold > np.median(scores[:200])
    assert ((scores > 0) & (scores < 1)).all()


def test_the_same_seed_gives_the_same_scores() -> None:
    blocks = rng.normal(0, 1, (50, 5))
    assert np.array_equal(Forest.fit(TRAIN).score(blocks), Forest.fit(TRAIN).score(blocks))
    assert not np.array_equal(Forest.fit(TRAIN).score(blocks), Forest.fit(TRAIN, seed=1).score(blocks))


def test_save_and_load(tmp_path: Path) -> None:
    forest = Forest.fit(TRAIN, trees=20)
    digest = forest.save(tmp_path / "forest.pkl")
    loaded = Forest.load(tmp_path / "forest.pkl", digest)
    assert loaded.width == 5
    assert np.array_equal(loaded.score(TRAIN[:10]), forest.score(TRAIN[:10]))


def test_a_changed_model_file_is_never_unpickled(tmp_path: Path) -> None:
    path = tmp_path / "forest.pkl"
    digest = Forest.fit(TRAIN, trees=5).save(path)
    body = path.read_bytes()
    path.write_bytes(body[:10] + bytes([body[10] ^ 1]) + body[11:])
    with pytest.raises(StoreError, match="refusing to load"):
        Forest.load(path, digest)


def test_a_file_holding_something_else_is_refused(tmp_path: Path) -> None:
    digest = store.save_object(tmp_path / "forest.pkl", {"not": "a forest"})
    with pytest.raises(ModelError, match="holds a dict"):
        Forest.load(tmp_path / "forest.pkl", digest)


@pytest.mark.parametrize(
    ("train", "message"),
    [
        (np.zeros(5), "at least 2 blocks"),
        (np.zeros((1, 5)), "at least 2 blocks"),
        (np.where(np.eye(5, dtype=bool), np.inf, 0.0), "NaN or infinity"),
    ],
)
def test_bad_training_data_is_refused(train: np.ndarray, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        Forest.fit(train)


def test_scoring_the_wrong_width_is_refused() -> None:
    with pytest.raises(ModelError, match="expected 5 columns"):
        Forest.fit(TRAIN, trees=5).score(np.zeros((3, 4)))
