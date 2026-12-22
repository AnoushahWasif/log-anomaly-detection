from pathlib import Path

import numpy as np
import pytest

from logad import store
from logad.evaluate import average_precision
from logad.models.supervised import KINDS, Classifier, ModelError
from logad.store import StoreError

rng = np.random.default_rng(0)


def blocks(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Failing blocks have one extra 'exception' count in column 3."""
    labels = rng.random(n) < 0.05
    x = rng.poisson(3, (n, 6)).astype(np.float32)
    x[:, 3] = labels
    return x, labels


TRAIN, LABELS = blocks(3000)


@pytest.mark.parametrize("kind", KINDS)
def test_a_clear_signal_is_learned(kind: str) -> None:
    model = Classifier.fit(kind, TRAIN, LABELS)
    x, y = blocks(1000)
    scores = model.score(x)
    assert ((scores >= 0) & (scores <= 1)).all()
    assert average_precision(scores, y) == 1.0


@pytest.mark.parametrize("kind", KINDS)
def test_a_fit_repeats_exactly(kind: str) -> None:
    x, _ = blocks(200)
    first = Classifier.fit(kind, TRAIN, LABELS).score(x)
    assert np.array_equal(first, Classifier.fit(kind, TRAIN, LABELS).score(x))


@pytest.mark.parametrize("kind", KINDS)
def test_save_and_load(kind: str, tmp_path: Path) -> None:
    model = Classifier.fit(kind, TRAIN, LABELS)
    digest = model.save(tmp_path / "m.pkl")
    loaded = Classifier.load(kind, tmp_path / "m.pkl", digest)
    assert loaded.width == 6
    assert np.array_equal(loaded.score(TRAIN[:20]), model.score(TRAIN[:20]))


def test_a_model_of_the_other_kind_is_refused(tmp_path: Path) -> None:
    digest = Classifier.fit("boosting", TRAIN, LABELS).save(tmp_path / "m.pkl")
    with pytest.raises(ModelError, match="not a logistic model"):
        Classifier.load("logistic", tmp_path / "m.pkl", digest)
    other = store.save_object(tmp_path / "x.pkl", [1, 2])
    with pytest.raises(ModelError, match="holds a list"):
        Classifier.load("boosting", tmp_path / "x.pkl", other)


def test_a_changed_file_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.pkl"
    digest = Classifier.fit("logistic", TRAIN, LABELS).save(path)
    body = path.read_bytes()
    path.write_bytes(body[:20] + bytes([body[20] ^ 1]) + body[21:])
    with pytest.raises(StoreError, match="refusing to load"):
        Classifier.load("logistic", path, digest)


@pytest.mark.parametrize(
    ("kind", "train", "labels", "message"),
    [
        ("forest", TRAIN, LABELS, "kind must be one of"),
        ("logistic", TRAIN[:10], LABELS, "one label per row"),
        ("logistic", TRAIN[0], LABELS[:1], "one label per row"),
        ("logistic", TRAIN, LABELS.astype(int), "True .failing. or False"),
        ("logistic", np.full((4, 2), np.nan), np.array([True, False, True, False]), "NaN or infinity"),
        ("boosting", TRAIN, np.zeros(3000, dtype=bool), "both failing and normal"),
        ("boosting", TRAIN, np.ones(3000, dtype=bool), "both failing and normal"),
    ],
)
def test_bad_training_input_is_refused(kind: str, train: np.ndarray, labels: np.ndarray, message: str) -> None:
    with pytest.raises(ModelError, match=message):
        Classifier.fit(kind, train, labels)


def test_scoring_the_wrong_width_is_refused() -> None:
    with pytest.raises(ModelError, match="expected 6 columns"):
        Classifier.fit("logistic", TRAIN, LABELS).score(np.zeros((2, 5)))
