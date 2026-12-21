"""Isolation forest (Liu, Ting and Zhou, ICDM 2008), via scikit-learn.

Random trees split random columns at random values; a block that's isolated after few splits is unusual.
The score is scikit-learn's anomaly score in (0, 1), higher meaning more unusual. The label-free threshold
is 0.5, the paper's and scikit-learn's default cut, rather than a contamination share, which would have to
be guessed from the labels.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import IsolationForest

from logad import store
from logad.dataset import Scores

SEED = 20081110  # the log's middle day; any fixed number would do
TREES = 100
THRESHOLD = 0.5

Matrix = npt.NDArray[np.floating]


class ModelError(ValueError):
    pass


@dataclass(frozen=True)
class Forest:
    model: Any  # a fitted sklearn IsolationForest
    width: int
    threshold: float = THRESHOLD

    @classmethod
    def fit(cls, train: Matrix, seed: int = SEED, trees: int = TREES) -> Self:
        if train.ndim != 2 or train.shape[0] < 2:
            raise ModelError(f"need at least 2 blocks in rows, not shape {train.shape}")
        if not np.isfinite(train).all():
            raise ModelError("training vectors contain NaN or infinity")
        model = IsolationForest(n_estimators=trees, random_state=seed).fit(train)
        return cls(model, train.shape[1])

    def score(self, blocks: Matrix) -> Scores:
        if blocks.ndim != 2 or blocks.shape[1] != self.width:
            raise ModelError(f"expected {self.width} columns, not shape {blocks.shape}")
        # score_samples is the negated paper score: flip it so higher means more unusual.
        return np.asarray(-self.model.score_samples(blocks), dtype=np.float64)

    def save(self, path: Path) -> str:
        return store.save_object(path, self.model)

    @classmethod
    def load(cls, path: Path, sha256: str) -> Self:
        model = store.load_object(path, sha256)
        if not isinstance(model, IsolationForest):
            raise ModelError(f"{path} holds a {type(model).__name__}, not an isolation forest")
        return cls(model, int(model.n_features_in_))
