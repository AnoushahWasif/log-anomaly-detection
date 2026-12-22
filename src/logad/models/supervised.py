"""Supervised reference: how much do labels add on top of the label-free detectors?

Both are trained on the training part's labels only and score a block by its predicted chance of failing.

- Logistic regression on standardised counts, with balanced class weights so the 3% of failing blocks
  aren't outvoted. Standardising also means TF-IDF would give the same model, so counts are enough.
- Histogram gradient boosting (scikit-learn's version of LightGBM's method). Early stopping is off: it
  holds out a random slice of training, and a fixed number of rounds keeps the fit simple to repeat.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from logad import store
from logad.dataset import Labels, Scores

SEED = 20081109
ROUNDS = 200
KINDS = ("logistic", "boosting")

Matrix = npt.NDArray[np.floating]


class ModelError(ValueError):
    pass


@dataclass(frozen=True)
class Classifier:
    kind: str
    model: Any  # a fitted sklearn Pipeline (logistic) or HistGradientBoostingClassifier (boosting)
    width: int

    @classmethod
    def fit(cls, kind: str, train: Matrix, labels: Labels, seed: int = SEED) -> Self:
        if kind not in KINDS:
            raise ModelError(f"kind must be one of {', '.join(KINDS)}, not {kind!r}")
        if train.ndim != 2 or len(train) != len(labels):
            raise ModelError(f"need one label per row, not shapes {train.shape} and {labels.shape}")
        if labels.dtype != np.bool_:
            raise ModelError(f"labels must be True (failing) or False, not {labels.dtype}")
        if not np.isfinite(train).all():
            raise ModelError("training vectors contain NaN or infinity")
        if labels.all() or not labels.any():
            raise ModelError("training needs both failing and normal blocks")
        model: Any
        if kind == "logistic":
            model = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000))
        else:
            model = HistGradientBoostingClassifier(max_iter=ROUNDS, early_stopping=False, random_state=seed)
        return cls(kind, model.fit(train, labels), train.shape[1])

    def score(self, blocks: Matrix) -> Scores:
        if blocks.ndim != 2 or blocks.shape[1] != self.width:
            raise ModelError(f"expected {self.width} columns, not shape {blocks.shape}")
        return np.asarray(self.model.predict_proba(blocks)[:, 1], dtype=np.float64)

    def save(self, path: Path) -> str:
        return store.save_object(path, self.model)

    @classmethod
    def load(cls, kind: str, path: Path, sha256: str) -> Self:
        model = store.load_object(path, sha256)
        expected = Pipeline if kind == "logistic" else HistGradientBoostingClassifier
        if kind not in KINDS or not isinstance(model, expected):
            raise ModelError(f"{path} holds a {type(model).__name__}, not a {kind} model")
        return cls(kind, model, int(model.n_features_in_))
