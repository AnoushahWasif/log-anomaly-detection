"""PCA residual detector (Xu et al., SOSP 2009).

Fitted on training blocks without labels. The components that explain 95% of the variance describe what
blocks normally look like; a block's score is its squared distance off that subspace, the squared
prediction error (SPE). Failing blocks tend to have events in combinations normal blocks don't.

The label-free threshold is the Q-statistic (Jackson and Mudholkar, 1979) at alpha = 0.001, as in the
paper: the SPE that a block from the normal model would exceed with probability alpha, worked out from the
discarded eigenvalues alone.
"""

from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Self

import numpy as np
import numpy.typing as npt

from logad import store
from logad.dataset import Scores

VARIANCE = 0.95
ALPHA = 0.001

Matrix = npt.NDArray[np.floating]


class ModelError(ValueError):
    pass


@dataclass(frozen=True)
class PCA:
    mean: npt.NDArray[np.float64]
    components: npt.NDArray[np.float64]  # one row per kept component
    threshold: float  # the Q-statistic: label-free

    @classmethod
    def fit(cls, train: Matrix, variance: float = VARIANCE, alpha: float = ALPHA) -> Self:
        if train.ndim != 2 or train.shape[0] < 2 or train.shape[1] < 2:
            raise ModelError(f"need at least 2 blocks and 2 columns, not shape {train.shape}")
        if not 0 < variance < 1 or not 0 < alpha < 1:
            raise ModelError(f"variance and alpha must be between 0 and 1, not {variance} and {alpha}")
        x = train.astype(np.float64)
        if not np.isfinite(x).all():
            raise ModelError("training vectors contain NaN or infinity")
        mean = x.mean(axis=0)
        _, singular, vt = np.linalg.svd(x - mean, full_matrices=False)
        eigen = singular**2 / (len(x) - 1)
        total = eigen.sum()
        if total == 0:
            raise ModelError("every training block has the same vector; there's nothing to model")
        # Keep the fewest components reaching the variance share, but always leave a residual subspace.
        k = min(int(np.searchsorted(np.cumsum(eigen) / total, variance)) + 1, len(eigen) - 1)
        return cls(mean, vt[:k], q_statistic(eigen[k:], alpha))

    def score(self, blocks: Matrix) -> Scores:
        if blocks.ndim != 2 or blocks.shape[1] != len(self.mean):
            raise ModelError(f"expected {len(self.mean)} columns, not shape {blocks.shape}")
        centred = blocks.astype(np.float64) - self.mean
        residual = centred - (centred @ self.components.T) @ self.components
        return np.asarray((residual**2).sum(axis=1), dtype=np.float64)

    def save(self, path: Path) -> str:
        return store.save_arrays(
            path, {"mean": self.mean, "components": self.components, "threshold": np.array(self.threshold)}
        )

    @classmethod
    def load(cls, path: Path, sha256: str) -> Self:
        saved = store.load_arrays(path, sha256)
        return cls(saved["mean"], saved["components"], float(saved["threshold"]))


def q_statistic(discarded: npt.NDArray[np.float64], alpha: float) -> float:
    """The SPE a normal block exceeds with probability alpha, from the discarded eigenvalues."""
    theta1, theta2, theta3 = (float(np.sum(discarded**i)) for i in (1, 2, 3))
    if theta1 <= 0:
        return 0.0  # no variance left off the subspace: any residual at all is unusual
    z = NormalDist().inv_cdf(1 - alpha)
    h0 = 1 - 2 * theta1 * theta3 / (3 * theta2**2)
    if h0 > 0:
        inner = z * np.sqrt(2 * theta2 * h0**2) / theta1 + 1 + theta2 * h0 * (h0 - 1) / theta1**2
        if inner > 0:
            return float(theta1 * inner ** (1 / h0))
    # A very uneven spectrum breaks Jackson-Mudholkar. Fall back to Box (1954): SPE ~ g * chi2(h), with the
    # chi-squared quantile from the Wilson-Hilferty approximation.
    g, h = theta2 / theta1, theta1**2 / theta2
    return float(g * h * (1 - 2 / (9 * h) + z * np.sqrt(2 / (9 * h))) ** 3)
