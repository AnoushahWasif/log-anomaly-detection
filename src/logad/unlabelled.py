"""The n-gram with no labels in training, and how much a few unnoticed failures cost it.

`logad sequence` trains on normal blocks only, and knowing which blocks are normal takes labels. Here the
n-gram learns from every training block, or from the ones PCA doesn't flag. PCA is fitted on the same blocks
without labels, and so is its threshold (the Q-statistic).

Validation labels still choose n, as they do for every n-gram here.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np

from logad import evaluate, results, split
from logad.dataset import Blocks, Dataset, Labels
from logad.features import Vocabulary
from logad.models import ngram, pca

SHARES = (0.001, 0.01, 0.05, 0.1, 0.25, 1.0)  # of the failing training blocks, left in among the normal ones
# A very uniform log can leave PCA a threshold of 0, and then rounding alone would flag every block.
ROUNDING = 1e-9
DRAWS = 3  # random picks of failing blocks per share


@dataclass(frozen=True)
class Found:
    detectors: dict[str, Any]
    settings: dict[str, Any]


def unflagged(train: Blocks) -> Labels:
    """The training blocks PCA on TF-IDF finds ordinary, using no labels."""
    vectors = Vocabulary.fit(train).tfidf(train)
    plane = pca.PCA.fit(vectors)
    return plane.score(vectors) < max(plane.threshold, ROUNDING)


def run(data: Dataset, max_n: int, clean_n: int, rounds: int) -> Found:
    """clean_n is the n logad sequence chose; the contamination curve keeps it fixed."""
    parts = split.by_time(data.first)
    train, failing = data.part(parts.train)
    valid, test = data.part(parts.valid), data.part(parts.test)
    kept = unflagged(train)
    detectors, by_n = {}, {}
    for name, blocks in (("unfiltered", train), ("PCA-filtered", train.keep(kept))):
        biggest = ngram.NGram.fit(blocks, max_n)
        scores = {n: _valid(biggest.shorter(n), valid) for n in range(1, max_n + 1)}
        best = max(scores, key=lambda n: (scores[n], -n))  # the shorter n on a tie
        model = biggest.shorter(best)
        by_n[name] = {str(n): ap for n, ap in scores.items()}
        detectors[f"{name} n-gram (n={best})"] = results.summarize(
            (model.score(valid[0])[1], valid[1]), (model.score(test[0])[1], test[1]), rounds=rounds
        )
    return Found(
        detectors,
        {
            "valid_pr_auc_by_n": by_n,
            "filter": {
                "failing_dropped": int((~kept & failing).sum()),
                "failing_left": int((kept & failing).sum()),
                "normal_dropped": int((~kept & ~failing).sum()),
                "normal_left": int((kept & ~failing).sum()),
            },
            "contamination": {
                "n": clean_n,
                "normal_blocks": int((~failing).sum()),
                "rows": _contamination(train, failing, valid, clean_n),
            },
        },
    )


def _contamination(train: Blocks, failing: Labels, valid: tuple[Blocks, Labels], n: int) -> list[dict[str, Any]]:
    """Validation PR-AUC with a random share of the failing blocks left in training."""
    clean = ngram.NGram.fit(train.keep(~failing), n)
    rows = [{"share": 0.0, "failing_blocks": 0, "valid_pr_auc": [_valid(clean, valid)]}]
    where = np.flatnonzero(failing)
    rng = np.random.default_rng(split.SEED)
    for share in SHARES:
        size = max(1, round(share * len(where)))
        scores = []
        for _ in range(DRAWS if size < len(where) else 1):
            left_in = np.zeros(len(train), dtype=np.bool_)
            left_in[rng.choice(where, size, replace=False)] = True
            scores.append(_valid(clean.plus(ngram.NGram.fit(train.keep(left_in), n)), valid))
        rows.append({"share": share, "failing_blocks": size, "valid_pr_auc": scores})
    return rows


def _valid(model: ngram.NGram, valid: tuple[Blocks, Labels]) -> float:
    return evaluate.average_precision(model.score(valid[0])[1], valid[1])
