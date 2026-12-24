"""How much a split flatters the scores: the same detectors trained and scored three ways.

- time split: the split every other result uses, blocks ordered by their first line.
- random split: blocks shuffled before the cut, as many HDFS papers do. Blocks from the same hours land in
  train and test alike.
- time split, cut at validation start: the time split, but each training block keeps only the events logged
  before validation starts. Splitting by first line lets a long training block run on into the validation and
  test hours; a model trained at the cut couldn't have seen those events. Blocks still running at the cut get
  no n-gram end marker, since they didn't end there.

Validation and test blocks are the same in the two time setups; only what the models learn from changes.
"""

from typing import Any

import numpy as np
import pyarrow as pa

from logad import results, split
from logad.dataset import Blocks, Dataset, Labels
from logad.features import Vocabulary
from logad.models import baselines, ngram, pca

N = 8  # the n-gram length day 7 chose on the time split's validation part; kept fixed so only the split changes
SETUPS = ("time split", "random split", "time split, cut at validation start")


def run(data: Dataset, times: Any, rounds: int) -> dict[str, Any]:
    """Every detector's summary under every setup, plus what each setup trained on."""
    by_time = split.by_time(data.first)
    found: dict[str, Any] = {}
    for setup in SETUPS:
        parts = split.by_random(len(data.label)) if setup == "random split" else by_time
        train, train_labels = data.part(parts.train)
        ended = np.ones(len(train), dtype=np.bool_)
        if setup.endswith("cut at validation start"):
            cut = int(data.first[parts.valid].min().astype("datetime64[ms]").astype(np.int64))
            train, ended = split.cut_off(train, times.take(pa.array(parts.train)).flatten().to_numpy(), cut)
        found[setup] = {
            "trained_on": {
                "blocks": len(train),
                "events": len(train.ids),
                "still_running": int((~ended).sum()),
            },
            "test_failing_share": float(data.label[parts.test].mean()),
            "detectors": _detectors(data, train, _normal(train, train_labels, ended), parts, rounds),
        }
    return found


def _detectors(
    data: Dataset, train: Blocks, normal: tuple[Blocks, Labels], parts: split.Split, rounds: int
) -> dict[str, Any]:
    """The label-free models learn from every training block, the n-gram from the normal ones only."""
    valid, test = data.part(parts.valid), data.part(parts.test)
    rare = baselines.RareTemplate.fit(train)
    vocab = Vocabulary.fit(train)
    plane = pca.PCA.fit(vocab.tfidf(train))
    order = ngram.NGram.fit(normal[0], N, ended=normal[1])
    return {
        "grep rule": results.summarize(
            (baselines.grep_rule(valid[0], data.templates), valid[1]),
            (baselines.grep_rule(test[0], data.templates), test[1]),
            rounds=rounds,
        ),
        "rare template": results.summarize(
            (rare.score(valid[0]), valid[1]), (rare.score(test[0]), test[1]), rounds=rounds
        ),
        "PCA tf-idf": results.summarize(
            (plane.score(vocab.tfidf(valid[0])), valid[1]),
            (plane.score(vocab.tfidf(test[0])), test[1]),
            rounds=rounds,
            label_free=plane.threshold,
        ),
        f"n-gram surprise (n={N})": results.summarize(
            (order.score(valid[0])[1], valid[1]), (order.score(test[0])[1], test[1]), rounds=rounds
        ),
    }


def _normal(train: Blocks, labels: Labels, ended: Labels) -> tuple[Blocks, Labels]:
    """The normal training blocks and which of them had ended."""
    ids = train.ids.tolist()
    bounds = zip(train.starts[:-1].tolist(), train.starts[1:].tolist(), strict=True)
    kept = [ids[a:b] for (a, b), bad in zip(bounds, labels.tolist(), strict=True) if not bad]
    return Blocks.from_lists(kept), ended[~labels]
