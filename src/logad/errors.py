"""What the detectors miss on the test part, and whether anything could have caught it.

Every model is loaded from models/ through the SHA-256 recorded in results/, then re-scored; if a model no
longer reproduces the test PR-AUC its results file reports, the analysis stops rather than explain numbers
that came from a different model. The two baselines are cheap and deterministic, so they're refitted.

Each detector is cut at the threshold it chose on validation, as in the results tables.
"""

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from logad import analysis, evaluate, split
from logad.dataset import Blocks, Dataset, Scores
from logad.features import Vocabulary
from logad.models import baselines, iforest, lstm, ngram, pca, supervised

# The line each finished copy of a block logs; HDFS keeps 3 copies.
RECEIVED = "Received block <BLK> of size <NUM> from /<IP>"
REFERENCE = "boosting"  # trained on labels, for reference
MODELS = ("PCA tf-idf", "forest", "n-gram", "LSTM")  # the label-free and normal-only models
TOP = 5


class ErrorsError(ValueError):
    pass


def run(data: Dataset, results: Path) -> dict[str, Any]:
    parts = split.by_time(data.first)
    train, train_labels = data.part(parts.train)
    normal, _ = data.part(parts.train[~train_labels])
    test, labels = data.part(parts.test)
    vocab = Vocabulary.fit(train)
    try:
        scored = _score_all(data, results, train, test, vocab)
    except KeyError as err:
        raise ErrorsError(f"a results file in {results} has no entry {err}; rerun the command that writes it") from err

    missed: dict[str, analysis.Mask] = {}
    for name, (scores, record) in scored.items():
        recorded = record["test"]["pr_auc"]
        found = evaluate.average_precision(scores, labels)
        if not math.isclose(found, recorded, abs_tol=1e-9):
            raise ErrorsError(
                f"{name} now scores PR-AUC {found:.6f}, not the recorded {recorded:.6f}; rerun its command"
            )
        missed[name] = analysis.misses(scores, labels, float(record["threshold"]))

    received = _count(test, _template(data.templates, RECEIVED))
    models = [name for name in MODELS if name in missed]
    return {
        "failing": int(labels.sum()),
        "detectors": {name: _group(test, mask, normal, received) for name, mask in missed.items()},
        "overlap": {a: {b: int((missed[a] & missed[b]).sum()) for b in missed if b != a} for a in missed},
        "missed_by_all_models": int(analysis.missed_by_all({k: missed[k] for k in models}).sum()),
        "signatures": {
            name: [
                {"templates": [data.templates[t] for t in s.templates], "blocks": s.blocks, "normal_training": s.normal}
                for s in analysis.signatures(test, missed[name], normal, TOP)
            ]
            for name in ("n-gram", "PCA tf-idf")
        },
    }


def _score_all(
    data: Dataset, results: Path, train: Blocks, test: Blocks, vocab: Vocabulary
) -> dict[str, tuple[Scores, dict[str, Any]]]:
    base, free, order, deep, taught = (
        _read(results / f"{f}.json") for f in ("baselines", "unsupervised", "sequence", "lstm", "supervised")
    )
    ngram_name = next((k for k in order["results"] if k.startswith("n-gram surprise")), None)
    if ngram_name is None:
        raise ErrorsError(f"{results / 'sequence.json'} has no n-gram surprise result")
    return {
        "grep rule": (baselines.grep_rule(test, data.templates), base["results"]["grep rule"]),
        "rare template": (baselines.RareTemplate.fit(train).score(test), base["results"]["rare template"]),
        "PCA tf-idf": (
            pca.PCA.load(*_model(free, "PCA tf-idf")).score(vocab.tfidf(test)),
            free["results"]["PCA tf-idf"],
        ),
        "forest": (
            iforest.Forest.load(*_model(free, "forest counts")).score(vocab.counts(test)),
            free["results"]["forest counts"],
        ),
        "n-gram": (ngram.NGram.load(*_model(order, "n-gram")).score(test)[1], order["results"][ngram_name]),
        "LSTM": (lstm.LSTM.load(*_model(deep, "LSTM")).score(test)[1], deep["results"]["LSTM surprise"]),
        REFERENCE: (
            supervised.Classifier.load(REFERENCE, *_model(taught, REFERENCE)).score(vocab.counts(test)),
            taught["results"][REFERENCE],
        ),
    }


def _read(path: Path) -> dict[str, Any]:
    try:
        body: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ErrorsError(f"{path} is missing; run the command that writes it first") from e
    return body


def _model(body: dict[str, Any], name: str) -> tuple[Path, str]:
    entry = body["run"]["models"][name]
    return Path(entry["file"]), entry["sha256"]


def _template(templates: dict[int, str], text: str) -> int:
    matches = [t for t, s in templates.items() if s == text]
    if len(matches) != 1:
        raise ErrorsError(f"expected one template {text!r}, found {len(matches)}")
    return matches[0]


def _count(blocks: Blocks, template: int) -> np.ndarray:
    hits = (blocks.ids == template).astype(np.int64)
    return np.add.reduceat(hits, blocks.starts[:-1]) if len(blocks) else np.zeros(0, np.int64)


def _group(blocks: Blocks, mask: analysis.Mask, normal: Blocks, received: np.ndarray) -> dict[str, int]:
    """How many are missed, how many copies of each were written, and how many have a normal twin."""
    copies = received[mask]
    found = analysis.twins(blocks, mask, normal)
    return {
        "missed": int(mask.sum()),
        "no_copies": int((copies == 0).sum()),
        "three_copies": int((copies == 3).sum()),
        "other_copies": int(((copies != 0) & (copies != 3)).sum()),
        "normal_twin_by_counts": int(found.counts.sum()),
        "normal_twin_by_sequence": int(found.sequence.sum()),
    }
