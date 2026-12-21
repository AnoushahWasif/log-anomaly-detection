"""What an operator would try before any model.

- Grep rule: flag a block if any of its lines says "exception", "error" or "fail". Matched on Drain templates,
  which keep every word of a line and only mask ids, addresses and numbers.
- Rarest template: score a block by how rare its rarest template was in training lines, -log(share). A
  template never seen in training scores +inf.
"""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import numpy as np

from logad.dataset import Blocks, Scores

KEYWORDS = re.compile(r"exception|error|fail", re.IGNORECASE)


class ModelError(ValueError):
    pass


def grep_rule(blocks: Blocks, templates: Mapping[int, str]) -> Scores:
    """1.0 for a block with any matching line, 0.0 otherwise."""
    unknown = set(np.unique(blocks.ids).tolist()) - set(templates)
    if unknown:
        raise ModelError(f"{len(unknown)} template ids have no text, e.g. {min(unknown)}")
    matches = np.zeros(max(templates, default=-1) + 1, dtype=np.float64)
    for template, text in templates.items():
        matches[template] = 1.0 if KEYWORDS.search(text) else 0.0
    return blocks.most(matches[blocks.ids])


@dataclass(frozen=True)
class RareTemplate:
    surprise: Scores  # -log(share of training lines) for each template id seen in training, +inf otherwise

    @classmethod
    def fit(cls, train: Blocks) -> Self:
        if not len(train):
            raise ModelError("no training blocks")
        counts = np.bincount(train.ids)
        with np.errstate(divide="ignore"):
            return cls(-np.log(counts / counts.sum()))

    def score(self, blocks: Blocks) -> Scores:
        # Ids past the end of the table were never seen in training.
        table = np.append(self.surprise, np.inf)
        return blocks.most(table[np.minimum(blocks.ids, len(self.surprise))])
