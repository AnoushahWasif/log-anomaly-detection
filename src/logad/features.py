"""Count vectors and TF-IDF: one row per block, one column per template, learned from training blocks only.

The columns are the templates seen in training, plus a last column for every template first seen later. A
new template is often the most telling thing in a block, so it's counted rather than dropped.

TF-IDF here is count * idf, with the smoothed idf = ln((1 + n) / (1 + df)) + 1, where n is the number of
training blocks and df how many of them contain the template. Templates in nearly every block get weight
close to 1, rare ones more. Rows aren't normalised: block length is a signal (the longest blocks fail more often).
"""

from dataclasses import dataclass
from typing import Self

import numpy as np
import numpy.typing as npt

from logad.dataset import Blocks, DatasetError

Matrix = npt.NDArray[np.float32]


@dataclass(frozen=True)
class Vocabulary:
    templates: npt.NDArray[np.int32]  # template id of each column; one more column follows for unseen ones
    idf: npt.NDArray[np.float32]  # one weight per column, the unseen column included

    @classmethod
    def fit(cls, train: Blocks) -> Self:
        if not len(train):
            raise DatasetError("no training blocks to learn the vocabulary from")
        templates = np.unique(train.ids).astype(np.int32)
        block = np.repeat(np.arange(len(train)), np.diff(train.starts))
        # Each (block, template) pair once, then count blocks per template.
        pairs = np.unique(block.astype(np.int64) * (int(templates.max()) + 1) + train.ids)
        df = np.bincount(pairs % (int(templates.max()) + 1))[templates]
        n = len(train)
        idf = np.log((1 + n) / (1 + np.append(df, 0))) + 1
        return cls(templates, idf.astype(np.float32))

    @property
    def width(self) -> int:
        return len(self.templates) + 1

    def counts(self, blocks: Blocks) -> Matrix:
        lookup = np.full(int(self.templates.max()) + 2, self.width - 1, dtype=np.int64)
        lookup[self.templates] = np.arange(len(self.templates))
        # Ids past the end of the lookup were never seen in training: they land in the last slot, "unseen".
        columns = lookup[np.minimum(blocks.ids, len(lookup) - 1)]
        rows = np.repeat(np.arange(len(blocks), dtype=np.int64), np.diff(blocks.starts))
        flat = np.bincount(rows * self.width + columns, minlength=len(blocks) * self.width)
        return flat.reshape(len(blocks), self.width).astype(np.float32)

    def tfidf(self, blocks: Blocks) -> Matrix:
        return self.counts(blocks) * self.idf
