"""The parsed blocks, ready for models: template ids per block, labels, first-seen times.

Template ids are kept flat with block start offsets rather than as a Python list per block, so numpy can
work on all 11 million events at once.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

Ids = npt.NDArray[np.int32]
Starts = npt.NDArray[np.int64]
Times = npt.NDArray[np.int64]  # milliseconds since 1970
Scores = npt.NDArray[np.float64]
Labels = npt.NDArray[np.bool_]


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class Blocks:
    """Template ids of every block, flattened: block i is ids[starts[i]:starts[i + 1]]."""

    ids: Ids
    starts: Starts

    def __post_init__(self) -> None:
        if self.starts.ndim != 1 or len(self.starts) < 1 or self.starts[0] != 0 or self.starts[-1] != len(self.ids):
            raise DatasetError("block starts must run from 0 to the number of events")
        if (np.diff(self.starts) <= 0).any():
            raise DatasetError(f"{int((np.diff(self.starts) <= 0).sum())} blocks have no events")
        if len(self.ids) and self.ids.min() < 0:
            raise DatasetError("template ids can't be negative")

    @classmethod
    def from_lists(cls, sequences: Sequence[Sequence[int]]) -> Self:
        lengths = np.array([len(s) for s in sequences], dtype=np.int64)
        ids = np.array([i for s in sequences for i in s], dtype=np.int32)
        return cls(ids, np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))

    @classmethod
    def from_arrow(cls, sequences: Any) -> Self:
        """From a pyarrow list<int32> array, which may be a slice of a bigger one."""
        offsets = sequences.offsets.to_numpy().astype(np.int64)
        ids = sequences.values.to_numpy()[offsets[0] : offsets[-1]].astype(np.int32)
        return cls(ids, offsets - offsets[0])

    def __len__(self) -> int:
        return len(self.starts) - 1

    def keep(self, mask: Labels) -> Self:
        """Only the blocks where mask is true, in the same order."""
        if len(mask) != len(self):
            raise DatasetError(f"{len(mask)} keep flags for {len(self)} blocks")
        lengths = np.diff(self.starts)
        return type(self)(
            self.ids[np.repeat(mask, lengths)], np.concatenate([[0], np.cumsum(lengths[mask])]).astype(np.int64)
        )

    def most(self, per_event: Scores) -> Scores:
        """The highest per-event value in each block."""
        return np.maximum.reduceat(per_event, self.starts[:-1]) if len(self) else np.empty(0)


@dataclass(frozen=True)
class Dataset:
    sequences: Any  # pyarrow list<int32>, one row per block
    first: npt.NDArray[np.datetime64]
    label: Labels
    templates: dict[int, str]

    def part(self, index: npt.NDArray[np.intp]) -> tuple[Blocks, Labels]:
        return Blocks.from_arrow(self.sequences.take(pa.array(index))), self.label[index]


def load(parsed: Path) -> Dataset:
    """Labelled blocks from logad parse output. Unlabelled blocks can't be scored, so they're left out."""
    blocks = pq.read_table(parsed / "blocks.parquet", columns=["first", "label", "sequence"])
    blocks = blocks.filter(blocks.column("label").is_valid())
    templates = pq.read_table(parsed / "templates.parquet", columns=["template", "text"]).to_pydict()
    return Dataset(
        sequences=blocks.column("sequence").combine_chunks(),
        first=blocks.column("first").to_numpy(),
        label=blocks.column("label").to_numpy(zero_copy_only=False),
        templates=dict(zip(templates["template"], templates["text"], strict=True)),
    )


def times(parsed: Path) -> Any:
    """Each labelled block's event times in ms, as a pyarrow list<int64> in the same rows and order as load().

    The events table is matched to each block's sequence template by template, so a parse folder whose two
    tables came from different runs is refused rather than paired up wrongly."""
    events = pq.read_table(parsed / "events.parquet", columns=["line", "block", "time", "template"])
    events = events.sort_by([("block", "ascending"), ("line", "ascending")])
    blocks = pq.read_table(parsed / "blocks.parquet", columns=["block", "label", "sequence"])
    blocks = blocks.filter(blocks.column("label").is_valid())
    numbers = events.column("block").to_numpy()
    seen, starts = np.unique(numbers, return_index=True)
    wanted = blocks.column("block").to_numpy()
    rows = np.searchsorted(seen, wanted)
    found = rows < len(seen)
    found[found] = seen[rows[found]] == wanted[found]
    if not found.all():
        raise DatasetError(f"{int((~found).sum())} blocks have no events in events.parquet; run logad parse again")
    offsets = np.append(starts, len(numbers)).astype(np.int32)
    stamps = events.column("time").combine_chunks().cast(pa.int64())
    by_block = pa.ListArray.from_arrays(pa.array(offsets), stamps).take(pa.array(rows))
    templates = pa.ListArray.from_arrays(pa.array(offsets), events.column("template").combine_chunks())
    if not templates.take(pa.array(rows)).equals(blocks.column("sequence").combine_chunks()):
        raise DatasetError("events.parquet and blocks.parquet don't match; run logad parse again")
    return by_block
