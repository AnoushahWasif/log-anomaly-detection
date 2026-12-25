from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from logad import dataset, parse
from logad.dataset import Blocks, DatasetError


def test_from_lists_and_most() -> None:
    blocks = Blocks.from_lists([[0, 1], [2], [1, 1, 3]])
    assert len(blocks) == 3
    assert blocks.ids.tolist() == [0, 1, 2, 1, 1, 3]
    assert blocks.starts.tolist() == [0, 2, 3, 6]
    assert blocks.most(np.array([1.0, 5.0, 2.0, 0.0, 0.0, 9.0])).tolist() == [5.0, 2.0, 9.0]


def test_no_blocks() -> None:
    blocks = Blocks.from_lists([])
    assert len(blocks) == 0
    assert blocks.most(np.empty(0)).tolist() == []


def test_from_arrow_handles_a_slice() -> None:
    sequences = pa.array([[0, 1], [2], [1, 1, 3], [4]], pa.list_(pa.int32()))
    blocks = Blocks.from_arrow(sequences.slice(1, 2))
    assert blocks.ids.tolist() == [2, 1, 1, 3]
    assert blocks.starts.tolist() == [0, 1, 4]


@pytest.mark.parametrize(
    ("ids", "starts", "message"),
    [
        ([0, 1], [0, 1], "run from 0"),
        ([0, 1], [1, 2], "run from 0"),
        ([0, 1], [], "run from 0"),
        ([0, 1], [0, 0, 2], "1 blocks have no events"),
        ([0, -1], [0, 2], "negative"),
    ],
)
def test_bad_blocks_are_refused(ids: list[int], starts: list[int], message: str) -> None:
    with pytest.raises(DatasetError, match=message):
        Blocks(np.array(ids, dtype=np.int32), np.array(starts, dtype=np.int64))


def write_parsed(folder: Path) -> None:
    blocks = pa.table(
        {
            "block": pa.array([10, 11, 12], pa.int64()),
            "first": pa.array([3, 1, 2], pa.int64()).cast(pa.timestamp("s")).cast(pa.timestamp("ms")),
            "events": pa.array([2, 1, 1], pa.int32()),
            "label": pa.array([True, None, False], pa.bool_()),
            "sequence": pa.array([[0, 1], [1], [0]], pa.list_(pa.int32())),
        },
        schema=parse.BLOCKS,
    )
    templates = pa.table(
        {"template": pa.array([0, 1], pa.int32()), "text": ["a <*>", "b"], "lines": pa.array([2, 2], pa.int64())},
        schema=parse.TEMPLATES,
    )
    parse.write(blocks, folder / "blocks.parquet")
    parse.write(templates, folder / "templates.parquet")
    write_events(folder, [(10, 3, 0), (11, 1, 1), (12, 2, 0), (10, 5, 1)])


def write_events(folder: Path, rows: list[tuple[int, int, int]]) -> None:
    """(block, time in s, template) per line, in log order."""
    events = pa.table(
        {
            "line": pa.array(range(len(rows)), pa.int64()),
            "block": pa.array([r[0] for r in rows], pa.int64()),
            "time": pa.array([r[1] for r in rows], pa.int64()).cast(pa.timestamp("s")).cast(pa.timestamp("ms")),
            "template": pa.array([r[2] for r in rows], pa.int32()),
        },
        schema=parse.EVENTS,
    )
    parse.write(events, folder / "events.parquet")


def test_load_leaves_out_unlabelled_blocks(tmp_path: Path) -> None:
    write_parsed(tmp_path)
    data = dataset.load(tmp_path)
    assert data.label.tolist() == [True, False]
    assert data.first.astype("datetime64[s]").astype(int).tolist() == [3, 2]
    assert data.templates == {0: "a <*>", 1: "b"}
    blocks, labels = data.part(np.array([1]))
    assert (blocks.ids.tolist(), labels.tolist()) == ([0], [False])


def test_load_before_parse(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        dataset.load(tmp_path)


def test_times_follow_load_order(tmp_path: Path) -> None:
    write_parsed(tmp_path)
    # Block 10 has lines 0 and 3; block 11 is unlabelled and left out, as load() leaves it out.
    assert dataset.times(tmp_path).to_pylist() == [[3000, 5000], [2000]]


def test_times_with_a_block_missing_from_events(tmp_path: Path) -> None:
    write_parsed(tmp_path)
    write_events(tmp_path, [(10, 3, 0), (10, 5, 1)])
    with pytest.raises(DatasetError, match="1 blocks have no events"):
        dataset.times(tmp_path)


def test_times_with_no_events_at_all(tmp_path: Path) -> None:
    write_parsed(tmp_path)
    write_events(tmp_path, [])
    with pytest.raises(DatasetError, match="2 blocks have no events"):
        dataset.times(tmp_path)


def test_times_from_another_parse(tmp_path: Path) -> None:
    write_parsed(tmp_path)
    write_events(tmp_path, [(10, 3, 1), (12, 2, 0), (10, 5, 1)])
    with pytest.raises(DatasetError, match="don't match"):
        dataset.times(tmp_path)


def test_keep_some_blocks() -> None:
    blocks = Blocks.from_lists([[1, 2], [3], [4, 5, 6]])
    kept = blocks.keep(np.array([True, False, True]))
    assert (kept.ids.tolist(), kept.starts.tolist()) == ([1, 2, 4, 5, 6], [0, 2, 5])
    assert len(blocks.keep(np.zeros(3, dtype=np.bool_))) == 0
    with pytest.raises(DatasetError, match="2 keep flags for 3 blocks"):
        blocks.keep(np.array([True, False]))
