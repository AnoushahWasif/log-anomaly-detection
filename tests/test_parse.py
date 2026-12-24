from datetime import datetime
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from logad import parse
from logad.parse import block_number, blocks_table, events_table, templates_table, write
from logad.templates import Matcher

LOG = [
    b"081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-5 src: /10.0.0.1:1 dest: /10.0.0.2:50010\n",
    b"081109 203518 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/job.jar. blk_7\n",
    b"081109 203519 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_7 src: /10.0.0.3:2 dest: /10.0.0.4:50010\n",
    b"081109 203520 26 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_7 is added to invalidSet of blk_9\n",
    b"not a log line blk_8\n",
    b"081109 203521 12 INFO dfs.DataNode: Starting up\n",
    b"081109 203517 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-5 src: /10.0.0.5:3 dest: /10.0.0.6:50010\n",
]


def stamp(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%d %H:%M:%S")


def test_block_number() -> None:
    assert block_number(b"blk_-1608999687919862906") == -1608999687919862906
    assert block_number(b"blk_9223372036854775807") == 2**63 - 1


def test_parse_counts_and_columns() -> None:
    parsed = parse.parse(LOG)
    assert (parsed.lines, parsed.bad_header, parsed.no_block, parsed.cut) == (7, 1, 1, 0)
    # Line 4 names two blocks, so it gives two events.
    assert list(parsed.line) == [1, 2, 3, 4, 4, 7]
    assert list(parsed.block) == [-5, 7, 7, 7, 9, -5]
    receiving = parsed.template[0]
    assert parsed.template[2] == parsed.template[5] == receiving
    assert len(parsed.drain.clusters) == 3


def test_events_table() -> None:
    table = events_table(parse.parse(LOG))
    assert table.schema == parse.EVENTS
    rows = table.to_pylist()
    assert rows[0] == {"line": 1, "block": -5, "time": stamp("2008-11-09 20:35:18"), "template": 0}
    assert [r["time"] for r in rows][-1] == stamp("2008-11-09 20:35:17")


def test_templates_table() -> None:
    table = templates_table(parse.parse(LOG))
    assert table.schema == parse.TEMPLATES
    assert table.to_pylist()[0] == {
        "template": 0,
        "text": "Receiving block <BLK> src: /<IP> dest: /<IP>",
        "lines": 3,
    }


def test_blocks_table_keeps_order_and_the_earliest_time() -> None:
    labels = {"blk_-5": False, "blk_7": True, "blk_404": True}
    table = blocks_table(parse.parse(LOG), labels)
    assert table.schema == parse.BLOCKS
    rows = {r["block"]: r for r in table.to_pylist()}
    assert list(rows) == [-5, 7, 9]  # order of first appearance in the file
    assert rows[-5]["first"] == stamp("2008-11-09 20:35:17")  # a later line had an earlier time
    assert rows[-5]["sequence"] == [0, 0]
    assert rows[7]["events"] == 3
    assert rows[7]["label"] is True
    assert rows[-5]["label"] is False
    assert rows[9]["label"] is None  # not in the label file


def test_lines_are_cut_before_matching(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parse, "MAX_LINE", 60)
    parsed = parse.parse([b"081109 203518 1 INFO dfs.X: " + b"a" * 100 + b" blk_1\n"])
    assert parsed.cut == 1
    assert parsed.no_block == 1


def test_a_repeated_bad_timestamp_stays_bad() -> None:
    parsed = parse.parse([b"081399 203518 1 INFO dfs.X: blk_1\n"] * 2)
    assert parsed.bad_header == 2
    assert len(parsed.block) == 0


def test_undecodable_bytes_are_replaced_not_fatal() -> None:
    parsed = parse.parse([b"081109 203518 1 INFO dfs.X: bad \xff\xfe bytes blk_1\n"])
    assert parsed.drain.clusters[0].template == "bad \ufffd\ufffd bytes <BLK>"


def test_write_round_trips_through_a_temp_file(tmp_path: Path) -> None:
    table = events_table(parse.parse(LOG))
    target = tmp_path / "parsed" / "events.parquet"
    write(table, target)
    assert pq.read_table(target).equals(table)
    assert not list(tmp_path.rglob("*.part"))


def test_empty_log() -> None:
    parsed = parse.parse([])
    assert events_table(parsed).num_rows == 0
    assert templates_table(parsed).num_rows == 0
    assert blocks_table(parsed, {}).num_rows == 0


def test_parse_with_fixed_templates_learns_nothing() -> None:

    lines = [
        b"081109 203615 148 INFO dfs.DataNode$PacketResponder: PacketResponder 1 for block blk_3886 terminating",
        b"081109 203807 222 INFO dfs.DataNode$PacketResponder: Something new for blk_-69",
    ]
    matcher = Matcher({5: "PacketResponder <NUM> for block <BLK> terminating"})
    parsed = parse.parse(lines, templates=matcher)
    assert list(parsed.template) == [5, 6]
    assert parsed.drain.clusters == []
    assert matcher.unmatched == 1
