from datetime import datetime
from pathlib import Path

import pytest

from logad.explore import MAX_LINE, LabelError, read_labels, report, summarize

LOG = (
    b"081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906"
    b" src: /10.250.19.102:54106 dest: /10.250.19.102:50010\n"
    b"081109 203519 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /mnt/job.jar. blk_7503483334202473044\n"
    b"081109 203520 143 WARN dfs.DataNode$DataXceiver: writeBlock blk_7503483334202473044"
    b" received exception java.io.IOException\n"
    b"081110 003520 26 INFO dfs.FSNamesystem: BLOCK* ask 10.250.11.53:50010 to replicate blk_-1608999687919862906"
    b" to datanode(s) 10.251.1.2:50010\n"
    b"081110 003521 26 INFO dfs.FSNamesystem: BLOCK* NameSystem.delete: blk_111 is added to invalidSet of blk_222\n"
    b"081110 003522 12 INFO dfs.DataNode: Starting up with no block mentioned\n"
)


def test_summarize_counts_everything() -> None:
    s = summarize(LOG.splitlines(keepends=True))
    assert (s.lines, s.no_block, s.several_blocks, s.bad_header, s.cut) == (6, 1, 1, 0, 0)
    assert s.first == datetime(2008, 11, 9, 20, 35, 18)
    assert s.last == datetime(2008, 11, 10, 0, 35, 22)
    assert s.levels == {"INFO": 5, "WARN": 1}
    assert s.components["dfs.FSNamesystem"] == 3
    first = s.blocks["blk_-1608999687919862906"]
    assert (first.lines, first.first, first.warn) == (2, datetime(2008, 11, 9, 20, 35, 18), False)
    second = s.blocks["blk_7503483334202473044"]
    assert (second.lines, second.warn) == (2, True)
    # A line naming two blocks counts once for each.
    assert s.blocks["blk_111"].lines == s.blocks["blk_222"].lines == 1


def test_unreadable_headers_and_bad_dates_are_counted_not_used() -> None:
    lines = [
        b"not a log line blk_1\n",
        b"081399 203518 1 INFO dfs.X: month 13 blk_2\n",
        b"081109 256199 1 INFO dfs.X: hour 25 blk_3\n",
        b"081109 203518 1 INFO dfs.X: fine blk_4\n",
    ]
    s = summarize(lines)
    assert (s.lines, s.bad_header) == (4, 3)
    assert list(s.blocks) == ["blk_4"]


def test_a_repeated_bad_timestamp_is_counted_every_time() -> None:
    s = summarize([b"081399 203518 1 INFO dfs.X: blk_1\n"] * 3)
    assert s.bad_header == 3


def test_huge_lines_are_cut_before_matching() -> None:
    huge = b"081109 203518 1 INFO dfs.X: " + b"a" * (MAX_LINE * 10) + b" blk_9\n"
    s = summarize([huge])
    assert s.cut == 1
    assert s.no_block == 1  # the id was past the cut


def test_out_of_order_lines_keep_the_earliest_time() -> None:
    s = summarize([b"081109 203520 1 INFO dfs.X: blk_1\n", b"081109 203510 1 INFO dfs.X: blk_1\n"])
    assert s.blocks["blk_1"].first == datetime(2008, 11, 9, 20, 35, 10)
    assert s.first == datetime(2008, 11, 9, 20, 35, 10)


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_labels(tmp_path: Path) -> None:
    labels = read_labels(write(tmp_path / "l.csv", "BlockId,Label\nblk_-1,Normal\nblk_2,Anomaly\n"))
    assert labels == {"blk_-1": False, "blk_2": True}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Block,Label\nblk_1,Normal\n", "should start with the header"),
        ("", "should start with the header"),
        ("BlockId,Label\nblk_1,normal\n", "line 2 isn't a block id"),
        ("BlockId,Label\nblock1,Normal\n", "line 2 isn't a block id"),
        ("BlockId,Label\nblk_1,Normal,extra\n", "line 2 isn't a block id"),
        ("BlockId,Label\nblk_1,Normal\nblk_1,Anomaly\n", "line 3: blk_1 is labelled twice"),
    ],
)
def test_bad_label_files_are_refused(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(LabelError, match=message):
        read_labels(write(tmp_path / "l.csv", text))


def test_report() -> None:
    s = summarize(LOG.splitlines(keepends=True))
    labels = {
        "blk_-1608999687919862906": False,
        "blk_7503483334202473044": True,
        "blk_111": False,
        "blk_missing": True,
    }
    text = report(s, labels)
    assert "Lines              6\n" in text
    assert "  no block id      1\n" in text
    assert "Time               2008-11-09 20:35:18 to 2008-11-10 00:35:22 (4.0 h)\n" in text
    assert "Blocks in the log  4\n  not labelled     1\n" in text  # blk_222
    assert "Labelled, not in the log 1\n" in text  # blk_missing
    assert "Anomalous blocks   1 of 3 (33.33%)\n" in text
    assert "  normal              1.5     2      2\n" in text
    assert "  anomaly               2     2      2\n" in text
    assert "1 of 1 anomalies (100.00%), 0 of 2 normal (0.00%)" in text
    assert "Levels             INFO 5, WARN 1\n" in text
    assert "  11-09 20:35        2 blocks       1 anomalous  50.00%\n" in text
    assert "  11-10 00:35        1 blocks       0 anomalous   0.00%\n" in text


def test_report_with_nothing() -> None:
    text = report(summarize([]), {})
    assert "Anomalous blocks   0 of 0 (n/a)" in text
    assert "Time " not in text
