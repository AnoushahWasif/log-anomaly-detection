from pathlib import Path

import pytest

from logad.check import Agreement, TraceError, compare, read_their_templates, read_traces, report


def test_a_perfect_parse() -> None:
    result = compare({1: [0, 1, 1], 2: [1, 0]}, [(1, [5, 22, 22]), (2, [22, 5])])
    assert result.grouping_accuracy() == 1.0
    assert result.exact_blocks == 2
    assert result.mapping() == {0: 5, 1: 22}
    assert result.merged() == {}
    assert result.split() == {}


def test_a_merge_makes_every_line_of_both_events_wrong() -> None:
    # Our template 0 holds lines of Loghub events 11 and 8; template 1 is right.
    result = compare({1: [0, 0, 1], 2: [0, 1]}, [(1, [11, 11, 3]), (2, [8, 3])])
    assert result.lines == 5
    assert result.grouping_accuracy() == pytest.approx(2 / 5)
    assert result.merged() == {0: {11: 2, 8: 1}}
    assert result.mapping()[0] == 11
    assert result.exact_blocks == 1  # block 2 has the minority event


def test_a_split_makes_its_lines_wrong_too() -> None:
    result = compare({1: [0, 1, 2]}, [(1, [7, 7, 9])])
    assert result.grouping_accuracy() == pytest.approx(1 / 3)
    assert result.split() == {7: {0: 1, 1: 1}}
    assert result.exact_blocks == 1  # a split still maps every template to the right event


def test_missing_and_mismatched_blocks_are_counted_not_compared() -> None:
    ours = {1: [0], 2: [0, 0], 3: [0]}
    result = compare(ours, [(1, [5]), (2, [5]), (4, [5])])
    assert (result.blocks, result.length_mismatch, result.only_ours, result.only_theirs) == (1, 1, 1, 1)
    assert result.lines == 1


def test_ties_in_the_mapping_go_to_the_lower_event_number() -> None:
    result = compare({1: [0, 0]}, [(1, [9, 4])])
    assert result.mapping() == {0: 4}


def test_nothing_to_compare() -> None:
    result = Agreement()
    assert result.grouping_accuracy() == 0.0
    assert "Blocks that agree  0 of 0 (n/a)" in report(result, {}, {})


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_read_traces(tmp_path: Path) -> None:
    path = write(
        tmp_path / "t.csv",
        'BlockId,Label,Type,Features,TimeInterval,Latency\nblk_-1,Success,,"[E5,E22,E5]",[],1\nblk_2,Fail,21,[E1],[],0\n',
    )
    assert list(read_traces(path)) == [(-1, [5, 22, 5]), (2, [1])]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("Block,Events\nblk_1,[E1]\n", "no BlockId and Features columns"),
        ("", "no BlockId and Features columns"),
        ("BlockId,Features\nblock1,[E1]\n", "line 2 isn't a block id"),
        ("BlockId,Features\nblk_1,E1\n", "line 2 isn't a block id"),
        ('BlockId,Features\nblk_1,"[E1,X2]"\n', "line 2: 'X2' isn't an event id"),
        ("BlockId,Features\nblk_1,[]\n", "line 2: '' isn't an event id"),
    ],
)
def test_bad_trace_files(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(TraceError, match=message):
        list(read_traces(write(tmp_path / "t.csv", text)))


def test_their_templates(tmp_path: Path) -> None:
    path = write(tmp_path / "t.csv", "EventId,EventTemplate\nE1,[*]Adding an already existing block[*]\nE29,x\n")
    assert read_their_templates(path) == {1: "[*]Adding an already existing block[*]", 29: "x"}
    with pytest.raises(TraceError, match="isn't an event id"):
        read_their_templates(write(tmp_path / "bad.csv", "EventId,EventTemplate\nEvent1,x\n"))


def test_report_names_merges_and_splits() -> None:
    result = compare({1: [0, 0, 1, 2]}, [(1, [11, 8, 7, 7])])
    text = report(
        result,
        {0: "PacketResponder <NUM> for block <BLK> <*>", 1: "a", 2: "b"},
        {11: "terminating", 8: "Interrupted", 7: "writeBlock"},
    )
    assert "Templates          3 ours, 3 Loghub\n" in text
    assert "Grouping accuracy  0.0000\n" in text
    assert (
        "  T0 PacketResponder <NUM> for block <BLK> <*>\n"
        "      E11          1  terminating\n"
        "      E8          1  Interrupted\n" in text
    )
    assert "  E7 writeBlock\n      T1          1  a\n      T2          1  b\n" in text
