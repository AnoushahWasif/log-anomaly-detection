import csv
import json
from pathlib import Path

import pytest

from logad import score, templates
from logad.dataset import Blocks
from logad.models.ngram import END, START, NGram, Step
from logad.score import ScoreError
from logad.store import StoreError

TABLE = {
    0: "Receiving block <BLK> src: /<IP> dest: /<IP>",
    1: "Received block <BLK> of size <NUM> from /<IP>",
    2: "Deleting block <BLK> file <*>",
}


def line(clock: str, message: str) -> bytes:
    return f"081109 {clock} 143 INFO dfs.DataNode$DataXceiver: {message}\n".encode()


def normal(block: str, clock: str) -> list[bytes]:
    return [
        line(clock, f"Receiving block {block} src: /10.0.0.1:1 dest: /10.0.0.2:50010"),
        line(clock, f"Received block {block} of size 67108864 from /10.0.0.1"),
        line(clock, f"Deleting block {block} file /data/{block}"),
    ]


@pytest.fixture
def results(tmp_path: Path) -> Path:
    """A results folder as logad sequence leaves it: the model, its template table and their hashes."""
    model = NGram.fit(Blocks.from_lists([[0, 1, 2]] * 50), n=2)
    folder = tmp_path / "results"
    folder.mkdir()
    model_file, table_file = tmp_path / "models" / "ngram-2.npz", tmp_path / "models" / "templates.npz"
    body = {
        "run": {
            "models": {
                "n-gram": {"file": str(model_file), "sha256": model.save(model_file)},
                "templates": {"file": str(table_file), "sha256": templates.save(TABLE, table_file)},
            }
        },
        "results": {"n-gram surprise (n=2)": {"threshold": 3.0}},
    }
    (folder / "sequence.json").write_text(json.dumps(body))
    return folder


def test_blocks_are_ranked_with_reasons(results: Path) -> None:
    log = [
        *normal("blk_1", "203518"),
        line("203519", "Receiving block blk_2 src: /10.0.0.1:1 dest: /10.0.0.2:50010"),  # stops early
        *normal("blk_3", "203520"),
        line("203521", "Something odd happened to blk_3"),  # fits no template
        b"not a log line\n",
        line("203522", "a line without a block id"),
    ]
    found = score.run(log, results)
    assert (found.lines, found.unusable, found.unmatched, found.threshold) == (10, 2, 1, 3.0)
    # blk_2 and blk_3 tie (each has a step seen 0 of 50 times), so log order decides.
    assert [r["block"] for r in found.rows] == ["blk_2", "blk_3", "blk_1"]
    assert [r["rank"] for r in found.rows] == [1, 2, 3]
    assert [r["flagged"] for r in found.rows] == [True, True, False]
    assert found.rows[1]["reason"] == 'a line that matches no known template, after "Deleting block <BLK> file <*>"'
    assert found.rows[0]["reason"] == (
        'the block stops after "Receiving block <BLK> src: /<IP> dest: /<IP>" (0 of 50 times in normal training)'
    )
    assert found.rows[2]["reason"].endswith("after the start of the block (50 of 50 times in normal training)")
    assert (found.rows[2]["lines"], found.rows[2]["first_seen"]) == (3, "2008-11-09 20:35:18")
    assert not any(r["partial"] for r in found.rows)


def test_a_block_that_began_before_the_log_is_partial(results: Path) -> None:
    # blk_7's Receiving and Received lines came before this log; only its delete is here.
    log = [line("203518", "Deleting block blk_7 file /data/blk_7"), *normal("blk_8", "203519")]
    found = score.run(log, results)
    assert found.partial == 1
    row = next(r for r in found.rows if r["block"] == "blk_7")
    assert (row["partial"], row["flagged"]) == (True, False)
    assert row["reason"] == 'the block stops after "Deleting block <BLK> file <*>" (50 of 50 times in normal training)'


def test_ties_keep_log_order(results: Path) -> None:
    found = score.run([*normal("blk_9", "203518"), *normal("blk_4", "203519")], results)
    assert [r["block"] for r in found.rows] == ["blk_9", "blk_4"]


def test_a_log_with_no_usable_lines(results: Path) -> None:
    with pytest.raises(ScoreError, match="no usable lines with a block id in 2 lines"):
        score.run([b"junk\n", line("203518", "no block here")], results)


def test_reasons() -> None:
    assert score.reason(Step(5.0, 1, START, 0, 10, 1), TABLE, 3) == (
        '"Received block <BLK> of size <NUM> from /<IP>" after the start of the block '
        "(0 of 10 times in normal training)"
    )
    assert score.reason(Step(5.0, END, 3, 0, 10, 1), TABLE, 3) == (
        "the block stops after a line that matches no known template (0 of 10 times in normal training)"
    )
    assert score.reason(Step(9.0, 1, 3, 0, 500, 0), TABLE, 4) == (
        '"Received block <BLK> of size <NUM> from /<IP>", which no normal training block ever logged'
    )
    assert score.reason(Step(1.0, 1, 3, 7, 500, 0), TABLE, 4) == (
        '"Received block <BLK> of size <NUM> from /<IP>" after a line that matches no known template, '
        "which no normal training block ever logged"
    )
    long = {0: "x" * 200}
    assert score.reason(Step(1.0, 0, START, 1, 1_000_000, 1), long, 1).endswith(
        '..." after the start of the block (1 of 1,000,000 times in normal training)'
    )


@pytest.mark.parametrize("value", ["=HYPERLINK(1)", "+1", "-1", "@SUM(A1)", "\tx", "\rx"])
def test_formula_cells_are_defused(value: str) -> None:
    assert score.safe(value) == "'" + value


@pytest.mark.parametrize("value", ["blk_-5", "a line", -1.5, 3, True])
def test_other_cells_are_left_alone(value: object) -> None:
    assert score.safe(value) == value


def test_log_text_cannot_drive_the_terminal() -> None:
    assert score.plain("a\x1b[2Jb\r\nc\u202ed é") == "a?[2Jb??c?d é"


def test_write(tmp_path: Path) -> None:
    rows = [
        {"rank": 1, "block": "blk_-5", "first_seen": "x", "lines": 2, "score": 1.5, "flagged": True, "reason": "=1+1"}
    ]
    path = tmp_path / "out" / "scores.csv"
    score.write(rows, path)
    with path.open(newline="", encoding="utf-8") as f:
        written = list(csv.DictReader(f))
    assert written[0]["reason"] == "'=1+1"
    assert written[0]["block"] == "blk_-5"
    assert not (tmp_path / "out" / "scores.csv.part").exists()


def test_missing_results(tmp_path: Path) -> None:
    with pytest.raises(ScoreError, match="is missing; run logad sequence first"):
        score.run([], tmp_path)


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ("{not json", "isn't valid JSON"),
        (json.dumps({"results": {}, "run": {}}), "no n-gram model with its template table"),
        (json.dumps({"results": {"n-gram surprise (n=2)": {"threshold": 1}}, "run": {"models": {}}}), "no n-gram"),
        (json.dumps({"results": {"n-gram surprise (n=2)": {"threshold": "x"}}, "run": {}}), "no n-gram"),
    ],
)
def test_bad_results(tmp_path: Path, body: str, message: str) -> None:
    (tmp_path / "sequence.json").write_text(body)
    with pytest.raises(ScoreError, match=message):
        score.run([], tmp_path)


def test_a_changed_model_file_is_refused(results: Path) -> None:
    entry = json.loads((results / "sequence.json").read_text())["run"]["models"]["templates"]
    templates.save(TABLE | {3: "extra"}, Path(entry["file"]))
    with pytest.raises(StoreError, match="refusing to load"):
        score.run(normal("blk_1", "203518"), results)
