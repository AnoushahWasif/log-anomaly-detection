"""logad score end to end on a synthetic HDFS-format log: parse it, fit the n-gram, then score a new log.

This is the check CI runs in place of the 1.6 GB real log."""

import csv
import json
from pathlib import Path

import pytest

from logad.cli import main

START = 20 * 3600 + 35 * 60  # 20:35:00 on 9 Nov 2008, as in HDFS_v1


def stamp(second: int) -> str:
    second += START
    return f"081109 {second // 3600:02d}{second // 60 % 60:02d}{second % 60:02d}"


def block_lines(number: int, second: int, *, fails: bool = False, stops: bool = False) -> list[str]:
    block, at = f"blk_{number}", stamp(second)
    lines = [
        f"{at} 35 INFO dfs.FSNamesystem: BLOCK* NameSystem.allocateBlock: /user/job/part-{number}. {block}",
        f"{at} 143 INFO dfs.DataNode$DataXceiver: Receiving block {block} src: /10.0.0.1:1 dest: /10.0.0.2:50010",
    ]
    if stops:
        return lines
    if fails:
        lines.append(
            f"{at} 143 INFO dfs.DataNode$DataXceiver: writeBlock {block} received exception java.io.IOException"
        )
    lines += [
        f"{at} 148 INFO dfs.DataNode$PacketResponder: Received block {block} of size 67108864 from /10.0.0.1",
        f"{at} 19 INFO dfs.FSDataset: Deleting block {block} file /mnt/hadoop/dfs/data/current/{block}",
    ]
    return lines


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """1,000 synthetic blocks a second apart, parsed and fitted as on the real log. Every 10th fails: half log an
    exception, half stop after "Receiving", which only a model that knows order can tell from normal."""
    root = tmp_path_factory.mktemp("synthetic")
    folder = root / "HDFS_v1"
    (folder / "preprocessed").mkdir(parents=True)
    lines, labels = [], ["BlockId,Label"]
    for i in range(1000):
        fails = i % 10 == 0
        lines += block_lines(i, i, fails=fails and i % 20 == 0, stops=fails and i % 20 != 0)
        labels.append(f"blk_{i},{'Anomaly' if fails else 'Normal'}")
    (folder / "HDFS.log").write_text("\n".join(lines) + "\n")
    (folder / "preprocessed" / "anomaly_label.csv").write_text("\n".join(labels) + "\n")
    assert main(["parse", "--raw", str(root), "--out", str(root / "parsed")]) == 0
    common = ["--parsed", str(root / "parsed"), "--out", str(root / "results"), "--models", str(root / "models")]
    assert main(["sequence", *common, "--rounds", "2", "--max-n", "3"]) == 0
    return root


def test_score_a_new_log(trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "new.log"
    lines = [
        *block_lines(5001, 0),
        *block_lines(5002, 1, fails=True),
        *block_lines(5003, 2, stops=True),
        *block_lines(5004, 3),
        f"{stamp(4)} 1 WARN dfs.DataNode: Something new about blk_5004",
        "a line with no header",
    ]
    log.write_text("\n".join(lines) + "\n")
    out = tmp_path / "scores.csv"
    capsys.readouterr()
    assert main(["score", str(log), "--results", str(trained / "results"), "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("17 lines, 4 blocks; 3 flagged at score >= ")
    assert "1 lines skipped: no timestamp or no block id\n" in printed
    assert "1 lines match no template from training; they count as never seen\n" in printed
    assert "began before this log" not in printed
    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["block"] for r in rows][-1] == "blk_5001"
    assert {r["block"] for r in rows if r["flagged"] == "True"} == {"blk_5002", "blk_5003", "blk_5004"}
    reasons = {r["block"]: r["reason"] for r in rows}
    assert reasons["blk_5003"].startswith('the block stops after "Receiving block <BLK> src: /<IP> dest: /<IP>"')
    assert "matches no known template" in reasons["blk_5004"]
    assert '"writeBlock <BLK> received exception java.io.IOException"' in reasons["blk_5002"]


def test_score_a_missing_log(trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["score", str(tmp_path / "nope.log"), "--results", str(trained / "results")]) == 2
    assert "can't read" in capsys.readouterr().err


def test_score_a_folder(trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["score", str(tmp_path), "--results", str(trained / "results")]) == 2
    assert "can't read" in capsys.readouterr().err


def test_score_before_sequence(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "x.log").write_text("x\n")
    assert main(["score", str(tmp_path / "x.log"), "--results", str(tmp_path)]) == 2
    assert "run logad sequence first" in capsys.readouterr().err


def test_score_an_empty_log(trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "empty.log").write_text("")
    assert main(["score", str(tmp_path / "empty.log"), "--results", str(trained / "results")]) == 2
    assert "no usable lines with a block id in 0 lines" in capsys.readouterr().err


def test_score_with_a_changed_model(trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    body = json.loads((trained / "results" / "sequence.json").read_text())
    body["run"]["models"]["n-gram"]["sha256"] = "0" * 64
    (tmp_path / "sequence.json").write_text(json.dumps(body))
    (tmp_path / "x.log").write_text("\n".join(block_lines(1, 0)) + "\n")
    assert main(["score", str(tmp_path / "x.log"), "--results", str(tmp_path)]) == 2
    assert "refusing to load" in capsys.readouterr().err


def test_score_to_a_place_it_cant_write(trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "x.log").write_text("\n".join(block_lines(1, 0)) + "\n")
    (tmp_path / "scores.csv").mkdir()
    args = [
        "score",
        str(tmp_path / "x.log"),
        "--results",
        str(trained / "results"),
        "--out",
        str(tmp_path / "scores.csv"),
    ]
    assert main(args) == 2
    assert "can't write" in capsys.readouterr().err


def test_score_a_log_that_starts_mid_block(trained: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    log = tmp_path / "tail.log"
    lines = block_lines(7001, 0)[-2:] + block_lines(7002, 1)  # 7001's first lines came before this file
    log.write_text("\n".join(lines) + "\n")
    capsys.readouterr()
    assert main(["score", str(log), "--results", str(trained / "results"), "--out", str(tmp_path / "s.csv")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("6 lines, 2 blocks; 0 flagged at score >= ")
    assert "1 blocks began before this log; they're judged on their later lines\n" in printed
