import json
from collections.abc import Sequence
from importlib.metadata import entry_points, version
from pathlib import Path

import pytest

from logad import data, errors, templates
from logad.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["--version"])
    assert stopped.value.code == 0
    assert capsys.readouterr().out == f"logad {version('log-anomaly-detection')}\n"


def test_console_script_is_installed() -> None:
    (script,) = entry_points(group="console_scripts", name="logad")
    assert script.value == "logad.cli:main"


def test_help_with_no_command(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "data" in capsys.readouterr().out


def test_data_downloads_then_unzips(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    calls: list[tuple[str, Path]] = []

    def fake_download(dest: Path, client: object) -> Path:
        calls.append(("download", dest))
        return dest

    def fake_extract(archive: Path, target: Path) -> list[Path]:
        calls.append(("extract", target))
        return [target / "HDFS.log", target / "preprocessed" / "anomaly_label.csv"]

    monkeypatch.setattr(data, "download", fake_download)
    monkeypatch.setattr(data, "extract", fake_extract)
    assert main(["data", "--raw", str(tmp_path)]) == 0
    assert calls == [("download", tmp_path / "HDFS_v1.zip"), ("extract", tmp_path / "HDFS_v1")]
    assert capsys.readouterr().out == (
        f"{tmp_path / 'HDFS_v1.zip'} verified (MD5 and SHA-256), 2 files in {tmp_path / 'HDFS_v1'}\n"
    )


def test_data_errors_exit_2_with_the_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def refuse(dest: Path, client: object) -> Path:
        raise data.DataError("HDFS_v1.zip doesn't match the pinned hashes; delete it and download again")

    monkeypatch.setattr(data, "download", refuse)
    assert main(["data", "--raw", str(tmp_path)]) == 2
    assert (
        capsys.readouterr().err == "logad: HDFS_v1.zip doesn't match the pinned hashes; delete it and download again\n"
    )


def test_data_reports_a_folder_it_cant_write(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def no_space(dest: Path, client: object) -> Path:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(data, "download", no_space)
    assert main(["data", "--raw", str(tmp_path)]) == 2
    assert capsys.readouterr().err == f"logad: can't write under {tmp_path}: No space left on device\n"


def test_look_prints_the_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "HDFS_v1"
    (folder / "preprocessed").mkdir(parents=True)
    (folder / "HDFS.log").write_bytes(
        b"081109 203518 1 INFO dfs.X: Receiving blk_1\n081109 203519 1 WARN dfs.X: blk_2\n"
    )
    (folder / "preprocessed" / "anomaly_label.csv").write_text("BlockId,Label\nblk_1,Normal\nblk_2,Anomaly\n")
    assert main(["look", "--raw", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Anomalous blocks   1 of 2 (50.00%)" in out


def test_look_before_data_says_what_to_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["look", "--raw", str(tmp_path)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("logad: ")
    assert err.endswith("is missing; run logad data first\n")


def test_look_with_a_bad_label_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = tmp_path / "HDFS_v1"
    (folder / "preprocessed").mkdir(parents=True)
    (folder / "HDFS.log").write_bytes(b"")
    (folder / "preprocessed" / "anomaly_label.csv").write_text("wrong\n")
    assert main(["look", "--raw", str(tmp_path)]) == 2
    assert "should start with the header BlockId,Label" in capsys.readouterr().err


def hdfs_folder(tmp_path: Path, log: bytes, labels: str) -> Path:
    folder = tmp_path / "HDFS_v1"
    (folder / "preprocessed").mkdir(parents=True)
    (folder / "HDFS.log").write_bytes(log)
    (folder / "preprocessed" / "anomaly_label.csv").write_text(labels)
    return folder


def test_parse_writes_three_tables(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hdfs_folder(
        tmp_path,
        b"081109 203518 1 INFO dfs.X: Receiving blk_1\n081109 203519 1 INFO dfs.X: Receiving blk_2\nbad line\n",
        "BlockId,Label\nblk_1,Normal\nblk_3,Anomaly\n",
    )
    out = tmp_path / "parsed"
    assert main(["parse", "--raw", str(tmp_path), "--out", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["blocks.parquet", "events.parquet", "templates.parquet"]
    text = capsys.readouterr().out
    assert text.startswith(f"3 lines -> 2 events, 1 templates, 2 blocks in {out} (")
    assert "Not used: 1 unreadable headers, 0 lines with no block id, 0 lines cut at 4096 bytes\n" in text
    assert text.endswith("Labels: 1 blocks unlabelled, 1 labelled blocks not in the log\n")


def test_parse_before_data(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["parse", "--raw", str(tmp_path), "--out", str(tmp_path / "out")]) == 2
    assert "run logad data first" in capsys.readouterr().err


def test_parse_with_bad_labels(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hdfs_folder(tmp_path, b"", "nope\n")
    assert main(["parse", "--raw", str(tmp_path), "--out", str(tmp_path / "out")]) == 2
    assert "BlockId,Label" in capsys.readouterr().err


def test_parse_to_a_place_it_cant_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    hdfs_folder(tmp_path, b"081109 203518 1 INFO dfs.X: blk_1\n", "BlockId,Label\nblk_1,Normal\n")
    blocker = tmp_path / "blocker"
    blocker.write_text("a file, not a folder")
    assert main(["parse", "--raw", str(tmp_path), "--out", str(blocker)]) == 2
    assert f"can't write under {blocker}" in capsys.readouterr().err


def test_check_parse_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = hdfs_folder(
        tmp_path,
        b"081109 203518 1 INFO dfs.X: Receiving blk_1\n081109 203519 1 INFO dfs.X: Verified blk_1\n",
        "BlockId,Label\nblk_1,Normal\n",
    )
    (folder / "preprocessed" / "Event_traces.csv").write_text('BlockId,Features\nblk_1,"[E5,E2]"\n')
    (folder / "preprocessed" / "HDFS.log_templates.csv").write_text("EventId,EventTemplate\nE2,v\nE5,r\n")
    parsed = tmp_path / "parsed"
    assert main(["parse", "--raw", str(tmp_path), "--out", str(parsed)]) == 0
    capsys.readouterr()
    assert main(["check-parse", "--raw", str(tmp_path), "--parsed", str(parsed)]) == 0
    assert "Grouping accuracy  1.0000\n" in capsys.readouterr().out


def test_check_parse_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check-parse", "--raw", str(tmp_path), "--parsed", str(tmp_path / "none")]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def test_check_parse_with_a_bad_trace_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = hdfs_folder(tmp_path, b"081109 203518 1 INFO dfs.X: blk_1\n", "BlockId,Label\nblk_1,Normal\n")
    (folder / "preprocessed" / "Event_traces.csv").write_text("nothing,useful\n")
    (folder / "preprocessed" / "HDFS.log_templates.csv").write_text("EventId,EventTemplate\nE1,x\n")
    parsed = tmp_path / "parsed"
    main(["parse", "--raw", str(tmp_path), "--out", str(parsed)])
    capsys.readouterr()
    assert main(["check-parse", "--raw", str(tmp_path), "--parsed", str(parsed)]) == 2
    assert "no BlockId and Features columns" in capsys.readouterr().err


def write_blocks(folder: Path, first: list[int], label: Sequence[bool | None]) -> None:
    import pyarrow as pa  # noqa: PLC0415

    from logad import parse  # noqa: PLC0415

    table = pa.table(
        {
            "block": pa.array(range(len(first)), pa.int64()),
            "first": pa.array(first, pa.int64()).cast(pa.timestamp("s")).cast(pa.timestamp("ms")),
            "events": pa.array([1] * len(first), pa.int32()),
            "label": pa.array(label, pa.bool_()),
            "sequence": pa.array([[0]] * len(first), pa.list_(pa.int32())),
        },
        schema=parse.BLOCKS,
    )
    parse.write(table, folder / "blocks.parquet")


def test_split_shows_both_splits(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first = list(range(1_226_262_918, 1_226_262_918 + 11))
    labels: list[bool | None] = [False] * 9
    write_blocks(tmp_path, first, [*labels, True, None])
    assert main(["split", "--parsed", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("10 labelled blocks (1 unlabelled left out)")
    assert "train        6          0   0.00%  2008-11-09 20:35:18" in out
    assert "test         2          1  50.00%" in out
    assert "Random, seed 20081109" in out


def test_split_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["split", "--parsed", str(tmp_path)]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def test_split_that_cannot_be_cut(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_blocks(tmp_path, [1_226_262_918] * 10, [False] * 10)
    assert main(["split", "--parsed", str(tmp_path)]) == 2
    assert "same second" in capsys.readouterr().err


def write_parsed(folder: Path, failing_every: int, received: bool = False) -> None:
    """1,000 blocks a second apart; every failing_every-th fails and logs an exception.

    With received, every block also logs the "Received block" line logad errors counts copies by."""
    import pyarrow as pa  # noqa: PLC0415

    from logad import parse  # noqa: PLC0415

    label = [i % failing_every == 0 for i in range(1000)]
    table = pa.table(
        {
            "block": pa.array(range(1000), pa.int64()),
            "first": pa.array(range(1000), pa.int64()).cast(pa.timestamp("s")).cast(pa.timestamp("ms")),
            "events": pa.array([2] * 1000, pa.int32()),
            "label": pa.array(label, pa.bool_()),
            "sequence": pa.array(
                [[0, 1 if bad else 0, *([2] if received else [])] for bad in label], pa.list_(pa.int32())
            ),
        },
        schema=parse.BLOCKS,
    )
    parse.write(table, folder / "blocks.parquet")
    templates = pa.table(
        {
            "template": pa.array([0, 1, 2], pa.int32()),
            "text": ["ok", "got exception", errors.RECEIVED],
            "lines": pa.array([1, 1, 1]),
        },
        schema=parse.TEMPLATES,
    )
    parse.write(templates, folder / "templates.parquet")


def test_baselines_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    out = tmp_path / "results"
    assert main(["baselines", "--parsed", str(tmp_path), "--out", str(out), "--rounds", "5"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("Test: 40 failing of 200 blocks (20.00%)")
    assert "grep rule       1.000" in printed
    saved = json.loads((out / "baselines.json").read_text())
    assert set(saved["results"]) == {"grep rule", "rare template"}
    assert saved["run"]["bootstrap"] == {"rounds": 5, "seed": 20081111}
    assert saved["results"]["grep rule"]["test"]["at_threshold"]["recall"] == 1.0


def test_baselines_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["baselines", "--parsed", str(tmp_path)]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def test_baselines_with_no_failures_to_find(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=10_000)  # only block 0 fails, so validation has none
    assert main(["baselines", "--parsed", str(tmp_path), "--out", str(tmp_path / "r")]) == 2
    assert "no failing blocks" in capsys.readouterr().err


def test_baselines_cannot_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    (tmp_path / "taken").write_text("a file where the folder should go")
    assert main(["baselines", "--parsed", str(tmp_path), "--out", str(tmp_path / "taken"), "--rounds", "2"]) == 2
    assert "can't write" in capsys.readouterr().err


def test_unsupervised_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from logad.models.iforest import Forest  # noqa: PLC0415
    from logad.models.pca import PCA  # noqa: PLC0415

    write_parsed(tmp_path, failing_every=5)
    out, models = tmp_path / "results", tmp_path / "models"
    args = ["unsupervised", "--parsed", str(tmp_path), "--out", str(out), "--models", str(models), "--rounds", "5"]
    assert main(args) == 0
    printed = capsys.readouterr().out
    assert "PCA counts" in printed
    assert "PCA tf-idf" in printed
    assert "without labels" in printed
    saved = json.loads((out / "unsupervised.json").read_text())
    entry = saved["run"]["models"]["PCA tf-idf"]
    assert entry["file"].endswith("pca-tf-idf.npz")
    PCA.load(Path(entry["file"]), entry["sha256"])  # loads only if the recorded hash matches
    assert saved["results"]["PCA counts"]["components"] >= 1
    assert set(saved["results"]) == {"PCA counts", "PCA tf-idf", "forest counts", "forest tf-idf"}
    forest = saved["run"]["models"]["forest counts"]
    Forest.load(Path(forest["file"]), forest["sha256"])


def test_unsupervised_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["unsupervised", "--parsed", str(tmp_path)]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def test_unsupervised_with_no_failures_to_find(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=10_000)
    args = ["unsupervised", "--parsed", str(tmp_path), "--out", str(tmp_path / "r"), "--models", str(tmp_path / "m")]
    assert main(args) == 2
    assert "no failing blocks" in capsys.readouterr().err


def test_unsupervised_cannot_save_models(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    (tmp_path / "taken").write_text("a file where the folder should go")
    args = ["unsupervised", "--parsed", str(tmp_path), "--models", str(tmp_path / "taken"), "--rounds", "2"]
    assert main(args) == 2
    assert "can't save a model" in capsys.readouterr().err


def test_unsupervised_cannot_write_results(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    (tmp_path / "taken").write_text("a file where the folder should go")
    args = [
        "unsupervised",
        "--parsed",
        str(tmp_path),
        "--out",
        str(tmp_path / "taken"),
        "--models",
        str(tmp_path / "m"),
    ]
    assert main([*args, "--rounds", "2"]) == 2
    assert "can't write" in capsys.readouterr().err


def test_supervised_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from logad.models.supervised import Classifier  # noqa: PLC0415

    write_parsed(tmp_path, failing_every=5)
    out, models = tmp_path / "results", tmp_path / "models"
    args = ["supervised", "--parsed", str(tmp_path), "--out", str(out), "--models", str(models), "--rounds", "5"]
    assert main(args) == 0
    assert "boosting" in capsys.readouterr().out
    saved = json.loads((out / "supervised.json").read_text())
    assert set(saved["results"]) == {"logistic", "boosting"}
    entry = saved["run"]["models"]["logistic"]
    Classifier.load("logistic", Path(entry["file"]), entry["sha256"])
    assert saved["results"]["boosting"]["test"]["pr_auc"] == 1.0


def test_supervised_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["supervised", "--parsed", str(tmp_path)]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def test_supervised_with_no_failures_to_find(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=10_000)  # only block 0 fails: training has both kinds, validation none
    args = ["supervised", "--parsed", str(tmp_path), "--out", str(tmp_path / "r"), "--models", str(tmp_path / "m")]
    assert main(args) == 2
    assert "no failing blocks" in capsys.readouterr().err


def test_supervised_cannot_save_or_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    (tmp_path / "taken").write_text("a file where the folder should go")
    base = ["supervised", "--parsed", str(tmp_path), "--rounds", "2"]
    assert main([*base, "--models", str(tmp_path / "taken")]) == 2
    assert "can't save a model" in capsys.readouterr().err
    assert main([*base, "--models", str(tmp_path / "m"), "--out", str(tmp_path / "taken")]) == 2
    assert "can't write" in capsys.readouterr().err


def test_sequence_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from logad.models.ngram import NGram  # noqa: PLC0415

    write_parsed(tmp_path, failing_every=5)
    out, models = tmp_path / "results", tmp_path / "models"
    args = ["sequence", "--parsed", str(tmp_path), "--out", str(out), "--models", str(models), "--rounds", "5"]
    assert main([*args, "--max-n", "3"]) == 0
    printed = capsys.readouterr().out
    assert "Validation PR-AUC by n: 1: 1.000, 2: 1.000, 3: 1.000; chose n = 1" in printed
    saved = json.loads((out / "sequence.json").read_text())
    assert set(saved["results"]) == {"n-gram surprise (n=1)", "n-gram top-k (n=1)"}
    assert saved["results"]["n-gram top-k (n=1)"]["label_free_threshold"] == 10
    assert saved["run"]["trained_on"] == "480 normal training blocks"
    entry = saved["run"]["models"]["n-gram"]
    assert NGram.load(Path(entry["file"]), entry["sha256"]).n == 1
    table = saved["run"]["models"]["templates"]
    assert templates.load(Path(table["file"]), table["sha256"]) == {0: "ok", 1: "got exception", 2: errors.RECEIVED}


def test_sequence_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["sequence", "--parsed", str(tmp_path)]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def test_sequence_with_a_bad_max_n(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    assert main(["sequence", "--parsed", str(tmp_path), "--max-n", "0", "--models", str(tmp_path / "m")]) == 2
    assert "at least 1" in capsys.readouterr().err


def test_sequence_cannot_save_or_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    (tmp_path / "taken").write_text("a file where the folder should go")
    base = ["sequence", "--parsed", str(tmp_path), "--rounds", "2", "--max-n", "2"]
    assert main([*base, "--models", str(tmp_path / "taken")]) == 2
    assert "can't save a model" in capsys.readouterr().err
    assert main([*base, "--models", str(tmp_path / "m"), "--out", str(tmp_path / "taken")]) == 2
    assert "can't write" in capsys.readouterr().err


def test_lstm_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from logad.models.lstm import LSTM  # noqa: PLC0415

    write_parsed(tmp_path, failing_every=5)
    out, models = tmp_path / "results", tmp_path / "models"
    args = ["lstm", "--parsed", str(tmp_path), "--out", str(out), "--models", str(models), "--rounds", "5"]
    assert main([*args, "--epochs", "2"]) == 0
    assert "LSTM top-k" in capsys.readouterr().out
    saved = json.loads((out / "lstm.json").read_text())
    assert set(saved["results"]) == {"LSTM surprise", "LSTM top-k"}
    assert saved["run"]["lstm"]["epochs"] == 2
    entry = saved["run"]["models"]["LSTM"]
    assert LSTM.load(Path(entry["file"]), entry["sha256"]).events == 2


def test_lstm_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["lstm", "--parsed", str(tmp_path)]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def test_lstm_with_bad_epochs(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    assert main(["lstm", "--parsed", str(tmp_path), "--epochs", "0", "--models", str(tmp_path / "m")]) == 2
    assert "epochs must be at least 1" in capsys.readouterr().err


def test_lstm_cannot_save_or_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    (tmp_path / "taken").write_text("a file where the folder should go")
    base = ["lstm", "--parsed", str(tmp_path), "--rounds", "2", "--epochs", "1"]
    assert main([*base, "--models", str(tmp_path / "taken")]) == 2
    assert "can't save the model" in capsys.readouterr().err
    assert main([*base, "--models", str(tmp_path / "m"), "--out", str(tmp_path / "taken")]) == 2
    assert "can't write" in capsys.readouterr().err


@pytest.fixture(scope="module")
def every_model(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small parse with every model command run on it, as logad errors expects."""
    folder = tmp_path_factory.mktemp("all")
    write_parsed(folder, failing_every=5, received=True)
    common = ["--parsed", str(folder), "--out", str(folder / "results"), "--models", str(folder / "models")]
    assert main(["baselines", "--parsed", str(folder), "--out", str(folder / "results"), "--rounds", "2"]) == 0
    for command in (["unsupervised"], ["supervised"], ["sequence", "--max-n", "2"], ["lstm", "--epochs", "1"]):
        assert main([*command, *common, "--rounds", "2"]) == 0
    return folder


def copy_of(folder: Path, tmp_path: Path) -> Path:
    import shutil  # noqa: PLC0415

    shutil.copytree(folder, tmp_path / "copy")
    return tmp_path / "copy"


def test_errors_end_to_end(every_model: Path, capsys: pytest.CaptureFixture[str]) -> None:
    capsys.readouterr()
    assert main(["errors", "--parsed", str(every_model), "--results", str(every_model / "results")]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("40 failing test blocks.")
    assert "Missed by all of PCA tf-idf, forest, n-gram, LSTM:" in printed
    saved = json.loads((every_model / "results" / "errors.json").read_text())["results"]
    assert set(saved["detectors"]) == {
        "grep rule",
        "rare template",
        "PCA tf-idf",
        "forest",
        "n-gram",
        "LSTM",
        "boosting",
    }
    assert saved["detectors"]["grep rule"]["missed"] == 0
    assert set(saved["signatures"]) == {"n-gram", "PCA tf-idf"}


def test_errors_refuses_a_stale_model(every_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = copy_of(every_model, tmp_path)
    path = folder / "results" / "supervised.json"
    body = json.loads(path.read_text())
    body["results"]["boosting"]["test"]["pr_auc"] = 0.5
    path.write_text(json.dumps(body))
    assert main(["errors", "--parsed", str(folder), "--results", str(folder / "results")]) == 2
    assert "not the recorded 0.500000; rerun its command" in capsys.readouterr().err


def test_errors_refuses_a_changed_model_file(
    every_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    folder = copy_of(every_model, tmp_path)
    entry = json.loads((folder / "results" / "lstm.json").read_text())["run"]["models"]["LSTM"]
    # The results file points at the original models folder; change that file's copy in place and restore it after.
    model = Path(entry["file"])
    original = model.read_bytes()
    try:
        model.write_bytes(original + b"x")
        assert main(["errors", "--parsed", str(folder), "--results", str(folder / "results")]) == 2
        assert "refusing to load" in capsys.readouterr().err
    finally:
        model.write_bytes(original)


def test_errors_needs_every_results_file(every_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = copy_of(every_model, tmp_path)
    (folder / "results" / "lstm.json").unlink()
    assert main(["errors", "--parsed", str(folder), "--results", str(folder / "results")]) == 2
    assert "lstm.json is missing" in capsys.readouterr().err


def test_errors_with_an_entry_missing(every_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = copy_of(every_model, tmp_path)
    path = folder / "results" / "unsupervised.json"
    body = json.loads(path.read_text())
    del body["results"]["PCA tf-idf"]
    path.write_text(json.dumps(body))
    assert main(["errors", "--parsed", str(folder), "--results", str(folder / "results")]) == 2
    assert "has no entry 'PCA tf-idf'" in capsys.readouterr().err


def test_errors_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["errors", "--parsed", str(tmp_path)]) == 2
    # pyarrow's FileNotFoundError has no filename; the message must still name the file.
    assert "blocks.parquet is missing; run logad data and logad parse first" in capsys.readouterr().err


def test_errors_cannot_write(every_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = copy_of(every_model, tmp_path)
    (folder / "results" / "errors.json").unlink(missing_ok=True)
    (folder / "results" / "errors.json").mkdir()
    assert main(["errors", "--parsed", str(folder), "--results", str(folder / "results")]) == 2
    assert "can't write" in capsys.readouterr().err


def test_errors_without_an_ngram_result(every_model: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    folder = copy_of(every_model, tmp_path)
    path = folder / "results" / "sequence.json"
    body = json.loads(path.read_text())
    body["results"] = {k: v for k, v in body["results"].items() if not k.startswith("n-gram surprise")}
    path.write_text(json.dumps(body))
    assert main(["errors", "--parsed", str(folder), "--results", str(folder / "results")]) == 2
    assert "has no n-gram surprise result" in capsys.readouterr().err


def write_events(folder: Path, failing_every: int, late: int = 300) -> None:
    """events.parquet for write_parsed's blocks: block i logs its two lines at i s and i + late s."""
    import pyarrow as pa  # noqa: PLC0415

    from logad import parse  # noqa: PLC0415

    rows = [
        (i, t, 1 if (i % failing_every == 0 and j == 1) else 0)
        for i in range(1000)
        for j, t in enumerate((i, i + late))
    ]
    rows.sort(key=lambda r: r[1])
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


def test_leakage_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    write_events(tmp_path, failing_every=5)
    out = tmp_path / "results"
    assert main(["leakage", "--parsed", str(tmp_path), "--out", str(out), "--rounds", "2"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("Test PR-AUC\n  detector")
    saved = json.loads((out / "leakage.json").read_text())["results"]
    assert list(saved) == ["time split", "random split", "time split, cut at validation start"]
    # Validation starts at 600 s; blocks 300 to 599 log their second line at 600 s or later.
    assert saved["time split"]["trained_on"] == {"blocks": 600, "events": 1200, "still_running": 0}
    assert saved["time split, cut at validation start"]["trained_on"] == {
        "blocks": 600,
        "events": 900,
        "still_running": 300,
    }
    timed, cut = saved["time split"]["detectors"], saved["time split, cut at validation start"]["detectors"]
    assert timed["grep rule"] == cut["grep rule"]  # nothing learned, same test blocks
    assert set(timed) == {
        "grep rule",
        "rare template",
        "PCA tf-idf",
        "n-gram surprise (n=8)",
        "PCA-filtered n-gram (n=2)",
    }


def test_leakage_before_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)  # no events.parquet
    assert main(["leakage", "--parsed", str(tmp_path)]) == 2
    assert "events.parquet is missing" in capsys.readouterr().err


def test_leakage_with_events_from_another_parse(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    write_events(tmp_path, failing_every=3)
    assert main(["leakage", "--parsed", str(tmp_path), "--out", str(tmp_path / "results")]) == 2
    assert "don't match" in capsys.readouterr().err


def test_leakage_cannot_write(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=5)
    write_events(tmp_path, failing_every=5)
    (tmp_path / "results" / "leakage.json").mkdir(parents=True)
    assert main(["leakage", "--parsed", str(tmp_path), "--out", str(tmp_path / "results"), "--rounds", "2"]) == 2
    assert "can't write" in capsys.readouterr().err


def test_leakage_with_no_failing_blocks_to_score(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_parsed(tmp_path, failing_every=1000)  # only block 0 fails, and it's in training
    write_events(tmp_path, failing_every=1000)
    assert main(["leakage", "--parsed", str(tmp_path), "--out", str(tmp_path / "results"), "--rounds", "2"]) == 2
    err = capsys.readouterr().err
    assert err == "logad: no failing blocks, so recall is undefined\n"
    assert not (tmp_path / "results" / "leakage.json").exists()
