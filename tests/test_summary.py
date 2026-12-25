import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from logad import summary
from logad.cli import main
from logad.summary import SummaryError

RUN = {"data_sha256": "abc", "split": {"by": "first-seen time", "fractions": [0.6, 0.2, 0.2]}}


def found(valid: float, test: float) -> dict[str, Any]:
    return {
        "threshold": 1.0,
        "valid": {"pr_auc": valid},
        "test": {
            "pr_auc": test,
            "pr_auc_95": [test - 0.01, test + 0.01],
            "at_budget": {"20": {"recall": 0.9, "precision": 0.5}},
        },
    }


DETECTORS = {
    "baselines": {"grep rule": found(0.6, 0.5)},
    "unsupervised": {"PCA tf-idf": found(0.86, 0.96)},
    "supervised": {"boosting": found(1.0, 1.0)},
    "sequence": {"n-gram surprise (n=8)": found(0.99, 0.97)},
    "unlabelled": {"PCA-filtered n-gram (n=2)": found(0.97, 0.965)},
    "lstm": {"LSTM surprise": found(0.96, 0.91)},
}


def write(folder: Path, name: str, body: object) -> None:
    (folder / f"{name}.json").write_text(json.dumps(body), encoding="utf-8")


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    for name, detectors in DETECTORS.items():
        write(tmp_path, name, {"run": RUN, "results": detectors})
    return tmp_path


def leakage(cut: dict[str, float], run: dict[str, Any] = RUN) -> dict[str, Any]:
    detectors = {name: {"test": {"pr_auc": value}} for name, value in cut.items()}
    return {"run": run, "results": {summary.CUT: {"detectors": detectors}}}


def test_one_row_per_detector_in_file_order(folder: Path) -> None:
    rows = summary.load(folder)
    assert [row.detector for row in rows] == [
        "grep rule",
        "PCA tf-idf",
        "boosting",
        "n-gram surprise (n=8)",
        "PCA-filtered n-gram (n=2)",
        "LSTM surprise",
    ]
    assert [row.label_free for row in rows] == [True, True, False, False, True, False]
    assert rows[3].test_interval == pytest.approx((0.96, 0.98))
    assert all(row.cut_pr_auc is None for row in rows)


def test_one_pick_per_group_and_none_for_labelled_detectors(folder: Path) -> None:
    write(folder, "unsupervised", {"run": RUN, "results": {"PCA tf-idf": found(0.86, 0.9)}})
    assert summary.verdict(summary.load(folder)).splitlines() == [
        "With no labels in training, validation picks PCA-filtered n-gram (n=2) (0.970). Test agrees (0.965).",
        "Trained on known-normal blocks, validation picks n-gram surprise (n=8) (0.990). Test agrees (0.970).",
    ]


def test_verdict_says_when_test_disagrees(folder: Path) -> None:
    write(folder, "unsupervised", {"run": RUN, "results": {"PCA tf-idf": found(0.86, 0.98)}})
    said = summary.verdict(summary.load(folder)).splitlines()[0]
    assert said.endswith("Test disagrees: PCA tf-idf scores 0.980 there, against 0.965 for the pick.")


def test_verdict_names_a_better_detector_at_the_cut(folder: Path) -> None:
    write(folder, "leakage", leakage({"PCA tf-idf": 0.988, "PCA-filtered n-gram (n=2)": 0.93}))
    rows = summary.load(folder)
    assert (rows[1].cut_pr_auc, rows[2].cut_pr_auc) == (0.988, None)
    said = summary.verdict(rows).splitlines()[0]
    assert said.endswith("Trained at the cut, PCA tf-idf does better: 0.988 against 0.930.")


def test_verdict_is_quiet_about_the_cut_when_the_pick_wins_there(folder: Path) -> None:
    write(folder, "leakage", leakage({"PCA tf-idf": 0.9, "PCA-filtered n-gram (n=2)": 0.95}))
    assert "cut" not in summary.verdict(summary.load(folder))


def test_the_cut_is_compared_within_a_group(folder: Path) -> None:
    write(folder, "leakage", leakage({"PCA tf-idf": 0.99, "n-gram surprise (n=8)": 0.93}))
    assert "cut" not in summary.verdict(summary.load(folder)).splitlines()[1]


def test_ties_keep_table_order(folder: Path) -> None:
    rows = [row for row in summary.load(folder) if row.detector in {"n-gram surprise (n=8)", "LSTM surprise"}]
    tied = [replace(row, valid_pr_auc=0.9) for row in rows]
    assert summary.pick(tied).detector == "n-gram surprise (n=8)"


def test_markdown_table(folder: Path) -> None:
    write(folder, "leakage", leakage({"n-gram surprise (n=8)": 0.928}))
    table = summary.markdown(summary.load(folder)).splitlines()
    assert table[0].startswith("| Detector | Trained on | Validation PR-AUC |")
    assert len(table) == 2 + len(DETECTORS)
    assert table[2] == "| grep rule | nothing: three fixed words | 0.600 | 0.500 (0.490-0.510) |  | 90.0% | 50.0% |"
    assert "| 0.970 (0.960-0.980) | 0.928 |" in table[5]


def test_missing_file_names_the_command(folder: Path) -> None:
    (folder / "lstm.json").unlink()
    with pytest.raises(SummaryError, match=re.escape("lstm.json is missing; run logad lstm first")):
        summary.load(folder)


@pytest.mark.parametrize("text", ["{not json", "[1, 2]", "\xff"])
def test_unreadable_file(folder: Path, text: str) -> None:
    (folder / "baselines.json").write_bytes(text.encode("latin-1"))
    with pytest.raises(SummaryError, match=re.escape("baselines.json")):
        summary.load(folder)


def test_results_from_other_data_are_refused(folder: Path) -> None:
    write(folder, "lstm", {"run": {**RUN, "data_sha256": "other"}, "results": DETECTORS["lstm"]})
    with pytest.raises(SummaryError, match="lstm were made with a different data_sha256"):
        summary.load(folder)


def test_results_from_another_split_are_refused(folder: Path) -> None:
    write(folder, "lstm", {"run": {**RUN, "split": {"by": "random"}}, "results": DETECTORS["lstm"]})
    with pytest.raises(SummaryError, match="different split"):
        summary.load(folder)


def test_leakage_from_other_data_is_refused(folder: Path) -> None:
    write(folder, "leakage", leakage({}, run={**RUN, "data_sha256": "other"}))
    with pytest.raises(SummaryError, match="different data_sha256"):
        summary.load(folder)


def test_a_detector_with_missing_numbers(folder: Path) -> None:
    broken = found(0.9, 0.9)
    del broken["test"]["at_budget"]["20"]
    write(folder, "lstm", {"run": RUN, "results": {"LSTM surprise": broken}})
    with pytest.raises(SummaryError, match="'LSTM surprise' has no usable '20'; rerun logad lstm"):
        summary.load(folder)


def test_a_file_with_no_results(folder: Path) -> None:
    write(folder, "baselines", {"run": RUN})
    with pytest.raises(SummaryError, match=re.escape("baselines.json has no 'results'")):
        summary.load(folder)


def test_a_run_that_is_not_an_object(folder: Path) -> None:
    write(folder, "sequence", {"run": [], "results": DETECTORS["sequence"]})
    with pytest.raises(SummaryError, match=re.escape("sequence.json: 'run' should be an object")):
        summary.load(folder)


def test_files_with_no_detectors(folder: Path) -> None:
    for name in DETECTORS:
        write(folder, name, {"run": RUN, "results": {}})
    with pytest.raises(SummaryError, match="no detector results"):
        summary.load(folder)


def test_leakage_with_missing_numbers(folder: Path) -> None:
    write(folder, "leakage", {"run": RUN, "results": {summary.CUT: {"detectors": {"PCA tf-idf": {}}}}})
    with pytest.raises(SummaryError, match=re.escape("leakage.json has no usable 'test'; rerun logad leakage")):
        summary.load(folder)


def test_an_unknown_detector_is_not_guessed(folder: Path) -> None:
    write(folder, "lstm", {"run": RUN, "results": {"transformer": found(0.9, 0.9)}})
    with pytest.raises(SummaryError, match="don't know what 'transformer' was trained on"):
        summary.load(folder)


def test_cli_prints_the_table_and_the_pick(folder: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["summary", "--results", str(folder)]) == 0
    out = capsys.readouterr().out
    assert "| n-gram surprise (n=8) | known-normal training blocks | 0.990 |" in out
    assert out.rstrip().endswith("Test agrees (0.970).")


def test_cli_reports_a_bad_folder(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["summary", "--results", str(tmp_path / "nowhere")]) == 2
    assert "baselines.json is missing; run logad baselines first" in capsys.readouterr().err


def test_the_committed_results_agree_with_themselves() -> None:
    """The real results files: same data and split, every detector known, and the picks as reported."""
    rows = summary.load(Path(__file__).parents[1] / "results")
    assert len(rows) == 14
    assert summary.pick([row for row in rows if row.label_free]).detector == "PCA-filtered n-gram (n=2)"
    assert summary.pick([row for row in rows if row.trained_on == summary.NORMAL]).detector == "n-gram surprise (n=8)"
