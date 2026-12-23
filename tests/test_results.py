import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from logad import data, results

rng = np.random.default_rng(0)
LABELS = rng.random(2000) < 0.1
SCORES = LABELS + rng.normal(0, 1, 2000)
PART = (SCORES, LABELS)


def test_summarize_reports_test_intervals_only() -> None:
    found = results.summarize(PART, PART, budgets=(50, 100), rounds=20)
    valid, test = found["valid"], found["test"]
    assert valid["blocks"] == test["blocks"] == 2000
    assert "pr_auc_95" not in valid
    assert "recall_95" not in valid["at_budget"]["50"]
    low, high = test["pr_auc_95"]
    assert low < test["pr_auc"] < high
    assert test["at_budget"]["100"]["alerts"] == 200
    assert test["at_threshold"]["f1"] == pytest.approx(valid["at_threshold"]["f1"])


def test_an_infinite_threshold_is_saved_as_text(tmp_path: Path) -> None:
    labels = np.array([True, False] * 50)
    part = (np.where(labels, np.inf, 0.0), labels)
    found = results.summarize(part, part, budgets=(250,), rounds=5)
    assert found["threshold"] == "inf"
    results.write({"rare": found}, tmp_path / "out.json", {})
    assert json.loads((tmp_path / "out.json").read_text())["results"]["rare"]["threshold"] == "inf"


def test_write_records_how_the_numbers_were_made(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "baselines.json"
    results.write({"x": 1}, path, {"budgets_per_1000": [5]})
    body = json.loads(path.read_text())
    run = body["run"]
    assert body["results"] == {"x": 1}
    assert run["data_sha256"] == data.SHA256
    assert run["budgets_per_1000"] == [5]
    assert run["split"] == {"by": "first-seen time", "fractions": [0.6, 0.2, 0.2]}
    assert not path.with_name("baselines.json.part").exists()


def test_run_details_inside_this_repo() -> None:
    run = results.run_details({})
    if shutil.which("git") is None:
        pytest.skip("git is not installed")
    assert run["commit"] is not None
    assert len(run["commit"]) == 40
    assert isinstance(run["uncommitted_changes"], bool)


def test_run_details_without_git(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(shutil, "which", lambda _: None)
    run = results.run_details({})
    assert (run["commit"], run["uncommitted_changes"]) == (None, None)


def test_run_details_outside_a_repo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path.parent))
    run = results.run_details({})
    assert (run["commit"], run["uncommitted_changes"]) == (None, None)


def test_table() -> None:
    found = {"grep rule": results.summarize(PART, PART, budgets=(50,), rounds=5)}
    head, row = results.table(found).splitlines()
    assert "recall @50/1k" in head
    assert row.startswith("grep rule")
    assert results.table({}).startswith("detector")


def test_a_label_free_threshold_is_reported_on_both_parts() -> None:
    found = results.summarize(PART, PART, budgets=(50,), rounds=5, label_free=1.5)
    assert found["label_free_threshold"] == 1.5
    for part in ("valid", "test"):
        point = found[part]["at_label_free_threshold"]
        assert point["alerts"] == int((SCORES >= 1.5).sum())
    assert "With the threshold each detector set without labels:" in results.table({"pca": found})


def test_no_label_free_threshold_no_section() -> None:
    found = results.summarize(PART, PART, budgets=(50,), rounds=5)
    assert "label_free_threshold" not in found
    assert "without labels" not in results.table({"grep": found})


def test_rewriting_results_does_not_count_as_changed_code(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []

    def fake_run(args: list[str], **_: object) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="abc\n" if "rev-parse" in args else "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert results._git() == ("abc", False)
    status = calls[1]
    assert status[1:4] == ["status", "--porcelain", "--untracked-files=no"]
    assert status[-2:] == [":(top)", ":(top,exclude)results"]


def test_code_hash_follows_content_not_line_endings(tmp_path: Path) -> None:
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.py").write_bytes(b"x = 1\n")
    (tmp_path / "sub" / "b.py").write_bytes(b"y = 2\n")
    first = results.code_hash(tmp_path)
    (tmp_path / "a.py").write_bytes(b"x = 1\r\n")
    assert results.code_hash(tmp_path) == first
    (tmp_path / "notes.txt").write_text("not code")
    assert results.code_hash(tmp_path) == first
    (tmp_path / "sub" / "b.py").write_bytes(b"y = 3\n")
    assert results.code_hash(tmp_path) != first


def test_run_details_carry_the_code_hash() -> None:
    assert results.run_details({})["code_sha256"] == results.code_hash()


def test_table_widens_for_long_names() -> None:
    found = results.summarize(PART, PART, budgets=(50,), rounds=5, label_free=1.0)
    lines = results.table({"n-gram surprise (n=10)": found, "x": found}).splitlines()
    assert lines[1].startswith("n-gram surprise (n=10)  ")
    assert lines[2].index("0.") == lines[1].index("0.")
