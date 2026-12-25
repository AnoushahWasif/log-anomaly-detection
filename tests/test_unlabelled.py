import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from logad import unlabelled
from logad.cli import main
from logad.dataset import Blocks, Dataset

HEALTHY, BROKEN = [0, 1, 1, 1, 2], [0, 3, 4]


def dataset(n: int = 1000, failing_every: int = 50) -> Dataset:
    """A block a second; the failing ones log two templates of their own. Healthy ones vary in length, so
    PCA spends its components on that and the failures stay in the residual."""
    label = np.arange(n) % failing_every == 0
    lists = [BROKEN if bad else HEALTHY + [1] * (i % 7 * 3) + [2] * (i % 11 * 2) for i, bad in enumerate(label)]
    first = np.arange(n).astype("datetime64[s]").astype("datetime64[ms]")
    return Dataset(pa.array(lists, pa.list_(pa.int32())), first, label, {i: str(i) for i in range(5)})


def test_the_filter_flags_the_odd_blocks_without_labels() -> None:
    data = dataset()
    train, _ = data.part(np.arange(600))
    kept = unlabelled.unflagged(train)
    assert not kept[data.label[:600]].any()
    assert kept[~data.label[:600]].all()


def test_a_log_pca_describes_exactly_keeps_every_block() -> None:
    train = Blocks.from_lists([[0, 0]] * 10 + [[0, 1]] * 5)
    assert unlabelled.unflagged(train).all()


def test_run_reports_both_models_the_filter_and_the_curve() -> None:
    found = unlabelled.run(dataset(), max_n=3, clean_n=2, rounds=2)
    assert [name.split(" (")[0] for name in found.detectors] == ["unfiltered n-gram", "PCA-filtered n-gram"]
    assert found.settings["filter"] == {
        "failing_dropped": 12,
        "failing_left": 0,
        "normal_dropped": 0,
        "normal_left": 588,
    }
    curve = found.settings["contamination"]
    assert (curve["n"], curve["normal_blocks"]) == (2, 588)
    assert [row["failing_blocks"] for row in curve["rows"]] == [0, 1, 1, 1, 1, 3, 12]
    assert [len(row["valid_pr_auc"]) for row in curve["rows"]] == [1, 3, 3, 3, 3, 3, 1]


def test_the_curve_ends_at_the_model_fitted_on_everything() -> None:
    data = dataset(failing_every=5)
    found = unlabelled.run(data, max_n=2, clean_n=2, rounds=2)
    everything = found.settings["valid_pr_auc_by_n"]["unfiltered"]["2"]
    assert found.settings["contamination"]["rows"][-1]["valid_pr_auc"] == [everything]


def test_an_empty_training_set_is_refused() -> None:
    with pytest.raises(ValueError, match="no training blocks"):
        unlabelled.unflagged(Blocks.from_lists([]))


def test_cli_needs_sequence_first(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["unlabelled", "--parsed", str(tmp_path)]) == 2
    assert "run logad data and logad parse first" in capsys.readouterr().err


def chosen(folder: Path, ngram: object) -> None:
    folder.mkdir(exist_ok=True)
    (folder / "sequence.json").write_text(json.dumps({"run": {"ngram": ngram}}), encoding="utf-8")


def test_cli_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("logad.cli.dataset.load", lambda _: dataset())
    args = ["unlabelled", "--out", str(tmp_path), "--rounds", "2", "--max-n", "2"]
    assert main(args) == 2
    assert "sequence.json is missing; run logad sequence first" in capsys.readouterr().err
    chosen(tmp_path, {})
    assert main(args) == 2
    assert "doesn't say which n was chosen" in capsys.readouterr().err
    chosen(tmp_path, {"chosen_n": 2})
    assert main(args) == 0
    out = capsys.readouterr().out
    assert "PCA dropped 12 failing and 0 normal training blocks; 0 failing ones got through" in out
    assert "Failing blocks left among 588 normal ones, n = 2" in out
    saved = json.loads((tmp_path / "unlabelled.json").read_text(encoding="utf-8"))
    assert saved["run"]["contamination"]["n"] == 2


def test_cli_cannot_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr("logad.cli.dataset.load", lambda _: dataset())
    chosen(tmp_path, {"chosen_n": 1})
    (tmp_path / "unlabelled.json").mkdir()
    assert main(["unlabelled", "--out", str(tmp_path), "--rounds", "2", "--max-n", "1"]) == 2
    assert "can't write" in capsys.readouterr().err
