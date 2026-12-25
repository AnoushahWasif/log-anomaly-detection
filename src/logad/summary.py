"""One table of every detector, built from the results files the other commands saved.

Detectors fall into three groups by what training needs: no labels, blocks known to be normal, or a label for
every block. One is picked from each of the first two, on validation PR-AUC only. Test isn't looked at for the
pick, so whether test agrees with it is a fair check.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILES = ("baselines", "unsupervised", "supervised", "sequence", "unlabelled", "lstm")
BUDGET = "20"  # alerts per 1,000 blocks: the smallest budget that can catch every failing test block
CUT = "time split, cut at validation start"

# By name prefix, what each detector learned from. Finding the normal blocks takes labels too.
NOTHING, UNLABELLED, FILTERED = (
    "nothing: three fixed words",
    "training blocks, no labels",
    "blocks PCA doesn't flag, no labels",
)
NORMAL, LABELS = "known-normal training blocks", "training labels"
NO_LABELS = (NOTHING, UNLABELLED, FILTERED)
TRAINED_ON = (
    ("grep rule", NOTHING),
    ("rare template", UNLABELLED),
    ("PCA ", UNLABELLED),
    ("forest ", UNLABELLED),
    ("n-gram ", NORMAL),
    ("unfiltered n-gram ", UNLABELLED),
    ("PCA-filtered n-gram ", FILTERED),
    ("LSTM ", NORMAL),
    ("logistic", LABELS),
    ("boosting", LABELS),
)


class SummaryError(ValueError):
    pass


@dataclass(frozen=True)
class Row:
    detector: str
    trained_on: str
    valid_pr_auc: float
    test_pr_auc: float
    test_interval: tuple[float, float]
    recall: float  # on test, at BUDGET
    precision: float
    cut_pr_auc: float | None  # test PR-AUC when trained only on lines logged before validation starts

    @property
    def label_free(self) -> bool:
        return self.trained_on in NO_LABELS


def load(folder: Path) -> list[Row]:
    bodies = {name: _read(folder / f"{name}.json") for name in FILES}
    _same_run(bodies)
    cut = _cut_scores(folder / "leakage.json", bodies["sequence"])
    rows = []
    for name, body in bodies.items():
        for detector, found in _get(body, "results", where=name).items():
            try:
                test = found["test"]
                point = test["at_budget"][BUDGET]
                low, high = test["pr_auc_95"]
                rows.append(
                    Row(
                        detector=detector,
                        trained_on=_trained_on(detector),
                        valid_pr_auc=float(found["valid"]["pr_auc"]),
                        test_pr_auc=float(test["pr_auc"]),
                        test_interval=(float(low), float(high)),
                        recall=float(point["recall"]),
                        precision=float(point["precision"]),
                        cut_pr_auc=cut.get(detector),
                    )
                )
            except (KeyError, TypeError, ValueError) as e:
                raise SummaryError(f"{name}.json: {detector!r} has no usable {e}; rerun logad {name}") from e
    if not rows:
        raise SummaryError(f"no detector results in {folder}")
    return rows


def pick(rows: list[Row]) -> Row:
    """The best validation PR-AUC. Ties keep table order."""
    return max(rows, key=lambda row: row.valid_pr_auc)


def markdown(rows: list[Row]) -> str:
    lines = [
        f"| Detector | Trained on | Validation PR-AUC | Test PR-AUC (95% interval) | Test, trained at the cut "
        f"| Recall @ {BUDGET}/1k | Precision @ {BUDGET}/1k |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        low, high = row.test_interval
        cut = "" if row.cut_pr_auc is None else f"{row.cut_pr_auc:.3f}"
        lines.append(
            f"| {row.detector} | {row.trained_on} | {row.valid_pr_auc:.3f} "
            f"| {row.test_pr_auc:.3f} ({low:.3f}-{high:.3f}) | {cut} | {row.recall:.1%} | {row.precision:.1%} |"
        )
    return "\n".join(lines) + "\n"


def verdict(rows: list[Row]) -> str:
    groups = (
        ("With no labels in training", [row for row in rows if row.label_free]),
        ("Trained on known-normal blocks", [row for row in rows if row.trained_on == NORMAL]),
    )
    return "\n".join(_verdict(name, group) for name, group in groups if group)


def _verdict(name: str, rows: list[Row]) -> str:
    chosen, test = pick(rows), max(rows, key=lambda row: row.test_pr_auc)
    said = f"{name}, validation picks {chosen.detector} ({chosen.valid_pr_auc:.3f})."
    if test is chosen:
        said += f" Test agrees ({chosen.test_pr_auc:.3f})."
    else:
        said += (
            f" Test disagrees: {test.detector} scores {test.test_pr_auc:.3f} there,"
            f" against {chosen.test_pr_auc:.3f} for the pick."
        )
    if chosen.cut_pr_auc is not None:
        best = max(rows, key=lambda row: row.cut_pr_auc or 0.0)
        if best is not chosen:
            said += (
                f" Trained at the cut, {best.detector} does better: {best.cut_pr_auc:.3f}"
                f" against {chosen.cut_pr_auc:.3f}."
            )
    return said


def chosen_n(folder: Path) -> int:
    """The n logad sequence settled on."""
    settings = _get(_read(folder / "sequence.json"), "run", where="sequence")
    try:
        return int(settings["ngram"]["chosen_n"])
    except (KeyError, TypeError, ValueError) as e:
        raise SummaryError("sequence.json doesn't say which n was chosen; rerun logad sequence") from e


def _read(path: Path) -> dict[str, Any]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise SummaryError(f"{path} is missing; run logad {path.stem} first") from e
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise SummaryError(f"{path} isn't valid JSON: {e}") from e
    if not isinstance(body, dict):
        raise SummaryError(f"{path} should hold an object, not {type(body).__name__}")
    return body


def _get(body: dict[str, Any], key: str, *, where: str) -> Any:
    try:
        value = body[key]
    except KeyError as e:
        raise SummaryError(f"{where}.json has no {key!r}; rerun logad {where}") from e
    if not isinstance(value, dict):
        raise SummaryError(f"{where}.json: {key!r} should be an object")
    return value


def _same_run(bodies: dict[str, dict[str, Any]]) -> None:
    """Numbers from different data or a different split can't share a table."""
    for key in ("data_sha256", "split"):
        seen = {
            name: json.dumps(_get(body, "run", where=name).get(key), sort_keys=True) for name, body in bodies.items()
        }
        if len(set(seen.values())) > 1:
            first = next(iter(seen.values()))
            odd = sorted(name for name, value in seen.items() if value != first)
            raise SummaryError(f"{', '.join(odd)} were made with a different {key} from the rest; rerun them")


def _cut_scores(path: Path, sequence: dict[str, Any]) -> dict[str, float]:
    """Optional: leakage.json is slow to rebuild and the table is still useful without it."""
    if not path.exists():
        return {}
    body = _read(path)
    _same_run({"sequence": sequence, "leakage": body})
    detectors = _get(_get(body, "results", where="leakage"), CUT, where="leakage").get("detectors", {})
    try:
        return {name: float(found["test"]["pr_auc"]) for name, found in detectors.items()}
    except (KeyError, TypeError, ValueError) as e:
        raise SummaryError(f"leakage.json has no usable {e}; rerun logad leakage") from e


def _trained_on(detector: str) -> str:
    for prefix, what in TRAINED_ON:
        if detector.startswith(prefix):
            return what
    raise SummaryError(f"don't know what {detector!r} was trained on; add it to summary.TRAINED_ON")
