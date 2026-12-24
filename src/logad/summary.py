"""One table of every detector, built from the results files the other commands saved.

The detector to use is picked on validation PR-AUC only, among the ones that need no labels. Test isn't
looked at for the pick, so whether test agrees with it is a fair check.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FILES = ("baselines", "unsupervised", "supervised", "sequence", "lstm")
BUDGET = "20"  # alerts per 1,000 blocks: the smallest budget that can catch every failing test block
CUT = "time split, cut at validation start"

# By name prefix, what each detector learned from. Only "training labels" uses the labels.
TRAINED_ON = (
    ("grep rule", "nothing: three fixed words"),
    ("rare template", "training blocks, no labels"),
    ("PCA ", "training blocks, no labels"),
    ("forest ", "training blocks, no labels"),
    ("n-gram ", "normal training blocks"),
    ("LSTM ", "normal training blocks"),
    ("logistic", "training labels"),
    ("boosting", "training labels"),
)
LABELS = "training labels"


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
        return self.trained_on != LABELS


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
    """The label-free detector with the best validation PR-AUC. Ties keep table order."""
    free = [row for row in rows if row.label_free]
    if not free:
        raise SummaryError("every detector here needs labels; nothing to pick")
    return max(free, key=lambda row: row.valid_pr_auc)


def best_on_test(rows: list[Row]) -> Row:
    return max((row for row in rows if row.label_free), key=lambda row: row.test_pr_auc)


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
    chosen, test = pick(rows), best_on_test(rows)
    said = f"Picked on validation, without labels: {chosen.detector} ({chosen.valid_pr_auc:.3f})."
    if test is chosen:
        said += f" Test agrees: it is also the best label-free detector there ({chosen.test_pr_auc:.3f})."
    else:
        said += (
            f" Test disagrees: {test.detector} scores {test.test_pr_auc:.3f} there,"
            f" against {chosen.test_pr_auc:.3f} for the pick."
        )
    cut = [row for row in rows if row.label_free and row.cut_pr_auc is not None]
    if chosen.cut_pr_auc is not None:
        best = max(cut, key=lambda row: row.cut_pr_auc or 0.0)
        if best is not chosen:
            said += (
                f" Trained at the cut, {best.detector} does better: {best.cut_pr_auc:.3f}"
                f" against {chosen.cut_pr_auc:.3f}."
            )
    return said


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
