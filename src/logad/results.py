"""Turn a detector's scores into the numbers the README reports, and save them with how they were made.

The threshold is chosen on validation and applied unchanged to test. Bootstrap intervals are computed on
test only: validation is for choosing, test is what gets reported.
"""

import json
import math
import shutil
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from logad import data, evaluate, split
from logad.dataset import Labels, Scores

BUDGETS = (5, 10, 20)  # alerts per 1,000 blocks; test has 14.6 failing blocks per 1,000

Part = tuple[Scores, Labels]


def summarize(
    valid: Part, test: Part, *, budgets: tuple[int, ...] = BUDGETS, rounds: int = evaluate.ROUNDS
) -> dict[str, Any]:
    threshold = evaluate.best_threshold(*valid)
    return {
        "threshold": _number(threshold),
        "valid": _part(*valid, threshold=threshold, budgets=budgets, rounds=0),
        "test": _part(*test, threshold=threshold, budgets=budgets, rounds=rounds),
    }


def _part(scores: Scores, labels: Labels, *, threshold: float, budgets: tuple[int, ...], rounds: int) -> dict[str, Any]:
    out: dict[str, Any] = {
        "blocks": len(labels),
        "failing": int(labels.sum()),
        "pr_auc": evaluate.average_precision(scores, labels),
    }
    if rounds:
        out["pr_auc_95"] = evaluate.interval(evaluate.average_precision, scores, labels, rounds=rounds)
    out["at_budget"] = {}
    for budget in budgets:
        point = evaluate.at_budget(scores, labels, budget)
        row: dict[str, Any] = {
            "alerts": point.alerts,
            "caught": point.caught,
            "recall": point.recall,
            "precision": point.precision,
        }
        if rounds:
            row["recall_95"] = evaluate.interval(_recall_at(budget), scores, labels, rounds=rounds)
        out["at_budget"][str(budget)] = row
    point = evaluate.at_threshold(scores, labels, threshold)
    out["at_threshold"] = {
        "alerts": point.alerts,
        "caught": point.caught,
        "recall": point.recall,
        "precision": point.precision,
        "f1": point.f1,
    }
    return out


def _recall_at(budget: int) -> Callable[[Scores, Labels], float]:
    def recall(scores: Scores, labels: Labels) -> float:
        return evaluate.at_budget(scores, labels, budget).recall

    return recall


def table(results: dict[str, dict[str, Any]]) -> str:
    """One line per detector, test part only."""
    budgets = next(iter(results.values()))["test"]["at_budget"] if results else {}
    head = f"{'detector':<16}{'PR-AUC (95% interval)':<26}" + "".join(f"{'recall @' + b + '/1k':>17}" for b in budgets)
    rows = [head + f"{'F1 @ valid thr.':>17}{'alerts':>9}"]
    for name, result in results.items():
        test = result["test"]
        low, high = test["pr_auc_95"]
        line = f"{name:<16}{test['pr_auc']:.3f} ({low:.3f}-{high:.3f})      "
        for row in test["at_budget"].values():
            line += f"{row['recall']:>9.1%} p {row['precision']:>5.1%}"
        line += f"{test['at_threshold']['f1']:>17.3f}{test['at_threshold']['alerts']:>9,}"
        rows.append(line)
    return "\n".join(rows) + "\n"


def write(results: dict[str, Any], path: Path, settings: dict[str, Any]) -> None:
    body = {"run": run_details(settings), "results": results}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(body, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def run_details(settings: dict[str, Any]) -> dict[str, Any]:
    commit, dirty = _git()
    return {
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "logad": version("log-anomaly-detection"),
        "commit": commit,
        "uncommitted_changes": dirty,
        "data_sha256": data.SHA256,
        "split": {"by": "first-seen time", "fractions": list(split.FRACTIONS)},
        **settings,
    }


def _git() -> tuple[str | None, bool | None]:
    """The commit the numbers came from, and whether the code had changes on top of it."""
    git = shutil.which("git")
    if git is None:
        return None, None
    # Fixed arguments and a resolved path: nothing from outside reaches the command line.
    head = subprocess.run([git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)  # noqa: S603
    if head.returncode:
        return None, None
    status = subprocess.run(  # noqa: S603
        [git, "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=False
    )
    return head.stdout.strip(), bool(status.stdout.strip())


def _number(value: float) -> float | str:
    """JSON has no infinity; a threshold of +inf means 'only templates never seen in training'."""
    return value if math.isfinite(value) else str(value)
