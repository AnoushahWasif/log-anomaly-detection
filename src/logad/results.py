"""Turn a detector's scores into the numbers the README reports, and save them with how they were made.

The threshold is chosen on validation and applied unchanged to test. Bootstrap intervals are computed on
test only: validation is for choosing, test is what gets reported.
"""

import hashlib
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
    valid: Part,
    test: Part,
    *,
    budgets: tuple[int, ...] = BUDGETS,
    rounds: int = evaluate.ROUNDS,
    label_free: float | None = None,
) -> dict[str, Any]:
    """label_free is a threshold the detector set without labels, reported next to the validation one."""
    threshold = evaluate.best_threshold(*valid)
    found: dict[str, Any] = {
        "threshold": _number(threshold),
        "valid": _part(*valid, threshold=threshold, budgets=budgets, rounds=0),
        "test": _part(*test, threshold=threshold, budgets=budgets, rounds=rounds),
    }
    if label_free is not None:
        found["label_free_threshold"] = _number(label_free)
        for name, (scores, labels) in (("valid", valid), ("test", test)):
            found[name]["at_label_free_threshold"] = _point(evaluate.at_threshold(scores, labels, label_free))
    return found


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
    out["at_threshold"] = _point(evaluate.at_threshold(scores, labels, threshold))
    return out


def _point(point: evaluate.Point) -> dict[str, Any]:
    return {
        "alerts": point.alerts,
        "caught": point.caught,
        "recall": point.recall,
        "precision": point.precision,
        "f1": point.f1,
    }


def _recall_at(budget: int) -> Callable[[Scores, Labels], float]:
    def recall(scores: Scores, labels: Labels) -> float:
        return evaluate.at_budget(scores, labels, budget).recall

    return recall


def table(results: dict[str, dict[str, Any]]) -> str:
    """One line per detector, test part only."""
    budgets = next(iter(results.values()))["test"]["at_budget"] if results else {}
    wide = max([16, *(len(name) + 2 for name in results)])
    head = f"{'detector':<{wide}}{'PR-AUC (95% interval)':<26}" + "".join(
        f"{'recall @' + b + '/1k':>17}" for b in budgets
    )
    rows = [head + f"{'F1 @ valid thr.':>17}{'alerts':>9}"]
    for name, result in results.items():
        test = result["test"]
        low, high = test["pr_auc_95"]
        line = f"{name:<{wide}}{test['pr_auc']:.3f} ({low:.3f}-{high:.3f})      "
        for row in test["at_budget"].values():
            line += f"{row['recall']:>9.1%} p {row['precision']:>5.1%}"
        line += f"{test['at_threshold']['f1']:>17.3f}{test['at_threshold']['alerts']:>9,}"
        rows.append(line)
    free = {name: r["test"]["at_label_free_threshold"] for name, r in results.items() if "label_free_threshold" in r}
    if free:
        rows.append("\nWith the threshold each detector set without labels:")
        rows.extend(
            f"{name:<{wide}}{p['alerts']:>9,} alerts  recall {p['recall']:.1%}  precision {p['precision']:.1%}"
            for name, p in free.items()
        )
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
        "code_sha256": code_hash(),
        "data_sha256": data.SHA256,
        "split": {"by": "first-seen time", "fractions": list(split.FRACTIONS)},
        **settings,
    }


def code_hash(package: Path = Path(__file__).parent) -> str:
    """SHA-256 over the package's source, so a result still traces to its code after a squash merge rewrites
    the commit. Line endings are normalised, so a Windows checkout and CI agree."""
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return digest.hexdigest()


def _git() -> tuple[str | None, bool | None]:
    """The commit the numbers came from, and whether the code had changes on top of it."""
    git = shutil.which("git")
    if git is None:
        return None, None
    # Fixed arguments and a resolved path: nothing from outside reaches the command line.
    head = subprocess.run([git, "rev-parse", "HEAD"], capture_output=True, text=True, check=False)  # noqa: S603
    if head.returncode:
        return None, None
    # Only tracked code counts: not untracked files, and not results/, which this run is rewriting.
    status = subprocess.run(  # noqa: S603
        [git, "status", "--porcelain", "--untracked-files=no", "--", ":(top)", ":(top,exclude)results"],
        capture_output=True,
        text=True,
        check=False,
    )
    return head.stdout.strip(), bool(status.stdout.strip())


def _number(value: float) -> float | str:
    """JSON has no infinity; a threshold of +inf means 'only templates never seen in training'."""
    return value if math.isfinite(value) else str(value)
