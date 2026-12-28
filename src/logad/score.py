"""Score a new HDFS-format log with the saved n-gram model: one ranked row per block, with the reason.

The model and its template table are loaded only through the SHA-256s that `logad sequence` recorded in
results/sequence.json. Lines are matched to the trained templates (templates.py), grouped by block id, and
each block is scored by its most surprising step. A block is flagged when its score reaches the threshold
chosen on validation, the same cut the results report precision and recall at.

A log file usually starts in the middle of some blocks' lives. A block whose first line never opens a normal
training block is marked partial and judged on its later steps, not on how it opens. On the last 2 million
lines of HDFS_v1, all 72,316 blocks that began earlier were flagged before this; now 342 are, 98.5% of them
failing.

The reason quotes template text, which comes from the log. A spreadsheet runs a cell that starts with = + - @
as a formula, so such cells get a leading apostrophe (threat model: elevation of privilege).
"""

import csv
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from logad import parse, templates
from logad.dataset import Blocks
from logad.models import ngram

COLUMNS = ("rank", "block", "first_seen", "lines", "score", "flagged", "partial", "reason")
FORMULA = ("=", "+", "-", "@", "\t", "\r")
MAX_TEXT = 120  # characters of template text quoted in a reason


class ScoreError(ValueError):
    pass


@dataclass(frozen=True)
class Scored:
    rows: list[dict[str, Any]]  # ranked, most surprising first
    lines: int
    unusable: int  # bad header or no block id
    unmatched: int  # lines that fit no trained template
    threshold: float

    @property
    def partial(self) -> int:
        return sum(row["partial"] for row in self.rows)


def run(lines: Iterable[bytes], results: Path) -> Scored:
    model, table, threshold = _load(results / "sequence.json")
    matcher = templates.Matcher(table)
    parsed = parse.parse(lines, templates=matcher)
    if not len(parsed.block):
        raise ScoreError(f"no usable lines with a block id in {parsed.lines:,} lines")
    found = parse.blocks_table(parsed, labels={})
    blocks = Blocks.from_arrow(found.column("sequence").combine_chunks())
    # A block whose first line never opens a normal block most likely began before this log did.
    opening = model.opening()
    partial = np.array([bool(opening) and seq[0] not in opening for seq in found.column("sequence").to_pylist()])
    steps = model.worst(blocks, partial=partial)
    numbers, firsts = found.column("block").to_pylist(), found.column("first").to_pylist()
    lengths = found.column("events").to_pylist()
    rows = [
        {
            "block": f"blk_{number}",
            "first_seen": first.isoformat(sep=" "),
            "lines": length,
            "score": round(step.surprise, 4),
            "flagged": step.surprise >= threshold,
            "partial": cut,
            "reason": reason(step, table, matcher.unseen),
        }
        for number, first, length, step, cut in zip(numbers, firsts, lengths, steps, partial.tolist(), strict=True)
    ]
    order = sorted(range(len(rows)), key=lambda i: -steps[i].surprise)  # stable: ties keep log order
    ranked = [rows[i] | {"rank": rank} for rank, i in enumerate(order, start=1)]
    return Scored(ranked, parsed.lines, parsed.bad_header + parsed.no_block, matcher.unmatched, threshold)


def reason(step: ngram.Step, table: dict[int, str], unseen: int) -> str:
    event, previous = _name(step.event, table), _name(step.previous, table)
    if step.event == unseen:
        return f"a line that matches no known template, after {previous}"
    if step.context == 0:
        # The model backed off to no context: the line before was never seen in normal training either.
        if step.count == 0:
            return f"{event}, which no normal training block ever logged"
        return f"{event} after {previous}, which no normal training block ever logged"
    seen = f"{step.count:,} of {step.total:,} times in normal training"
    if step.event == ngram.END:
        return f"the block stops after {previous} ({seen})"
    return f"{event} after {previous} ({seen})"


def write(rows: list[dict[str, Any]], path: Path, columns: Sequence[str] = COLUMNS) -> None:
    """Through a temp file, so a crash never leaves a half-written CSV that looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=columns)
        out.writeheader()
        out.writerows({k: safe(v) for k, v in row.items()} for row in rows)
    tmp.replace(path)


def safe(value: object) -> object:
    """A text cell a spreadsheet would run as a formula gets a leading apostrophe; numbers stay numbers."""
    if isinstance(value, str) and value.startswith(FORMULA):
        return "'" + value
    return value


def plain(text: str) -> str:
    """Log text for a terminal, where an escape sequence could rewrite or hide what the screen shows."""
    return "".join(c if c.isprintable() else "?" for c in text)


def _name(event: int, table: dict[int, str]) -> str:
    if event == ngram.START:
        return "the start of the block"
    text = table.get(event)
    if text is None:
        return "a line that matches no known template"
    return '"' + (text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 3] + "...") + '"'


def _load(path: Path) -> tuple[ngram.NGram, dict[int, str], float]:
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise ScoreError(f"{path} is missing; run logad sequence first") from e
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        raise ScoreError(f"{path} isn't valid JSON: {e}") from e
    try:
        name = next(k for k in body["results"] if k.startswith("n-gram surprise"))
        threshold = float(body["results"][name]["threshold"])
        model, table = body["run"]["models"]["n-gram"], body["run"]["models"]["templates"]
        files = (Path(model["file"]), model["sha256"]), (Path(table["file"]), table["sha256"])
    except (KeyError, StopIteration, TypeError, ValueError) as e:
        raise ScoreError(f"{path} has no n-gram model with its template table; run logad sequence again") from e
    return ngram.NGram.load(*files[0]), templates.load(*files[1]), threshold
