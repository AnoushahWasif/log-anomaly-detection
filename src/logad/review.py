"""Rank the newest sessions of an exported CloudTrail folder, oddest first, with a reason for each.

The n-gram learns from the older days of the same export and scores the days after them, because calls that
are ordinary in one AWS account are odd in another. Every identity's older sessions go into one model.

This is a list to read from the top, not an alarm. On the flaws.cloud log it found few recorded attacks that
used only familiar calls (docs/CLOUDTRAIL.md, day 13), so nothing here is marked as an attack, and a session
low on the list hasn't been cleared.
"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

import numpy as np
import pyarrow as pa

from logad.dataset import Blocks
from logad.models import ngram

N = 3  # as evaluated in attacks.py
RECENT = 0.2  # share of the days that is ranked
COLUMNS = ("rank", "identity", "address", "first_call", "calls", "score", "new_identity", "new_calls", "reason")
MAX_NAME = 120  # characters of a call name quoted in a reason


class ReviewError(ValueError):
    """The log can't be ranked. The message is safe to show."""


@dataclass(frozen=True)
class Ranked:
    rows: list[dict[str, Any]]  # most surprising first
    since: Any  # the first ranked day
    days: int
    train_sessions: int
    train_days: int
    unseen: list[tuple[str, int]]  # calls nobody made in the older days, and how many ranked sessions hold each


def rank(sessions: pa.Table, calls: pa.Table, recent: int | None = None) -> Ranked:
    """recent is how many of the newest days to rank. Only days with calls count."""
    day = sessions.column("day").to_numpy()
    days = np.unique(day)
    if len(days) < 2:
        raise ReviewError("every call is on one day; at least two are needed, one to learn from and one to rank")
    if recent is None:
        recent = max(int(len(days) * RECENT), 1)
    if not 1 <= recent < len(days):
        raise ReviewError(f"can't rank {recent} of {len(days)} days: at least one must be ranked and one learned from")
    since = days[-recent]
    old = sessions.filter(pa.array(day < since))
    new = sessions.filter(pa.array(day >= since))
    names = calls.column("text").to_pylist()
    made: defaultdict[str, set[int]] = defaultdict(set)
    for who, sequence in zip(old.column("who").to_pylist(), old.column("sequence").to_pylist(), strict=True):
        made[who].update(sequence)
    known = set().union(*made.values())
    model = ngram.NGram.fit(_blocks(old), N)
    rows, unseen = [], Counter[int]()
    for row, step in zip(new.to_pylist(), model.worst(_blocks(new)), strict=True):
        distinct = set(row["sequence"])
        unseen.update(distinct - known)
        rows.append(
            {
                "identity": row["who"],
                "address": row["address"],
                "first_call": row["first"].isoformat(sep=" "),
                "calls": row["events"],
                "score": round(step.surprise, 4),
                "new_identity": row["who"] not in made,
                "new_calls": len(distinct - made.get(row["who"], set())),
                "reason": reason(step, names, known),
            }
        )
    rows.sort(key=lambda row: -row["score"])  # stable: ties stay in time order
    return Ranked(
        [{"rank": i} | row for i, row in enumerate(rows, start=1)],
        since,
        recent,
        old.num_rows,
        len(days) - recent,
        [(names[call], count) for call, count in sorted(unseen.items(), key=lambda x: (-x[1], x[0]))],
    )


def reason(step: ngram.Step, names: list[str], known: set[int]) -> str:
    before = "at the start of the session" if step.previous == ngram.START else f"after {_name(names, step.previous)}"
    if step.event != ngram.END and step.event not in known:
        return f"{_name(names, step.event)} {before}: nobody made this call in the older days"
    what = f"the session ends {before}" if step.event == ngram.END else f"{_name(names, step.event)} {before}"
    if step.context == 0:
        return f"{what}, which nobody called in the older days"
    # "Same place" because up to two calls before the step decide what is expected, and only one is named.
    return f"{what} ({step.count:,} of {step.total:,} times in the same place in the older days)"


def _blocks(sessions: pa.Table) -> Blocks:
    return Blocks.from_arrow(sessions.column("sequence").combine_chunks())


def _name(names: list[str], call: int) -> str:
    name = names[call]
    return name if len(name) <= MAX_NAME else name[: MAX_NAME - 3] + "..."
