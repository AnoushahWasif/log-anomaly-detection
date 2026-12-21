"""How well our Drain parse agrees with Loghub's own parse of HDFS_v1, line by line.

Loghub's Event_traces.csv lists each block's events (E1 to E29) in log order, so each of our events
lines up with one of theirs. Grouping accuracy (Zhu et al., ICSE-SEIP 2019) counts a line as right only
when our template holds exactly the same lines as one Loghub event: a template that merges two events,
or an event split over two templates, makes all of their lines wrong.

This checks the parser; it doesn't tune it. Matching Loghub's answer by hand would fit the parser to its
own checker.
"""

import csv
import re
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

EVENT = re.compile(r"E(\d{1,4})")


class TraceError(ValueError):
    """The Loghub file can't be used. The message is safe to show."""


@dataclass
class Agreement:
    pairs: Counter[tuple[int, int]] = field(default_factory=Counter)  # (our template, Loghub event) -> lines
    blocks: int = 0
    exact_blocks: int = 0
    length_mismatch: int = 0
    only_ours: int = 0
    only_theirs: int = 0

    @property
    def lines(self) -> int:
        return sum(self.pairs.values())

    def ours(self) -> Counter[int]:
        totals: Counter[int] = Counter()
        for (t, _), n in self.pairs.items():
            totals[t] += n
        return totals

    def theirs(self) -> Counter[int]:
        totals: Counter[int] = Counter()
        for (_, e), n in self.pairs.items():
            totals[e] += n
        return totals

    def grouping_accuracy(self) -> float:
        ours, theirs = self.ours(), self.theirs()
        right = sum(n for (t, e), n in self.pairs.items() if n == ours[t] == theirs[e])
        return right / self.lines if self.lines else 0.0

    def mapping(self) -> dict[int, int]:
        """Each of our templates -> the Loghub event most of its lines belong to."""
        best: dict[int, tuple[int, int]] = {}
        for (t, e), n in self.pairs.items():
            if t not in best or (n, -e) > (best[t][1], -best[t][0]):
                best[t] = (e, n)
        return {t: e for t, (e, _) in best.items()}

    def merged(self) -> dict[int, Counter[int]]:
        """Our templates holding lines of more than one Loghub event."""
        return _spread(((t, e, n) for (t, e), n in self.pairs.items()))

    def split(self) -> dict[int, Counter[int]]:
        """Loghub events whose lines went to more than one of our templates."""
        return _spread(((e, t, n) for (t, e), n in self.pairs.items()))


def _spread(rows: Iterable[tuple[int, int, int]]) -> dict[int, Counter[int]]:
    groups: dict[int, Counter[int]] = {}
    for key, other, n in rows:
        groups.setdefault(key, Counter())[other] += n
    return {k: v for k, v in groups.items() if len(v) > 1}


def read_traces(path: Path) -> Iterator[tuple[int, list[int]]]:
    """(block number, Loghub event numbers in order) for each row of Event_traces.csv."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        if rows.fieldnames is None or not {"BlockId", "Features"} <= set(rows.fieldnames):
            raise TraceError(f"{path.name} has no BlockId and Features columns")
        for number, row in enumerate(rows, start=2):
            block, features = row["BlockId"], row["Features"] or ""
            if not re.fullmatch(r"blk_-?\d+", block or "") or not (features.startswith("[") and features.endswith("]")):
                raise TraceError(f"{path.name} line {number} isn't a block id and a [E1,...] list")
            events = []
            for item in features[1:-1].split(","):
                match = EVENT.fullmatch(item.strip())
                if match is None:
                    raise TraceError(f"{path.name} line {number}: {item.strip()[:20]!r} isn't an event id")
                events.append(int(match.group(1)))
            yield int(block[4:]), events


def compare(ours: dict[int, list[int]], traces: Iterable[tuple[int, list[int]]]) -> Agreement:
    result = Agreement()
    theirs: dict[int, list[int]] = {}
    for block, events in traces:
        sequence = ours.get(block)
        if sequence is None:
            result.only_theirs += 1
            continue
        if len(sequence) != len(events):
            result.length_mismatch += 1
            continue
        result.blocks += 1
        theirs[block] = events
        result.pairs.update(zip(sequence, events, strict=True))
    result.only_ours = sum(1 for b in ours if b not in theirs) - result.length_mismatch
    mapping = result.mapping()
    result.exact_blocks = sum(
        all(mapping[t] == e for t, e in zip(ours[b], events, strict=True)) for b, events in theirs.items()
    )
    return result


def report(result: Agreement, our_text: dict[int, str], their_text: dict[int, str]) -> str:
    out = [
        f"Blocks compared    {result.blocks:,} ({result.length_mismatch:,} with different lengths, "
        f"{result.only_ours:,} only in ours, {result.only_theirs:,} only in Loghub's)",
        f"Lines compared     {result.lines:,}",
        f"Templates          {len(result.ours())} ours, {len(result.theirs())} Loghub",
        f"Grouping accuracy  {result.grouping_accuracy():.4f}",
        f"Blocks that agree  {result.exact_blocks:,} of {result.blocks:,} "
        f"({_share(result.exact_blocks, result.blocks)})",
        "",
        "Our templates that merge Loghub events:",
    ]
    for t, events in sorted(result.merged().items(), key=lambda kv: -sum(kv[1].values())):
        out.append(f"  T{t} {our_text.get(t, '?')[:90]}")
        out += [f"      E{e} {n:>10,}  {their_text.get(e, '?')[:70]}" for e, n in events.most_common()]
    out += ["", "Loghub events we split:"]
    for e, templates in sorted(result.split().items(), key=lambda kv: -sum(kv[1].values())):
        out.append(f"  E{e} {their_text.get(e, '?')[:90]}")
        out += [f"      T{t} {n:>10,}  {our_text.get(t, '?')[:70]}" for t, n in templates.most_common()]
    return "\n".join(out) + "\n"


def read_their_templates(path: Path) -> dict[int, str]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = csv.DictReader(f)
        found = {}
        for row in rows:
            match = EVENT.fullmatch(row.get("EventId") or "")
            if match is None:
                raise TraceError(f"{path.name} has a row that isn't an event id")
            found[int(match.group(1))] = row.get("EventTemplate") or ""
        return found


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f}%" if whole else "n/a"
