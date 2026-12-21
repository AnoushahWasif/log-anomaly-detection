"""A first look at an HDFS log and its labels, in one streamed pass.

The line format is `yymmdd hhmmss pid LEVEL component: message`, and each block is named
`blk_<signed integer>` in the message. Everything here is counted, nothing is dropped: lines with no
block id, two ids or a header that doesn't parse are reported, because a new log may have them even
if HDFS_v1 doesn't.
"""

import csv
import re
import statistics
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

BLOCK = re.compile(rb"blk_-?\d+")
HEADER = re.compile(rb"(\d{6}) (\d{6}) (\d+) ([A-Z]+) ([^:\s]+):")
MAX_LINE = 4096  # longest line in HDFS_v1 is 322 bytes; anything longer is cut before matching
WINDOW = timedelta(hours=4)
_WARN_LEVELS = frozenset({b"WARN", b"ERROR", b"FATAL"})


class LabelError(ValueError):
    """The label file can't be used. The message is safe to show."""


@dataclass(slots=True)
class Block:
    lines: int
    first: datetime
    warn: bool  # has a WARN, ERROR or FATAL line


@dataclass
class Summary:
    lines: int = 0
    no_block: int = 0
    several_blocks: int = 0
    bad_header: int = 0
    cut: int = 0
    first: datetime | None = None
    last: datetime | None = None
    levels: Counter[str] = field(default_factory=Counter)
    components: Counter[str] = field(default_factory=Counter)
    blocks: dict[str, Block] = field(default_factory=dict)


def summarize(lines: Iterable[bytes]) -> Summary:
    result = Summary()
    times: dict[bytes, datetime | None] = {}
    levels: Counter[bytes] = Counter()
    components: Counter[bytes] = Counter()
    blocks = result.blocks
    first = last = None
    lines_seen = no_block = several = bad = cut = 0
    for raw in lines:
        lines_seen += 1
        line = raw
        if len(line) > MAX_LINE:
            cut += 1
            line = line[:MAX_LINE]
        header = HEADER.match(line)
        if header is None:
            bad += 1
            continue
        when = _when(times, line, header)
        if when is None:
            bad += 1
            continue
        level = header.group(4)
        levels[level] += 1
        components[header.group(5)] += 1
        if first is None or when < first:
            first = when
        if last is None or when > last:
            last = when
        found = BLOCK.findall(line)
        if not found:
            no_block += 1
            continue
        ids = set(found) if len(found) > 1 else found
        if len(ids) > 1:
            several += 1
        _count(blocks, ids, when, level in _WARN_LEVELS)
    result.lines, result.no_block, result.several_blocks, result.bad_header, result.cut = (
        lines_seen,
        no_block,
        several,
        bad,
        cut,
    )
    result.first, result.last = first, last
    result.levels = Counter({k.decode("ascii"): v for k, v in levels.items()})
    result.components = Counter({k.decode("ascii", "replace"): v for k, v in components.items()})
    return result


def _when(times: dict[bytes, datetime | None], line: bytes, header: re.Match[bytes]) -> datetime | None:
    # Timestamps have one-second resolution, so the same 13 bytes repeat thousands of times.
    stamp = line[:13]
    if stamp not in times:
        times[stamp] = parse_time(header.group(1), header.group(2))
    return times[stamp]


def _count(blocks: dict[str, Block], ids: Iterable[bytes], when: datetime, warn: bool) -> None:
    for raw_id in ids:
        key = raw_id.decode("ascii")
        block = blocks.get(key)
        if block is None:
            blocks[key] = Block(1, when, warn)
        else:
            block.lines += 1
            block.first = min(block.first, when)
            block.warn = block.warn or warn


def parse_time(day: bytes, clock: bytes) -> datetime | None:
    # Two-digit years are taken as 20yy, as strptime's %y does for 00-68; HDFS_v1 is 2008.
    try:
        return datetime(
            2000 + int(day[:2]), int(day[2:4]), int(day[4:6]), int(clock[:2]), int(clock[2:4]), int(clock[4:6])
        )
    except ValueError:
        return None


def read_labels(path: Path) -> dict[str, bool]:
    """Block id -> True for an anomaly. Refuses anything but the two expected columns and values."""
    labels: dict[str, bool] = {}
    with path.open(newline="", encoding="utf-8") as f:
        rows = csv.reader(f)
        if next(rows, None) != ["BlockId", "Label"]:
            raise LabelError(f"{path.name} should start with the header BlockId,Label")
        for number, row in enumerate(rows, start=2):
            if len(row) != 2 or not BLOCK.fullmatch(row[0].encode()) or row[1] not in ("Normal", "Anomaly"):
                raise LabelError(f"{path.name} line {number} isn't a block id and Normal/Anomaly")
            if row[0] in labels:
                raise LabelError(f"{path.name} line {number}: {row[0]} is labelled twice")
            labels[row[0]] = row[1] == "Anomaly"
    return labels


def report(summary: Summary, labels: dict[str, bool]) -> str:
    blocks = summary.blocks
    unlabelled = [b for b in blocks if b not in labels]
    missing = [b for b in labels if b not in blocks]
    both = [b for b in blocks if b in labels]
    anomalies = [b for b in both if labels[b]]
    out = [
        f"Lines              {summary.lines:,}",
        f"  no block id      {summary.no_block:,}",
        f"  several ids      {summary.several_blocks:,}",
        f"  header unreadable {summary.bad_header:,}",
        f"  cut at {MAX_LINE} bytes {summary.cut:,}",
    ]
    if summary.first and summary.last:
        hours = (summary.last - summary.first).total_seconds() / 3600
        out.append(
            f"Time               {summary.first:%Y-%m-%d %H:%M:%S} to {summary.last:%Y-%m-%d %H:%M:%S} ({hours:.1f} h)"
        )
    out += [
        f"Blocks in the log  {len(blocks):,}",
        f"  not labelled     {len(unlabelled):,}",
        f"Labelled, not in the log {len(missing):,}",
        f"Anomalous blocks   {len(anomalies):,} of {len(both):,} ({_share(len(anomalies), len(both))})",
        "",
        "Lines per block    median   p99    max",
    ]
    for name, flag in (("normal", False), ("anomaly", True)):
        counts = sorted(blocks[b].lines for b in both if labels[b] == flag)
        if counts:
            p99 = counts[min(len(counts) - 1, int(len(counts) * 0.99))]
            out.append(f"  {name:<16} {statistics.median(counts):>6g} {p99:>5} {counts[-1]:>6}")
    warn_anomalies = sum(blocks[b].warn for b in anomalies)
    warn_normal = sum(blocks[b].warn for b in both if not labels[b])
    out += [
        "",
        f"Blocks with a WARN/ERROR/FATAL line: {warn_anomalies:,} of {len(anomalies):,} anomalies "
        f"({_share(warn_anomalies, len(anomalies))}), {warn_normal:,} of {len(both) - len(anomalies):,} normal "
        f"({_share(warn_normal, len(both) - len(anomalies))})",
        "Levels             " + ", ".join(f"{k} {v:,}" for k, v in summary.levels.most_common()),
        "Components         " + ", ".join(f"{k} {v:,}" for k, v in summary.components.most_common(6)),
        "",
        f"Anomaly rate by first-seen time ({WINDOW.total_seconds() / 3600:g} h windows)",
    ]
    if both:
        start = min(blocks[b].first for b in both)
        windows: dict[int, list[int]] = {}
        for b in both:
            slot = int((blocks[b].first - start) / WINDOW)
            counts = windows.setdefault(slot, [0, 0])
            counts[0] += 1
            counts[1] += labels[b]
        for slot in sorted(windows):
            total, bad = windows[slot]
            begins = start + slot * WINDOW
            out.append(f"  {begins:%m-%d %H:%M}  {total:>7,} blocks  {bad:>6,} anomalous  {_share(bad, total):>6}")
    return "\n".join(out) + "\n"


def _share(part: int, whole: int) -> str:
    return f"{100 * part / whole:.2f}%" if whole else "n/a"
