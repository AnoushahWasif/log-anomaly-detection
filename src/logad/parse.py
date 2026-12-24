"""Parse the whole log once with Drain and keep the result as three Parquet tables.

- events: one row per (line, block): line number, block id, time, template id, in log order.
- templates: id, template text, number of lines.
- blocks: block id, first-seen time, number of events, label (null when unlabelled), template ids in order.

Everything after this reads the tables, not the 1.6 GB text. Lines that can't be used are counted and
reported, as in explore.py.
"""

import calendar
from array import array
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from logad.drain import Drain
from logad.explore import BLOCK, HEADER, MAX_LINE, parse_time
from logad.templates import Matcher

# Parquet has no seconds unit and would hand timestamp[s] back as [ms], so the schema says ms: what's
# written is exactly what's read. The log itself has one-second resolution.
EVENTS = pa.schema(
    [("line", pa.int64()), ("block", pa.int64()), ("time", pa.timestamp("ms")), ("template", pa.int32())]
)
TEMPLATES = pa.schema([("template", pa.int32()), ("text", pa.string()), ("lines", pa.int64())])
BLOCKS = pa.schema(
    [
        ("block", pa.int64()),
        ("first", pa.timestamp("ms")),
        ("events", pa.int32()),
        ("label", pa.bool_()),  # True for an anomaly; null when the label file doesn't mention the block
        ("sequence", pa.list_(pa.int32())),
    ]
)


@dataclass
class Parsed:
    lines: int = 0
    bad_header: int = 0
    cut: int = 0
    no_block: int = 0
    drain: Drain = field(default_factory=Drain)
    # Column arrays, not Python lists: 11 million rows of Python ints would take gigabytes.
    line: array[int] = field(default_factory=lambda: array("q"))
    block: array[int] = field(default_factory=lambda: array("q"))
    time: array[int] = field(default_factory=lambda: array("q"))
    template: array[int] = field(default_factory=lambda: array("i"))


def block_number(raw: bytes) -> int:
    """blk_-1608999687919862906 -> -1608999687919862906. HDFS block ids are Java longs."""
    return int(raw[4:])


def parse(lines: Iterable[bytes], drain: Drain | None = None, *, templates: Matcher | None = None) -> Parsed:
    """With templates, lines are matched to those fixed templates and Drain learns nothing (logad score)."""
    result = Parsed(drain=drain or Drain())
    assign = (templates or result.drain).add
    seconds: dict[bytes, int | None] = {}
    for number, raw in enumerate(lines, start=1):
        result.lines += 1
        line = raw
        if len(line) > MAX_LINE:
            result.cut += 1
            line = line[:MAX_LINE]
        header = HEADER.match(line)
        when = _seconds(seconds, line, header.group(1), header.group(2)) if header else None
        if header is None or when is None:
            result.bad_header += 1
            continue
        ids = set(BLOCK.findall(line))
        if not ids:
            result.no_block += 1
            continue
        message = line[header.end() :].decode("utf-8", "replace").strip()
        template = assign(message).id
        for raw_id in sorted(ids):
            result.line.append(number)
            result.block.append(block_number(raw_id))
            result.time.append(when)
            result.template.append(template)
    return result


def _seconds(cache: dict[bytes, int | None], line: bytes, day: bytes, clock: bytes) -> int | None:
    stamp = line[:13]
    if stamp not in cache:
        when = parse_time(day, clock)
        cache[stamp] = None if when is None else calendar.timegm(when.timetuple())
    return cache[stamp]


def events_table(parsed: Parsed) -> pa.Table:
    return pa.table(
        {
            "line": pa.array(parsed.line, pa.int64()),
            "block": pa.array(parsed.block, pa.int64()),
            "time": pa.array(parsed.time, pa.int64()).cast(pa.timestamp("s")).cast(pa.timestamp("ms")),
            "template": pa.array(parsed.template, pa.int32()),
        },
        schema=EVENTS,
    )


def templates_table(parsed: Parsed) -> pa.Table:
    clusters = parsed.drain.clusters
    return pa.table(
        {
            "template": pa.array([c.id for c in clusters], pa.int32()),
            "text": pa.array([c.template for c in clusters], pa.string()),
            "lines": pa.array([c.size for c in clusters], pa.int64()),
        },
        schema=TEMPLATES,
    )


def blocks_table(parsed: Parsed, labels: dict[str, bool]) -> pa.Table:
    """One row per block, in order of first appearance; the sequence keeps log order."""
    first: dict[int, int] = {}
    sequences: dict[int, list[int]] = {}
    for block, when, template in zip(parsed.block, parsed.time, parsed.template, strict=True):
        if block not in first:
            first[block] = when
            sequences[block] = []
        elif when < first[block]:
            first[block] = when
        sequences[block].append(template)
    numbers = list(first)
    return pa.table(
        {
            "block": pa.array(numbers, pa.int64()),
            "first": pa.array([first[b] for b in numbers], pa.int64()).cast(pa.timestamp("s")).cast(pa.timestamp("ms")),
            "events": pa.array([len(sequences[b]) for b in numbers], pa.int32()),
            "label": pa.array([labels.get(f"blk_{b}") for b in numbers], pa.bool_()),
            "sequence": pa.array([sequences[b] for b in numbers], pa.list_(pa.int32())),
        },
        schema=BLOCKS,
    )


def write(table: pa.Table, path: Path) -> None:
    """Through a temp file, so a crash never leaves a half-written table that looks complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)
