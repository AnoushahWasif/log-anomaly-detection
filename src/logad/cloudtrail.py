"""Read CloudTrail logs into sessions: one identity, from one address, on one UTC day.

CloudTrail writes gzipped {"Records": [...]} files. They are streamed record by record, so a file's size
never decides how much memory is used, and every text field in them is something a caller could have chosen.

Three things make the order of calls usable (docs/CLOUDTRAIL.md):
- a repeated event id is the same event delivered twice, so only the first copy counts;
- times are whole seconds, so calls within one second are sorted by name: their file order means nothing;
- a run of the same call becomes one, or a single retry loop would drown the session.
"""

import codecs
import gzip
import json
import re
import tarfile
import zlib
from array import array
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from itertools import repeat
from pathlib import Path
from typing import IO, Any, NamedTuple

import numpy as np
import numpy.typing as npt
import pyarrow as pa

from logad.data import CHUNK, Pin
from logad.parse import TEMPLATES

FLAWS = Pin(
    url="https://summitroute.com/downloads/flaws_cloudtrail_logs.tar",
    size=251_688_960,
    md5=None,  # the publisher gives no hash
    sha256="f26c2b8da56bb00d695a57f00f86208117582b9216bb52424d68e718ca2a96aa",  # ours, 26 Dec 2026
    source="Summit Route",
)
ARCHIVE = Path("flaws") / "flaws_cloudtrail_logs.tar"
MEMBER = re.compile(r"flaws_cloudtrail_logs/flaws_cloudtrail\d\d\.json\.gz")

MAX_RECORD = 1024 * 1024  # characters; the longest in the flaws.cloud log is 30,945
MAX_FILE = 512 * 1024**2  # bytes once unzipped; the largest flaws.cloud file is 139 million
WORKERS = 4
DAY = 86_400

HEAD = re.compile(r'\s*\{\s*"Records"\s*:\s*\[')
TAIL = re.compile(r"\s*\]\s*\}\s*")
GAP = re.compile(r"[\s,]*")
# What AWS writes next to the logs in the same bucket. Neither kind of file holds API calls.
NOT_LOGS = {"CloudTrail-Digest", "CloudTrail-Insight"}
TIME = re.compile(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ")
SERVICE = ".amazonaws.com"

SESSIONS = pa.schema(
    [
        ("who", pa.string()),
        ("address", pa.string()),
        ("day", pa.date32()),
        ("first", pa.timestamp("ms")),
        ("events", pa.int32()),  # before runs of the same call are collapsed
        ("sequence", pa.list_(pa.int32())),
    ]
)

Ints = npt.NDArray[np.int64]


class CloudTrailError(ValueError):
    """The log can't be used. The message is safe to show."""


class Event(NamedTuple):
    id: str
    time: int  # seconds since 1970
    call: str  # service:Name
    who: str | None  # None for AWS's own service events
    address: str
    failed: bool


@dataclass
class Log:
    records: int = 0
    unusable: int = 0  # no id, time, call, address or identity
    repeats: int = 0
    service: int = 0
    failed: int = 0  # counted before repeats are dropped
    whos: dict[str, int] = field(default_factory=dict)
    addresses: dict[str, int] = field(default_factory=dict)
    calls: dict[str, int] = field(default_factory=dict)
    # Column arrays, not Python lists, for the same reason as in parse.py.
    who: array[int] = field(default_factory=lambda: array("q"))
    address: array[int] = field(default_factory=lambda: array("q"))
    time: array[int] = field(default_factory=lambda: array("q"))
    call: array[int] = field(default_factory=lambda: array("q"))


def archive(path: Path, workers: int = WORKERS) -> Log:
    """The flaws.cloud tar, read in place and never unpacked to disk. Files are decoded side by side, because
    JSON is most of the work, and put together in name order, so the result doesn't depend on timing."""
    try:
        with tarfile.open(path, "r:") as tar:
            infos = [info for info in tar.getmembers() if not info.isdir()]
    except tarfile.TarError as e:
        raise CloudTrailError(f"{path.name} is not a readable tar: {e}") from None
    for info in infos:
        if not info.isreg() or not MEMBER.fullmatch(info.name):
            raise CloudTrailError(f"{path.name} holds something unexpected ({info.name!r:.80})")
    names = sorted(info.name for info in infos)
    log = Log()
    seen: set[str] = set()
    with ProcessPoolExecutor(workers) as pool:
        for found in pool.map(_member, repeat(path), names):
            add(log, found, seen)
    return log


def export(path: Path, workers: int = WORKERS) -> tuple[Log, int, int]:
    """(log, files read, digest and Insight files left out) of one exported file, or a folder of them at any depth."""
    if path.is_dir():
        found = sorted(p for p in path.rglob("*") if p.name.endswith((".json", ".json.gz")) and p.is_file())
        names = [p.relative_to(path) for p in found]
        files = [(path, name) for name in names if not NOT_LOGS & set(name.parts)]
        if not files:
            raise CloudTrailError(f"no CloudTrail .json or .json.gz files under {path}")
    else:
        found, files = [path], [(path.parent, Path(path.name))]
    log = Log()
    seen: set[str] = set()
    # An export is usually thousands of small files, quicker sent in batches. A few big ones go one at a time.
    batch = max(len(files) // (workers * 8), 1)
    with ProcessPoolExecutor(min(workers, len(files))) as pool:
        for events in pool.map(_exported, *zip(*files, strict=True), chunksize=batch):
            add(log, events, seen)
    return log, len(files), len(found) - len(files)


def _exported(folder: Path, name: Path) -> list[Event | None]:
    with (folder / name).open("rb") as stream:
        return [event(record) for record in records(name.as_posix(), stream)]


def _member(path: Path, name: str) -> list[Event | None]:
    with tarfile.open(path, "r:") as tar:
        stream = tar.extractfile(name)
        if stream is None:  # pragma: no cover - archive() has refused anything that isn't a file
            raise CloudTrailError(f"{name} has no content")
        return [event(record) for record in records(name, stream)]


def records(name: str, stream: IO[bytes], max_file: int = MAX_FILE) -> Iterator[Any]:
    """Every record of one file, unzipped if it's named .gz.

    A damaged file stops the read: skipping it would hide a gap."""
    if not name.endswith(".gz"):
        yield from _records(name, _counted(name, stream, max_file))
        return
    try:
        with gzip.GzipFile(fileobj=stream) as unzipped:
            yield from _records(name, _counted(name, unzipped, max_file))
    except (gzip.BadGzipFile, EOFError, zlib.error) as e:
        raise CloudTrailError(f"{name} is not a complete gzip file: {e}") from None


def _counted(name: str, stream: IO[bytes] | gzip.GzipFile, limit: int) -> Iterator[bytes]:
    total = 0
    while chunk := stream.read(CHUNK):
        total += len(chunk)
        if total > limit:
            raise CloudTrailError(f"{name} holds more than the {limit:,} byte limit")
        yield chunk


def _records(name: str, chunks: Iterator[bytes]) -> Iterator[Any]:
    text = codecs.getincrementaldecoder("utf-8")("replace")
    decoder = json.JSONDecoder()
    buffer = text.decode(next(chunks, b""))
    head = HEAD.match(buffer)
    if head is None:
        raise CloudTrailError(f'{name} is not a CloudTrail file: it doesn\'t start with {{"Records": [')
    at, more = head.end(), True
    while True:
        gap = GAP.match(buffer, at)
        at = gap.end() if gap else at
        if buffer.startswith("{", at):
            try:
                record, end = decoder.raw_decode(buffer, at)
            except RecursionError:
                raise CloudTrailError(f"{name} holds a record nested too deeply to read") from None
            except ValueError:
                end = None  # cut by the end of the buffer, or broken: more text tells which
            if (len(buffer) if end is None else end) - at > MAX_RECORD:
                raise CloudTrailError(f"{name} holds a broken record, or one over {MAX_RECORD:,} characters")
            if end is not None:
                yield record
                at = end
                continue
        elif not more and TAIL.fullmatch(buffer, at):
            return
        elif at < len(buffer) and buffer[at] != "]":
            raise CloudTrailError(f"{name} holds something that isn't a record")
        elif len(buffer) - at > MAX_RECORD:
            raise CloudTrailError(f"{name} goes on after its last record")
        if not more:
            raise CloudTrailError(f"{name} ends in the middle of a record or list")
        chunk = next(chunks, b"")
        more = bool(chunk)
        buffer, at = buffer[at:] + text.decode(chunk, final=not chunk), 0


def event(record: Any) -> Event | None:
    """The fields a session needs, or None when one is missing or has the wrong type."""
    identity = record.get("userIdentity")
    if not isinstance(identity, dict):
        return None
    fields = [record.get(k) for k in ("eventID", "eventSource", "eventName", "sourceIPAddress")]
    when = _seconds(record.get("eventTime"))
    if when is None or not all(isinstance(f, str) and f for f in fields):
        return None
    number, source, name, address = fields
    who = None
    if identity.get("type") != "AWSService":
        who = _who(identity)
        if who is None:
            return None
    call = f"{source.removesuffix(SERVICE)}:{name}"
    return Event(number, when, call, who, address, record.get("errorCode") is not None)


def _who(identity: dict[str, Any]) -> str | None:
    """A role is its ARN, not the session name its caller picked, so a new session name isn't a new identity."""

    def text(value: Any) -> str | None:
        return value if isinstance(value, str) and value else None

    kind, arn = text(identity.get("type")), text(identity.get("arn"))
    if kind is None:
        return None
    if kind == "AssumedRole":
        context = identity.get("sessionContext")
        issuer = context.get("sessionIssuer") if isinstance(context, dict) else None
        role = text(issuer.get("arn")) if isinstance(issuer, dict) else None
        if role or arn:
            return role or (arn or "").rsplit("/", 1)[0]
    if arn:
        return arn
    # Another account's caller has an id that can carry a session name, so the account comes first there.
    keys = ("accountId", "principalId") if kind == "AWSAccount" else ("userName", "principalId", "accountId")
    name = next((found for key in keys if (found := text(identity.get(key)))), None)
    return f"{kind}:{name}" if name else None


def _seconds(value: Any) -> int | None:
    if not isinstance(value, str) or not TIME.fullmatch(value):
        return None
    try:
        return int(datetime.fromisoformat(value).timestamp())
    except ValueError:
        return None


def add(log: Log, found: Iterable[Event | None], seen: set[str]) -> None:
    """Add one file's events. seen holds the event ids so far, since a repeat can sit in another file."""
    for parsed in found:
        log.records += 1
        if parsed is None:
            log.unusable += 1
            continue
        log.failed += parsed.failed
        if parsed.id in seen:
            log.repeats += 1
            continue
        seen.add(parsed.id)
        if parsed.who is None:
            log.service += 1
            continue
        log.who.append(log.whos.setdefault(parsed.who, len(log.whos)))
        log.address.append(log.addresses.setdefault(parsed.address, len(log.addresses)))
        log.time.append(parsed.time)
        log.call.append(log.calls.setdefault(parsed.call, len(log.calls)))


def tables(log: Log) -> tuple[pa.Table, pa.Table]:
    """(sessions in order of their first call, call names). Call ids follow name order."""
    if not log.time:
        raise CloudTrailError(f"no usable calls in {log.records:,} records")
    who, address, when, call = _columns(log)
    day = when // DAY
    order = np.lexsort((call, when, day, address, who))
    who, address, when, call, day = (column[order] for column in (who, address, when, call, day))
    new = np.append(True, _changes(who, address, day))
    starts = np.flatnonzero(new)
    kept = new | np.append(True, call[1:] != call[:-1])
    before = np.append(0, np.cumsum(kept))  # kept calls before each position
    sequences = pa.ListArray.from_arrays(
        pa.array(before[np.append(starts, len(call))], pa.int32()), pa.array(call[kept], pa.int32())
    )
    whos, addresses = pa.array(log.whos, pa.string()), pa.array(log.addresses, pa.string())
    rows = pa.table(
        {
            "who": whos.take(pa.array(who[starts])),
            "address": addresses.take(pa.array(address[starts])),
            "day": pa.array(day[starts], pa.int32()).cast(pa.date32()),
            "first": pa.array(when[starts] * 1000, pa.int64()).cast(pa.timestamp("ms")),
            "events": pa.array(np.diff(np.append(starts, len(call))), pa.int32()),
            "sequence": sequences,
        },
        schema=SESSIONS,
    )
    names = sorted(log.calls)
    calls = pa.table(
        {
            "template": pa.array(range(len(names)), pa.int32()),
            "text": pa.array(names, pa.string()),
            "lines": pa.array(np.bincount(call, minlength=len(names)), pa.int64()),
        },
        schema=TEMPLATES,
    )
    return rows.sort_by([("first", "ascending"), ("who", "ascending"), ("address", "ascending")]), calls


def mixed_seconds(log: Log) -> float:
    """Share of calls that share their second with a different call from the same identity and address."""
    who, address, when, call = _columns(log)
    order = np.lexsort((call, when, address, who))
    who, address, when, call = (column[order] for column in (who, address, when, call))
    starts = np.flatnonzero(np.append(True, _changes(who, address, when)))
    ends = np.append(starts[1:], len(call))
    # Sorted by call within a second, so its first and last differ exactly when any two do.
    mixed = call[starts] != call[ends - 1]
    return float((ends - starts)[mixed].sum() / len(call))


def _columns(log: Log) -> tuple[Ints, Ints, Ints, Ints]:
    rank = {name: i for i, name in enumerate(sorted(log.calls))}
    by_name = np.array([rank[name] for name in log.calls], dtype=np.int64)
    who, address, when, call = (np.array(c, dtype=np.int64) for c in (log.who, log.address, log.time, log.call))
    return who, address, when, by_name[call]


def _changes(*columns: Ints) -> npt.NDArray[np.bool_]:
    changed: npt.NDArray[np.bool_] = np.logical_or.reduce([column[1:] != column[:-1] for column in columns])
    return changed
