"""logad: the project's command line. Commands are added as each stage lands."""

import argparse
import sys
import time
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

import pyarrow.parquet as pq

from logad import check, data, explore, parse, split

OK, USAGE = 0, 2
PARSED = Path("data/parsed")


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="logad", description=__doc__)
    root.add_argument("--version", action="version", version=f"%(prog)s {version('log-anomaly-detection')}")
    commands = root.add_subparsers(dest="command")
    get = commands.add_parser("data", help="download HDFS_v1 (pinned, hash-checked) and unzip it")
    get.add_argument("--raw", type=Path, default=data.RAW, metavar="DIR", help=f"where to put it (default {data.RAW})")
    look = commands.add_parser("look", help="a first look at the log and labels (one pass, a few minutes)")
    look.add_argument(
        "--raw", type=Path, default=data.RAW, metavar="DIR", help=f"where logad data put it (default {data.RAW})"
    )
    run = commands.add_parser("parse", help="parse the log with Drain into Parquet tables (a few minutes)")
    run.add_argument(
        "--raw", type=Path, default=data.RAW, metavar="DIR", help=f"where logad data put it (default {data.RAW})"
    )
    run.add_argument(
        "--out", type=Path, default=PARSED, metavar="DIR", help=f"where to write the tables (default {PARSED})"
    )
    agree = commands.add_parser("check-parse", help="compare our parse with Loghub's per-block traces")
    agree.add_argument(
        "--raw", type=Path, default=data.RAW, metavar="DIR", help=f"where logad data put it (default {data.RAW})"
    )
    agree.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    cut = commands.add_parser("split", help="show the time split (and the random one it's compared with)")
    cut.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "data":
        return _data(args.raw)
    if args.command == "look":
        return _look(args.raw / "HDFS_v1")
    if args.command == "parse":
        return _parse(args.raw / "HDFS_v1", args.out)
    if args.command == "check-parse":
        return _check(args.raw / "HDFS_v1" / "preprocessed", args.parsed)
    if args.command == "split":
        return _split(args.parsed)
    parser().print_help()
    return OK


def _data(raw: Path) -> int:
    try:
        with data.new_client() as client:
            archive = data.download(raw / "HDFS_v1.zip", client)
        files = data.extract(archive, raw / "HDFS_v1")
    except data.DataError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except OSError as e:
        print(f"logad: can't write under {raw}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(f"{archive} verified (MD5 and SHA-256), {len(files)} files in {raw / 'HDFS_v1'}")
    return OK


def _look(folder: Path) -> int:
    log, labels = folder / "HDFS.log", folder / "preprocessed" / "anomaly_label.csv"
    try:
        known = explore.read_labels(labels)
        with log.open("rb") as f:
            summary = explore.summarize(f)
    except FileNotFoundError as e:
        print(f"logad: {e.filename} is missing; run logad data first", file=sys.stderr)
        return USAGE
    except explore.LabelError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    print(explore.report(summary, known), end="")
    return OK


def _parse(folder: Path, out: Path) -> int:
    started = time.perf_counter()
    try:
        labels = explore.read_labels(folder / "preprocessed" / "anomaly_label.csv")
        with (folder / "HDFS.log").open("rb") as f:
            parsed = parse.parse(f)
        blocks = parse.blocks_table(parsed, labels)
        parse.write(parse.events_table(parsed), out / "events.parquet")
        parse.write(parse.templates_table(parsed), out / "templates.parquet")
        parse.write(blocks, out / "blocks.parquet")
    except FileNotFoundError as e:
        print(f"logad: {e.filename} is missing; run logad data first", file=sys.stderr)
        return USAGE
    except explore.LabelError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except OSError as e:
        print(f"logad: can't write under {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    unlabelled = blocks.column("label").null_count
    missing = len(labels) - (blocks.num_rows - unlabelled)
    print(
        f"{parsed.lines:,} lines -> {len(parsed.block):,} events, {len(parsed.drain.clusters)} templates, "
        f"{blocks.num_rows:,} blocks in {out} ({time.perf_counter() - started:.0f} s)\n"
        f"Not used: {parsed.bad_header:,} unreadable headers, {parsed.no_block:,} lines with no block id, "
        f"{parsed.cut:,} lines cut at {explore.MAX_LINE} bytes\n"
        f"Labels: {unlabelled:,} blocks unlabelled, {missing:,} labelled blocks not in the log"
    )
    return OK


def _check(preprocessed: Path, parsed: Path) -> int:
    try:
        blocks = pq.read_table(parsed / "blocks.parquet", columns=["block", "sequence"]).to_pydict()
        templates = pq.read_table(parsed / "templates.parquet", columns=["template", "text"]).to_pydict()
        theirs = check.read_their_templates(preprocessed / "HDFS.log_templates.csv")
        result = check.compare(
            dict(zip(blocks["block"], blocks["sequence"], strict=True)),
            check.read_traces(preprocessed / "Event_traces.csv"),
        )
    except FileNotFoundError as e:
        print(f"logad: {e.filename} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    except check.TraceError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    ours = dict(zip(templates["template"], templates["text"], strict=True))
    print(check.report(result, ours, theirs), end="")
    return OK


def _split(parsed: Path) -> int:
    try:
        blocks = pq.read_table(parsed / "blocks.parquet", columns=["first", "label"])
    except FileNotFoundError as e:
        print(f"logad: {e.filename} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    labelled = blocks.filter(blocks.column("label").is_valid())
    first = labelled.column("first").to_numpy()
    label = labelled.column("label").to_numpy(zero_copy_only=False)
    try:
        by_time = split.by_time(first)
    except split.SplitError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    print(f"{labelled.num_rows:,} labelled blocks ({blocks.num_rows - labelled.num_rows:,} unlabelled left out)\n")
    print("By first-seen time (used for every result):")
    print(split.describe(by_time, first, label))
    print(f"Random, seed {split.SEED} (only for the comparison on day 9):")
    print(split.describe(split.by_random(labelled.num_rows), first, label), end="")
    return OK
