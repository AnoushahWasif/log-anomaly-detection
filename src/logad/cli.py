"""logad: the project's command line. Commands are added as each stage lands."""

import argparse
import sys
from collections.abc import Sequence
from importlib.metadata import version
from pathlib import Path

from logad import data, explore

OK, USAGE = 0, 2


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
    return root


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "data":
        return _data(args.raw)
    if args.command == "look":
        return _look(args.raw / "HDFS_v1")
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
