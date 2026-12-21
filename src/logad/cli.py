"""logad: the project's command line. Commands are added as each stage lands."""

import argparse
from collections.abc import Sequence
from importlib.metadata import version


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="logad", description=__doc__)
    root.add_argument("--version", action="version", version=f"%(prog)s {version('log-anomaly-detection')}")
    return root


def main(argv: Sequence[str] | None = None) -> int:
    parser().parse_args(argv)
    return 0
