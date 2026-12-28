"""logad: the project's command line. Commands are added as each stage lands."""

import argparse
import sys
import time
from collections.abc import Callable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from logad import (
    attacks,
    check,
    cloudtrail,
    data,
    dataset,
    errors,
    evaluate,
    explore,
    leakage,
    parse,
    results,
    review,
    score,
    split,
    store,
    summary,
    templates,
    unlabelled,
)
from logad.features import Vocabulary
from logad.models import baselines, iforest, lstm, ngram, pca, supervised

OK, USAGE = 0, 2
PARSED = Path("data/parsed")
CLOUDTRAIL = Path("data/cloudtrail")
RESULTS = Path("results")
MODELS = Path("models")
MAX_N = 10
SCORES = Path("scores.csv")
SHOWN = 5  # top rows printed after scoring
REVIEW = CLOUDTRAIL / "review.csv"  # git-ignored: it holds account ids and addresses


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
    base = commands.add_parser("baselines", help="score the grep rule and rarest-template baselines on the time split")
    base.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    base.add_argument(
        "--out", type=Path, default=RESULTS, metavar="DIR", help=f"where to write baselines.json (default {RESULTS})"
    )
    base.add_argument(
        "--rounds", type=int, default=evaluate.ROUNDS, help=f"bootstrap rounds (default {evaluate.ROUNDS})"
    )
    free = commands.add_parser(
        "unsupervised", help="fit PCA and isolation forest without labels on count and TF-IDF vectors"
    )
    free.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    free.add_argument(
        "--out", type=Path, default=RESULTS, metavar="DIR", help=f"where to write unsupervised.json (default {RESULTS})"
    )
    free.add_argument(
        "--models", type=Path, default=MODELS, metavar="DIR", help=f"where to save fitted models (default {MODELS})"
    )
    free.add_argument(
        "--rounds", type=int, default=evaluate.ROUNDS, help=f"bootstrap rounds (default {evaluate.ROUNDS})"
    )
    taught = commands.add_parser("supervised", help="fit the supervised reference models on training labels")
    taught.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    taught.add_argument(
        "--out", type=Path, default=RESULTS, metavar="DIR", help=f"where to write supervised.json (default {RESULTS})"
    )
    taught.add_argument(
        "--models", type=Path, default=MODELS, metavar="DIR", help=f"where to save fitted models (default {MODELS})"
    )
    taught.add_argument(
        "--rounds", type=int, default=evaluate.ROUNDS, help=f"bootstrap rounds (default {evaluate.ROUNDS})"
    )
    order = commands.add_parser("sequence", help="fit the n-gram next-event model on normal training blocks")
    order.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    order.add_argument(
        "--out", type=Path, default=RESULTS, metavar="DIR", help=f"where to write sequence.json (default {RESULTS})"
    )
    order.add_argument(
        "--models", type=Path, default=MODELS, metavar="DIR", help=f"where to save the fitted model (default {MODELS})"
    )
    order.add_argument(
        "--rounds", type=int, default=evaluate.ROUNDS, help=f"bootstrap rounds (default {evaluate.ROUNDS})"
    )
    order.add_argument(
        "--max-n",
        type=int,
        default=MAX_N,
        help=f"longest n to try; each n up to it is compared on validation (default {MAX_N})",
    )
    deep = commands.add_parser("lstm", help="train the LSTM next-event model on normal training blocks (CPU, minutes)")
    deep.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    deep.add_argument(
        "--out", type=Path, default=RESULTS, metavar="DIR", help=f"where to write lstm.json (default {RESULTS})"
    )
    deep.add_argument(
        "--models", type=Path, default=MODELS, metavar="DIR", help=f"where to save the weights (default {MODELS})"
    )
    deep.add_argument(
        "--rounds", type=int, default=evaluate.ROUNDS, help=f"bootstrap rounds (default {evaluate.ROUNDS})"
    )
    deep.add_argument("--epochs", type=int, default=lstm.EPOCHS, help=f"training epochs (default {lstm.EPOCHS})")
    _leakage_parser(commands)
    _score_parser(commands)
    _unlabelled_parser(commands)
    _summary_parser(commands)
    _cloudtrail_parser(commands)
    miss = commands.add_parser("errors", help="what the saved models miss on test, and whether anything could catch it")
    miss.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    miss.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
        metavar="DIR",
        help=f"where the other commands wrote their results; errors.json goes here too (default {RESULTS})",
    )
    return root


def _score_parser(commands: Any) -> None:
    rank = commands.add_parser("score", help="rank the blocks of a new HDFS-format log, with a reason for each")
    rank.add_argument("log", type=Path, metavar="LOGFILE", help="the log to score, in HDFS format")
    rank.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
        metavar="DIR",
        help=f"where logad sequence wrote sequence.json (default {RESULTS})",
    )
    rank.add_argument(
        "--out", type=Path, default=SCORES, metavar="FILE", help=f"where to write the ranked CSV (default {SCORES})"
    )


def _leakage_parser(commands: Any) -> None:
    leak = commands.add_parser("leakage", help="the same detectors on a random split and with training cut at a moment")
    leak.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    leak.add_argument(
        "--out", type=Path, default=RESULTS, metavar="DIR", help=f"where to write leakage.json (default {RESULTS})"
    )
    leak.add_argument(
        "--rounds", type=int, default=evaluate.ROUNDS, help=f"bootstrap rounds (default {evaluate.ROUNDS})"
    )


def _unlabelled_parser(commands: Any) -> None:
    bare = commands.add_parser(
        "unlabelled", help="the n-gram with no labels in training, and what a few failures cost it"
    )
    bare.add_argument(
        "--parsed", type=Path, default=PARSED, metavar="DIR", help=f"logad parse output (default {PARSED})"
    )
    bare.add_argument(
        "--out",
        type=Path,
        default=RESULTS,
        metavar="DIR",
        help=f"where logad sequence wrote sequence.json; unlabelled.json goes here too (default {RESULTS})",
    )
    bare.add_argument(
        "--rounds", type=int, default=evaluate.ROUNDS, help=f"bootstrap rounds (default {evaluate.ROUNDS})"
    )
    bare.add_argument("--max-n", type=int, default=MAX_N, help=f"longest n to try (default {MAX_N})")


def _cloudtrail_parser(commands: Any) -> None:
    trail = commands.add_parser("cloudtrail", help="the same method on AWS CloudTrail logs (docs/CLOUDTRAIL.md)")
    steps = trail.add_subparsers(dest="step", required=True)
    get = steps.add_parser(
        "data", help="download the public flaws.cloud log and the recorded attacks (240 MB, hash-checked)"
    )
    run = steps.add_parser("parse", help="read the log into sessions (about a minute)")
    test = steps.add_parser("evaluate", help="insert recorded attacks and count how many are caught (a minute)")
    test.add_argument("--period", choices=attacks.PERIODS, default="valid", help="test is meant to be scored once")
    test.add_argument(
        "--parsed", type=Path, default=CLOUDTRAIL, metavar="DIR", help=f"where parse wrote them (default {CLOUDTRAIL})"
    )
    test.add_argument(
        "--out", type=Path, default=RESULTS, metavar="DIR", help=f"where to save the numbers (default {RESULTS})"
    )
    rank = steps.add_parser("score", help="rank the newest sessions of your own exported logs, with a reason for each")
    rank.add_argument("path", type=Path, metavar="PATH", help="a .json or .json.gz file, or a folder of them")
    rank.add_argument(
        "--recent", type=int, metavar="DAYS", help="rank this many of the newest days (default: a fifth of them)"
    )
    rank.add_argument(
        "--out", type=Path, default=REVIEW, metavar="FILE", help=f"where to write the ranked CSV (default {REVIEW})"
    )
    for step in (get, run, test):
        step.add_argument(
            "--raw", type=Path, default=data.RAW, metavar="DIR", help=f"where the download goes (default {data.RAW})"
        )
    run.add_argument(
        "--out", type=Path, default=CLOUDTRAIL, metavar="DIR", help=f"where to write the tables (default {CLOUDTRAIL})"
    )


def _summary_parser(commands: Any) -> None:
    final = commands.add_parser("summary", help="every detector in one table, and the pick made on validation only")
    final.add_argument(
        "--results",
        type=Path,
        default=RESULTS,
        metavar="DIR",
        help=f"where the other commands wrote their results (default {RESULTS})",
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    commands: dict[str, Callable[[], int]] = {
        "data": lambda: _data(args.raw),
        "look": lambda: _look(args.raw / "HDFS_v1"),
        "parse": lambda: _parse(args.raw / "HDFS_v1", args.out),
        "check-parse": lambda: _check(args.raw / "HDFS_v1" / "preprocessed", args.parsed),
        "split": lambda: _split(args.parsed),
        "baselines": lambda: _baselines(args.parsed, args.out / "baselines.json", args.rounds),
        "unsupervised": lambda: _unsupervised(args.parsed, args.out / "unsupervised.json", args.models, args.rounds),
        "supervised": lambda: _supervised(args.parsed, args.out / "supervised.json", args.models, args.rounds),
        "sequence": lambda: _sequence(args.parsed, args.out / "sequence.json", args.models, args.rounds, args.max_n),
        "errors": lambda: _errors(args.parsed, args.results),
        "unlabelled": lambda: _unlabelled(args.parsed, args.out, args.rounds, args.max_n),
        "summary": lambda: _summary(args.results),
        "cloudtrail": lambda: _cloudtrail(args),
        "score": lambda: _score(args.log, args.results, args.out),
        "leakage": lambda: _leakage(args.parsed, args.out / "leakage.json", args.rounds),
        "lstm": lambda: _lstm(args.parsed, args.out / "lstm.json", args.models, args.rounds, args.epochs),
    }
    if args.command in commands:
        return commands[args.command]()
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
        print(f"logad: {e.filename or e} is missing; run logad data first", file=sys.stderr)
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
        print(f"logad: {e.filename or e} is missing; run logad data first", file=sys.stderr)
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
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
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
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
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


def _baselines(parsed: Path, out: Path, rounds: int) -> int:
    started = time.perf_counter()
    try:
        blocks = dataset.load(parsed)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    try:
        parts = split.by_time(blocks.first)
        train, _ = blocks.part(parts.train)
        valid, test = blocks.part(parts.valid), blocks.part(parts.test)
        rare = baselines.RareTemplate.fit(train)
        found = {
            "grep rule": results.summarize(
                (baselines.grep_rule(valid[0], blocks.templates), valid[1]),
                (baselines.grep_rule(test[0], blocks.templates), test[1]),
                rounds=rounds,
            ),
            "rare template": results.summarize(
                (rare.score(valid[0]), valid[1]), (rare.score(test[0]), test[1]), rounds=rounds
            ),
        }
    except (split.SplitError, evaluate.MetricError, dataset.DatasetError, baselines.ModelError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    settings = {"budgets_per_1000": list(results.BUDGETS), "grep_keywords": baselines.KEYWORDS.pattern}
    try:
        results.write(found, out, settings | {"bootstrap": {"rounds": rounds, "seed": evaluate.SEED}})
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    share = test[1].mean()
    print(
        f"Test: {int(test[1].sum()):,} failing of {len(test[1]):,} blocks ({share:.2%}); "
        f"a random ranking gets PR-AUC about {share:.3f}\n"
    )
    print(results.table(found))
    print(f"Saved to {out} ({time.perf_counter() - started:.0f} s)")
    return OK


def _unsupervised(parsed: Path, out: Path, models: Path, rounds: int) -> int:
    started = time.perf_counter()
    try:
        blocks = dataset.load(parsed)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    found: dict[str, dict[str, object]] = {}
    saved: dict[str, dict[str, str]] = {}
    try:
        parts = split.by_time(blocks.first)
        train, _ = blocks.part(parts.train)
        valid, test = blocks.part(parts.valid), blocks.part(parts.test)
        vocab = Vocabulary.fit(train)
        for weighting, vectors in (("counts", vocab.counts), ("tf-idf", vocab.tfidf)):
            x_train, x_valid, x_test = vectors(train), vectors(valid[0]), vectors(test[0])
            fitted: list[tuple[str, Path, pca.PCA | iforest.Forest]] = [
                (f"PCA {weighting}", models / f"pca-{weighting}.npz", pca.PCA.fit(x_train)),
                (f"forest {weighting}", models / f"forest-{weighting}.pkl", iforest.Forest.fit(x_train)),
            ]
            for name, path, model in fitted:
                saved[name] = {"file": path.as_posix(), "sha256": model.save(path)}
                found[name] = results.summarize(
                    (model.score(x_valid), valid[1]),
                    (model.score(x_test), test[1]),
                    rounds=rounds,
                    label_free=model.threshold,
                )
                if isinstance(model, pca.PCA):
                    found[name]["components"] = len(model.components)
    except (split.SplitError, evaluate.MetricError, dataset.DatasetError, pca.ModelError, iforest.ModelError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except (OSError, store.StoreError) as e:
        print(f"logad: can't save a model under {models}: {e}", file=sys.stderr)
        return USAGE
    settings = {
        "budgets_per_1000": list(results.BUDGETS),
        "pca": {"variance": pca.VARIANCE, "alpha": pca.ALPHA},
        "forest": {"trees": iforest.TREES, "seed": iforest.SEED, "threshold": iforest.THRESHOLD},
        "models": saved,
        "bootstrap": {"rounds": rounds, "seed": evaluate.SEED},
    }
    try:
        results.write(found, out, settings)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(results.table(found))
    print(f"Saved to {out}, models in {models} ({time.perf_counter() - started:.0f} s)")
    return OK


def _supervised(parsed: Path, out: Path, models: Path, rounds: int) -> int:
    started = time.perf_counter()
    try:
        blocks = dataset.load(parsed)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    found: dict[str, dict[str, object]] = {}
    saved: dict[str, dict[str, str]] = {}
    try:
        parts = split.by_time(blocks.first)
        train, valid, test = (blocks.part(p) for p in (parts.train, parts.valid, parts.test))
        vocab = Vocabulary.fit(train[0])
        x_train, x_valid, x_test = (vocab.counts(p[0]) for p in (train, valid, test))
        for kind in supervised.KINDS:
            model = supervised.Classifier.fit(kind, x_train, train[1])
            path = models / f"{kind}-counts.pkl"
            saved[kind] = {"file": path.as_posix(), "sha256": model.save(path)}
            found[kind] = results.summarize(
                (model.score(x_valid), valid[1]), (model.score(x_test), test[1]), rounds=rounds
            )
    except (split.SplitError, evaluate.MetricError, dataset.DatasetError, supervised.ModelError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except (OSError, store.StoreError) as e:
        print(f"logad: can't save a model under {models}: {e}", file=sys.stderr)
        return USAGE
    settings = {
        "budgets_per_1000": list(results.BUDGETS),
        "features": "counts",
        "supervised": {"seed": supervised.SEED, "boosting_rounds": supervised.ROUNDS},
        "models": saved,
        "bootstrap": {"rounds": rounds, "seed": evaluate.SEED},
    }
    try:
        results.write(found, out, settings)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(results.table(found))
    print(f"Saved to {out}, models in {models} ({time.perf_counter() - started:.0f} s)")
    return OK


def _sequence(parsed: Path, out: Path, models: Path, rounds: int, max_n: int) -> int:
    started = time.perf_counter()
    try:
        blocks = dataset.load(parsed)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    try:
        parts = split.by_time(blocks.first)
        train_labels = blocks.label[parts.train]
        # Normal training blocks only: the model learns what normal order looks like.
        normal, _ = blocks.part(parts.train[~train_labels])
        valid, test = blocks.part(parts.valid), blocks.part(parts.test)
        biggest = ngram.NGram.fit(normal, max_n)
        by_n = {
            n: evaluate.average_precision(biggest.shorter(n).score(valid[0])[1], valid[1]) for n in range(1, max_n + 1)
        }
        best = max(by_n, key=lambda n: (by_n[n], -n))  # the shorter n on a tie
        model = biggest.shorter(best)
        path = models / f"ngram-{best}.npz"
        digest = model.save(path)
        # The ids mean nothing without the table they index; logad score matches new lines against it.
        table = models / "templates.npz"
        table_digest = templates.save(blocks.templates, table)
        (valid_rank, valid_surprise), (test_rank, test_surprise) = model.score(valid[0]), model.score(test[0])
        found = {
            f"n-gram surprise (n={best})": results.summarize(
                (valid_surprise, valid[1]), (test_surprise, test[1]), rounds=rounds
            ),
            # DeepLog's rule: flag a block with any event outside the top k, i.e. rank >= k + 1.
            f"n-gram top-k (n={best})": results.summarize(
                (valid_rank, valid[1]), (test_rank, test[1]), rounds=rounds, label_free=ngram.K + 1
            ),
        }
    except (split.SplitError, evaluate.MetricError, dataset.DatasetError, ngram.ModelError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except (OSError, store.StoreError) as e:
        print(f"logad: can't save a model under {models}: {e}", file=sys.stderr)
        return USAGE
    settings = {
        "budgets_per_1000": list(results.BUDGETS),
        "ngram": {"max_n": max_n, "chosen_n": best, "alpha": ngram.ALPHA, "label_free_k": ngram.K},
        "valid_pr_auc_by_n": {str(n): ap for n, ap in by_n.items()},
        "trained_on": f"{len(normal):,} normal training blocks",
        "models": {
            "n-gram": {"file": path.as_posix(), "sha256": digest},
            "templates": {"file": table.as_posix(), "sha256": table_digest},
        },
        "bootstrap": {"rounds": rounds, "seed": evaluate.SEED},
    }
    try:
        results.write(found, out, settings)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print("Validation PR-AUC by n: " + ", ".join(f"{n}: {ap:.3f}" for n, ap in by_n.items()) + f"; chose n = {best}\n")
    print(results.table(found))
    print(f"Saved to {out}, model in {path} ({time.perf_counter() - started:.0f} s)")
    return OK


def _lstm(parsed: Path, out: Path, models: Path, rounds: int, epochs: int) -> int:
    started = time.perf_counter()
    try:
        blocks = dataset.load(parsed)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    try:
        parts = split.by_time(blocks.first)
        normal, _ = blocks.part(parts.train[~blocks.label[parts.train]])
        valid, test = blocks.part(parts.valid), blocks.part(parts.test)
        trained = time.perf_counter()
        model = lstm.LSTM.fit(normal, epochs=epochs)
        training = time.perf_counter() - trained
        path = models / "lstm.npz"
        digest = model.save(path)
        (valid_rank, valid_surprise), (test_rank, test_surprise) = model.score(valid[0]), model.score(test[0])
        found = {
            "LSTM surprise": results.summarize((valid_surprise, valid[1]), (test_surprise, test[1]), rounds=rounds),
            "LSTM top-k": results.summarize(
                (valid_rank, valid[1]), (test_rank, test[1]), rounds=rounds, label_free=ngram.K + 1
            ),
        }
    except (split.SplitError, evaluate.MetricError, dataset.DatasetError, lstm.ModelError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except (OSError, store.StoreError) as e:
        print(f"logad: can't save the model under {models}: {e}", file=sys.stderr)
        return USAGE
    settings = {
        "budgets_per_1000": list(results.BUDGETS),
        "lstm": {
            "window": lstm.WINDOW,
            "embed": lstm.EMBED,
            "hidden": lstm.HIDDEN,
            "layers": lstm.LAYERS,
            "epochs": epochs,
            "batch": lstm.BATCH,
            "learning_rate": lstm.RATE,
            "seed": lstm.SEED,
            "label_free_k": ngram.K,
            "training_seconds": round(training),
        },
        "trained_on": f"{len(normal):,} normal training blocks",
        "models": {"LSTM": {"file": path.as_posix(), "sha256": digest}},
        "bootstrap": {"rounds": rounds, "seed": evaluate.SEED},
    }
    try:
        results.write(found, out, settings)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(results.table(found))
    print(
        f"Saved to {out}, weights in {path} (trained in {training:.0f} s, {time.perf_counter() - started:.0f} s in all)"
    )
    return OK


def _errors(parsed: Path, folder: Path) -> int:
    try:
        blocks = dataset.load(parsed)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    try:
        found = errors.run(blocks, folder)
    except (errors.ErrorsError, store.StoreError, split.SplitError, evaluate.MetricError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    try:
        results.write(found, folder / "errors.json", {"cut": "each detector's validation threshold"})
    except OSError as e:
        print(f"logad: can't write {folder / 'errors.json'}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(f"{found['failing']:,} failing test blocks. Missed at each detector's validation threshold:")
    print(f"  {'detector':<14}{'missed':>7}{'no copies':>11}{'3 copies':>10}{'normal twin':>13}")
    for name, row in found["detectors"].items():
        twin = row["normal_twin_by_counts"]
        print(f"  {name:<14}{row['missed']:>7,}{row['no_copies']:>11,}{row['three_copies']:>10,}{twin:>13,}")
    print(f"Missed by all of {', '.join(errors.MODELS)}: {found['missed_by_all_models']:,}")
    print(f"Saved to {folder / 'errors.json'}")
    return OK


def _unlabelled(parsed: Path, folder: Path, rounds: int, max_n: int) -> int:
    started = time.perf_counter()
    out = folder / "unlabelled.json"
    try:
        blocks = dataset.load(parsed)
        clean_n = summary.chosen_n(folder)
        found = unlabelled.run(blocks, max_n, clean_n, rounds)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    except (
        summary.SummaryError,
        split.SplitError,
        evaluate.MetricError,
        dataset.DatasetError,
        pca.ModelError,
        ngram.ModelError,
    ) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    settings = {
        "budgets_per_1000": list(results.BUDGETS),
        "ngram": {"max_n": max_n, "alpha": ngram.ALPHA},
        "pca": {"variance": pca.VARIANCE, "alpha": pca.ALPHA},
        **found.settings,
        "bootstrap": {"rounds": rounds, "seed": evaluate.SEED},
    }
    try:
        results.write(found.detectors, out, settings)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(results.table(found.detectors))
    sieve, curve = found.settings["filter"], found.settings["contamination"]
    print(
        f"PCA dropped {sieve['failing_dropped']:,} failing and {sieve['normal_dropped']:,} normal training blocks; "
        f"{sieve['failing_left']:,} failing ones got through\n"
    )
    print(f"Failing blocks left among {curve['normal_blocks']:,} normal ones, n = {curve['n']}: validation PR-AUC")
    for row in curve["rows"]:
        scores = row["valid_pr_auc"]
        spread = f" ({min(scores):.3f}-{max(scores):.3f})" if len(scores) > 1 else ""
        print(f"  {row['failing_blocks']:>7,}  {sum(scores) / len(scores):.3f}{spread}")
    print(f"Saved to {out} ({time.perf_counter() - started:.0f} s)")
    return OK


def _summary(folder: Path) -> int:
    try:
        rows = summary.load(folder)
        said = summary.verdict(rows)
    except summary.SummaryError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except OSError as e:
        print(f"logad: can't read {folder}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(summary.markdown(rows))
    print(said)
    return OK


def _leakage(parsed: Path, out: Path, rounds: int) -> int:
    started = time.perf_counter()
    try:
        blocks, times = dataset.load(parsed), dataset.times(parsed)
    except FileNotFoundError as e:
        print(f"logad: {e.filename or e} is missing; run logad data and logad parse first", file=sys.stderr)
        return USAGE
    except dataset.DatasetError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    try:
        found = leakage.run(blocks, times, rounds)
    except (
        dataset.DatasetError,
        split.SplitError,
        evaluate.MetricError,
        baselines.ModelError,
        pca.ModelError,
        ngram.ModelError,
    ) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    settings = {
        "budgets_per_1000": list(results.BUDGETS),
        "random_split_seed": split.SEED,
        "ngram_n": leakage.N,
        "filtered_ngram_n": leakage.FILTERED_N,
        "pca": {"variance": pca.VARIANCE, "alpha": pca.ALPHA},
        "bootstrap": {"rounds": rounds, "seed": evaluate.SEED},
    }
    try:
        results.write(found, out, settings)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    width = max(len(name) for setup in found.values() for name in setup["detectors"]) + 2
    print("Test PR-AUC")
    print(f"  {'detector':<{width}}{'time':>8}{'random':>8}{'cut':>8}")
    for name in found[leakage.SETUPS[0]]["detectors"]:
        row = "".join(f"{found[setup]['detectors'][name]['test']['pr_auc']:>8.3f}" for setup in leakage.SETUPS)
        print(f"  {name:<{width}}{row}")
    for setup, row in found.items():
        used = row["trained_on"]
        print(
            f"{setup}: trained on {used['blocks']:,} blocks, {used['events']:,} events "
            f"({used['still_running']:,} cut off); test failing share {row['test_failing_share']:.2%}"
        )
    print(f"Saved to {out} ({time.perf_counter() - started:.0f} s)")
    return OK


def _score(log: Path, folder: Path, out: Path) -> int:
    started = time.perf_counter()
    try:
        with log.open("rb") as lines:
            found = score.run(lines, folder)
    except (FileNotFoundError, IsADirectoryError, PermissionError) as e:
        print(f"logad: can't read {e.filename or log}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    except (score.ScoreError, store.StoreError, templates.TemplateError, ngram.ModelError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    try:
        score.write(found.rows, out)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    flagged = sum(row["flagged"] for row in found.rows)
    print(f"{found.lines:,} lines, {len(found.rows):,} blocks; {flagged:,} flagged at score >= {found.threshold:.2f}")
    if found.partial:
        print(f"{found.partial:,} blocks began before this log; they're judged on their later lines")
    if found.unusable:
        print(f"{found.unusable:,} lines skipped: no timestamp or no block id")
    if found.unmatched:
        print(f"{found.unmatched:,} lines match no template from training; they count as never seen")
    for row in found.rows[:SHOWN]:
        print(f"  {row['rank']:>3}  {row['block']}  {row['score']:7.2f}  {score.plain(row['reason'])}")
    print(f"Saved to {out} ({time.perf_counter() - started:.0f} s)")
    return OK


def _cloudtrail(args: argparse.Namespace) -> int:
    if args.step == "data":
        return _cloudtrail_data(args.raw)
    if args.step == "parse":
        return _cloudtrail_parse(args.raw, args.out)
    if args.step == "score":
        return _cloudtrail_score(args.path, args.recent, args.out)
    return _cloudtrail_evaluate(args.raw / attacks.FOLDER, args.parsed, args.out, args.period)


def _cloudtrail_data(raw: Path) -> int:
    try:
        with data.new_client() as client:
            archive = data.download(raw / cloudtrail.ARCHIVE, client, cloudtrail.FLAWS)
            attacks.download(raw / attacks.FOLDER, client)
    except data.DataError as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    except OSError as e:
        print(f"logad: can't write under {raw}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(f"{archive} and {len(attacks.FILES)} recorded attacks in {raw / attacks.FOLDER} verified (SHA-256)")
    return OK


def _cloudtrail_parse(raw: Path, out: Path) -> int:
    started = time.perf_counter()
    archive = raw / cloudtrail.ARCHIVE
    try:
        data.verify(archive, cloudtrail.FLAWS)
        log = cloudtrail.archive(archive)
        sessions, calls = cloudtrail.tables(log)
    except FileNotFoundError:
        print(f"logad: {archive} is missing; run logad cloudtrail data first", file=sys.stderr)
        return USAGE
    except (data.DataError, cloudtrail.CloudTrailError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    try:
        parse.write(calls, out / "templates.parquet")
        parse.write(sessions, out / "sessions.parquet")
    except OSError as e:
        print(f"logad: can't write under {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(
        f"{log.records:,} events -> {len(log.time):,} calls, {calls.num_rows:,} distinct, by {len(log.whos):,} "
        f"identities in {sessions.num_rows:,} sessions in {out} ({time.perf_counter() - started:.0f} s)\n"
        f"Not used: {log.repeats:,} repeated event ids, {log.service:,} events from AWS services, "
        f"{log.unusable:,} unusable records\n"
        f"{log.failed / log.records:.1%} of events are failed calls; {cloudtrail.mixed_seconds(log):.1%} of calls "
        "share their second with a different one"
    )
    return OK


def _cloudtrail_evaluate(recorded: Path, parsed: Path, folder: Path, period: str) -> int:
    started = time.perf_counter()
    out = folder / f"cloudtrail-{period}.json"
    if period == "test" and out.exists():
        print(f"logad: test was already scored in {out}; to reproduce it, use another --out", file=sys.stderr)
        return USAGE
    try:
        found = attacks.evaluate(
            attacks.load(parsed), attacks.techniques(recorded), period, draws=attacks.DRAWS, rounds=attacks.ROUNDS
        )
    except FileNotFoundError as e:
        print(
            f"logad: {e.filename or e} is missing; run logad cloudtrail data and logad cloudtrail parse first",
            file=sys.stderr,
        )
        return USAGE
    except (attacks.AttackError, data.DataError, dataset.DatasetError, pca.ModelError, ngram.ModelError) as e:
        print(f"logad: {e}", file=sys.stderr)
        return USAGE
    settings = {
        "data_sha256": cloudtrail.FLAWS.sha256,
        "attacks_commit": attacks.COMMIT,
        "split": {"by": "day", "fractions": list(attacks.FRACTIONS)},
        "period": period,
        "alerts_per_day": attacks.PER_DAY,
        "ngram": {"n": attacks.N, "alpha": ngram.ALPHA},
        "pca": {"variance": pca.VARIANCE},
        "insertions": {"per_technique": attacks.DRAWS, "seed": attacks.SEED},
        "bootstrap": {"over": "techniques", "rounds": attacks.ROUNDS},
    }
    try:
        results.write(found, out, settings)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(attacks.table(found) + f"Saved to {out} ({time.perf_counter() - started:.0f} s)")
    return OK


def _cloudtrail_score(path: Path, recent: int | None, out: Path) -> int:
    started = time.perf_counter()
    try:
        log, files, skipped = cloudtrail.export(path)
        found = review.rank(*cloudtrail.tables(log), recent)
    except OSError as e:
        print(f"logad: can't read {e.filename or path}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    except (cloudtrail.CloudTrailError, review.ReviewError) as e:
        print(f"logad: {score.plain(str(e))}", file=sys.stderr)
        return USAGE
    try:
        score.write(found.rows, out, review.COLUMNS)
    except OSError as e:
        print(f"logad: can't write {out}: {e.strerror or e}", file=sys.stderr)
        return USAGE
    print(
        f"{log.records:,} events in {files:,} files; learned from {found.train_sessions:,} sessions on "
        f"{found.train_days:,} days, ranked {len(found.rows):,} on the {found.days:,} from {found.since}\n"
        f"Not used: {log.repeats:,} repeated event ids, {log.service:,} events from AWS services, "
        f"{log.unusable:,} unusable records, {skipped:,} digest or Insight files"
    )
    if found.unseen:
        print(f"Calls nobody made in the older days: {len(found.unseen):,}. In the most sessions:")
        for name, count in found.unseen[:SHOWN]:
            print(f"  {count:>6,}  {score.plain(name)}")
    print("Oddest sessions first. This is a list to review: a high rank isn't proof, a low one isn't a clearance.")
    for row in found.rows[:SHOWN]:
        who = score.plain(f"{row['identity']} from {row['address']}")
        print(f"  {row['rank']:>3}  {row['first_call']}  {who}  {row['score']:.2f}  {score.plain(row['reason'])}")
    print(f"Saved to {out} ({time.perf_counter() - started:.0f} s)")
    return OK
