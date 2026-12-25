# log-anomaly-detection

Find the failing jobs in a large system log without reading it line by line. On the HDFS logs from Loghub (11.2 million lines, 575,061 storage blocks, each labelled normal or failing), this compares counting baselines, PCA, an isolation forest, an n-gram and an LSTM next-event model, and measures how many real failures each one catches for a fixed number of alerts.

The short answer: with no labels in training, letting PCA drop the odd-looking blocks and then counting which event follows which in the rest catches 97.9% of failing test blocks at 20 alerts per 1,000. Skip the PCA step and the failures hidden in the training data ruin the counts. A small LSTM does worse than a lookup table trained on the same blocks.

![CI](https://github.com/AnoushahWasif/log-anomaly-detection/actions/workflows/ci.yml/badge.svg)

## What it looks like

`logad score` ranks the blocks of a new HDFS-format log and says why each one was flagged:

```
rank,block,first_seen,lines,score,flagged,partial,reason
1,blk_-8338611834813524437,2008-11-11 08:07:41,16,18.1229,True,False,"""Receiving empty packet for block <BLK>"", which no normal training block ever logged"
```

On the last 2 million lines of the log (57 s on a laptop), it flags 1,796 of the 107,883 blocks that start inside the file and catches 99.1% of the failing ones, at 75.4% precision.

## Features

- Pinned, hash-checked download (MD5 and SHA-256) and a safe unzip: no paths outside the target folder, total size capped.
- Its own Drain parser (about 120 lines), checked against Loghub's parse on all 575,061 blocks before anything is trained on it.
- A time split: train on the first 60% of blocks by start time, choose thresholds on the next 20%, test on the last 20%. Tests check no block is in two parts.
- Recall and precision at an alert budget, PR-AUC, and 95% bootstrap intervals. Thresholds come from validation only.
- Saved models load only after a SHA-256 check against the hash recorded at training time. Every results file records the data hash, the commit and a hash of the source.
- `logad score`: a ranked CSV with a reason per block. Cells are formula-safe, because the reason quotes text from the log.
- `logad summary`: every detector in one table, and two picks made on validation PR-AUC alone: one with no labels in training, one trained on known-normal blocks.

## Stack

Python 3.12, uv, NumPy, PyArrow (Parquet), scikit-learn, PyTorch (CPU only). ruff, mypy and pytest, with a synthetic HDFS-format log for the end-to-end tests. GitHub Actions runs lint, types, tests (90% coverage floor), pip-audit, Gitleaks over the full history, Semgrep, actionlint and shellcheck.

## How it works

```mermaid
flowchart LR
    Z[(HDFS_v1.zip<br/>pinned, hash-checked)] --> D[data.py<br/>safe unzip]
    D --> P[parse.py<br/>Drain templates]
    P --> B[dataset.py<br/>block traces + labels]
    B --> S[split.py<br/>by first-seen time]
    S --> F[features.py<br/>counts, TF-IDF]
    S --> Q[event sequences]
    F --> M1[baselines, PCA,<br/>isolation forest,<br/>supervised]
    Q --> M2[n-gram, LSTM<br/>normal blocks only]
    M1 --> E[results/*.json<br/>recall at budget, PR-AUC]
    M2 --> E
    E --> R[logad summary]
    M2 --> C[logad score<br/>ranked CSV]
```

The design, threat model and decisions are in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The download is 187 MB and unpacks to 1.8 GB. Times are from a laptop CPU.

```
uv sync
uv run logad data   # download HDFS_v1 from Zenodo, check MD5 and SHA-256, unzip into data/raw/
uv run logad look   # counts, label share and anomaly rate over time (about 90 s)
uv run logad parse  # Drain templates for every line, into Parquet tables in data/parsed/ (about 4 min)
uv run logad check-parse  # how well that parse agrees with Loghub's own
uv run logad split  # train / validation / test by first-seen time, with each part's failure share
uv run logad baselines  # grep rule and rarest template (under a minute)
uv run logad unsupervised  # PCA and isolation forest without labels, on count and TF-IDF vectors (about 3 min)
uv run logad supervised  # logistic regression and gradient boosting on training labels, for reference (under 2 min)
uv run logad sequence  # n-gram next-event model on normal training blocks, n chosen on validation (about 3 min)
uv run logad unlabelled  # the n-gram with no labels in training, and what a few failures cost it (about 2 min)
uv run logad lstm  # DeepLog-style LSTM on normal training blocks (about 4 min)
uv run logad errors  # what each saved model misses, and whether the misses overlap (under a minute)
uv run logad leakage  # the same detectors on a random split and with training cut at the validation start (about 9 min)
uv run logad summary  # every detector in one table, and the picks made on validation
uv run logad score data/raw/HDFS_v1/HDFS.log  # rank the blocks of a log with the saved n-gram: scores.csv
```

## Results

From `logad summary` on the committed `results/` files. Test is the last 20% of blocks by start time: 115,007 blocks, 1,679 failing (1.46%). "Trained at the cut" means each training block keeps only the lines logged before validation starts, which is all a model trained at that moment could have seen. At 20 alerts per 1,000 there are 2,300 alerts for 1,679 failures, so precision can't go above 73%.

| Detector | Trained on | Validation PR-AUC | Test PR-AUC (95% interval) | Test, trained at the cut | Recall @ 20/1k | Precision @ 20/1k |
|---|---|---|---|---|---|---|
| grep rule | nothing: three fixed words | 0.606 | 0.495 (0.469-0.519) | 0.495 | 49.4% | 36.1% |
| rare template | training blocks, no labels | 0.871 | 0.714 (0.692-0.734) | 0.714 | 72.4% | 52.9% |
| PCA counts | training blocks, no labels | 0.615 | 0.794 (0.777-0.812) |  | 85.2% | 62.2% |
| forest counts | training blocks, no labels | 0.811 | 0.760 (0.742-0.779) |  | 70.5% | 51.4% |
| PCA tf-idf | training blocks, no labels | 0.859 | 0.957 (0.946-0.968) | 0.988 | 96.4% | 70.3% |
| forest tf-idf | training blocks, no labels | 0.811 | 0.760 (0.742-0.779) |  | 70.5% | 51.4% |
| logistic | training labels | 0.999 | 0.994 (0.990-0.997) |  | 99.5% | 72.7% |
| boosting | training labels | 1.000 | 1.000 (0.999-1.000) |  | 100.0% | 73.0% |
| n-gram surprise (n=8) | known-normal training blocks | 0.989 | 0.968 (0.960-0.974) | 0.928 | 99.3% | 72.5% |
| n-gram top-k (n=8) | known-normal training blocks | 0.972 | 0.758 (0.740-0.777) |  | 99.9% | 72.9% |
| unfiltered n-gram (n=1) | training blocks, no labels | 0.871 | 0.714 (0.692-0.734) |  | 72.4% | 52.9% |
| PCA-filtered n-gram (n=2) | blocks PCA doesn't flag, no labels | 0.973 | 0.976 (0.969-0.983) | 0.976 | 97.9% | 71.4% |
| LSTM surprise | known-normal training blocks | 0.957 | 0.912 (0.902-0.922) |  | 97.7% | 71.3% |
| LSTM top-k | known-normal training blocks | 0.736 | 0.791 (0.774-0.807) |  | 89.8% | 65.5% |

- **Best with no labels in training: PCA first, then a two-event n-gram.** PCA drops the training blocks it finds odd, using its own label-free threshold, and the n-gram learns from the rest. It's the validation pick among no-label detectors (0.973) and the best of them on test (0.976, against 0.957 for PCA alone, with intervals that just miss each other). Trained at the cut it keeps 0.976, though PCA alone reaches 0.988 there.
- **An n-gram needs clean training data.** Learning from every block, failing ones included, its validation PR-AUC at n = 8 falls from 0.989 to 0.618. As few as 112 failing blocks among 333,879 normal ones bring it to 0.969, and 1,116 bring it to 0.877. PCA removes 9,439 of the 11,158 failing training blocks and only 268 normal ones.
- **With known-normal blocks to learn from, the 8-event n-gram is the validation pick** (0.989, test 0.968). Trained at the cut it drops to 0.928.
- **Order helps, a deep model doesn't.** The n-gram beats the LSTM on the same normal blocks (0.968 against 0.912, intervals apart). Training holds only 33,661 distinct (window, next event) pairs, so a lookup table already remembers them all.
- **Weighting matters more than the model.** The same PCA goes from 0.794 to 0.957 when counts are weighted by IDF, and its threshold, set with no labels at all, lands within 2 alerts of the one chosen on labelled validation data.
- **Labels add little.** Gradient boosting on training labels is near perfect (1.000), and PCA, with or without the n-gram after it, is within 0.05 of it with none. One count does most of the work: a healthy block logs "Received block" exactly 3 times, once per copy.
- **The split moves scores as much as the model choice.** A random split takes the grep rule from 0.495 to 0.060, because it mixes the early hours, when a harmless "exception" line was everywhere, into test. Cutting training lines at the validation start moves PCA up (0.957 to 0.988) and the n-gram down (0.968 to 0.928), so it has to be measured per model.
- **No failing test block gets past PCA, the forest, the n-gram and the LSTM all at once.** The error analysis and each day's numbers are in [docs/RESULTS.md](docs/RESULTS.md).

## Project structure

```
src/logad/
  data.py        download, hash checks, safe unzip
  drain.py       the Drain parser
  parse.py       stream the log through Drain into Parquet
  check.py       compare our parse with Loghub's
  dataset.py     block traces, start times, labels
  split.py       time split, random split, cut at a moment
  features.py    count and TF-IDF vectors
  models/        baselines, PCA, isolation forest, supervised, n-gram, LSTM
  evaluate.py    PR-AUC, recall at a budget, bootstrap intervals
  results.py     numbers plus how they were made, written to results/
  store.py       saving and hash-checked loading of models
  analysis.py, errors.py, leakage.py   what the models miss, and how much the split matters
  templates.py, score.py               match a new log to the saved templates and rank its blocks
  unlabelled.py  the n-gram with no labels in training
  summary.py     every detector in one table
  cli.py         the logad command
results/         the numbers behind this README, one JSON file per command
docs/            ARCHITECTURE.md, DATA.md (first look and parse check), RESULTS.md (each day's results)
```

## Limitations

- **The test part isn't an untouched holdout.** The plan was to score it once at the end. In practice it was scored every day from day 4 to write up that day's results. Thresholds and n were chosen on validation, and the picks are made on validation alone, but the PCA-filtered n-gram was added last, with every other test score already known, and the partial-block rule in `logad score` was written after running it on test-hour lines. Treat the test numbers as a careful development score, not a sealed one.
- **One dataset, labelled by rules.** Loghub labelled HDFS with handcrafted rules, so "failing" means "matched those rules". Every number here comes from one 38.7-hour run of one system.
- **No labels in training isn't no labels at all.** Validation labels still choose n, the alert threshold and which detector to use. For the PCA-filtered n-gram any n from 2 to 10 scores 0.957 to 0.973 on validation, so that choice matters little.
- **Thresholds drift.** The PCA-filtered n-gram ranks best but its validation threshold carries over worst: precision falls from 88.2% to 48.9% on test (3,426 alerts for 1,676 caught failures). Use it as a ranked list with an alert budget. The 8-event n-gram's validation threshold gives 97.8% precision on validation and 78.7% on test: 533 normal test blocks contain an order of events no normal training block had.
- **`logad score` uses the 8-event n-gram, which needs known-normal blocks to train.** Its 0.968 also relied on lines from later hours: trained only on what was logged before validation starts, it drops to 0.928. Nothing here retrains over time; a real deployment would retrain on a schedule and watch for that drift.
- **A log file starts in the middle of many blocks.** `logad score` marks a block partial when its first line never opens a normal block, and judges it on later steps only. On the last 2 million lines it catches 11.1% of the failing blocks that began before the file.
- **HDFS format only.** `logad score` expects HDFS lines and `blk_` ids. Another log needs its own entity key and line format.
- **A detector trained on recent logs learns whatever was in them.** Someone who can write to the log before training can teach it their own lines as normal. The PCA filter removes odd blocks, not a careful attacker's.
- **The LSTM wasn't tuned.** It uses DeepLog's settings, while the n-gram had n chosen on validation, so the comparison slightly favours the n-gram.

## Data

[Loghub](https://github.com/logpai/loghub) HDFS_v1, downloaded by a script and never committed. Loghub datasets are free for research and academic work; please cite *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics* (Zhu et al., ISSRE 2023) and *Detecting Large-Scale System Problems by Mining Console Logs* (Xu et al., SOSP 2009).

## License

MIT for the code. The data keeps its own terms (above).
