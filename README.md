# log-anomaly-detection

Find the failing jobs in a large system log without reading it line by line. On the HDFS logs from Loghub (11.2 million lines, labelled per block), this compares simple counting baselines, PCA, isolation forest and a small sequence model, and reports how many real failures each one catches for a fixed number of alerts.

Work in progress. The design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Quick start

Needs Python 3.12 and [uv](https://docs.astral.sh/uv/). The download is 187 MB and unpacks to 1.8 GB.

```
uv sync
uv run logad data   # download HDFS_v1 from Zenodo, check MD5 and SHA-256, unzip into data/raw/
uv run logad look   # counts, label share and anomaly rate over time (about 90 s)
uv run logad parse  # Drain templates for every line, into Parquet tables in data/parsed/ (about 4 min)
uv run logad check-parse  # how well that parse agrees with Loghub's own
uv run logad split  # train / validation / test by first-seen time, with each part's failure share
uv run logad baselines  # grep rule and rarest template on the test part, into results/ (under a minute)
uv run logad unsupervised  # PCA and isolation forest without labels, on count and TF-IDF vectors (about 3 min)
uv run logad supervised  # logistic regression and gradient boosting on training labels, for reference (under 2 min)
uv run logad sequence  # n-gram next-event model on normal training blocks, n chosen on validation (about 3 min)
uv run logad lstm  # DeepLog-style LSTM on normal training blocks, CPU only (about 4 min)
uv run logad errors  # what each saved model misses, and whether the misses overlap (under a minute)
uv run logad leakage  # the same detectors on a random split and with training cut at the validation start
uv run logad score data/raw/HDFS_v1/HDFS.log  # rank the blocks of a log with the saved n-gram: scores.csv, with a reason per block
```

What the first look and the parse check found is in [docs/DATA.md](docs/DATA.md); scores so far are in [docs/RESULTS.md](docs/RESULTS.md).

## Data

[Loghub](https://github.com/logpai/loghub) HDFS_v1, downloaded by a script and never committed. Loghub datasets are free for research and academic work; please cite *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics* (Zhu et al., ISSRE 2023).

## License

MIT for the code. The data keeps its own terms (above).
