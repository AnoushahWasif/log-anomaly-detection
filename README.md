# log-anomaly-detection

Find the failing jobs in a large system log without reading it line by line. On the HDFS logs from Loghub (11.2 million lines, labelled per block), this compares simple counting baselines, PCA, isolation forest and a small sequence model, and reports how many real failures each one catches for a fixed number of alerts.

Work in progress. The design is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (under review).

## Data

[Loghub](https://github.com/logpai/loghub) HDFS_v1, downloaded by a script and never committed. Loghub datasets are free for research and academic work; please cite *Loghub: A Large Collection of System Log Datasets for AI-driven Log Analytics* (Zhu et al., ISSRE 2023).

## License

MIT for the code. The data keeps its own terms (above).
