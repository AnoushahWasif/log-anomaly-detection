# Architecture

## Context

A storage cluster writes millions of log lines a day. When a job fails, the evidence is in there, but nobody reads 11 million lines. Log anomaly detection turns the log into one record per job and ranks the jobs by how unusual they look, so an operator reads the top of the list instead of the whole file.

This project does that on the HDFS logs from Loghub, where every line belongs to a storage block and every block is labelled normal or anomalous. The questions it answers:

1. **How many failing blocks are caught for a fixed number of alerts?** An operator can look at so many blocks a day. Recall at that budget, and precision-recall AUC, matter; accuracy doesn't when only a few percent of blocks fail.
2. **How far do you get without labels?** Real logs rarely come labelled. PCA and isolation forest use no labels; a next-event model learns from normal blocks, which takes labels to find, or from the blocks PCA doesn't flag, which doesn't; a supervised model shows how much labels add on top.
3. **Does the order of events matter, or only which events happen?** Count vectors throw order away; sequence models keep it.
4. **How much does the usual random split flatter the scores?** Some published HDFS results shuffle blocks before splitting, so the model trains on blocks from later in the run than the ones it's tested on. This project splits by time and measures the difference.

It's an ML project first, but the setting is security and operations work: the same pipeline applies to authentication or proxy logs, and the threat model treats the downloaded log as untrusted input.

CloudTrail was added later as a second log. Its design, result and threats are in [CLOUDTRAIL.md](CLOUDTRAIL.md); this document covers HDFS.

## Data

| Item | Proposal | Notes |
|---|---|---|
| Source | Loghub HDFS_v1 (Zenodo record 8196385, v8, DOI 10.5281/zenodo.8196385). Generated on a private cloud running benchmark workloads (Xu et al., SOSP 2009) | 11,175,629 lines from 9 Nov 2008 20:35 to 11 Nov 2008 11:16 (38.7 hours). 575,061 blocks, of which 16,838 are anomalous (2.93%). Counted from the downloaded file |
| Labels | `anomaly_label.csv`, one label per block id. Loghub: "manually labeled through handcrafted rules" | Columns `BlockId`, `Label` (`Normal` / `Anomaly`). A block is a trace of every line that mentions its `blk_` id; in this file every line names exactly one block |
| Terms | "Freely available for research or academic work", cite the Loghub paper and link the repository; the Zenodo record's rights field says CC BY 4.0 | The data is never committed or re-hosted. A script downloads it, and the README cites Loghub (Zhu et al., ISSRE 2023) and Xu et al. (SOSP 2009). CI uses a small synthetic log, not a cut of the real one |
| Download | `HDFS_v1.zip`, 186.6 MB, Zenodo MD5 `76a24b4d9a6164d543fb275f89773260`. Our SHA-256: `04f919f2185821f23f045dca611a7586429bdabc601bd7b43f30005f8e289b01`. Both are checked on every run | A changed file fails the check instead of quietly changing every number |
| Contents | `HDFS.log` (1,577,982,906 bytes, longest line 322 bytes) and `preprocessed/`: `anomaly_label.csv`, `HDFS.log_templates.csv` (29 templates), `Event_traces.csv` and `Event_occurrence_matrix.csv` (Loghub's own parse, per block), `HDFS.npz` | The raw log isn't sanitised (Loghub says so); it holds internal 10.x IP addresses and paths, nothing personal |

## Known problems (to measure, not hide)

- **Random splits leak the future.** Blocks overlap in time, and later blocks share failure patterns with earlier ones. The main split is by the time of each block's first line: train on the first 60%, choose thresholds on the next 20%, test once on the last 20%. A random split is run as well, only to show the gap.
- **Unsupervised isn't label-free if you tune on labels.** PCA and isolation forest are fitted without labels, but any threshold chosen with labels is reported as such. The fully label-free number (a fixed contamination guess) is shown too.
- **Parsing errors become model errors.** Templates come from Drain (`drain.py`), run on the raw log. Its per-block event sequences are compared with Loghub's own parse (`Event_traces.csv`, 29 templates) for all 575,061 blocks before anything is trained on it. Loghub's preprocessed files are used only for that check, so the pipeline works on a log that doesn't come pre-parsed.
- **The labels come from rules.** Loghub labelled anomalies with handcrafted rules, so "anomaly" means "matched those rules". A model can score well by learning the rules, and the error analysis looks at what the rules might miss.

## Setup

| Item | Choice | Why |
|---|---|---|
| Unit | One block (all lines with its `blk_` id), as an event-count vector and as an ordered list of template ids | What the labels describe |
| Split | By block first-seen time: 60 / 20 / 20, test scored once at the end | Matches how it would run: train on yesterday, alert on today |
| Metrics | PR-AUC; recall and precision at a fixed alert budget (blocks flagged per 1,000); F1 at the threshold chosen on validation; bootstrap intervals over blocks. Tied scores at the budget cut count as their expected share, so a yes/no rule isn't helped or hurt by table order | The budget is what an operator controls |
| Baselines | Grep rule (flag blocks with a line containing "exception", "error" or "fail"); rarest-template score | A model has to beat what an operator would type first |
| Unsupervised | PCA residual (the method in Xu et al. 2009); isolation forest. Both on count vectors, with TF-IDF weighting compared | Label-free, cheap, easy to explain |
| Sequence | Next-event model trained on normal blocks only (n-gram first, then a small LSTM in the style of DeepLog, on CPU); a block is flagged when an event falls outside the top-k predictions | Keeps order; the standard semi-supervised approach |
| Supervised reference | Logistic regression and gradient boosting on count vectors | Shows how much labels are worth |

## Components

| Component | Responsibility |
|---|---|
| `data.py` | Pinned download, size cap, MD5 and SHA-256 checks, safe unzip (no paths outside the target folder, total uncompressed size capped) |
| `parse.py` | Streams the log line by line through Drain; writes one Parquet table of (line number, timestamp, template id) and a template table. Long lines are cut, undecodable bytes replaced |
| `blocks.py` | Pulls `blk_` ids out of each line (a fixed, linear regex), builds each block's ordered event list and first-seen time, joins the labels. Lines with no block id or with two are counted and reported, not dropped silently (HDFS_v1 has none, a new log may) |
| `split.py` | Time split and the random comparison split; tests check no block is in two parts and test blocks start after training blocks |
| `features.py` | Count vectors and TF-IDF, fitted on training blocks only |
| `models/` | Baselines, PCA, isolation forest, n-gram, LSTM, supervised reference; each with fit, score and a saved, hash-checked artefact |
| `evaluate.py` | Metrics at a budget, thresholds from validation, bootstrap intervals, run metadata (data hash, git commit, settings) |
| `summary.py` | Every detector from the results files in one table; refuses files made from different data or a different split; picks on validation PR-AUC only, once among detectors with no labels in training and once among those trained on known-normal blocks |
| `unlabelled.py` | The n-gram trained on every block and on the blocks PCA doesn't flag; how much failing blocks left in training cost |
| `cli.py` | `logad data`, `logad parse`, one command per detector family, `logad score LOGFILE` (a ranked CSV of blocks with the reason, formula-safe cells), `logad summary` |

```mermaid
flowchart LR
    Z[(HDFS_v1.zip<br/>pinned, hash-checked)] --> D[data.py<br/>safe unzip]
    D --> P[parse.py<br/>Drain templates]
    P --> B[blocks.py<br/>traces + labels]
    B --> S[split.py<br/>by first-seen time]
    S --> F[features.py<br/>counts, TF-IDF]
    S --> Q[event sequences]
    F --> M1[baselines, PCA,<br/>isolation forest,<br/>supervised]
    Q --> M2[n-gram, LSTM<br/>normal-only]
    M1 --> E[evaluate.py<br/>recall at budget, PR-AUC]
    M2 --> E
    E --> R[reports + README]
    M1 --> C[logad score<br/>ranked CSV]
```

## Decisions

| # | Decision | Why |
|---|---|---|
| 1 | HDFS_v1 only, not BGL or Thunderbird | Labelled per block, small enough for a laptop, and the dataset most papers report on, so results can be compared. Others could be added through the same parser |
| 2 | Our own Drain (He et al., ICWS 2017) in `drain.py`, checked block by block against Loghub's preprocessed traces. Changed on day 3 from the `drain3` package | drain3's last release was July 2022 and it saves state with jsonpickle, which runs code on load. Drain is about 120 lines and fully tested here; with variables masked it parses 1 million HDFS lines in 6.5 s. A new log won't come pre-parsed, and checking first keeps parse errors from hiding in model scores |
| 3 | Split by time; random split only as a comparison | The random split is the known way these results get inflated |
| 4 | Alert budget as the main metric | It's the number an operator actually controls |
| 5 | n-gram before LSTM | If counting next events works as well, the deep model isn't worth its cost; the comparison is the result |
| 6 | PyTorch CPU only, installed through a uv cache on D: | No GPU here, and the C: drive is nearly full |
| 7 | Parquet for parsed lines and blocks | 11 million rows load in seconds instead of re-parsing a 1.5 GB text file |
| 8 | Python 3.12, uv, ruff, mypy, pytest, GitHub Actions with Gitleaks and Semgrep | Same setup as the other repos |
| 9 | No sealed holdout at the end (day 11). The test part was scored every day from day 4 to report results, so `logad holdout` was dropped; `logad summary` picks on validation only and the README says what was seen | Scoring test "once" after looking at it for a week would only look careful. Saying so is more useful than a number that pretends otherwise |
| 10 | Training on known-normal blocks counts as using labels (25 Dec). The no-label n-gram filters its training blocks with PCA's own threshold | Calling the n-gram label-free was wrong: without the labels it falls from 0.989 to 0.871 on validation. PCA's threshold needs no contamination guess, and dropping a fixed 10% instead fell to 0.791 |

## Threat model (STRIDE)

The log and the zip come from the internet and are treated as untrusted, as a real log shipped from a compromised host would be.

| Threat | Example | Mitigation |
|---|---|---|
| Spoofing | A tampered copy of the dataset served instead of the real one | HTTPS from Zenodo only; MD5 published by Zenodo and our SHA-256 both checked before unzipping |
| Tampering | A zip entry named `../../.bashrc` (zip slip) | Every entry's resolved path must stay inside `data/raw/`; anything else stops the unzip |
| Tampering | Lines crafted to poison the "normal" training set | Out of scope for a public benchmark, but noted: a detector trained on recent logs learns whatever an attacker wrote there. The README says so |
| Repudiation | A result that can't be traced to its data and code | Each run records the data hash, git commit and settings next to its numbers |
| Information disclosure | The raw log holds internal hostnames and IPs | Data stays in the git-ignored `data/`; reports show template text and block ids, not raw lines |
| Denial of service | A zip bomb, a multi-gigabyte single line, a log with millions of distinct blocks | Total uncompressed size capped, lines cut at a fixed length, streaming parse, block count reported |
| Denial of service | A regex with catastrophic backtracking on a crafted line | Only simple linear patterns (`blk_-?\d+`); a test feeds long adversarial lines with a time limit |
| Elevation of privilege | Loading a saved model runs code (pickle) | Model files are loaded only after a SHA-256 check against the hash saved at training time |
| Elevation of privilege | Log text in the output CSV runs as a spreadsheet formula (`=HYPERLINK(...)`) | Cells starting with `= + - @` are prefixed, the same as in the demand-forecasting repo |
| Elevation of privilege | Control characters in log text reaching a terminal | Replaced with `?` before printing |

## Plan-days

| Day | Work |
|---|---|
| 1 | Repo, this document |
| 2 | Project setup (uv, ruff, mypy, pytest, CI with Gitleaks and Semgrep); pinned download, hash checks, safe unzip with zip-slip and size tests; first look: lines, blocks, label share, lines with no block id |
| 3 | Parsing: Drain over the full log, streamed; agreement with Loghub's 29 templates and per-block traces; templates table; block traces and first-seen times in Parquet |
| 4 | Time split with leakage tests; metrics module (recall at a budget, PR-AUC, bootstrap); grep-rule and rare-template baselines |
| 5 | Count and TF-IDF vectors; PCA residual and isolation forest, label-free and with validation thresholds |
| 6 | Supervised reference (logistic regression, gradient boosting): how much labels add |
| 7 | n-gram next-event model trained on normal blocks; choice of k on validation |
| 8 | Small LSTM next-event model on CPU against the n-gram |
| 9 | Error analysis: failing blocks every method misses, by template; time split against random split, and against training blocks cut off at the validation start |
| 10 | `logad` CLI (score a new log, ranked CSV with reasons), saved models with hash checks, CI on a synthetic log |
| 11 | Final table and pick on validation (`logad summary`), final README with results and limitations; no sealed holdout (decision 9) |
