# Data: Loghub HDFS_v1

Everything below was counted by `logad look` from the downloaded files (run on 21 Dec 2026, 89 s). Nothing is taken from papers.

## Files

`logad data` puts these in `data/raw/HDFS_v1/` (git-ignored):

| File | Bytes | What it is |
|---|---|---|
| `HDFS.log` | 1,577,982,906 | The raw log, one event per line |
| `preprocessed/anomaly_label.csv` | 18,637,554 | `BlockId,Label`, one row per block, `Normal` or `Anomaly` |
| `preprocessed/HDFS.log_templates.csv` | 1,607 | Loghub's 29 event templates, `E1` to `E29` |
| `preprocessed/Event_traces.csv` | 125,412,805 | Loghub's own parse: each block's event sequence |
| `preprocessed/Event_occurrence_matrix.csv` | 53,099,247 | The same as counts per block |
| `preprocessed/HDFS.npz` | 52,907,681 | The same in NumPy form |

Only `HDFS.log` and `anomaly_label.csv` feed the pipeline. The other preprocessed files are used once, on day 3, to check our own parse.

## Line format

```
081109 203518 143 INFO dfs.DataNode$DataXceiver: Receiving block blk_-1608999687919862906 src: /10.250.19.102:54106 dest: /10.250.19.102:50010
```

| Field | Example | Notes |
|---|---|---|
| Date | `081109` | `yymmdd`, all in November 2008 |
| Time | `203518` | `hhmmss`, one-second resolution |
| Thread id | `143` | |
| Level | `INFO` | Only `INFO` and `WARN` appear |
| Component | `dfs.DataNode$DataXceiver` | Six components |
| Message | `Receiving block blk_... src: ... dest: ...` | Holds the block id (`blk_` plus a signed 64-bit integer), internal IPs and paths |

## Counts

| | |
|---|---|
| Lines | 11,175,629 |
| Lines with no block id / two block ids / unreadable header | 0 / 0 / 0 |
| Longest line | 322 bytes |
| Time span | 2008-11-09 20:35:18 to 2008-11-11 11:16:28 (38.7 h) |
| Blocks | 575,061, every one labelled, and every labelled block in the log |
| Anomalous blocks | 16,838 (2.93%) |
| Levels | INFO 10,812,836, WARN 362,793 |
| Components | FSNamesystem 3,700,245; DataNode$PacketResponder 3,413,350; DataNode$DataXceiver 2,518,678; FSDataset 1,407,597; DataBlockScanner 120,046; DataNode 7,002 |

Lines per block:

| | median | 99th percentile | max |
|---|---|---|---|
| Normal | 19 | 32 | 298 |
| Anomaly | 20 | 42 | 284 |

Anomaly rate by when each block first appears (4-hour windows):

| Window starts | Blocks | Anomalous | Rate |
|---|---|---|---|
| 11-09 20:35 | 69,283 | 3,052 | 4.41% |
| 11-10 00:35 | 38,097 | 2,283 | 5.99% |
| 11-10 04:35 | 656 | 14 | 2.13% |
| 11-10 08:35 | 70,319 | 2,240 | 3.19% |
| 11-10 12:35 | 34,856 | 731 | 2.10% |
| 11-10 16:35 | 20 | 0 | 0.00% |
| 11-10 20:35 | 72,832 | 1,789 | 2.46% |
| 11-11 00:35 | 69,344 | 1,228 | 1.77% |
| 11-11 04:35 | 134,666 | 4,394 | 3.26% |
| 11-11 08:35 | 84,988 | 1,107 | 1.30% |

## What this means for the plan

- **A grep for warnings is a weak detector.** Only 48.2% of anomalous blocks have any WARN line, and 22.6% of normal blocks have one too. There are no ERROR or FATAL lines at all. The grep baseline (day 4) will catch about half the failures at a high false-alarm rate, which is the bar the models must clear.
- **Length alone won't separate them.** Normal and anomalous blocks have nearly the same median length (19 and 20 lines). The tails differ (99th percentile 32 against 42), so very long blocks are a hint, not an answer.
- **The anomaly rate drifts.** Blocks first seen in the first eight hours are 4.4-6.0% anomalous, while the last window is 1.3%. With the time split, the test set will hold fewer anomalies than training. A threshold set as "flag the top 3%" would be tuned to the wrong rate, which is one more reason the headline is recall at a fixed alert budget, chosen on validation and reported with its precision.
- **The cluster went quiet twice.** Two windows have 656 and 20 new blocks. Split boundaries are set by block counts (60/20/20 of blocks in first-seen order), not by clock time, so a quiet window can't leave a part nearly empty.
- **The log is clean.** No lines without a block id, no unreadable headers, and the log and label file agree on every block. The parser still counts and reports these cases, because a log from another system will have them.

## Parsing (day 3)

`logad parse` runs Drain (`drain.py`, paper defaults: depth 4, similarity 0.5) over the whole log in 226 s and writes three Parquet tables to `data/parsed/` (56 MB in all): one row per event, one per template, one per block with its ordered template ids. Every line was used: no unreadable headers, no lines without a block id, no lines cut.

`logad check-parse` lines our events up with Loghub's own parse (`Event_traces.csv`, 29 events) in 18 s:

| | |
|---|---|
| Blocks compared | 575,061 (every block, every length equal) |
| Templates | 46 ours, 29 Loghub's |
| Grouping accuracy | 0.8457 |
| Blocks that agree under the best mapping | 575,015 (99.99%) |

The two numbers disagree because grouping accuracy counts every line of a merged template as wrong, however small the merge:

- **One merge drives it.** Our `PacketResponder <NUM> for block <BLK> <*>` holds 1,706,679 "terminating" lines (Loghub E11) and 49 "Interrupted" lines (E8). The two messages differ in one token out of six, so Drain joins them, and that makes 15% of all lines "wrong". The 49 lines sit in 46 blocks, and all 46 are anomalous: E8 on its own would flag them, and our parse hides it. That's 46 of 16,838 anomalous blocks (0.27%). Day 9's error analysis checks whether other events still catch them.
- **The rest are splits, which lose nothing.** Loghub keeps one template per exception message; Drain splits them by exception type (E7 `writeBlock ... received exception` becomes 8 templates; E10 and E14 become 6 and 5). Lines naming two target nodes get their own template, because their token count differs (E18 and E25, 165 lines each). A model sees finer events, not wrong ones.
- **Not tuned away.** A rule that never wildcards a plain word would separate "terminating" from "Interrupted", but on SSH or CloudTrail logs it would make one template per username. Changing settings until we match Loghub's answer would fit the parser to its own checker. So the parse stays standard Drain and this section records its cost.


### Matching a new log (day 10)

A model only understands the template ids it was trained on, and running Drain again on a new log would number its templates differently. So `logad score` doesn't run Drain. It matches each line to the saved template table: the same masking, the same number of tokens, and every fixed token equal, with the most specific template winning. A line that fits none gets an "unseen" id, which the n-gram scores as the most surprising step. `logad sequence` saves the table next to the n-gram model, and its SHA-256 goes into `results/sequence.json`.

Matching the whole HDFS log this way gives the same template id as the full parse for all 11,175,629 lines, and no line goes unmatched (250 s).

## Split (day 4)

`logad split` orders the 575,061 blocks by the time of their first line and cuts them 60/20/20 by count. Blocks that start in the same second stay on one side of a cut; that moved the two cuts by 1 and 2 blocks. Every validation block starts after every training block, and every test block after every validation block.

| Part | Blocks | Failing | Share | First block starts | Last block starts |
|---|---|---|---|---|---|
| train | 345,037 | 11,158 | 3.23% | 2008-11-09 20:35:18 | 2008-11-11 04:17:26 |
| valid | 115,017 | 4,001 | 3.48% | 2008-11-11 04:17:27 | 2008-11-11 07:42:33 |
| test | 115,007 | 1,679 | 1.46% | 2008-11-11 07:42:34 | 2008-11-11 11:04:13 |

- **The test part fails less than half as often as training.** That is the drift from the table above, landing on the last 3.4 hours. Precision on test will be lower than on validation for any model, so test precision is reported next to the share a model that guesses at random would get (1.46%).
- **Training covers 31.7 hours, validation and test about 3.4 hours each.** The quiet windows on 10 November sit inside training, so the split is by blocks, not by clock time, as planned.
- **A random split hides all of this.** With seed 20081109 every part is 2.92-2.94% failing and spans the whole log. That split is kept only for the comparison on day 9.
- **Blocks are cut by when they start, and many run on past the cut.** The median block is written to for 2 hours (7,229 s; 99th percentile 14.8 h). 72,113 training blocks (886 failing) still get lines after validation starts, 63,965 validation blocks after test starts, and 1,470 training blocks reach into the test hours. No block is in two parts, so no label leaks, but training does see some activity from later hours. Day 9 measures how much that matters by cutting training blocks off at the validation start.
- **Training sees 44 of the 46 templates.** The other two first appear in 8 validation blocks, and all 8 fail. The count vectors keep one column for templates first seen after training, so these blocks don't look like empty ones. The test part has no unseen templates.
