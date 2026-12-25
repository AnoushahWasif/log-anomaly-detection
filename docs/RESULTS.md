# Results

Every number here is on the test part of the time split (the last 20% of blocks by first-seen time: 115,007 blocks, 1,679 failing, 1.46%), unless it says otherwise. Thresholds are chosen on validation only. Intervals are 95% bootstrap intervals over blocks (1,000 rounds). `logad baselines` and `logad unsupervised` write the full numbers to `results/`, with the data hash, the commit, whether tracked code had changes, and a hash of the package source. The source hash still identifies the code after a squash merge has rewritten the commit.

An alert budget of 5 per 1,000 blocks is 575 alerts, fewer than the 1,679 failing blocks, so no detector can recall more than 34.2% at that budget. At 10 per 1,000 the ceiling is 68.5%; at 20 per 1,000 it's 100%.

## Baselines (day 4)

| Detector | PR-AUC | Recall @ 5/1k | Recall @ 10/1k | Recall @ 20/1k | At the validation threshold |
|---|---|---|---|---|---|
| Random ranking | 0.015 | 0.5% | 1.0% | 2.0% | |
| Grep rule | 0.495 (0.469-0.519) | 34.2% (32.7-35.9) | 48.9% (46.3-51.3) | 49.4% (46.9-51.8) | 818 alerts, recall 48.7%, precision 100%, F1 0.655 |
| Rarest template | 0.714 (0.692-0.734) | 34.1% (32.5-35.8) | 68.4% (65.1-70.0) | 72.4% (70.2-74.4) | 1,704 alerts, recall 72.4%, precision 71.4%, F1 0.719 |

- **Grep rule**: flag a block if any of its lines says "exception", "error" or "fail". On test it's perfectly precise: all 818 blocks it flags are failing. It never gets past half the failures, because the other half log nothing with those words.
- **The grep rule's test score flatters it.** "Got exception while serving <block> to <client>" is a DataNode reporting a failed read, and it's mostly harmless for the block: it appears in 129,295 blocks, of which 3,178 fail. Those lines stop at 02:30 on 11 November, before validation starts. On the training hours grep flags 133,553 blocks at 5.6% precision. An operator running it on the first day and a half would have drowned. A random split would have shown that; the time split hides it, which is one more thing day 9 looks at.
- **Rarest template**: score a block by -log of the training share of its rarest template; a template never seen in training scores +inf. It is near the ceiling at 10 per 1,000 (68.4% of a possible 68.5%, precision 99.8%) and reaches 72.4% at 20 per 1,000. All 463 failing blocks it misses at 20 per 1,000 are made only of the nine most common templates (allocate, receive, PacketResponder, delete and so on), exactly like 97.4% of normal blocks. To find those, a model has to look at order or counts, not at which templates appear.
- **Validation is easier than test for both.** PR-AUC on validation is 0.606 (grep) and 0.871 (rarest template), against 0.495 and 0.714 on test, in line with the lower failure share on test (1.46% against 3.48%).


## PCA residual and isolation forest, no labels (day 5)

Fitted on training blocks without labels: keep the components that explain 95% of the variance, score each block by its squared residual off them (Xu et al., 2009). The label-free threshold is the Q-statistic at alpha = 0.001, worked out from the discarded eigenvalues; no label is used to fit or to set it.

| Detector | PR-AUC | Recall @ 10/1k | Recall @ 20/1k | Validation threshold | Label-free threshold |
|---|---|---|---|---|---|
| Rarest template (day 4) | 0.714 (0.692-0.734) | 68.4% | 72.4% | recall 72.4%, precision 71.4% | |
| PCA on counts (4 components) | 0.794 (0.777-0.812) | 62.8% (60.6-65.2) | 85.2% (83.5-87.0) | 1,921 alerts, recall 85.2%, precision 74.4% | 1,829 alerts, recall 79.7%, precision 73.2% |
| PCA on TF-IDF (5 components) | 0.957 (0.946-0.968) | 68.2% (65.0-71.5) | 96.4% (95.5-97.2) | 1,623 alerts, recall 96.4%, precision 99.7% | 1,621 alerts, recall 96.2%, precision 99.7% |
| Isolation forest (counts or TF-IDF) | 0.760 (0.742-0.779) | 66.2% (63.7-67.9) | 70.5% (68.3-72.7) | 4,125 alerts, recall 86.5%, precision 35.2% | 4,209 alerts, recall 91.3%, precision 36.4% |

- **Weighting matters more than the model.** The same PCA goes from 0.794 to 0.957 PR-AUC when counts are weighted by IDF. On raw counts the 4 components go to the templates whose counts vary most from block to block (served, "Got exception while serving", delete, verification), and the rare templates that mark a failure are small numbers next to them. IDF scales those up, and the fifth component it adds covers replication (received, transmitted, starting a transfer), which counts leave in the residual.
- **Labels add almost nothing here.** The Q-statistic, set with no labels, lands within 2 alerts of the threshold chosen on labelled validation data (1,621 against 1,623). The fully label-free detector catches 96.2% of test failures at 99.7% precision.
- **Validation is harder than test for PCA**, the reverse of the baselines: PR-AUC 0.859 on validation (label-free recall 77.3%, precision 99.8%). Day 9 looks at which failures make up each part.
- **The isolation forest scores exactly the same on counts and TF-IDF.** TF-IDF only rescales each column, and a tree splits a column at a random point between its minimum and maximum, so the splits rescale with it and every block is isolated at the same depth. Weighting is the whole difference for PCA and none at all for the forest.
- **The forest is the weaker label-free detector.** PR-AUC 0.760, below PCA even on raw counts. Its own cut (score above 0.5, from the paper; 100 trees, seeded) flags 4,209 test blocks to catch 91.3% of failures, so nearly two in three alerts are false. On validation it does better than on test (PR-AUC 0.811; the 0.5 cut catches 93.8% at 73.6% precision).
- The fitted models are saved to `models/` and their SHA-256 hashes are recorded in `results/unsupervised.json`; loading checks the hash first.

The bar for days 6 to 8 is now PCA on TF-IDF: 0.957 PR-AUC, 96.4% recall at 20 alerts per 1,000.

## Supervised reference (day 6)

Trained on the training part's labels, on count vectors: logistic regression (standardised, balanced class weights) and scikit-learn's histogram gradient boosting (200 rounds, seeded). These show how much labels add; they're not the goal, because a real log rarely comes labelled.

| Detector | PR-AUC | Recall @ 10/1k | Recall @ 20/1k | Validation threshold |
|---|---|---|---|---|
| PCA on TF-IDF, no labels (day 5) | 0.957 (0.946-0.968) | 68.2% | 96.4% | 1,623 alerts, recall 96.4%, precision 99.7% |
| Logistic regression | 0.994 (0.990-0.997) | 68.4% (65.2-71.7) | 99.5% (99.2-99.8) | 1,667 alerts, recall 99.2%, precision 99.9% |
| Gradient boosting | 0.9996 (0.9991-0.9999) | 68.5% (65.3-71.8) | 100% | 1,675 alerts, recall 99.7%, precision 99.9% |

- **With labels, HDFS is close to solved from event counts alone.** Gradient boosting ranks all but a handful of failing test blocks above every normal one. The label-free PCA gets within 0.04 PR-AUC of that.
- **The strongest single signal is a count.** HDFS writes each block to 3 machines, and a finished copy logs "Received block ... of size" once. Every one of the 113,328 normal test blocks logs it exactly 3 times. Failing blocks log it 3 times (645) or not at all (1,034). A one-rule decision tree, "two or fewer", flags 61.6% of test failures with no false alarms.
- **That explains the baseline's blind spot.** All 463 failures the rarest-template baseline misses at 20 per 1,000 have no "Received" line: the write failed before any copy was made, so the block is made only of common lines. Counting how often a template appears catches them; asking which templates appear can't.
- **PCA misses a different kind.** All 63 failing test blocks below PCA's label-free threshold have the full 3 receives, so their problem comes later in the block's life. Day 9 looks at what they have in common.

## n-gram next-event model (day 7)

The counting version of DeepLog. It is trained on the 333,879 normal training blocks only, and counts which event follows each run of n-1 events. A start marker pads the front, and an end marker counts as the event after the last line, so a block that stops early is a surprise too. A block's score is its most surprising step, -log P(next event | context), with add-0.1 smoothing. DeepLog's rule, "flag a block if any event falls outside the top k predictions", is scored as well.

n is chosen on validation by PR-AUC, from one fit at n = 10: 0.872 at n = 1 (no order at all), 0.936-0.942 at n = 2 to 4, then rising to **0.989 at n = 8**, and 0.988 and 0.985 at 9 and 10.

| Detector | PR-AUC | Recall @ 10/1k | Recall @ 20/1k | Validation threshold | Label-free threshold |
|---|---|---|---|---|---|
| PCA on TF-IDF (day 5) | 0.957 (0.946-0.968) | 68.2% | 96.4% | 1,623 alerts, recall 96.4%, precision 99.7% | 1,621 alerts, recall 96.2%, precision 99.7% |
| n-gram surprise, n = 8 | 0.968 (0.960-0.974) | 67.0% (63.9-69.7) | 99.3% (98.9-99.7) | 2,103 alerts, recall 98.6%, precision 78.7% | |
| n-gram top-k, n = 8 | 0.758 (0.740-0.777) | 52.0% (49.9-54.1) | 99.9% (99.6-100) | 2,209 alerts, recall 99.8%, precision 75.9% | k = 9: 2,219 alerts, recall 99.8%, precision 75.5% |

- **Order adds recall, not precision.** The n-gram catches 99.3% of failures at 20 alerts per 1,000 against PCA's 96.4%, and its PR-AUC is a little higher, though the two intervals overlap.
- **Its threshold doesn't carry over as well.** On validation the chosen threshold gives 97.8% precision; on test the same threshold raises 2,103 alerts at 78.7%. PCA's threshold kept 99.7%.
- **The false alarms are new normal orders.** 533 normal test blocks (0.47%) contain a step that never followed its context in any normal training block, against 117 on validation. The most common is a block that ends right after "addStoredBlock" (210 blocks). They are spread evenly across the test hours (0.2-0.6% of normal blocks in each band), so it isn't the log being cut off at its end. A model that knows order also flags orders it hasn't seen.
- **The top-k rule throws away too much.** A rank can only take 21 values, so many blocks tie, and PR-AUC drops to 0.758. As an alarm rule (k = 9, no labels) it still catches 99.8% of test failures, at 75.5% precision.

*Correction, 25 Dec 2026: "label-free threshold" above is about the threshold only. The n-gram trains on blocks known to be normal, which takes labels. What it does without them is under "The n-gram without labels" below.*

## LSTM next-event model (day 8)

DeepLog's model: the previous 10 events go through an embedding (16), two LSTM layers (64) and a softmax over the next event, end marker included. It's trained on the same 333,879 normal training blocks as the n-gram, for 30 epochs on a laptop CPU. Those blocks hold only 33,661 distinct (window, next event) pairs, so it trains on each pair once, weighted by its count, which gives the same loss as every position. Training took 164 s in the recorded run (267 s in an earlier run with other work on the machine). Its settings are DeepLog's and weren't tuned; the n-gram's n was chosen on validation.

| Detector | PR-AUC | Recall @ 10/1k | Recall @ 20/1k | Validation threshold | Label-free threshold |
|---|---|---|---|---|---|
| n-gram surprise, n = 8 (day 7) | 0.968 (0.960-0.974) | 67.0% | 99.3% | 2,103 alerts, recall 98.6%, precision 78.7% | |
| LSTM surprise | 0.912 (0.902-0.922) | 59.9% (57.8-61.9) | 97.7% (97.0-98.4) | 2,047 alerts, recall 97.6%, precision 80.1% | |
| LSTM top-k | 0.791 (0.774-0.807) | 57.8% (55.9-60.1) | 89.8% (86.8-91.1) | 2,300 alerts, recall 89.8%, precision 65.5% | k = 9: 1,773 alerts, recall 61.8%, precision 58.5% |

- **The deep model doesn't earn its cost here.** On the same split and the same normal blocks, counting next events beats the LSTM: 0.968 against 0.912 PR-AUC, with intervals that don't overlap, and the n-gram fits every n up to 10 in about a minute and a half, with nothing to tune but n. With 33,661 distinct windows in all, there's little a network can generalise that a lookup table can't simply remember.
- **DeepLog's k = 9 doesn't carry over.** The n-gram ranks an event only among the continuations it has seen; the LSTM ranks it among every event. A failure step that the n-gram puts last can still sit in the LSTM's top 9, so the same rule catches 61.8% of failures instead of 99.8%.
- **It repeats exactly.** A second training run on the same machine saved weights with the same SHA-256 and gave the same scores.

## What the detectors miss (day 9)

`logad errors` loads every saved model through the SHA-256 in its results file, scores the test part again and refuses to go on if a test PR-AUC differs from the recorded one. It then lists the failing test blocks each detector misses at its validation threshold, the same threshold as the "Validation threshold" columns above. Out of 1,679 failing test blocks:

| Detector | Missed | No "Received" line | 3 "Received" lines | Normal twin |
|---|---|---|---|---|
| grep rule | 861 | 463 | 398 | 0 |
| rare template | 463 | 463 | 0 | 0 |
| PCA on TF-IDF | 61 | 0 | 61 | 0 |
| isolation forest | 227 | 0 | 227 | 0 |
| n-gram, n = 8 | 23 | 0 | 23 | 0 |
| LSTM | 40 | 0 | 40 | 0 |
| gradient boosting (labels) | 5 | 0 | 5 | 0 |

A normal twin is a normal training block with exactly the same event counts, or exactly the same event sequence, as the missed block. A miss with a twin can't be fixed by any model on these features.

- **No miss is hopeless.** None of the missed blocks has a normal twin, by counts or by order, so each one differs from every normal training block somewhere. Every model's misses could in principle be caught.
- **The four models that don't learn from failing blocks miss nothing together.** No failing test block gets past PCA, the forest, the n-gram and the LSTM all at once. The only big overlap is PCA and the LSTM (37 shared misses); the n-gram shares 7 with PCA, 8 with the LSTM and 3 with the forest.
- **PCA's misses are one kind of block.** 58 of its 61 have the same set of templates: the full write, a re-replication, a delete and "added to invalidSet". Only 1 normal training block has that set. Each line on its own is common, so the block lands close to normal in TF-IDF space.
- **The n-gram's misses are small groups.** 7 contain "Unexpected error trying to delete block", a set no normal training block has; 4 have the set PCA misses; 4 have a set shared by 713 normal training blocks (written, replicated, deleted), so the difference is in the order or the counts.
- **Copy count settles the baselines' gap.** Every miss by a learned model has 3 "Received" lines. The 463 the rare-template baseline misses have none, and no learned model misses those.

## How much the split matters (day 9)

`logad leakage` trains and scores five detectors three ways. The n-grams keep their n in all three, so only the split changes.

- **Time split:** the split every result above uses.
- **Random split:** blocks shuffled before the 60/20/20 cut, as many HDFS papers do.
- **Cut at validation start:** the time split, but each training block keeps only the lines logged before validation starts (2008-11-11 04:17:27). Blocks are split by their first line, so a long block can start in training and keep logging into the validation and test hours. At the cut, 72,124 of the 345,037 training blocks (21%) are still running, and 430,403 training events (5.9%) come after it. Blocks still running get no n-gram end marker. Validation and test are the same as in the time split.

| Detector | Time split | Random split | Cut at validation start |
|---|---|---|---|
| grep rule | 0.495 (0.469-0.519) | 0.060 (0.057-0.063) | 0.495 |
| rare template | 0.714 (0.692-0.734) | 0.795 (0.780-0.808) | 0.714 |
| PCA on TF-IDF | 0.957 (0.946-0.968) | 0.969 (0.960-0.977) | 0.988 (0.980-0.993) |
| n-gram surprise, n = 8 | 0.968 (0.960-0.974) | 0.977 (0.973-0.981) | 0.928 (0.914-0.941) |
| PCA-filtered n-gram, n = 2 (added 25 Dec) | 0.976 (0.969-0.983) | 0.953 (0.945-0.961) | 0.976 (0.969-0.983) |

Test PR-AUC with 95% intervals. The random split's test part is 2.92% failing against 1.46% for the time split, so a random ranking scores about twice as high there. Recall at 20 alerts per 1,000 can't be compared across the two: with 29 failures per 1,000, 20 alerts catch at most 68%.

- **A random split mostly hides drift.** The grep rule drops from 0.495 to 0.060. The "serving" exceptions that hit normal blocks early in the log land in the test part too once blocks are shuffled. PCA and the 8-event n-gram gain about 0.01 PR-AUC, and their intervals overlap with the time split's.
- **Training on lines from later hours moved the two models in opposite directions.** Most lines lost to the cut are the late "Deleting block" (207,505) and "added to invalidSet" (206,167) lines. Normal training blocks with a re-replication ("ask ... to replicate") drop from 918 to 144.
- **PCA gets better without them: 0.957 to 0.988, and the intervals don't overlap.** The blocks PCA missed on day 9 were writes that got re-replicated and then deleted. With fewer normal examples of that pattern left in training, PCA flags it. Its validation threshold now gives 2,170 alerts at recall 100% and precision 77.4%, against 1,623 alerts at 96.4% and 99.7% before.
- **The n-gram gets worse: 0.968 to 0.928, and the intervals don't overlap.** 71,238 normal training blocks lose their endings, so more normal endings in the test part are new to it. The day 7 figure of 0.968 relied on lines a model trained at the cut couldn't have seen.
- **The baselines don't move.** The grep rule learns nothing, and the rare template's test scores come out the same to every digit (0.714).

A detector that runs in production is trained on what has been logged so far, so the cut column is the honest one. Which way it moves a score depends on the model, so it has to be measured, not assumed.

## Scoring a new log (day 10)

`logad score LOGFILE` ranks the blocks of a new HDFS-format log with the saved n-gram (n = 8). It matches each line to the trained templates, scores every block by its most surprising step, and flags the block when that score reaches the validation threshold (8.52). The model and its template table load only through the SHA-256s in `results/sequence.json`. The output is a CSV: rank, block, first seen, lines, score, flagged, partial, and the reason.

```
rank,block,first_seen,lines,score,flagged,partial,reason
1,blk_-8338611834813524437,2008-11-11 08:07:41,16,18.1229,True,False,"""Receiving empty packet for block <BLK>"", which no normal training block ever logged"
```

Run on the last 2,000,000 lines of HDFS_v1 (all from the test hours, 57 s), checked against Loghub's labels:

| Blocks | Count | Failing | Flagged | Recall | Precision |
|---|---|---|---|---|---|
| Start inside the file | 107,883 | 1,367 | 1,796 | 99.1% | 75.4% |
| Began before the file | 72,316 | 3,028 | 342 | 11.1% | 98.5% |
| All | 180,199 | 4,395 | 2,138 | 38.5% | 79.1% |

- **Blocks that start inside the file score like the test part.** Day 7's threshold gave recall 98.6% and precision 78.7% on test.
- **A file starts in the middle of many blocks.** 40% of the blocks here began before the first line. The first version flagged all 72,316 of them for opening with "Deleting block". Now a block whose first line never opens a normal training block is marked partial and judged on its later steps. That leaves 342 flags, nearly all real failures. Recall on these blocks is low because most of their failure lines came before the file started. Across the whole dataset, 11 blocks open with an unusual line on their own; all 11 are failures, and the partial rule can miss them.
- **The reason says what the model checked.** When the line before was never seen in normal training either, the model falls back to no context at all, and the reason says the line was never logged in normal training instead of quoting a pair it never looked up.
- **Cells are formula-safe.** The reason quotes template text, which comes from the log, so a cell starting with = + - @, a tab or a carriage return gets a leading apostrophe.

## The n-gram without labels (25 Dec)

The README first called the n-gram label-free. It isn't: `logad sequence` drops the 11,158 failing training blocks by their labels before it fits. `logad unlabelled` measures what happens without that step. n is chosen on validation each time.

| Trained on | n | Validation PR-AUC | Test PR-AUC | Recall @ 20/1k | At the validation threshold |
|---|---|---|---|---|---|
| Known-normal blocks (day 7) | 8 | 0.989 | 0.968 (0.960-0.974) | 99.3% | 2,103 alerts, recall 98.6%, precision 78.7% |
| Every block | 1 | 0.871 | 0.714 (0.692-0.734) | 72.4% | 1,704 alerts, recall 72.4%, precision 71.4% |
| Blocks PCA doesn't flag | 2 | 0.973 | 0.976 (0.969-0.983) | 97.9% | 3,426 alerts, recall 99.8%, precision 48.9% |

The filter is PCA on TF-IDF fitted on all training blocks, with its Q-statistic threshold. It drops 9,439 failing and 268 normal blocks, and lets 1,719 failing ones through.

- **Unfiltered, the n-gram learns the failures as normal.** Its best n is 1, which ignores order and scores the same as the rarest template.
- **It takes very few.** With a random share of the failing blocks left among the 333,879 normal ones (n = 8, mean of 3 draws):

| Failing blocks left in | 0 | 11 | 112 | 558 | 1,116 | 2,790 | 11,158 |
|---|---|---|---|---|---|---|---|
| Validation PR-AUC | 0.989 | 0.984 | 0.969 | 0.916 | 0.877 | 0.800 | 0.618 |

- **Filtered, a short memory works best.** Every n from 2 to 10 scores between 0.957 and 0.973 on validation. That's better than the curve suggests for 1,719 failing blocks, but those are the ones PCA finds ordinary, not a random sample.
- **PCA's cut has to come from PCA.** In a trial on validation, dropping the 5% of blocks with the highest scores gave about the same result. Dropping 10% also removed 22,944 normal blocks, and PR-AUC at n = 2 fell to 0.791.
- **The threshold doesn't carry over.** Precision goes from 88.2% on validation to 48.9% on test. The ranking is good; the cut isn't.
