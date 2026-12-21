# Results

Every number here is on the test part of the time split (the last 20% of blocks by first-seen time: 115,007 blocks, 1,679 failing, 1.46%), unless it says otherwise. Thresholds are chosen on validation only. Intervals are 95% bootstrap intervals over blocks (1,000 rounds). `logad baselines` writes the full numbers, with the commit and data hash, to `results/baselines.json`.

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

The bar for days 5 to 8: beat 0.714 PR-AUC and 72.4% recall at 20 alerts per 1,000 blocks.
