# CloudTrail: design

**Status: approved 26 Dec 2026** ([#11](https://github.com/AnoushahWasif/log-anomaly-detection/issues/11)).

HDFS showed the method works on a labelled benchmark. This phase runs it on a log a security team reads: AWS CloudTrail, the record of who called which AWS API.

## The question

**When an attacker uses a stolen login and makes only calls that login already makes, does the order of the calls give them away?**

If the attacker makes a call nobody has made before, a lookup of rare calls finds it and no model is needed. The issue's plan would mostly have tested that easy case, so this design replaces parts of it.

## What the data looks like

Measured with throwaway scripts first, then reproduced by `logad cloudtrail parse` (day 12).

| Fact | Number | What it means here |
|---|---|---|
| Events | 1,939,207, from 12 Feb 2017 to 7 Oct 2020 | Matches the publisher's count |
| Repeated event ids | 713,423 (36.8%), identical in all 15 fields compared | Keep the first copy, count the rest. 1,225,784 are left |
| Calls that failed | 77.7% of events before removing repeats | Mostly attackers trying things they aren't allowed to do |
| `RunInstances` | 1,323,105 events, 2 of them successful | Collapse runs of the same call, or one loop drowns everything |
| Users `backup` and `Level6` | 93.9% of events | Shared logins from a public hacking game. Many strangers use each one |
| Calls in the same second as a different call, same user and address | 17.0%, with AWS's own service events left out | CloudTrail times are whole seconds, so order inside a second means nothing |
| Sessions | 14,351, by 327 identities over 1,289 days, holding 1,173,882 calls (1,381 distinct) | Left out: 51,901 events from AWS's own services and one record with no caller |
| Object-level S3 logging | Off | The issue's "burst of `GetObject`" example can't be seen in this log |

The main consequence: **this background isn't normal activity.** flaws.cloud is a deliberately vulnerable account, and most of its traffic is people attacking it. So the test is whether a detector can pick out a *different* attack from everyday noise. It can't show a false-alarm rate for a normal company.

## Data

| Item | Source | Terms and handling |
|---|---|---|
| Background | [Summit Route's flaws.cloud logs](https://summitroute.com/blog/2020/10/09/public_dataset_of_cloudtrail_logs_from_flaws_cloud/), 251,688,960 bytes, SHA-256 `f26c2b8da56bb00d695a57f00f86208117582b9216bb52424d68e718ca2a96aa` (ours; none is published) | Addresses and account ids were anonymised by the publisher. No licence is stated, so it's downloaded by a pinned script, cited, and never committed |
| Attacks | CloudTrail logs recorded from 36 [Stratus Red Team](https://github.com/DataDog/stratus-red-team) AWS techniques, in `docs/detonation-logs/` at commit `2b63bed6d0d976b03e5124011ac9d53a9e6ecdf2` | Apache-2.0. Downloaded at that commit |

The issue planned hand-written attack sequences. The recorded ones are better: the calls and their order come from real runs. Nothing is run against AWS, so there's no cost.

## Trial on the validation period

Training was the first 60% of days (to 8 May 2019), validation the next 20% (to 23 Jan 2020). **The last 20% wasn't scored.** Each attack was inserted at a random point in a real `backup` session. Validation has 3,209 sessions, 12.4 a day. The figure is the share of modified sessions that would be flagged at **one alert a day**.

| Detector | All 36 techniques | The 9 using only calls `backup` already makes | Harmless calls inserted instead |
|---|---|---|---|
| Call never made by this user | 77% | 7% | 8% |
| Rarest call | 82% | 39% | 10% |
| n-gram, n = 1 | 85% | 49% | 10% |
| n-gram, n = 2 | 80% | 58% | 11% |
| n-gram, n = 3 | 76% | **62%** | 13% |

- On all 36, order adds nothing: the lookup does as well as the n-gram.
- On the 9 quiet ones, order seems to help: 62% against 39%.
- The last column is the control. Inserting anything breaks a sequence a little, and that accounts for only a small part of the result.
- At three alerts a day every detector except the first catches everything. That budget flags about a quarter of all sessions, so it's too loose to compare them.
- Nine techniques is few. This is a reason to run the test, not a result.

**A trap to avoid:** adding success or failure to each call makes "never made by this user" catch 100%. These logins are almost never allowed to do anything and the recorded attacks mostly succeed, so that measures the account's permissions, not the detector.

## Design

| Choice | Decision | Why |
|---|---|---|
| Session | One identity, from one address, on one UTC day | A stolen key used from a new address becomes its own session. Roles are grouped by role, not by their random session names |
| Template | `service:Call`, for example `iam:CreateUser` | CloudTrail is already structured, so Drain isn't needed |
| Order | By time, then by name within a second. Runs of the same call become one | Order inside a second is noise, and must not differ between inserted and real events. The trial kept file order there, so its numbers may move |
| AWS's own service events | Left out and counted | They aren't a person or a stolen login |
| Split | By calendar day, 60 / 20 / 20 | Same rule as HDFS |
| Detectors | Never made by this user, rarest call, PCA, n-gram | The lookups are the bar to beat. No LSTM: it didn't beat the n-gram on HDFS |
| Settings | n = 3, call names only, one alert a day. Fixed here, before test is scored | Test is then scored once |
| Sessions attacked | `backup`, `Level6` and the `flaws` role, reported separately | One user could be a fluke |
| Metric | Share caught at one alert a day, always next to the harmless-insert control | The background has no labels, so precision can't be measured and won't be reported |
| Intervals | Bootstrap over techniques, not sessions | Hundreds of insertions of 9 techniques are still 9 techniques |

**What counts as success, decided now:** on the quiet techniques, the n-gram beats the rarest-call lookup on test and the 95% interval of the difference stays above zero. Otherwise the README says the lookup is enough.

Two details settled on day 13, before anything was scored with the real code: each identity is judged on its own and the rule must hold for every one that has quiet techniques; and each harmless insert has the same number of calls as the attack it stands next to.

### Code

`Blocks` already feeds every model, so CloudTrail only has to produce `Blocks`. The issue's general log-source interface isn't needed, and the HDFS code stays as it is.

| File | Job |
|---|---|
| `cloudtrail.py` | Read `.json.gz` as a stream, drop repeats, build sessions. Plain `.json` and folders come with `score` |
| `attacks.py` | Load the recorded techniques, insert them and the harmless control |
| `data.py` | Second pinned download, through the existing checks |
| `cli.py` | `logad cloudtrail data`, `evaluate` and `score PATH` |

`score` works on any exported CloudTrail folder. It ranks sessions and gives a reason, such as "`iam:CreateAccessKey` after `sts:GetCallerIdentity` (0 of 5,120 times in training)". A model trained on flaws.cloud won't suit another account, so it trains on the older part of that folder and ranks the newer part.

## Threats

| Threat | Mitigation |
|---|---|
| Changed download | Size and SHA-256 checked before opening |
| Archive with links or paths outside the folder | Read from the tar without unpacking; only the expected file names |
| Gzip bomb, huge record or very deep JSON | Caps on unzipped file size, record size and depth. A damaged file stops the read and is named; a readable record missing a field is counted and reported |
| Caller-controlled text (user agent, user name) reaching a spreadsheet or terminal | The existing formula and control-character handling |
| Real account ids and addresses in the output | Output stays in git-ignored folders; tests use made-up records |
| Attacks already in the training period | Can't be removed here. Stated as a limitation |
| Attacker changes address, spreads calls over days or copies the usual order | Not caught. Stated as a limitation |

## Work

| Day | Work | Done when |
|---|---|---|
| 12 | Download, reader, sessions | The table of facts above is reproduced; HDFS results are unchanged |
| 13 | Attacks, control, evaluation | Validation checked, then test scored once |
| 14 | `score`, README, results | Runs on a made-up export in CI |

## Limits to state in the README

- One small, unusual account, with traffic from 2017 to 2020.
- 36 techniques from one tool, 9 of them quiet for `backup`. All 36 were seen during the validation trial, so test shows new days, not new attacks.
- Inserted attacks are neater than real intrusions.
- No precision and no false-alarm rate for a normal company.
