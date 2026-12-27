"""Would a detector notice a stolen login? Recorded attacks, inserted into real CloudTrail sessions.

The attacks are CloudTrail logs that Stratus Red Team (Apache-2.0) recorded while running its own AWS
techniques. Each one is inserted at a random point of real sessions of one identity, and counts as caught
when the changed session would be among the top alerts for the period (docs/CLOUDTRAIL.md).

Next to every attack goes a harmless insert: as many calls, in a row, from the same identity's own training
sessions. Any splice breaks a sequence a little, and a detector gets no credit for noticing that.

A technique is quiet for an identity when that identity made all of its calls in training. Those are the
ones a list of never-seen calls can't find.
"""

import json
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import numpy.typing as npt
import pyarrow.parquet as pq

from logad import cloudtrail, data
from logad.dataset import Blocks, Scores
from logad.features import Vocabulary
from logad.models import ngram, pca

COMMIT = "2b63bed6d0d976b03e5124011ac9d53a9e6ecdf2"
URL = f"https://raw.githubusercontent.com/DataDog/stratus-red-team/{COMMIT}/docs/detonation-logs/aws.{{}}.json"
FOLDER = Path("stratus")
# Size and SHA-256 of each file at that commit, 27 Dec 2026.
FILES = {
    "credential-access.ec2-get-password-data": (
        94254,
        "5d9ddd2921dd2fddd6b61bbef158c80626ed4ecbe22afafbe6b9712902852b60",
    ),
    "credential-access.ec2-steal-instance-credentials": (
        62677,
        "a8b425caff9b8d1385999b0942ad17700469beea00e760ec09511502b9d5d0f2",
    ),
    "credential-access.secretsmanager-batch-retrieve-secrets": (
        6752,
        "78ad40df953552efb6339d902b6abc9e88e3052459c43eb050aa61042aa1eff4",
    ),
    "credential-access.secretsmanager-retrieve-secrets": (
        27489,
        "a489639c688c33ee4f3040313207de1858d404a300ef08298758fc4dfa62f301",
    ),
    "credential-access.ssm-retrieve-securestring-parameters": (
        25017,
        "3215cb1d7dd8c88414f217a0712c08176fe0964ec1a4f0cbaed023c6844d8abc",
    ),
    "defense-evasion.cloudtrail-delete": (1233, "dad4efb68dd1e14c2a3562218a2b45d82f0490fc58a7bfc94ab05c80ce574245"),
    "defense-evasion.cloudtrail-event-selectors": (
        2392,
        "121ba0fac48a3f705d527f0794e3572681130706edeebe03c668120ba1c4b7c1",
    ),
    "defense-evasion.cloudtrail-stop": (1239, "eee5d39e15f92088af9b77d3f60663a551b60eec9df878e922254a395e42c313"),
    "defense-evasion.dns-delete-logs": (1967, "808abd8ca17fcd66c8b3ebfc21ff3c4b45ad56df4e2db3c5820074c8c757a423"),
    "defense-evasion.organizations-leave": (7559, "3ed8e5d579167ed1f07e875786d6c3e05c1db978f91e1b2a0d6d71a1d7d78d03"),
    "defense-evasion.vpc-remove-flow-logs": (1527, "69f3dadcede86e4395c1adf0181ef01a191a289beb18177ce41a77c8c9711ead"),
    "discovery.ec2-download-user-data": (51627, "7d7a0ef31c12a9d349211c2dec0450d354e0c26d63e4a81feac578bd0697fd15"),
    "execution.ec2-launch-unusual-instances": (
        8905,
        "d0ebb3dff57cedd27290eb3ed2238cb8c2c4c72ad4b6d6c3c47e784a75445349",
    ),
    "execution.ec2-user-data": (48104, "e79ccbf20de8ca07167fa06cba5d79fe9cbf91328b4540f07bd83d9c461082e5"),
    "execution.ssm-send-command": (81644, "a811a500d8c43b32d44d56bb57e2ace64a0a6e0650d80821084334985f0503de"),
    "execution.ssm-start-session": (41692, "41e7726d607d5dd46261f168b31e63e8c786e6a480ef63e5b92cf02ede3359b2"),
    "exfiltration.ec2-security-group-open-port-22-ingress": (
        1933,
        "3a8562b2f96c96468b8a0f3a95e441e2c0d3ebc7e227cd0d4475568dee1c7962",
    ),
    "exfiltration.ec2-share-ami": (1541, "8cdf5b8bedb2c3f08c1ac45a6eba6204928c66e9561728641bcd8469b1c4d7b2"),
    "exfiltration.ec2-share-ebs-snapshot": (1566, "a8893b719dcd60f626063b9bd83dc2b34958f4a59b1d3c16bdda8c49cecf8411"),
    "exfiltration.ec2-share-ebs-volume": (3266, "95db47890d6134b755033567a33d660938ed6e822a9e77d9f75bc4e0f1174f34"),
    "exfiltration.rds-share-snapshot": (1577, "4412c2d3a09fc78f0cfed0a3640b7ce4ef6159c8694c80b0771067b2c6dfee2a"),
    "impact.bedrock-invoke-model": (25403, "08782e790ac69becc525a3704bccddf29cef9441e1c029d6234e7a4f03b9f8a1"),
    "initial-access.console-login-without-mfa": (
        1283,
        "63b799ba53b91ba38e66708be778e61a2ec1dd3ea3dfae76dc9bf81de891383a",
    ),
    "lateral-movement.ec2-instance-connect": (4403, "269318b4cf326a81aea1d387398c7bf07494cc442607c421c0777859a665697c"),
    "lateral-movement.ec2-serial-console-send-ssh-public-key": (
        8483,
        "29fde1ccf8a96a908fcbcc54c1571003c1dfd86866879ac713f7ea889eda754a",
    ),
    "persistence.iam-backdoor-role": (1632, "78ebac889753addb4fc1856902d29030b2fa59a8e9750f20e2817b4a034c3064"),
    "persistence.iam-backdoor-user": (1428, "42407438f6f8a0c5e9ea81114b5df6577bc87e6f7e84e0a5d82ce9fa99eb79c5"),
    "persistence.iam-create-admin-user": (4389, "3e2e66bd0387b3f1f3ea6bed2f28306cbfde03fb9169a4ffe10d23923c0e8658"),
    "persistence.iam-create-backdoor-role": (3747, "b7f86bc19fd196b1dcdbc37029364f287d76e6bdf39a63c014eebc752c336908"),
    "persistence.iam-create-user-login-profile": (
        3985,
        "f292aa5386e42bbcbaef298d9a4d9280eb0810b9775f827bf7a95743e74fe6a6",
    ),
    "persistence.lambda-backdoor-function": (1580, "418dc8a0e9ca71183c7fd59625163fe9fcd42f058a37120b8de8eff812898d25"),
    "persistence.lambda-layer-extension": (3412, "80d65282c5104f9c75f99cd740631de0f84ba9ca484456a6e086ba32d447abcd"),
    "persistence.lambda-overwrite-code": (3198, "f07b8beeec5731ffe77b08e9b67dfba8cd1a7f683a2fea277842489af94cc177"),
    "persistence.rolesanywhere-create-trust-anchor": (
        9557,
        "f9f8a807b60c0402d24c55b3c77519185319533bc3dd8a26ddd948f537378767",
    ),
    "persistence.sts-federation-token": (4478, "3f5911a3bb4aa81dcfccfed3d7425420d10dae6e963ed5323f582163ae7c7de8"),
    "privilege-escalation.iam-update-user-login-profile": (
        1214,
        "5ee882a9b33465a3b0691cd123061e242902a3b36e6decaf4ffba0cbf1105b52",
    ),
}

FRACTIONS = (0.6, 0.2, 0.2)  # of the days
PERIODS = ("valid", "test")
PER_DAY = 1  # alerts
N = 3
DRAWS = 100  # insertions of each technique into each identity's sessions
ROUNDS = 10_000
SEED = 20170212  # the log's first day; any fixed number would do
TARGETS = ("user/backup", "user/Level6", "role/flaws")
UNKNOWN, RAREST, PLANE, ORDER = DETECTORS = (
    "never made by this identity",
    "rarest call",
    "PCA on TF-IDF",
    f"n-gram (n={N})",
)

Calls = tuple[int, ...]
Shares = npt.NDArray[np.float64]


class AttackError(ValueError):
    """The attacks or sessions can't be used. The message is safe to show."""


@dataclass(frozen=True)
class Sessions:
    who: list[str]
    day: npt.NDArray[np.datetime64]
    calls: list[Calls]
    names: list[str]  # call id -> service:Name

    def pick(self, keep: npt.NDArray[np.bool_]) -> "Sessions":
        rows = np.flatnonzero(keep).tolist()
        return Sessions([self.who[i] for i in rows], self.day[keep], [self.calls[i] for i in rows], self.names)

    def of(self, who: str) -> list[Calls]:
        return [calls for name, calls in zip(self.who, self.calls, strict=True) if name == who]


def download(folder: Path, client: httpx.Client) -> None:
    for name, (size, sha256) in FILES.items():
        pin = data.Pin(URL.format(name), size, None, sha256, "GitHub")
        data.download(folder / f"{name}.json", client, pin)


def techniques(folder: Path) -> dict[str, list[str]]:
    """Each technique's calls, ordered and collapsed by the same rules as a real session."""
    found = {}
    for name, (size, sha256) in FILES.items():
        path = folder / f"{name}.json"
        data.verify(path, data.Pin("", size, None, sha256))
        events = {e.id: e for e in map(cloudtrail.event, json.loads(path.read_bytes())) if e and e.who is not None}
        if not events:
            raise AttackError(f"{path.name} has no usable calls")
        found[name] = [
            call for call, _ in groupby(call for _, call in sorted((e.time, e.call) for e in events.values()))
        ]
    return found


def load(parsed: Path) -> Sessions:
    table = pq.read_table(parsed / "sessions.parquet", columns=["who", "day", "sequence"])
    names = pq.read_table(parsed / "templates.parquet", columns=["text"]).column("text").to_pylist()
    return Sessions(
        table.column("who").to_pylist(),
        table.column("day").to_numpy(),
        [tuple(calls) for calls in table.column("sequence").to_pylist()],
        names,
    )


def periods(sessions: Sessions) -> dict[str, Sessions]:
    days = np.unique(sessions.day)
    cuts = [int(len(days) * share) for share in np.cumsum(FRACTIONS[:2])]
    if not 0 < cuts[0] < cuts[1] < len(days):
        raise AttackError(f"{len(days)} days are too few to split")
    first, second = days[cuts[0]], days[cuts[1]]
    day = sessions.day
    return {
        "train": sessions.pick(day < first),
        "valid": sessions.pick((day >= first) & (day < second)),
        "test": sessions.pick(day >= second),
    }


class Detectors:
    """All four, fitted on the training sessions. No labels: whatever attacks they hold stay in."""

    def __init__(self, train: Sessions) -> None:
        blocks = Blocks.from_lists(train.calls)
        self.made: defaultdict[str, set[int]] = defaultdict(set)
        for who, calls in zip(train.who, train.calls, strict=True):
            self.made[who].update(calls)
        self.vocabulary = Vocabulary.fit(blocks)
        self.plane = pca.PCA.fit(self.vocabulary.tfidf(blocks))
        self.order = ngram.NGram.fit(blocks, N)

    def score(self, who: Sequence[str], calls: Sequence[Calls]) -> dict[str, Scores]:
        blocks = Blocks.from_lists(calls)
        known = {name: self.made.get(name, set()) for name in set(who)}
        # idf falls as more training sessions hold a call, so the highest idf is the rarest call.
        idf = np.full(max(int(blocks.ids.max()), int(self.vocabulary.templates.max())) + 1, self.vocabulary.idf[-1])
        idf[self.vocabulary.templates] = self.vocabulary.idf[:-1]
        return {
            UNKNOWN: np.array([len(set(c) - known[w]) for w, c in zip(who, calls, strict=True)], dtype=np.float64),
            RAREST: blocks.most(idf[blocks.ids].astype(np.float64)),
            PLANE: self.plane.score(self.vocabulary.tfidf(blocks)),
            ORDER: self.order.score(blocks)[1],
        }


def caught(scores: Scores, background: Scores, alerts: int) -> Shares:
    """How likely each score is to be among the period's top alerts. A tie at the cut gets its fair share."""
    if not 0 < alerts <= len(background):
        raise AttackError(f"{alerts} alerts for {len(background)} sessions")
    cut = np.partition(background, len(background) - alerts)[len(background) - alerts]
    left = alerts - int((background > cut).sum())
    return np.asarray((scores > cut) + (scores == cut) * left / int((background == cut).sum()), dtype=np.float64)


def insert(host: Calls, extra: Calls, at: int) -> Calls:
    return tuple(call for call, _ in groupby(host[:at] + extra + host[at:]))


def fragment(sessions: Sequence[Calls], length: int, rng: np.random.Generator) -> Calls:
    """length calls in a row from a random session, or the most any session has."""
    length = min(length, max(map(len, sessions)))
    long = [calls for calls in sessions if len(calls) >= length]
    calls = long[rng.integers(len(long))]
    start = int(rng.integers(len(calls) - length + 1))
    return calls[start : start + length]


def evaluate(
    sessions: Sessions, attacks: dict[str, list[str]], period: str, *, draws: int, rounds: int
) -> dict[str, Any]:
    parts = periods(sessions)
    train, now = parts["train"], parts[period]
    detectors = Detectors(train)
    background = detectors.score(now.who, now.calls)
    days = len(np.unique(now.day))
    ids = {name: i for i, name in enumerate(sessions.names)}
    # A call the log never holds still needs an id: one past the known ones, unseen by every detector.
    coded = {name: tuple(ids.setdefault(c, len(ids)) for c in calls) for name, calls in attacks.items()}
    found: dict[str, Any] = {"sessions": len(now.who), "train_sessions": len(train.who), "days": days, "identities": {}}
    for target in TARGETS:
        whos = {who for who in train.who if who.endswith(f":{target}")} & set(now.who)
        if len(whos) != 1:
            raise AttackError(f"expected one {target} with sessions in both periods, found {len(whos)}")
        who = whos.pop()
        hosts, own = now.of(who), train.of(who)
        rng = np.random.default_rng(SEED)
        changed: dict[str, list[Calls]] = {"attack": [], "harmless": [], "untouched": []}
        for extra in coded.values():
            for _ in range(draws):
                host = hosts[rng.integers(len(hosts))]
                at = int(rng.integers(len(host) + 1))
                changed["attack"].append(insert(host, extra, at))
                changed["harmless"].append(insert(host, fragment(own, len(extra), rng), at))
                changed["untouched"].append(host)
        shares = {
            kind: {
                name: caught(scores, background[name], days * PER_DAY).reshape(len(coded), draws).mean(axis=1)
                for name, scores in detectors.score([who] * len(calls), calls).items()
            }
            for kind, calls in changed.items()
        }
        quiet = np.array([set(calls) <= detectors.made[who] for calls in coded.values()])
        found["identities"][target] = {
            "sessions": len(hosts),
            "quiet": [name for name, is_quiet in zip(coded, quiet, strict=True) if is_quiet],
            "groups": {
                group: _group(shares, keep, rounds)
                for group, keep in (("all", np.ones(len(coded), dtype=np.bool_)), ("quiet", quiet))
                if keep.any()
            },
            "by_technique": {
                name: {d: float(shares["attack"][d][i]) for d in DETECTORS} for i, name in enumerate(coded)
            },
        }
    found["order_beats_lookup"] = verdict(found)
    return found


def _group(shares: dict[str, dict[str, Shares]], keep: npt.NDArray[np.bool_], rounds: int) -> dict[str, Any]:
    out: dict[str, Any] = {"techniques": int(keep.sum())}
    for name in DETECTORS:
        attack = shares["attack"][name][keep]
        out[name] = {
            "caught": float(attack.mean()),
            "caught_95": interval(attack, rounds),
            "harmless": float(shares["harmless"][name][keep].mean()),
            "untouched": float(shares["untouched"][name][keep].mean()),
        }
    gap = shares["attack"][ORDER][keep] - shares["attack"][RAREST][keep]
    out["order_minus_lookup"] = {"mean": float(gap.mean()), "interval_95": interval(gap, rounds)}
    return out


def interval(per_technique: Shares, rounds: int) -> tuple[float, float]:
    """95% bootstrap over techniques: many insertions of nine techniques are still nine techniques."""
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0, len(per_technique), (rounds, len(per_technique)))
    low, high = np.quantile(per_technique[picks].mean(axis=1), [0.025, 0.975])
    return float(low), float(high)


def verdict(found: dict[str, Any]) -> bool:
    """The success rule from docs/CLOUDTRAIL.md, written before test was scored."""
    groups = [who["groups"]["quiet"] for who in found["identities"].values() if "quiet" in who["groups"]]
    return bool(groups) and all(group["order_minus_lookup"]["interval_95"][0] > 0 for group in groups)


def table(found: dict[str, Any]) -> str:
    rows = [f"{found['sessions']:,} sessions over {found['days']} days, {PER_DAY} alert a day"]
    for target, who in found["identities"].items():
        for group, result in who["groups"].items():
            rows.append(f"\n{target}, {group} techniques ({result['techniques']}), {who['sessions']:,} sessions")
            rows.append(f"{'':<30}{'caught (95% interval)':<26}{'harmless':>9}{'untouched':>11}")
            for name in DETECTORS:
                r = result[name]
                low, high = r["caught_95"]
                span = f"{r['caught']:.1%} ({low:.1%}-{high:.1%})"
                rows.append(f"{name:<30}{span:<26}{r['harmless']:>9.1%}{r['untouched']:>11.1%}")
            gap = result["order_minus_lookup"]
            low, high = gap["interval_95"]
            rows.append(f"n-gram minus rarest call: {gap['mean']:+.1%} ({low:+.1%} to {high:+.1%})")
    rows.append(f"\nSuccess rule met: {'yes' if found['order_beats_lookup'] else 'no'}")
    return "\n".join(rows) + "\n"
