import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from logad import attacks, cloudtrail, parse
from logad.attacks import ORDER, PLANE, RAREST, UNKNOWN, AttackError, Detectors, Sessions
from logad.cli import main

NAMES = ["ec2:DescribeInstances", "iam:CreateAccessKey", "iam:GetUser", "s3:ListBuckets", "sts:GetCallerIdentity"]
WHOS = [f"arn:aws:iam::111122223333:{target}" for target in attacks.TARGETS]
RECORDED = {
    "quiet": ["iam:CreateAccessKey", "sts:GetCallerIdentity"],
    "loud": ["cloudtrail:StopLogging"],
}


def toy(days: int = 50) -> Sessions:
    """Each identity logs in, looks around and lists buckets, every day. One training day it makes a key first."""
    who, day, calls = [], [], []
    for d in range(days):
        for name in WHOS:
            for start in (4, 0):
                who.append(name)
                day.append(np.datetime64("2020-01-01") + np.timedelta64(d, "D"))
                calls.append((1, 2, 3, 0) if d == 3 and start == 0 else (start, 2, 3, 2, 0)[: 3 + d % 3])
    return Sessions(who, np.array(day, dtype="datetime64[D]"), calls, NAMES)


def write(folder: Path, sessions: Sessions) -> None:
    n = len(sessions.who)
    rows = {
        "who": pa.array(sessions.who),
        "address": pa.array(["192.0.2.1"] * n),
        "day": pa.array(sessions.day),
        "first": pa.array(sessions.day.astype("datetime64[ms]")),
        "events": pa.array([len(c) for c in sessions.calls], pa.int32()),
        "sequence": pa.array([list(c) for c in sessions.calls], pa.list_(pa.int32())),
    }
    parse.write(pa.table(rows, schema=cloudtrail.SESSIONS), folder / "sessions.parquet")
    pq.write_table(pa.table({"text": sessions.names}), folder / "templates.parquet")


def pin(monkeypatch: pytest.MonkeyPatch, bodies: dict[str, bytes]) -> None:
    files = {name: (len(body), hashlib.sha256(body).hexdigest()) for name, body in bodies.items()}
    monkeypatch.setattr(attacks, "FILES", files)


def recorded(*calls: str, **changes: Any) -> bytes:
    events = []
    for i, call in enumerate(calls):
        service, name = call.split(":")
        events.append(
            {
                "eventID": f"id-{i}",
                "eventTime": f"2024-07-31T13:06:{i:02d}Z",
                "eventSource": f"{service}.amazonaws.com",
                "eventName": name,
                "sourceIPAddress": "192.0.2.9",
                "userIdentity": {"type": "IAMUser", "arn": "arn:aws:iam::1:user/christophe"},
            }
            | changes
        )
    return json.dumps(events).encode()


def test_techniques_follow_the_same_rules_as_sessions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    same_second = recorded("s3:ListBuckets", "iam:GetUser", "s3:ListBuckets", eventTime="2024-07-31T13:06:24Z")
    twice = recorded("iam:GetUser", "iam:GetUser", eventID="one")
    bodies = {"same-second": same_second, "twice": twice}
    pin(monkeypatch, bodies)
    for name, body in bodies.items():
        (tmp_path / f"{name}.json").write_bytes(body)
    assert attacks.techniques(tmp_path) == {
        "same-second": ["iam:GetUser", "s3:ListBuckets"],
        "twice": ["iam:GetUser"],
    }


def test_a_technique_with_only_service_events_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = recorded("s3:ListBuckets", userIdentity={"type": "AWSService"})
    pin(monkeypatch, {"a": body})
    (tmp_path / "a.json").write_bytes(body)
    with pytest.raises(AttackError, match="no usable calls"):
        attacks.techniques(tmp_path)


def test_download_asks_for_the_pinned_commit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = recorded("s3:ListBuckets")
    pin(monkeypatch, {"impact.a": body})
    asked = []

    def handler(request: httpx.Request) -> httpx.Response:
        asked.append(str(request.url))
        return httpx.Response(200, content=body)

    attacks.download(tmp_path, httpx.Client(transport=httpx.MockTransport(handler)))
    assert asked == [attacks.URL.format("impact.a")]
    assert attacks.COMMIT in asked[0]
    assert (tmp_path / "impact.a.json").read_bytes() == body


def test_periods_split_whole_days_in_order() -> None:
    parts = attacks.periods(toy())
    assert [len(np.unique(parts[p].day)) for p in ("train", "valid", "test")] == [30, 10, 10]
    assert parts["train"].day.max() < parts["valid"].day.min()
    assert parts["valid"].day.max() < parts["test"].day.min()
    with pytest.raises(AttackError, match="2 days are too few"):
        attacks.periods(toy(days=2))


def test_caught_shares_the_last_alerts_between_ties() -> None:
    background = np.array([9.0, 5.0, 5.0, 5.0, 5.0, 1.0])
    scores = np.array([9.0, 6.0, 5.0, 1.0])
    # Three alerts: one goes to the 9, two are left for the four 5s.
    assert attacks.caught(scores, background, 3).tolist() == [1.0, 1.0, 0.5, 0.0]
    for alerts in (0, 7):
        with pytest.raises(AttackError, match="alerts for 6 sessions"):
            attacks.caught(scores, background, alerts)


def test_an_unchanged_background_is_caught_at_exactly_the_budget() -> None:
    background = np.random.default_rng(1).integers(0, 5, 200).astype(np.float64)
    assert attacks.caught(background, background, 30).sum() == pytest.approx(30)


def test_insert_keeps_the_host_and_collapses_runs() -> None:
    assert attacks.insert((1, 2), (7, 8), 1) == (1, 7, 8, 2)
    assert attacks.insert((1, 2), (2, 8), 2) == (1, 2, 8)
    assert attacks.insert((1, 2), (7,), 0) == (7, 1, 2)


def test_a_fragment_is_calls_in_a_row() -> None:
    rng = np.random.default_rng(1)
    own = [(1,), (1, 2, 3, 4)]
    found = {attacks.fragment(own, 2, rng) for _ in range(50)}
    assert found == {(1, 2), (2, 3), (3, 4)}
    assert attacks.fragment(own, 99, rng) == (1, 2, 3, 4)


def test_what_each_detector_reacts_to() -> None:
    detectors = Detectors(attacks.periods(toy())["train"])
    usual, shuffled, rare, new = (4, 2, 3), (3, 2, 4), (4, 1, 3), (4, 99, 3)
    scores = detectors.score([WHOS[0]] * 4, [usual, shuffled, rare, new])
    assert scores[UNKNOWN].tolist() == [0, 0, 0, 1]
    assert scores[RAREST][0] == scores[RAREST][1] < scores[RAREST][2] < scores[RAREST][3]
    assert scores[PLANE][0] == pytest.approx(scores[PLANE][1], abs=1e-6)
    assert scores[ORDER][0] < scores[ORDER][1]  # only the n-gram sees order
    assert detectors.score(["a stranger"], [usual])[UNKNOWN].tolist() == [3]


def test_evaluate_end_to_end() -> None:
    found = attacks.evaluate(toy(), RECORDED, "valid", draws=20, rounds=200)
    assert (found["train_sessions"], found["sessions"], found["days"]) == (180, 60, 10)
    for who in found["identities"].values():
        assert who["quiet"] == ["quiet"]
        assert who["by_technique"]["loud"][UNKNOWN] == 1.0
        # A quiet attack makes no new call, so the lookup of never-made calls does no better than chance.
        quiet = who["groups"]["quiet"][UNKNOWN]
        assert quiet["caught"] == quiet["harmless"] == quiet["untouched"]
    assert found == attacks.evaluate(toy(), RECORDED, "valid", draws=20, rounds=200)
    assert "user/backup, quiet techniques (1), 20 sessions" in attacks.table(found)


def test_an_identity_must_be_in_both_periods() -> None:
    sessions = toy()
    gone = np.array(
        [w != WHOS[1] or d < np.datetime64("2020-01-31") for w, d in zip(sessions.who, sessions.day, strict=True)]
    )
    with pytest.raises(AttackError, match="expected one user/Level6"):
        attacks.evaluate(sessions.pick(gone), RECORDED, "valid", draws=1, rounds=2)


@pytest.mark.parametrize(
    ("lows", "met"), [([0.1, 0.2], True), ([0.1, -0.01], False), ([0.1, 0.0], False), ([], False), ([0.1, None], True)]
)
def test_the_success_rule_must_hold_for_every_identity(lows: list[float | None], met: bool) -> None:
    identities = {
        str(i): {"groups": {} if low is None else {"quiet": {"order_minus_lookup": {"interval_95": (low, 0.5)}}}}
        for i, low in enumerate(lows)
    }
    assert attacks.verdict({"identities": identities}) is met


def test_the_real_pins() -> None:
    assert len(attacks.FILES) == 36
    assert all(len(sha256) == 64 and 0 < size < 200_000 for size, sha256 in attacks.FILES.values())


def test_evaluate_command_scores_test_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(attacks, "DRAWS", 5)
    bodies = {name: recorded(*calls) for name, calls in RECORDED.items()}
    pin(monkeypatch, bodies)
    command = ["cloudtrail", "evaluate", "--raw", str(tmp_path), "--parsed", str(tmp_path), "--out", str(tmp_path)]
    assert main(command) == 2
    assert "run logad cloudtrail data" in capsys.readouterr().err
    write(tmp_path, toy())
    (tmp_path / "stratus").mkdir()
    for name, body in bodies.items():
        (tmp_path / "stratus" / f"{name}.json").write_bytes(body)
    assert main(command) == 0
    assert "Success rule met:" in capsys.readouterr().out
    saved = json.loads((tmp_path / "cloudtrail-valid.json").read_text(encoding="utf-8"))
    assert saved["run"]["data_sha256"] == cloudtrail.FLAWS.sha256
    assert saved["run"]["period"] == "valid"
    assert main([*command, "--period", "test"]) == 0
    before = (tmp_path / "cloudtrail-test.json").read_bytes()
    capsys.readouterr()
    assert main([*command, "--period", "test"]) == 2
    assert "test was already scored" in capsys.readouterr().err
    assert (tmp_path / "cloudtrail-test.json").read_bytes() == before


def test_evaluate_command_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    body = recorded("s3:ListBuckets")
    pin(monkeypatch, {"a": body})
    write(tmp_path, toy(days=2))
    (tmp_path / "stratus").mkdir()
    (tmp_path / "stratus" / "a.json").write_bytes(body[::-1])
    command = ["cloudtrail", "evaluate", "--raw", str(tmp_path), "--parsed", str(tmp_path), "--out"]
    assert main([*command, str(tmp_path)]) == 2
    assert "doesn't match the pinned hashes" in capsys.readouterr().err
    (tmp_path / "stratus" / "a.json").write_bytes(body)
    assert main([*command, str(tmp_path)]) == 2
    assert "too few to split" in capsys.readouterr().err
    write(tmp_path, toy())
    (tmp_path / "file").write_text("in the way")
    assert main([*command, str(tmp_path / "file")]) == 2
    assert "can't write" in capsys.readouterr().err
