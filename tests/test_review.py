"""logad cloudtrail score end to end on a made-up export, laid out as CloudTrail writes one to S3."""

import csv
import gzip
import json
from pathlib import Path
from typing import Any

import pytest

from logad import cloudtrail, review
from logad.cli import main
from logad.cloudtrail import CloudTrailError, Log, add, event, export, tables
from logad.models.ngram import Step
from logad.review import ReviewError

USER = "arn:aws:iam::111122223333:user/{}"
USUAL = ("sts:GetCallerIdentity", "s3:ListBuckets", "ec2:DescribeInstances")
QUIET = ("s3:ListBuckets", "sts:GetCallerIdentity", "ec2:DescribeInstances")  # only familiar calls, wrong order


def session(day: int, calls: tuple[str, ...] = USUAL, user: str = "deploy", address: str = "192.0.2.1") -> list[Any]:
    found = []
    for i, call in enumerate(calls):
        service, name = call.split(":", 1)
        found.append(
            {
                "eventID": f"{user}-{address}-{day}-{i}",
                "eventTime": f"2026-01-{day:02d}T10:{i:02d}:00Z",
                "eventSource": f"{service}.amazonaws.com",
                "eventName": name,
                "sourceIPAddress": address,
                "userIdentity": {"type": "IAMUser", "arn": USER.format(user)},
            }
        )
    return found


def write(path: Path, records: list[Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps({"Records": records}).encode()
    path.write_bytes(gzip.compress(body) if path.suffix == ".gz" else body)


def ranked(records: list[Any], recent: int | None = None) -> review.Ranked:
    log = Log()
    add(log, map(event, records), set())
    return review.rank(*tables(log), recent)


def usual(days: range) -> list[Any]:
    return [record for day in days for record in session(day)]


@pytest.fixture
def exported(tmp_path: Path) -> Path:
    """Ten days, two of them ranked: a file a day, half of them zipped, with the other files AWS writes."""
    logs = tmp_path / "export" / "AWSLogs" / "111122223333"
    for day in range(1, 11):
        name = f"CloudTrail/eu-west-1/2026/01/{day:02d}/log.json" + (".gz" if day % 2 else "")
        write(logs / name, session(day))
    write(logs / "CloudTrail/us-east-1/2026/01/10/log.json.gz", session(10, QUIET, address="198.51.100.7"))
    write(logs / "CloudTrail/us-east-1/2026/01/10/again.json.gz", session(10, QUIET, address="198.51.100.7"))
    digest = logs / "CloudTrail-Digest/us-east-1/digest.json.gz"
    digest.parent.mkdir(parents=True)
    digest.write_bytes(gzip.compress(b'{"digestStartTime": "x"}'))
    write(logs / "CloudTrail-Insight/us-east-1/insight.json.gz", [{"eventType": "AwsCloudTrailInsight"}])
    (logs / "notes.txt").write_text("not a log")
    return tmp_path / "export"


def test_score_command(exported: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "out" / "review.csv"
    assert main(["cloudtrail", "score", str(exported), "--out", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "36 events in 12 files; learned from 8 sessions on 8 days, ranked 3 on the 2 from 2026-01-09" in shown
    assert "3 repeated event ids, 0 events from AWS services, 0 unusable records, 2 digest or Insight files" in shown
    assert "a list to review" in shown
    assert "Calls nobody made" not in shown
    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0]) == review.COLUMNS
    assert [r["address"] for r in rows] == ["198.51.100.7", "192.0.2.1", "192.0.2.1"]
    assert (rows[0]["new_identity"], rows[0]["new_calls"]) == ("False", "0")
    assert float(rows[0]["score"]) > float(rows[1]["score"])
    assert (
        rows[0]["reason"]
        == "s3:ListBuckets at the start of the session (0 of 8 times in the same place in the older days)"
    )


def test_a_single_file_and_a_folder_read_the_same(tmp_path: Path) -> None:
    write(tmp_path / "all.json", usual(range(1, 4)))
    alone, together = export(tmp_path / "all.json"), export(tmp_path)
    assert alone == together
    assert alone[1:] == (1, 0)


def test_new_calls_and_identities_are_named(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    grab = ("sts:GetCallerIdentity", "iam:CreateAccessKey")
    records = usual(range(1, 6)) + session(6, grab, "visitor") + session(6, grab, "deploy")
    write(tmp_path / "log.json", records)
    assert main(["cloudtrail", "score", str(tmp_path), "--recent", "1", "--out", str(tmp_path / "o.csv")]) == 0
    assert "Calls nobody made in the older days: 1." in (shown := capsys.readouterr().out)
    assert "2  iam:CreateAccessKey\n" in shown
    rows = {row["identity"].rsplit("/")[-1]: row for row in ranked(records, 1).rows}
    assert (rows["visitor"]["new_identity"], rows["visitor"]["new_calls"]) == (True, 2)
    assert (rows["deploy"]["new_identity"], rows["deploy"]["new_calls"]) == (False, 1)
    assert rows["deploy"]["reason"] == (
        "iam:CreateAccessKey after sts:GetCallerIdentity: nobody made this call in the older days"
    )


def test_reasons_for_a_session_that_stops_early_and_one_after_an_unknown_call() -> None:
    early = ranked(usual(range(1, 6)) + session(6, USUAL[:2]), 1).rows[0]
    assert early["reason"] == (
        "the session ends after s3:ListBuckets (0 of 5 times in the same place in the older days)"
    )
    names = ["s3:ListBuckets", "x" * 200]
    step = Step(9.0, 0, 1, 3, 90, 0)
    assert review.reason(step, names, {0}) == (
        "s3:ListBuckets after " + "x" * 117 + "..., which nobody called in the older days"
    )


def test_the_newest_fifth_of_the_days_is_ranked_and_at_least_one() -> None:
    assert (ranked(usual(range(1, 3))).train_days, ranked(usual(range(1, 3))).days) == (1, 1)
    assert (ranked(usual(range(1, 21))).train_days, ranked(usual(range(1, 21))).days) == (16, 4)
    assert ranked(usual(range(1, 4)), 2).days == 2


def test_ties_stay_in_time_order() -> None:
    rows = ranked(usual(range(1, 11)), 5).rows
    assert [r["rank"] for r in rows] == [1, 2, 3, 4, 5]
    assert [r["first_call"][:10] for r in rows] == [f"2026-01-{day:02d}" for day in range(6, 11)]


def test_days_that_cannot_be_split() -> None:
    with pytest.raises(ReviewError, match="every call is on one day"):
        ranked(session(1))
    for recent in (0, -1, 3, 4):
        with pytest.raises(ReviewError, match=f"can't rank {recent} of 3 days"):
            ranked(usual(range(1, 4)), recent)


def test_hostile_text_is_safe_on_screen_and_in_a_spreadsheet(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    trick = session(6, ("s3:\x1b[2JListBuckets",), "x", address="=HYPERLINK(1)")
    write(tmp_path / "log.json", usual(range(1, 6)) + trick)
    out = tmp_path / "o.csv"
    assert main(["cloudtrail", "score", str(tmp_path / "log.json"), "--out", str(out)]) == 0
    shown = capsys.readouterr().out
    assert "\x1b" not in shown
    assert "s3:?[2JListBuckets" in shown
    with out.open(newline="", encoding="utf-8") as f:
        assert "'=HYPERLINK(1)" in {row["address"] for row in csv.DictReader(f)}


def test_problems_are_reported_without_writing(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = tmp_path / "o.csv"

    def fails(path: Path, *more: str) -> str:
        assert main(["cloudtrail", "score", str(path), "--out", str(out), *more]) == 2
        assert not out.exists()
        return capsys.readouterr().err

    assert "can't read" in fails(tmp_path / "gone.json")
    (tmp_path / "empty").mkdir()
    assert "no CloudTrail .json or .json.gz files" in fails(tmp_path / "empty")
    write(tmp_path / "logs/a.json", usual(range(1, 4)))
    assert "can't rank 9 of 3 days" in fails(tmp_path / "logs", "--recent", "9")
    (tmp_path / "logs/sub").mkdir()
    (tmp_path / "logs/sub/b.json").write_text('{"Events": []}')
    assert "sub/b.json is not a CloudTrail file" in fails(tmp_path / "logs")
    (tmp_path / "logs/sub/b.json").unlink()
    out.mkdir()
    assert main(["cloudtrail", "score", str(tmp_path / "logs"), "--out", str(out)]) == 2
    assert "can't write" in capsys.readouterr().err


def test_a_plain_file_has_the_size_limit_too(tmp_path: Path) -> None:
    with (tmp_path / "a.json").open("wb+") as stream:
        stream.write(b'{"Records": [' + b" " * 5000)
        stream.seek(0)
        with pytest.raises(CloudTrailError, match="more than the 2,000 byte limit"):
            list(cloudtrail.records("a.json", stream, max_file=2000))
