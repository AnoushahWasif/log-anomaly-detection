import gzip
import io
import json
import tarfile
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pytest

from logad import attacks, cloudtrail, data
from logad.cli import main
from logad.cloudtrail import CloudTrailError, Log, add, archive, event, mixed_seconds, records, tables

USER = "arn:aws:iam::111122223333:user/backup"
ROLE = "arn:aws:iam::111122223333:role/flaws"
NAME = "flaws_cloudtrail_logs/flaws_cloudtrail{:02d}.json.gz"


def record(number: int, call: str = "s3:ListBuckets", when: str = "2020-01-01T10:00:00Z", **changes: Any) -> Any:
    service, name = call.split(":")
    return {
        "eventID": f"id-{number}",
        "eventTime": when,
        "eventSource": f"{service}.amazonaws.com",
        "eventName": name,
        "sourceIPAddress": "192.0.2.1",
        "userIdentity": {"type": "IAMUser", "arn": USER},
    } | changes


def packed(body: Any) -> bytes:
    return gzip.compress(body if isinstance(body, bytes) else json.dumps(body).encode())


def read(body: Any) -> list[Any]:
    return list(records("a.json.gz", io.BytesIO(packed(body))))


def logged(*found: Any) -> Log:
    log = Log()
    add(log, map(event, found), set())
    return log


def write_tar(path: Path, files: dict[str, bytes], link: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w") as tar:
        folder = tarfile.TarInfo("flaws_cloudtrail_logs")
        folder.type = tarfile.DIRTYPE
        tar.addfile(folder)
        for name, body in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
        if link:
            info = tarfile.TarInfo(link)
            info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
            tar.addfile(info)
    return path


# Reading


def test_records_are_read_across_chunk_edges(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [record(i, note='é } ] " \\') for i in range(20)]
    for size in (40, 41, 97):  # edges fall inside keys, strings and multi-byte characters
        monkeypatch.setattr(cloudtrail, "CHUNK", size)
        body = json.dumps({"Records": found}, ensure_ascii=False).encode()
        assert read(body) == found


def test_an_empty_file_of_records_is_fine() -> None:
    assert read({"Records": []}) == []
    assert read(b'\n{ "Records" : [ ] }\n') == []


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (b"", "not a CloudTrail file"),
        (b"<html>", "not a CloudTrail file"),
        (b'{"digestStartTime": "x"}', "not a CloudTrail file"),
        (b'{"Records": [{"a": 1}', "ends in the middle"),
        (b'{"Records": [{"a": 1}]', "ends in the middle"),
        (b'{"Records": [{"a": ', "ends in the middle"),
        (b'{"Records": [{"a": oops}]}', "ends in the middle"),
        (b'{"Records": [1, 2]}', "isn't a record"),
        (b'{"Records": [{"a": ' + b"[" * 200_000 + b"]" * 200_000 + b"}]}", "nested too deeply"),
    ],
)
def test_a_damaged_file_stops_the_read(body: bytes, message: str) -> None:
    with pytest.raises(CloudTrailError, match=message):
        read(body)


def test_oversized_and_broken_records_are_refused_without_reading_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cloudtrail, "MAX_RECORD", 500)
    monkeypatch.setattr(cloudtrail, "CHUNK", 100)
    for body in (
        {"Records": [{"a": "x" * 600}]},
        b'{"Records": [{"a": oops ' + b"x" * 5000,
    ):
        with pytest.raises(CloudTrailError, match="over 500 characters"):
            read(body)
    with pytest.raises(CloudTrailError, match="goes on after its last record"):
        read(b'{"Records": []' + b" " * 5000 + b"}")


def test_a_large_record_inside_one_chunk_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cloudtrail, "MAX_RECORD", 500)
    with pytest.raises(CloudTrailError, match="over 500 characters"):
        read({"Records": [{"a": "x" * 600}]})


def test_a_gzip_bomb_stops_at_the_limit() -> None:
    body = packed(b'{"Records": [' + b" " * 5_000_000)
    with pytest.raises(CloudTrailError, match="more than the 2,000,000 byte limit"):
        list(records("a.json.gz", io.BytesIO(body), max_file=2_000_000))


@pytest.mark.parametrize("body", [b"plain text", packed({"Records": [record(1)]})[:-12]])
def test_a_broken_gzip_is_refused(body: bytes) -> None:
    with pytest.raises(CloudTrailError, match="not a complete gzip"):
        list(records("a.json.gz", io.BytesIO(body)))


# One event


@pytest.mark.parametrize(
    ("identity", "who"),
    [
        ({"type": "IAMUser", "arn": USER, "userName": "backup"}, USER),
        ({"type": "IAMUser", "userName": "HIDDEN_DUE_TO_SECURITY_REASONS"}, "IAMUser:HIDDEN_DUE_TO_SECURITY_REASONS"),
        ({"type": "Root", "arn": "arn:aws:iam::111122223333:root"}, "arn:aws:iam::111122223333:root"),
        ({"type": "AssumedRole", "arn": "x/s", "sessionContext": {"sessionIssuer": {"arn": ROLE}}}, ROLE),
        (
            {"type": "AssumedRole", "arn": "arn:aws:sts::111122223333:assumed-role/flaws/i-0abc"},
            "arn:aws:sts::111122223333:assumed-role/flaws",
        ),
        ({"type": "AWSAccount", "accountId": "444455556666", "principalId": "AIDA:me"}, "AWSAccount:444455556666"),
        ({"type": "AssumedRole", "sessionContext": "odd", "principalId": "AROA"}, "AssumedRole:AROA"),
    ],
)
def test_who_made_the_call(identity: dict[str, Any], who: str) -> None:
    found = event(record(1, userIdentity=identity))
    assert found is not None
    assert found.who == who


def test_two_session_names_of_a_role_are_one_identity() -> None:
    whos = {
        found.who
        for name in ("i-0abc", "evil")
        if (found := event(record(1, userIdentity={"type": "AssumedRole", "arn": f"arn:x:assumed-role/flaws/{name}"})))
    }
    assert len(whos) == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"eventID": None},
        {"eventID": 7},
        {"eventName": ""},
        {"eventSource": ["s3"]},
        {"sourceIPAddress": None},
        {"eventTime": None},
        {"eventTime": "2020-01-01 10:00:00"},
        {"eventTime": "2020-13-01T10:00:00Z"},
        {"userIdentity": None},
        {"userIdentity": "root"},
        {"userIdentity": {}},
        {"userIdentity": {"type": "IAMUser"}},
    ],
)
def test_a_record_missing_what_a_session_needs_is_unusable(changes: dict[str, Any]) -> None:
    assert event(record(1, **changes)) is None


# Sessions


def test_repeats_service_events_and_unusable_records_are_counted() -> None:
    service = {"type": "AWSService", "invokedBy": "ec2.amazonaws.com"}
    denied = record(1, errorCode="AccessDenied")
    log = logged(denied, denied, record(2, userIdentity=service), record(3, eventTime="soon"), record(4))
    assert (log.records, log.repeats, log.service, log.unusable, log.failed) == (5, 1, 1, 1, 2)
    assert len(log.time) == 2


def test_a_session_is_one_identity_one_address_one_day() -> None:
    root = {"type": "Root", "arn": "arn:aws:iam::111122223333:root"}
    log = logged(
        record(1, when="2020-01-01T23:59:59Z"),
        record(2, when="2020-01-02T00:00:00Z"),
        record(3, when="2020-01-01T12:00:00Z", sourceIPAddress="192.0.2.2"),
        record(4, when="2020-01-01T11:00:00Z", userIdentity=root),
        record(5, when="2020-01-01T13:00:00Z"),
    )
    rows = tables(log)[0].to_pylist()
    assert [(r["who"], r["address"][-1], r["day"], r["first"], r["events"]) for r in rows] == [
        (root["arn"], "1", date(2020, 1, 1), datetime(2020, 1, 1, 11), 1),
        (USER, "2", date(2020, 1, 1), datetime(2020, 1, 1, 12), 1),
        (USER, "1", date(2020, 1, 1), datetime(2020, 1, 1, 13), 2),
        (USER, "1", date(2020, 1, 2), datetime(2020, 1, 2, 0), 1),
    ]


def test_order_inside_a_second_is_by_name_and_runs_collapse() -> None:
    second = [record(1, "s3:ListBuckets"), record(2, "iam:GetUser"), record(3, "s3:ListBuckets")]
    later = [record(i, "s3:ListBuckets", "2020-01-01T10:00:01Z") for i in (4, 5)]
    last = record(6, "iam:GetUser", "2020-01-01T10:00:02Z")
    expected = None
    for found in ([*second, *later, last], [last, *later, *reversed(second)]):  # file order changes nothing
        sessions, calls = tables(logged(*found))
        names = calls.column("text").to_pylist()
        assert names == ["iam:GetUser", "s3:ListBuckets"]
        assert calls.column("lines").to_pylist() == [2, 4]
        row = sessions.to_pylist()[0]
        assert row["events"] == 6
        assert [names[i] for i in row["sequence"]] == ["iam:GetUser", "s3:ListBuckets", "iam:GetUser"]
        expected = expected or sessions
        assert sessions.equals(expected)


def test_the_same_call_in_the_next_session_is_not_collapsed_away() -> None:
    log = logged(record(1), record(2, sourceIPAddress="192.0.2.2"))
    assert tables(log)[0].column("sequence").to_pylist() == [[0], [0]]


def test_mixed_seconds() -> None:
    log = logged(
        record(1, "s3:ListBuckets"),
        record(2, "iam:GetUser"),
        record(3, "iam:GetUser", sourceIPAddress="192.0.2.2"),
        record(4, "iam:GetUser", "2020-01-01T10:00:05Z"),
        record(5, "iam:GetUser", "2020-01-01T10:00:05Z"),
    )
    assert mixed_seconds(log) == pytest.approx(2 / 5)


def test_no_usable_calls() -> None:
    with pytest.raises(CloudTrailError, match="no usable calls in 1 records"):
        tables(logged(record(1, eventTime=None)))


# The archive and the commands


def test_a_repeat_in_another_file_is_dropped(tmp_path: Path) -> None:
    files = {
        NAME.format(1): packed({"Records": [record(1, "iam:GetUser"), record(2)]}),
        NAME.format(0): packed({"Records": [record(1)]}),
    }
    log = archive(write_tar(tmp_path / "a.tar", files), workers=2)
    assert (log.records, log.repeats) == (3, 1)
    assert list(log.calls) == ["s3:ListBuckets"]  # file 00 is read first, wherever it sits in the tar


def test_an_archive_with_anything_unexpected_is_refused(tmp_path: Path) -> None:
    good = {NAME.format(0): packed({"Records": [record(1)]})}
    for number, tar in enumerate(
        [
            write_tar(tmp_path / "path.tar", good | {"../evil.json.gz": b""}),
            write_tar(tmp_path / "link.tar", good, link=NAME.format(1)),
        ]
    ):
        with pytest.raises(CloudTrailError, match="something unexpected"):
            archive(tar, workers=number + 1)


def test_not_a_tar(tmp_path: Path) -> None:
    (tmp_path / "a.tar").write_bytes(b"<html>gone</html>")
    with pytest.raises(CloudTrailError, match="not a readable tar"):
        archive(tmp_path / "a.tar")


def pin(monkeypatch: pytest.MonkeyPatch, path: Path) -> None:
    sha256 = data.hashes(path)[1]
    fake = data.Pin("https://example.test/a.tar", path.stat().st_size, None, sha256, "Summit Route")
    monkeypatch.setattr(cloudtrail, "FLAWS", fake)


def test_parse_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    found = [record(1), record(1), record(2, "iam:GetUser", errorCode="AccessDenied")]
    pin(monkeypatch, write_tar(tmp_path / cloudtrail.ARCHIVE, {NAME.format(0): packed({"Records": found})}))
    command = ["cloudtrail", "parse", "--raw", str(tmp_path), "--out"]
    assert main([*command, str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "3 events -> 2 calls, 2 distinct, by 1 identities in 1 sessions" in out
    assert "1 repeated event ids, 0 events from AWS services, 0 unusable records" in out
    assert "33.3% of events are failed calls; 100.0% of calls share" in out
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["sessions.parquet", "templates.parquet"]
    (tmp_path / "file").write_text("in the way")
    assert main([*command, str(tmp_path / "file")]) == 2
    assert "can't write under" in capsys.readouterr().err


def test_parse_command_refuses_a_missing_changed_or_damaged_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    command = ["cloudtrail", "parse", "--raw", str(tmp_path), "--out", str(tmp_path / "out")]
    assert main(command) == 2
    assert "run logad cloudtrail data first" in capsys.readouterr().err
    path = write_tar(tmp_path / cloudtrail.ARCHIVE, {NAME.format(0): b"not gzip"})
    assert main(command) == 2
    assert "bytes, expected 251,688,960" in capsys.readouterr().err
    pin(monkeypatch, path)
    assert main(command) == 2
    assert "not a complete gzip file" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_data_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    asked = []

    def fake(dest: Path, client: object, wanted: data.Pin) -> Path:
        asked.append(wanted)
        return dest

    monkeypatch.setattr(data, "download", fake)
    monkeypatch.setattr(attacks, "FILES", {})
    assert main(["cloudtrail", "data", "--raw", str(tmp_path)]) == 0
    assert asked == [cloudtrail.FLAWS]
    assert (
        capsys.readouterr().out
        == f"{tmp_path / cloudtrail.ARCHIVE} and 0 recorded attacks in {tmp_path / 'stratus'} verified (SHA-256)\n"
    )


@pytest.mark.parametrize(
    ("problem", "message"),
    [(data.DataError("Summit Route answered 503"), "answered 503"), (OSError(28, "No space left"), "can't write")],
)
def test_data_command_failures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    problem: Exception,
    message: str,
) -> None:
    def refuse(*_: object) -> Path:
        raise problem

    monkeypatch.setattr(data, "download", refuse)
    assert main(["cloudtrail", "data", "--raw", str(tmp_path)]) == 2
    assert message in capsys.readouterr().err
