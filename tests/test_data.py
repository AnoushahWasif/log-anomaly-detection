import hashlib
import io
import stat
import zipfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from logad import data
from logad.data import DataError, Pin, download, extract, hashes, verify

BLOB = bytes(range(256)) * 40  # 10,240 bytes
PIN = Pin(
    url="https://zenodo.org/records/1/files/test.zip?download=1",
    size=len(BLOB),
    md5=hashlib.md5(BLOB, usedforsecurity=False).hexdigest(),
    sha256=hashlib.sha256(BLOB).hexdigest(),
)


class Cut(httpx.SyncByteStream):
    """Sends the first `upto` bytes, then the connection drops."""

    def __init__(self, body: bytes, upto: int) -> None:
        self.body, self.upto = body, upto

    def __iter__(self) -> Iterator[bytes]:
        yield self.body[: self.upto]
        raise httpx.RemoteProtocolError("peer closed connection")


class Zenodo:
    def __init__(self, body: bytes = BLOB) -> None:
        self.body = body
        self.ranges: list[str | None] = []
        self.cut_at: list[int] = []  # one per request; the next request is served whole
        self.honour_range = True
        self.content_range: str | None = None
        self.status = 200

    def handler(self, request: httpx.Request) -> httpx.Response:
        asked = request.headers.get("Range")
        self.ranges.append(asked)
        if self.status != 200:
            return httpx.Response(self.status)
        start = int(asked.removeprefix("bytes=").rstrip("-")) if asked and self.honour_range else 0
        body = self.body[start:]
        headers = {}
        status = 200
        if start:
            status = 206
            headers["Content-Range"] = self.content_range or f"bytes {start}-{len(self.body) - 1}/{len(self.body)}"
        if self.cut_at:
            return httpx.Response(status, headers=headers, stream=Cut(body, self.cut_at.pop(0)))
        return httpx.Response(status, headers=headers, content=body)

    def client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def zenodo() -> Zenodo:
    return Zenodo()


def fetch(zenodo: Zenodo, dest: Path, sleeps: list[float] | None = None, attempts: int = 5) -> Path:
    waits = sleeps if sleeps is not None else []
    return download(dest, zenodo.client(), PIN, attempts=attempts, sleep=waits.append)


def test_download_verifies_and_renames(tmp_path: Path, zenodo: Zenodo) -> None:
    dest = fetch(zenodo, tmp_path / "raw" / "test.zip")
    assert dest.read_bytes() == BLOB
    assert not (tmp_path / "raw" / "test.zip.part").exists()
    assert zenodo.ranges == [None]


def test_a_dropped_connection_resumes_where_it_stopped(tmp_path: Path, zenodo: Zenodo) -> None:
    zenodo.cut_at = [4000]
    sleeps: list[float] = []
    dest = fetch(zenodo, tmp_path / "test.zip", sleeps)
    assert dest.read_bytes() == BLOB
    assert zenodo.ranges == [None, "bytes=4000-"]
    assert sleeps == [1.0]


def test_a_part_file_from_an_earlier_run_is_resumed(tmp_path: Path, zenodo: Zenodo) -> None:
    (tmp_path / "test.zip.part").write_bytes(BLOB[:7000])
    assert fetch(zenodo, tmp_path / "test.zip").read_bytes() == BLOB
    assert zenodo.ranges == ["bytes=7000-"]


def test_a_server_that_ignores_the_range_starts_over(tmp_path: Path, zenodo: Zenodo) -> None:
    (tmp_path / "test.zip.part").write_bytes(BLOB[:7000])
    zenodo.honour_range = False
    assert fetch(zenodo, tmp_path / "test.zip").read_bytes() == BLOB


def test_a_resume_from_the_wrong_place_is_refused(tmp_path: Path, zenodo: Zenodo) -> None:
    (tmp_path / "test.zip.part").write_bytes(BLOB[:7000])
    zenodo.content_range = f"bytes 0-{len(BLOB) - 1}/{len(BLOB)}"
    with pytest.raises(DataError, match="resumed from a different place"):
        fetch(zenodo, tmp_path / "test.zip")


def test_more_bytes_than_pinned_are_refused(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="more than the expected 10,240 bytes"):
        fetch(Zenodo(BLOB + b"extra"), tmp_path / "test.zip")


def test_a_wrong_file_of_the_right_size_is_refused_and_removed(tmp_path: Path) -> None:
    with pytest.raises(DataError, match="doesn't match the pinned hashes"):
        fetch(Zenodo(bytes(len(BLOB))), tmp_path / "test.zip")
    assert list(tmp_path.iterdir()) == []


def test_a_server_that_stops_early_without_an_error_is_asked_again(tmp_path: Path) -> None:
    short = Zenodo()
    answers = iter([BLOB[:5000], BLOB[5000:]])

    def handler(request: httpx.Request) -> httpx.Response:
        short.ranges.append(request.headers.get("Range"))
        chunk = next(answers)
        if request.headers.get("Range"):
            return httpx.Response(
                206, headers={"Content-Range": f"bytes 5000-{len(BLOB) - 1}/{len(BLOB)}"}, content=chunk
            )
        return httpx.Response(200, content=chunk)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert download(tmp_path / "test.zip", client, PIN, sleep=lambda _: None).read_bytes() == BLOB
    assert short.ranges == [None, "bytes=5000-"]


def test_giving_up_says_how_to_resume(tmp_path: Path, zenodo: Zenodo) -> None:
    zenodo.cut_at = [1000, 1000, 1000]
    sleeps: list[float] = []
    with pytest.raises(DataError, match=r"connection failed \(RemoteProtocolError\), 3 attempts. Run it again"):
        fetch(zenodo, tmp_path / "test.zip", sleeps, attempts=3)
    assert sleeps == [1.0, 2.0]
    assert (tmp_path / "test.zip.part").stat().st_size == 3000


@pytest.mark.parametrize("status", [302, 403, 404, 503])
def test_anything_but_the_file_is_an_error(tmp_path: Path, zenodo: Zenodo, status: int) -> None:
    zenodo.status = status
    with pytest.raises(DataError, match=f"Zenodo answered {status}"):
        fetch(zenodo, tmp_path / "test.zip")


def test_an_existing_good_file_is_checked_not_fetched(tmp_path: Path, zenodo: Zenodo) -> None:
    (tmp_path / "test.zip").write_bytes(BLOB)
    fetch(zenodo, tmp_path / "test.zip")
    assert zenodo.ranges == []


def test_an_existing_bad_file_is_reported_and_kept(tmp_path: Path, zenodo: Zenodo) -> None:
    (tmp_path / "test.zip").write_bytes(b"x" * 10)
    with pytest.raises(DataError, match="is 10 bytes, expected 10,240"):
        fetch(zenodo, tmp_path / "test.zip")
    assert (tmp_path / "test.zip").exists()
    assert zenodo.ranges == []


def test_the_real_client_refuses_redirects() -> None:
    with data.new_client() as client:
        assert client.follow_redirects is False
        assert client.headers["User-Agent"].startswith("log-anomaly-detection/")


def test_hashes_and_the_real_pin() -> None:
    assert data.Pin() == Pin(data.URL, 186_645_559, data.MD5, data.SHA256)
    assert data.URL.startswith("https://zenodo.org/")
    assert len(data.SHA256) == 64


def test_verify_reads_in_chunks(tmp_path: Path) -> None:
    big = tmp_path / "big"
    big.write_bytes(b"a" * (data.CHUNK * 2 + 5))
    assert hashes(big) == (
        hashlib.md5(b"a" * (data.CHUNK * 2 + 5), usedforsecurity=False).hexdigest(),
        hashlib.sha256(b"a" * (data.CHUNK * 2 + 5)).hexdigest(),
    )
    with pytest.raises(DataError, match="expected 1"):
        verify(big, Pin(size=1))


def make_zip(path: Path, entries: dict[str, bytes], method: int = zipfile.ZIP_DEFLATED) -> Path:
    with zipfile.ZipFile(path, "w", method) as z:
        for name, body in entries.items():
            z.writestr(name, body)
    return path


def test_extract_writes_every_file(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"HDFS.log": b"line\n" * 100, "preprocessed/labels.csv": b"BlockId,Label\n"})
    files = extract(archive, tmp_path / "out")
    assert sorted(p.relative_to((tmp_path / "out").resolve()).as_posix() for p in files) == [
        "HDFS.log",
        "preprocessed/labels.csv",
    ]
    assert (tmp_path / "out" / "HDFS.log").read_bytes() == b"line\n" * 100
    assert not list((tmp_path / "out").rglob("*.part"))


def test_extract_keeps_files_already_there_and_redoes_cut_ones(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"a.log": b"aaaa", "b.log": b"bbbb"})
    out = tmp_path / "out"
    extract(archive, out)
    (out / "a.log").write_bytes(b"AAAA")  # same size: kept as it is
    (out / "b.log").write_bytes(b"b")  # cut short: written again
    extract(archive, out)
    assert (out / "a.log").read_bytes() == b"AAAA"
    assert (out / "b.log").read_bytes() == b"bbbb"


def test_directory_entries_are_made(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("preprocessed/", b"")
        z.writestr("preprocessed/x.csv", b"x")
    assert len(extract(archive, tmp_path / "out")) == 1
    assert (tmp_path / "out" / "preprocessed").is_dir()


@pytest.mark.parametrize(
    "name",
    ["../evil.txt", "a/../../evil.txt", "/etc/evil", "C:/Windows/evil.txt", "..\\evil.txt", "c:evil.txt", "/"],
)
def test_unsafe_paths_stop_the_unzip_before_anything_is_written(tmp_path: Path, name: str) -> None:
    archive = make_zip(tmp_path / "a.zip", {"fine.log": b"ok", name: b"pwned"})
    with pytest.raises(DataError, match="unsafe path"):
        extract(archive, tmp_path / "out")
    assert not (tmp_path / "out").exists() or not any((tmp_path / "out").iterdir())
    assert not (tmp_path / "evil.txt").exists()


def test_a_link_entry_stops_the_unzip(tmp_path: Path) -> None:
    archive = tmp_path / "a.zip"
    with zipfile.ZipFile(archive, "w") as z:
        link = zipfile.ZipInfo("data.log")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        z.writestr(link, "/etc/passwd")
    with pytest.raises(DataError, match="holds a link"):
        extract(archive, tmp_path / "out")


def test_a_zip_bomb_is_refused_from_its_index(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"big.log": b"\0" * 100_000})
    assert archive.stat().st_size < 1_000
    with pytest.raises(DataError, match="would unpack to 100,000 bytes, over the 50,000 limit"):
        extract(archive, tmp_path / "out", max_total=50_000)
    assert not (tmp_path / "out" / "big.log").exists()


def test_a_corrupted_entry_is_caught_by_its_checksum(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"a.log": b"hello world, this is the log"}, zipfile.ZIP_STORED)
    raw = archive.read_bytes().replace(b"hello world", b"HELLO WORLD")
    archive.write_bytes(raw)
    with pytest.raises(DataError, match="not a readable zip"):
        extract(archive, tmp_path / "out")


def test_not_a_zip(tmp_path: Path) -> None:
    (tmp_path / "a.zip").write_bytes(b"<html>Zenodo is down</html>")
    with pytest.raises(DataError, match="not a readable zip"):
        extract(tmp_path / "a.zip", tmp_path / "out")


def test_zip_member_names_with_odd_bytes_are_shown_safely(tmp_path: Path) -> None:
    archive = make_zip(tmp_path / "a.zip", {"../\x1b[2Jx": b"x"})
    with pytest.raises(DataError) as caught:
        extract(archive, tmp_path / "out")
    assert "\x1b" not in str(caught.value)


def test_extract_reads_big_entries_in_chunks(tmp_path: Path) -> None:
    body = io.BytesIO(b"z" * (data.CHUNK * 2 + 1)).getvalue()
    archive = make_zip(tmp_path / "a.zip", {"z.log": body})
    extract(archive, tmp_path / "out")
    assert (tmp_path / "out" / "z.log").stat().st_size == len(body)


def test_a_complete_part_file_is_verified_without_asking_again(tmp_path: Path, zenodo: Zenodo) -> None:
    (tmp_path / "test.zip.part").write_bytes(BLOB)
    assert fetch(zenodo, tmp_path / "test.zip").read_bytes() == BLOB
    assert zenodo.ranges == []


def test_a_link_already_inside_the_target_cant_be_used_to_write_outside(tmp_path: Path) -> None:
    out, elsewhere = tmp_path / "out", tmp_path / "elsewhere"
    out.mkdir()
    elsewhere.mkdir()
    try:
        (out / "link").symlink_to(elsewhere, target_is_directory=True)
    except OSError:
        pytest.skip("this machine doesn't allow creating symlinks")
    archive = make_zip(tmp_path / "a.zip", {"link/planted.txt": b"x"})
    with pytest.raises(DataError, match="unsafe path"):
        extract(archive, out)
    assert not (elsewhere / "planted.txt").exists()


def test_a_pin_without_an_md5_still_checks_the_sha256(tmp_path: Path) -> None:
    pin = Pin(size=len(BLOB), md5=None, sha256=PIN.sha256, source="Summit Route")
    good, bad = tmp_path / "good.tar", tmp_path / "bad.tar"
    good.write_bytes(BLOB)
    bad.write_bytes(BLOB[::-1])
    verify(good, pin)
    with pytest.raises(DataError, match="doesn't match the pinned hashes"):
        verify(bad, pin)


def test_errors_name_the_source_they_came_from(tmp_path: Path, zenodo: Zenodo) -> None:
    zenodo.status = 503
    with pytest.raises(DataError, match="Summit Route answered 503"):
        download(tmp_path / "a.tar", zenodo.client(), Pin(size=1, source="Summit Route"))
