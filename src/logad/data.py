"""Get Loghub HDFS_v1: a pinned download, two hash checks, and an unzip that can't write outside its folder.

The zip comes from the internet, so it's treated as untrusted (ARCHITECTURE, threat model): nothing is
unzipped until both hashes match, and every entry is checked before any is written.
"""

import hashlib
import stat
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path, PurePosixPath

import httpx

URL = "https://zenodo.org/records/8196385/files/HDFS_v1.zip?download=1"
SIZE = 186_645_559
MD5 = "76a24b4d9a6164d543fb275f89773260"  # published by Zenodo
SHA256 = "04f919f2185821f23f045dca611a7586429bdabc601bd7b43f30005f8e289b01"  # ours, 20 Dec 2026
# The real archive unpacks to 1,828,043,147 bytes. A little headroom, and a zip bomb still can't fill the disk.
MAX_UNZIPPED = 2 * 1024**3
RAW = Path("data/raw")
CHUNK = 1024 * 1024


class DataError(Exception):
    """The data can't be fetched or trusted. The message is safe to show."""


@dataclass(frozen=True)
class Pin:
    url: str = URL
    size: int = SIZE
    md5: str | None = MD5  # None when the publisher gives none
    sha256: str = SHA256
    source: str = "Zenodo"


def new_client() -> httpx.Client:
    # Both sources serve the file directly; a redirect would be a different file from somewhere else.
    return httpx.Client(
        timeout=httpx.Timeout(60.0, connect=10.0),
        follow_redirects=False,
        headers={"User-Agent": f"log-anomaly-detection/{version('log-anomaly-detection')}"},
    )


def hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)  # only to compare with Zenodo's published value
    sha256 = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            md5.update(chunk)
            sha256.update(chunk)
    return md5.hexdigest(), sha256.hexdigest()


def verify(path: Path, pin: Pin) -> None:
    size = path.stat().st_size
    if size != pin.size:
        raise DataError(f"{path.name} is {size:,} bytes, expected {pin.size:,}")
    md5, sha256 = hashes(path)
    if sha256 != pin.sha256 or pin.md5 not in (None, md5):
        raise DataError(f"{path.name} doesn't match the pinned hashes; delete it and download again")


def download(
    dest: Path,
    client: httpx.Client,
    pin: Pin = Pin(),
    attempts: int = 5,
    sleep: Callable[[float], None] = time.sleep,
) -> Path:
    """The verified zip at dest, downloading or resuming only what's missing."""
    if dest.exists():
        verify(dest, pin)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    problem = "no attempt made"
    for attempt in range(attempts):
        have = part.stat().st_size if part.exists() else 0
        if have >= pin.size:
            break
        try:
            _fetch(client, pin, part, have)
        except httpx.TransportError as e:
            problem = f"the connection failed ({type(e).__name__})"
        else:
            if part.stat().st_size >= pin.size:
                break
            problem = f"{pin.source} closed the connection early"
        if attempt < attempts - 1:
            sleep(min(2.0**attempt, 30.0))
    else:
        raise DataError(f"Download stopped: {problem}, {attempts} attempts. Run it again to resume.")
    try:
        verify(part, pin)
    except DataError:
        part.unlink()  # or every later run would find a "complete" bad file and stop here again
        raise
    part.replace(dest)
    return dest


def _fetch(client: httpx.Client, pin: Pin, part: Path, have: int) -> None:
    headers = {"Range": f"bytes={have}-"} if have else {}
    with client.stream("GET", pin.url, headers=headers) as response:
        if response.status_code == 206 and have:
            expected = f"bytes {have}-{pin.size - 1}/{pin.size}"
            if response.headers.get("Content-Range") != expected:
                raise DataError(f"{pin.source} resumed from a different place than asked; delete the .part file")
            mode = "ab"
        elif response.status_code == 200:
            mode, have = "wb", 0  # a full answer: start over
        else:
            raise DataError(f"{pin.source} answered {response.status_code}")
        with part.open(mode) as f:
            # As they arrive: a chunk size makes httpx hold up to that much back, lost if the connection drops.
            for chunk in response.iter_bytes():
                have += len(chunk)
                if have > pin.size:
                    raise DataError(f"{pin.source} sent more than the expected {pin.size:,} bytes")
                f.write(chunk)


def extract(archive: Path, target: Path, max_total: int = MAX_UNZIPPED) -> list[Path]:
    """Unzip into target after checking every entry. Already-extracted files of the right size are kept."""
    try:
        with zipfile.ZipFile(archive) as z:
            infos = z.infolist()
            root = target.resolve()
            planned = [(info, _destination(info, root)) for info in infos]
            total = sum(info.file_size for info in infos)
            if total > max_total:
                raise DataError(f"The zip would unpack to {total:,} bytes, over the {max_total:,} limit")
            files = []
            for info, out in planned:
                if info.is_dir():
                    out.mkdir(parents=True, exist_ok=True)
                    continue
                files.append(out)
                if out.is_file() and out.stat().st_size == info.file_size:
                    continue
                out.parent.mkdir(parents=True, exist_ok=True)
                tmp = out.with_name(out.name + ".part")
                # zipfile stops at each entry's declared size and checks its CRC, so the
                # total above holds even if an entry's compressed data says otherwise.
                with z.open(info) as src, tmp.open("wb") as dst:
                    while chunk := src.read(CHUNK):
                        dst.write(chunk)
                tmp.replace(out)
            return files
    except zipfile.BadZipFile as e:
        raise DataError(f"{archive.name} is not a readable zip: {e}") from None


def _destination(info: zipfile.ZipInfo, root: Path) -> Path:
    name = info.filename
    if stat.S_ISLNK(info.external_attr >> 16):
        raise DataError(f"The zip holds a link ({name!r:.80}); refusing to unzip")
    parts = PurePosixPath(name.replace("\\", "/"))
    if parts.is_absolute() or ".." in parts.parts or ":" in name or not name.strip("/"):
        raise DataError(f"The zip holds an unsafe path ({name!r:.80}); refusing to unzip")
    out = (root / parts).resolve()
    if not out.is_relative_to(root):
        raise DataError(f"The zip holds an unsafe path ({name!r:.80}); refusing to unzip")
    return out
