"""Save fitted models and load them back only if they are the exact bytes that were saved.

save() returns the file's SHA-256, and the caller records it in the git-tracked results file. load() takes
that hash and refuses any other bytes. A hash kept in a file next to the model would only catch accidents:
whoever can swap the model can swap that file too.

Array models use .npz loaded with allow_pickle=False, so even a matching file can't run code. Only a model
that can't be written as arrays (scikit-learn's isolation forest) is pickled, and the hash check is what
stands between that file and pickle.loads.
"""

import hashlib
import io
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt


class StoreError(ValueError):
    pass


def save_arrays(path: Path, arrays: dict[str, npt.NDArray[Any]]) -> str:
    buffer = io.BytesIO()
    np.savez(buffer, allow_pickle=False, **arrays)
    return _write(path, buffer.getvalue())


def load_arrays(path: Path, sha256: str) -> dict[str, npt.NDArray[Any]]:
    with np.load(io.BytesIO(_read(path, sha256)), allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


def save_object(path: Path, model: object) -> str:
    return _write(path, pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL))


def load_object(path: Path, sha256: str) -> object:
    return pickle.loads(_read(path, sha256))  # noqa: S301 - the bytes match the hash recorded when it was saved


def _write(path: Path, body: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(body)
    tmp.replace(path)
    return hashlib.sha256(body).hexdigest()


def _read(path: Path, sha256: str) -> bytes:
    if len(sha256) != 64 or not all(c in "0123456789abcdef" for c in sha256):
        raise StoreError(f"expected a SHA-256 in lower-case hex, not {sha256!r}")
    try:
        body = path.read_bytes()
    except FileNotFoundError as e:
        raise StoreError(f"{path} is missing; fit the model again") from e
    found = hashlib.sha256(body).hexdigest()
    if found != sha256:
        raise StoreError(f"{path} has SHA-256 {found}, not the recorded {sha256}; refusing to load it")
    return body
