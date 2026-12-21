import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

from logad import store
from logad.store import StoreError


def test_arrays_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "m.npz"
    digest = store.save_arrays(path, {"a": np.arange(3), "b": np.eye(2)})
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    loaded = store.load_arrays(path, digest)
    assert loaded["a"].tolist() == [0, 1, 2]
    assert loaded["b"].tolist() == [[1, 0], [0, 1]]
    assert not path.with_name("m.npz.part").exists()


def test_objects_round_trip(tmp_path: Path) -> None:
    digest = store.save_object(tmp_path / "m.pkl", {"trees": [1, 2]})
    assert store.load_object(tmp_path / "m.pkl", digest) == {"trees": [1, 2]}


def test_changed_bytes_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "m.pkl"
    digest = store.save_object(path, [1, 2, 3])
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(StoreError, match="refusing to load"):
        store.load_object(path, digest)


def test_missing_file(tmp_path: Path) -> None:
    with pytest.raises(StoreError, match="missing"):
        store.load_arrays(tmp_path / "none.npz", "0" * 64)


@pytest.mark.parametrize("digest", ["", "abc", "A" * 64, "g" * 64, "0" * 63])
def test_a_malformed_hash_is_refused(tmp_path: Path, digest: str) -> None:
    store.save_object(tmp_path / "m.pkl", 1)
    with pytest.raises(StoreError, match="SHA-256 in lower-case hex"):
        store.load_object(tmp_path / "m.pkl", digest)


def test_an_array_file_holding_objects_never_unpickles(tmp_path: Path) -> None:
    # Even with the right hash, .npz is read with allow_pickle=False.
    buffer = io.BytesIO()
    np.savez(buffer, a=np.array([{"x": 1}], dtype=object))
    path = tmp_path / "m.npz"
    path.write_bytes(buffer.getvalue())
    with pytest.raises(ValueError, match="allow_pickle"):
        store.load_arrays(path, hashlib.sha256(buffer.getvalue()).hexdigest())
