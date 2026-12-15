from pathlib import Path

import numpy as np
import pytest

from handobj.io.chunk_resolve import (
    chunk_ids_from_object_keys,
    is_span_chunk_id,
    list_logical_chunk_ids,
    logical_chunk_id_from_dirname,
    minio_storage_chunk_prefix,
    resolve_chunk_dir,
    sequence_chunk_ids,
    span_chunk_id,
)
from service.store import DirStore
from service.materialize import next_chunk_name, validate_chunk_id
from handobj.io.session_loader import discover_chunks


def _stub_chunk(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    (path / "frames").mkdir()
    np.save(path / "poses_full.npy", np.zeros((2, 8, 2)))


def test_prefers_fixed_when_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KANVIS_PREFER_ORIGINAL", raising=False)
    base = tmp_path / "chunk_001"
    fixed = tmp_path / "chunk_001_fixed"
    _stub_chunk(base)
    _stub_chunk(fixed)
    assert resolve_chunk_dir(tmp_path, "chunk_001") == fixed
    monkeypatch.setenv("KANVIS_PREFER_ORIGINAL", "1")
    assert resolve_chunk_dir(tmp_path, "chunk_001") == base


def test_logical_ids_exclude_duplicate(tmp_path: Path):
    _stub_chunk(tmp_path / "chunk_001")
    _stub_chunk(tmp_path / "chunk_001_fixed")
    _stub_chunk(tmp_path / "chunk_002")
    assert list_logical_chunk_ids(tmp_path) == ["chunk_001", "chunk_002"]


def test_only_fixed_lists_logical(tmp_path: Path):
    _stub_chunk(tmp_path / "chunk_003_fixed")
    assert list_logical_chunk_ids(tmp_path) == ["chunk_003"]
    assert logical_chunk_id_from_dirname("chunk_003_fixed") == "chunk_003"


def test_missing_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        resolve_chunk_dir(tmp_path, "chunk_099")


def test_only_chunk_filter_matches_fixed_dir(tmp_path: Path):
    fixed = tmp_path / "chunk_001_fixed"
    _stub_chunk(fixed)
    paths = discover_chunks(tmp_path)
    assert paths == [fixed]
    logical = [logical_chunk_id_from_dirname(p.name) for p in paths]
    assert logical == ["chunk_001"]
    filtered = [
        p
        for p in paths
        if (logical_chunk_id_from_dirname(p.name) or p.name) == "chunk_001"
    ]
    assert filtered == [fixed]


def test_span_chunk_is_logical_and_prefers_fixed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KANVIS_PREFER_ORIGINAL", raising=False)
    _stub_chunk(tmp_path / "chunk_001")
    _stub_chunk(tmp_path / "chunk_001_002")
    _stub_chunk(tmp_path / "chunk_001_002_fixed")
    _stub_chunk(tmp_path / "chunk_002")
    assert logical_chunk_id_from_dirname("chunk_001_002_fixed") == "chunk_001_002"
    assert is_span_chunk_id("chunk_001_002")
    assert not is_span_chunk_id("chunk_001")
    assert span_chunk_id("chunk_001", "chunk_002") == "chunk_001_002"
    assert list_logical_chunk_ids(tmp_path) == ["chunk_001", "chunk_001_002", "chunk_002"]
    assert resolve_chunk_dir(tmp_path, "chunk_001_002") == tmp_path / "chunk_001_002_fixed"
    monkeypatch.setenv("KANVIS_PREFER_ORIGINAL", "1")
    assert resolve_chunk_dir(tmp_path, "chunk_001_002") == tmp_path / "chunk_001_002"
    assert sequence_chunk_ids(list_logical_chunk_ids(tmp_path)) == ["chunk_001", "chunk_002"]


def test_object_keys_collapse_span_fixed():
    keys = [
        "sessions/s/chunk_001/poses_full.npy",
        "sessions/s/chunk_001_002_fixed/frames/frame_000.jpg",
        "sessions/s/chunk_002_fixed/poses_full.npy",
    ]
    assert chunk_ids_from_object_keys(keys, "sessions/s") == [
        "chunk_001",
        "chunk_001_002",
        "chunk_002",
    ]


def test_minio_span_prefers_fixed_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("KANVIS_PREFER_ORIGINAL", raising=False)
    bucket = "kanvis-chunks"
    prefix = "sessions/demo"
    for name in ("chunk_001_002", "chunk_001_002_fixed"):
        frames = tmp_path / bucket / prefix / name / "frames"
        frames.mkdir(parents=True)
        (frames / "frame_000.jpg").write_bytes(b"jpg")
        (tmp_path / bucket / prefix / name / "poses_full.npy").write_bytes(b"npy")
    store = DirStore(tmp_path)
    assert (
        minio_storage_chunk_prefix(prefix, "chunk_001_002", store=store, bucket=bucket)
        == "chunk_001_002_fixed"
    )


def test_validate_span_chunk_id():
    assert validate_chunk_id("chunk_001_002") == "chunk_001_002"
    assert next_chunk_name("chunk_001") == "chunk_002"
    with pytest.raises(Exception):
        next_chunk_name("chunk_001_002")