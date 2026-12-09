from pathlib import Path

import cv2
import numpy as np

from service.session_resolve import normalize_session_id, resolve_session_prefix
from service.store import DirStore

BUCKET = "kanvis-chunks"


def _write_chunk(root: Path, session_prefix: str, chunk_id: str) -> None:
    base = root / BUCKET / session_prefix / chunk_id
    folder = base / "frames"
    folder.mkdir(parents=True)
    image = np.full((64, 64, 3), 40, np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    (folder / "000000.jpg").write_bytes(encoded.tobytes())
    poses = np.zeros((1, 17, 3), dtype=np.float32)
    np.save(base / "poses_full.npy", poses)


def test_normalize_session_id():
    assert normalize_session_id("A1A587BD-1341-4394-8D69-EFF74432CBA0") == "a1a587bd134143948d69eff74432cba0"


def test_resolve_nested_path(tmp_path: Path):
    sid = "f816bee88ac84ca5ac44701a280c43a2"
    full = (
        "sessions/cliente-demo/b1597c1f-6045-4d61-a147-75e1711aef1f"
        "/41dd1e65-c2bd-452b-a38e-1e4bddff78cd/" + sid
    )
    _write_chunk(tmp_path, full, "chunk_001")
    store = DirStore(tmp_path)
    assert resolve_session_prefix(store, BUCKET, sid) == full


def test_resolve_full_prefix_without_search(tmp_path: Path):
    full = "sessions/demo1"
    _write_chunk(tmp_path, full, "chunk_003")
    store = DirStore(tmp_path)
    assert resolve_session_prefix(store, BUCKET, full) == full