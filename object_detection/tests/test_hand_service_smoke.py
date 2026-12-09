"""Smoke: gRPC + directory store, no MinIO server and no GPU."""
from __future__ import annotations

import json
import sys
from concurrent import futures
from pathlib import Path

import cv2
import grpc
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent
for p in (ROOT, REPO / "har", REPO / "har_frames"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from service import kanvis_hand_pb2 as pb
from service import kanvis_hand_pb2_grpc as pb_grpc
from service.server import HandInferenceServicer
from service.store import DirStore

BUCKET = "pilot"
PREFIX = "sessions/demo1"


def _write_chunk(root: Path, chunk_id: str, *, frames: int = 14, fps: float = 6.0) -> None:
    base = root / BUCKET / PREFIX / chunk_id
    folder = base / "frames"
    folder.mkdir(parents=True)
    image = np.full((180, 320, 3), 40, np.uint8)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    skeleton = np.array(
        [
            [0.42, 0.35],
            [0.58, 0.35],
            [0.40, 0.48],
            [0.60, 0.48],
            [0.38, 0.62],
            [0.62, 0.62],
            [0.46, 0.62],
            [0.54, 0.62],
        ],
        dtype=np.float64,
    )
    poses = np.zeros((frames, 8, 3), dtype=np.float64)
    meta_frames = []
    blob = encoded.tobytes()
    for i in range(frames):
        name = f"f_{i:03d}.jpg"
        (folder / name).write_bytes(blob)
        poses[i, :, :2] = skeleton
        poses[i, :, 2] = 0.95
        meta_frames.append(
            {
                "file": name,
                "order": i,
                "source_index": i,
                "clip_time_seconds": round(i / fps, 4),
            }
        )
    np.save(base / "poses_full.npy", poses)
    (base / "frames_meta.json").write_text(
        json.dumps(
            {
                "export_fps": fps,
                "process_fps": 12.0,
                "video_fps": 12.0,
                "frames": meta_frames,
            }
        ),
        encoding="utf-8",
    )
    (base / "meta.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def stub(tmp_path: Path):
    _write_chunk(tmp_path, "chunk_003")
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=2))
    pb_grpc.add_HandInferenceServicer_to_server(
        HandInferenceServicer(DirStore(tmp_path)), server
    )
    port = server.add_insecure_port("127.0.0.1:0")
    server.start()
    channel = grpc.insecure_channel(f"127.0.0.1:{port}")
    try:
        yield pb_grpc.HandInferenceStub(channel)
    finally:
        channel.close()
        server.stop(grace=0)


def test_har_v3_returns_json(stub):
    reply = stub.RunHarV3(
        pb.ChunkRequest(bucket=BUCKET, session_prefix=PREFIX, chunk_id="chunk_003")
    )
    body = json.loads(reply.json)
    assert reply.exit_code == 0
    assert body["chunk_id"] == "chunk_003"
    assert "har_v3" in body
    assert "exit_code" not in body


def test_theft_filter_returns_json_without_gpu(stub):
    reply = stub.RunTheftFilter(
        pb.TheftFilterRequest(
            bucket=BUCKET,
            session_prefix=PREFIX,
            chunk_id="chunk_003",
            next_chunk_status="session_ended",
        )
    )
    body = json.loads(reply.json)
    assert reply.exit_code == 0
    assert body["filter"] == "theft_candidate_hoi_har_v3"
    assert body["chunk_id"] == "chunk_003"
    assert body["verdict"] in {"false_positive", "tentative_theft", "indeterminate"}
    assert "exit_code" not in body
    assert body["export_fps"] == 6.0


def test_missing_chunk_is_exit_10(stub):
    reply = stub.RunHarV3(
        pb.ChunkRequest(bucket=BUCKET, session_prefix=PREFIX, chunk_id="chunk_009")
    )
    body = json.loads(reply.json)
    assert reply.exit_code == 10
    assert body["error"]["code"] == "input_invalid"
    assert body["error"]["retryable"] is False


def test_bad_chunk_id_is_invalid_argument(stub):
    with pytest.raises(grpc.RpcError) as caught:
        stub.RunHarV3(
            pb.ChunkRequest(bucket=BUCKET, session_prefix=PREFIX, chunk_id="../chunk_003")
        )
    assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
