"""gRPC filtro en carpeta de solape con pose_frame_link_v1 (misma ruta que el visor)."""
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
PREFIX = "sessions/span1"


def _write_overlap_chunk(root: Path) -> None:
    chunk_id = "chunk_001_002"
    base = root / BUCKET / PREFIX / chunk_id
    frames = base / "frames"
    frames.mkdir(parents=True)
    blob = cv2.imencode(".jpg", np.zeros((72, 128, 3), np.uint8))[1].tobytes()
    poses = np.zeros((10, 8, 2), dtype=np.float32)
    meta = []
    link_frames = []
    for i in range(2):
        fname = f"frame_{i:03d}.jpg"
        (frames / fname).write_bytes(blob)
        poses[i * 4, 0, 0] = 0.5 + i * 0.01
        poses[i * 4, 0, 1] = 0.4
        meta.append(
            {
                "file": fname,
                "order": i,
                "source_index": i * 4,
                "clip_time_seconds": float(i),
            }
        )
        link_frames.append(
            {
                "file": fname,
                "poses_full_row_index": i * 4,
                "jpeg_width": 128,
                "jpeg_height": 72,
                "keypoints_px": [[64.0 + i, 28.0]] + [[np.nan, np.nan]] * 7,
                "pose_usable": True,
            }
        )
    np.save(base / "poses_full.npy", poses)
    (base / "frames_meta.json").write_text(
        json.dumps({"export_fps": 6.0, "frames": meta}),
        encoding="utf-8",
    )
    (base / "pose_frame_link_v1.json").write_text(
        json.dumps(
            {
                "projection_rule_id": "video_normalized_v1",
                "frames": link_frames,
            }
        ),
        encoding="utf-8",
    )
    (base / "meta.json").write_text("{}", encoding="utf-8")


@pytest.fixture
def stub(tmp_path: Path):
    _write_overlap_chunk(tmp_path)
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


def test_span_filter_uses_pose_frame_link(stub):
    reply = stub.RunTheftFilter(
        pb.TheftFilterRequest(
            bucket=BUCKET,
            session_prefix=PREFIX,
            chunk_id="chunk_001_002",
            next_chunk_status="auto",
            next_chunk_id="chunk_003",
            json_detail="minimal",
        )
    )
    body = json.loads(reply.json)
    assert reply.exit_code == 0
    assert body["chunk_id"] == "chunk_001_002"
    assert body["filter"] == "theft_candidate_hoi_har_v3"
    assert "verdict" in body
    assert "frame_trace" not in body