import sys
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parents[2]
for _p in (_ROOT / "har", _ROOT / "har_frames"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hybrid_chunk_loader import _overlay_pose, jpeg_video_frame_index  # noqa: E402


def _pose(x: float) -> np.ndarray:
    row = np.zeros((8, 2), dtype=np.float64)
    row[:, 0] = x
    row[:, 1] = 0.5
    return row


def test_chunk_only_keeps_poses_full_when_playback_exists() -> None:
    local = _pose(0.2)
    playback = np.stack([_pose(0.9), _pose(0.8)])
    merged = np.stack([_pose(0.7)])
    chosen, source = _overlay_pose(
        local_pose=local,
        playback=playback,
        pb_valid=None,
        merged=merged,
        jpeg_video_i=1,
        pose_global_i=0,
        dense_jpeg=True,
        use_video_track=True,
        allow_session_tracks=False,
    )
    assert source == "chunk_npy"
    assert chosen[0, 0] == 0.2


def test_hybrid_can_use_playback_when_allowed() -> None:
    local = _pose(0.2)
    playback = np.stack([_pose(0.9), _pose(0.8)])
    chosen, source = _overlay_pose(
        local_pose=local,
        playback=playback,
        pb_valid=None,
        merged=None,
        jpeg_video_i=1,
        pose_global_i=0,
        dense_jpeg=True,
        use_video_track=True,
        allow_session_tracks=True,
    )
    assert source == "playback"
    assert chosen[0, 0] == 0.8


def test_video_index_uses_clip_frame_not_pose_row() -> None:
    entry = {
        "source_index": 32,
        "order": 16,
        "clip_video_frame_index": 40,
        "clip_time_seconds": 1.6,
    }
    meta = {
        "frames_uploaded_from_clip_dense": True,
        "dense_slice_index_min": 100,
    }
    assert jpeg_video_frame_index(meta, entry, video_fps=25.0) == 40
