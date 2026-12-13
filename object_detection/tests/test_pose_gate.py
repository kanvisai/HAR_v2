from __future__ import annotations

from pathlib import Path

import numpy as np

from handobj.io.session_loader import FrameItem, SessionClip
from theft_filter.pose_gate import assess_clip_pose, result_no_person_in_chunk


def _frame(wrist_ok: bool) -> FrameItem:
    kpts = np.full((8, 3), np.nan)
    if wrist_ok:
        kpts[5] = (100.0, 100.0, 0.9)
    bb = (10, 10, 80, 120) if wrist_ok else None
    return FrameItem(
        session_id="s",
        chunk_id="chunk_001",
        frame_idx_global=0,
        ts_ms=0.0,
        image_path=Path("/tmp/x.jpg"),
        kpts=kpts,
        person_bbox=bb,
    )


def test_assess_no_person() -> None:
    clip = SessionClip(
        session_id="s",
        session_dir=Path("/tmp"),
        frames=[_frame(False) for _ in range(10)],
        export_fps=3.0,
    )
    a = assess_clip_pose(clip)
    assert a["status"] == "no_person"


def test_result_no_person_skips_hoi_fields() -> None:
    out = result_no_person_in_chunk(
        "chunk_002",
        {"status": "no_person", "frames": 10, "wrist_frac": 0.0},
        export_fps=3.0,
        load_session_s=0.1,
        wall_s=0.2,
    )
    assert out["reason"] == "no_person_in_chunk"
    assert out["timing"]["hoi_infer_calls"] == 0