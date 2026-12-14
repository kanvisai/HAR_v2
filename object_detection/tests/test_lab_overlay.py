"""Lab overlay JSON for MinIO viewer replay."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from handobj.io.session_loader import FrameItem, SessionClip
from handobj.pipeline import AnalyzedFrame, SessionAnalysis
from handobj.viz.lab_replay import body_contact_overlay_line
from theft_filter.lab_overlay import build_lab_overlay


def test_build_lab_overlay_minimal() -> None:
    clip = SessionClip(
        session_id="sess",
        session_dir=Path("/tmp"),
        export_fps=3.0,
        frames=[],
    )
    fr = FrameItem(
        session_id="sess",
        chunk_id="chunk_001",
        image_path=Path("/tmp/x.jpg"),
        pose_index=0,
        frame_idx_global=0,
        ts_ms=100,
        kpts=np.zeros((8, 3)),
        person_bbox=(10, 10, 100, 200),
    )
    af = AnalyzedFrame(frame=fr, left_wrist_zone="chest", right_wrist_zone="unknown")
    analysis = SessionAnalysis(clip=clip, frames=[af])
    out = build_lab_overlay(
        analysis,
        chunk_id="chunk_001",
        export_fps=3.0,
        har_v3_raw=[{"hand": "right", "where": "chest", "from_s": 0.0, "to_s": 1.0}],
    )
    assert out["schema"] == "kanvis_lab_overlay_v1"
    assert len(out["frames"]) == 1
    assert out["har_v3_events"][0]["where"] == "chest"
    assert out["frames"][0]["left_wrist_zone"] == "chest"


def test_body_contact_pose_zone_without_har() -> None:
    line = body_contact_overlay_line(
        1.0,
        [],
        {"left_wrist_zone": "left_pocket", "left_pocket": True},
        use_har=False,
    )
    assert line.startswith("Mano al cuerpo: SÍ")
    assert "left pocket" in line
    assert "HAR" not in line


def test_body_contact_har_without_pose() -> None:
    line = body_contact_overlay_line(
        0.5,
        [{"hand": "right", "from_s": 0.0, "to_s": 2.0}],
        {"left_wrist_zone": "free", "right_wrist_zone": "free"},
        use_har=True,
    )
    assert "HAR: der." in line