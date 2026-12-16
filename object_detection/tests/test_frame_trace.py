"""Traza por frame del filtro."""
from __future__ import annotations

import numpy as np

from handobj.fusion.fuse import FusedHandFrame
from pathlib import Path

from handobj.io.session_loader import FrameItem, SessionClip
from handobj.pipeline import AnalyzedFrame, SessionAnalysis
from theft_filter.core import Obs
from theft_filter.frame_trace import build_frame_trace


def test_build_frame_trace_lines_match_overlay_fields() -> None:
    fr = FrameItem(
        session_id="sess",
        chunk_id="chunk_001_002",
        frame_idx_global=0,
        ts_ms=7830.0,
        image_path=Path("/tmp/frames/frame_022.jpg"),
        pose_index=0,
        person_bbox=None,
        kpts=np.array(
            [
                [100, 80, 0.9],
                [200, 80, 0.9],
                [90, 120, 0.9],
                [210, 120, 0.9],
                [108, 195, 0.7],
                [245, 165, 0.8],
                [110, 200, 0.9],
                [190, 200, 0.9],
            ],
            dtype=np.float64,
        ),
    )
    af = AnalyzedFrame(
        frame=fr,
        left=FusedHandFrame("unknown", 0.0, None, {}, reason="hand_in_pocket_not_evaluated"),
        right=FusedHandFrame("holding", 0.71, None, {}, reason="zero_shot_holding_strict"),
        left_roi=(0, 0, 10, 10),
        right_roi=(0, 0, 10, 10),
        left_pocket=True,
        right_pocket=False,
        left_wrist_zone="left_pocket",
        right_wrist_zone="free",
    )
    clip = SessionClip(
        session_id="s",
        session_dir=Path("/tmp"),
        frames=[fr],
        export_fps=3.0,
    )
    analysis = SessionAnalysis(clip=clip, frames=[af])
    slot = 1.0 / 3.0
    left = [Obs(7.83, slot, "U", 0.0, False, True, True)]
    right = [Obs(7.83, slot, "H", 0.71, False, False, True)]
    trace = build_frame_trace(
        analysis,
        left,
        right,
        chunk_id="chunk_001_002",
        har_v3_raw=[],
        filter_summary={"verdict": "indeterminate", "reason": "test"},
    )
    assert trace["lines"]
    line = trace["lines"][0]
    assert "frame_022.jpg" in line
    assert "OBJETO EN MANO DERECHA" in line
    assert "filtro" in line
    assert trace["frames"][0]["right"]["filter"]["y"] == "H"