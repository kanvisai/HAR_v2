#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.fusion.fuse import FusedHandFrame
from handobj.io.session_loader import FrameItem
from handobj.pipeline import AnalyzedFrame
from handobj.temporal.smooth_hands import apply_hand_temporal_policy


def _fr(label: str, score: float = 0.5, reason: str = "zero_shot_holding_strict"):
    return AnalyzedFrame(
        frame=FrameItem("s", "c", 0, 0.0, Path("x.mp4"), None, None),
        left=FusedHandFrame(label, score, None, {}, reason=reason),
    )


def test_two_frames_to_hold() -> None:
    frames = [
        _fr("holding", 0.5),
        _fr("holding", 0.52),
        _fr("unknown", 0.0, "insufficient_evidence"),
    ]
    apply_hand_temporal_policy(frames, {"hold_confirm_frames": 2, "hold_release_frames": 2})
    assert frames[0].left.label == "unknown"
    assert frames[0].left.reason == "holding_pending_confirmation"
    assert frames[1].left.label == "holding"
    assert frames[1].left.reason == "temporal_hold_confirmed"
    assert frames[2].left.label == "holding"


def test_single_frame_no_hold() -> None:
    frames = [_fr("holding"), _fr("unknown", reason="insufficient_evidence")]
    apply_hand_temporal_policy(frames, {"hold_confirm_frames": 2})
    assert frames[0].left.label == "unknown"


if __name__ == "__main__":
    test_two_frames_to_hold()
    test_single_frame_no_hold()
    print("ok")