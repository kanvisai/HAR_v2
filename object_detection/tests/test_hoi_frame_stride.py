"""HOI frame stride carry-forward (theft filter latency)."""
from pathlib import Path

from handobj.fusion.fuse import FusedHandFrame
from handobj.io.session_loader import FrameItem
from handobj.pipeline import AnalyzedFrame, _apply_hoi_stride_carry_forward


def _frame(idx: int) -> AnalyzedFrame:
    fr = FrameItem(
        session_id="sess",
        chunk_id="chunk_001",
        frame_idx_global=idx,
        ts_ms=idx * 166,
        image_path=Path(f"/tmp/f{idx}.jpg"),
        kpts=None,
        person_bbox=None,
        pose_index=idx,
    )
    return AnalyzedFrame(frame=fr)


def test_stride_carry_forward_copies_last_hoi_label():
    f0 = _frame(0)
    f1 = _frame(1)
    f0.left = FusedHandFrame("holding", 0.8, None, {}, reason="")
    f1.left = FusedHandFrame("unknown", 0.0, None, {}, reason="hoi_stride_skip")
    frames = [f0, f1]
    _apply_hoi_stride_carry_forward(frames)
    assert f1.left.label == "holding"
    assert f1.left.score == 0.8
    assert f1.left.reason == "hoi_stride_carried"


def test_stride_skip_without_prior_stays_unknown():
    f0 = _frame(0)
    f0.left = FusedHandFrame("unknown", 0.0, None, {}, reason="hoi_stride_skip")
    _apply_hoi_stride_carry_forward([f0])
    assert f0.left.reason == "hoi_stride_skip"