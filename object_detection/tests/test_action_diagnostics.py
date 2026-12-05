from types import SimpleNamespace

from handobj.eval.action_diagnostics import summarize_action_analysis
from handobj.judges.base import JudgeResult


def _af(left_lab, left_reason="", hoi_left="unknown", right_lab="empty"):
    left_j = (
        {"hoi_detr": JudgeResult("hoi_detr", hoi_left, 0.5)}
        if hoi_left
        else {}
    )
    return SimpleNamespace(
        left=SimpleNamespace(
            label=left_lab, reason=left_reason, judges=left_j, score=0.5
        ),
        right=SimpleNamespace(label=right_lab, reason="", judges={}, score=0.0),
        frame=SimpleNamespace(ts_ms=0),
    )


def test_tags_torso_and_hoi_gap():
    frames = []
    for _ in range(10):
        frames.append(
            _af(
                "unknown",
                "wrist_occluded_by_torso",
                hoi_left="holding",
                right_lab="empty",
            )
        )
    diag = summarize_action_analysis(
        frames, category_id=1, n_match=0, coverage=0.0, passed=False
    )
    assert "torso_occlusion" in diag["scene_tags"]
    assert diag["hoi_raw_holding_frac"] == 1.0
    assert diag["fused_holding_frac"] == 0.0
    assert "hoi_raw_strong_fused_weak" in diag["scene_tags"]