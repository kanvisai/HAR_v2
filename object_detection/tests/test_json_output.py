from theft_filter.json_output import apply_json_detail, slim_lab_overlay


def test_minimal_strips_segments_and_hoi_timing_blob() -> None:
    body = {
        "verdict": "false_positive",
        "reason": "no_body_approach",
        "har_v3": {
            "state": "no_approach",
            "body_approach": False,
            "approach_events": [],
            "wrist_coverage": 0.9,
            "approach_timing_used": True,
            "source": "har_v3",
        },
        "hands": {
            "left": {
                "outcome": "NEVER_HELD",
                "reason": "x",
                "phases": ["A"],
                "segments": [{"y": "H"}],
                "coverage": 0.8,
            },
        },
        "parameters": {"hold_confirm_s": 1.0},
        "limitations": ["a", "b"],
        "timing": {
            "wall_s": 1.2,
            "hoi_infer_s": 0.5,
            "hoi": {"infer_wall_s": 0.5, "device": "cuda"},
        },
    }
    out = apply_json_detail(body, "minimal")
    assert out["json_detail"] == "minimal"
    assert "parameters" not in out
    assert "limitations" not in out
    assert "segments" not in out["hands"]["left"]
    assert "phases" not in out["hands"]["left"]
    assert "hoi" not in out["timing"]
    assert "wrist_coverage" not in out["har_v3"]
    assert "frame_trace" not in out
    assert "lab_overlay" not in out


def test_slim_lab_overlay_drops_kpts() -> None:
    lab = {
        "frames": [{"i": 0, "kpts": [[1.0, 2.0, 3.0]], "person_bbox": [0, 0, 10, 10], "left": {}}],
    }
    slim = slim_lab_overlay(lab)
    assert "kpts" not in slim["frames"][0]
    assert slim["pose_included"] is False