from handobj.events.infer_events import (
    find_raw_holding_segments,
    group_holding_tracks,
    infer_session_events,
)


def _row(
    label: str,
    *,
    wrist_zone: str = "free",
    bbox=None,
    frame_idx: int = 0,
    ts_ms: float = 0.0,
    hand: str = "left",
):
    left = {"label": "empty", "score": 0.8, "bbox": None}
    right = {"label": "empty", "score": 0.8, "bbox": None}
    side_state = {"label": label, "score": 0.9, "bbox": bbox or [10, 10, 50, 50]}
    if hand == "left":
        left = side_state
        lz, rz = wrist_zone, "free"
    else:
        right = side_state
        lz, rz = "free", wrist_zone
    return {
        "ts_ms": ts_ms,
        "frame_idx": frame_idx,
        "left": left,
        "right": right,
        "left_wrist_zone": lz,
        "right_wrist_zone": rz,
        "left_pocket": lz == "left_pocket",
        "right_pocket": rz == "right_pocket",
    }


def _timeline_holding_ranges(ranges: list[tuple[int, int]], n: int = 120):
    holding = set()
    for a, b in ranges:
        holding.update(range(a, b + 1))
    timeline = []
    for i in range(n):
        lab = "holding" if i in holding else "empty"
        timeline.append(_row(lab, frame_idx=i, ts_ms=i * 83.33))  # ~12 fps
    return timeline


def test_merge_short_gap_same_object_track():
    # 45-77 y 82-100 con hueco 78-81 (4 frames)
    timeline = _timeline_holding_ranges([(45, 77), (82, 100)])
    events = infer_session_events(
        timeline,
        cfg={
            "n_miss_frames": 3,
            "object_track_merge_gap_frames": 12,
            "n_after_frames": 6,
            "empty_confirm_after_loss": 2,
        },
    )
    left = [e for e in events if e.hand == "left"]
    assert len(left) == 1
    ev = left[0]
    assert ev.evidence["first_seen_frame_idx"] == 45
    assert ev.evidence["last_seen_frame_idx"] == 100
    assert ev.evidence["object_track_merged"] is True
    assert len(ev.evidence["bridged_internal_gaps"]) == 1
    assert ev.evidence["bridged_internal_gaps"][0]["gap_frames"] == 4


def test_split_long_gap_two_tracks():
    # Dos tramos separados por 24 frames vacíos
    timeline = _timeline_holding_ranges([(10, 20), (45, 55)])
    events = infer_session_events(
        timeline,
        cfg={
            "n_miss_frames": 3,
            "object_track_merge_gap_frames": 12,
        },
    )
    left = [e for e in events if e.hand == "left"]
    assert len(left) == 2
    assert left[0].evidence["object_track_merged"] is False
    assert left[1].evidence["object_track_merged"] is False


def test_concealed_opposite_pocket_at_loss():
    timeline = []
    for i in range(20):
        lab = "holding" if i < 15 else "empty"
        zone = "right_pocket" if i in (14, 15) else "free"
        timeline.append(
            _row(
                lab,
                wrist_zone=zone,
                frame_idx=100 + i,
                ts_ms=float(i * 100),
            )
        )
    events = infer_session_events(
        timeline,
        cfg={
            "n_miss_frames": 2,
            "n_after_frames": 6,
            "loss_zone_window_frames": 3,
            "empty_confirm_after_loss": 2,
            "object_track_merge_gap_frames": 12,
        },
    )
    assert len(events) == 1
    assert events[0].event_type == "concealed_probable"


def test_raw_segments_found():
    timeline = _timeline_holding_ranges([(45, 77), (82, 100)])
    raw = find_raw_holding_segments(timeline, "left", n_miss=3)
    assert len(raw) == 2
    groups = group_holding_tracks(
        timeline, raw, max_gap_frames=12, max_gap_ms=None
    )
    assert len(groups) == 1
    assert groups[0][0] == 45 and groups[0][1] == 100