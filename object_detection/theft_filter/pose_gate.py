"""Skip HAR/HOI when the chunk has no usable person pose (empty aisle, etc.)."""
from __future__ import annotations

from typing import Any

import numpy as np

from handobj.io.session_loader import SessionClip

_MIN_PERSON_FRAC = 0.08
_MIN_WRIST_FRAC = 0.08
_MIN_BBOX_SIDE_PX = 12


def assess_clip_pose(clip: SessionClip) -> dict[str, Any]:
    frames = clip.frames
    n = len(frames)
    if n == 0:
        return {
            "status": "no_frames",
            "frames": 0,
            "person_frac": 0.0,
            "wrist_frac": 0.0,
        }
    person_hits = 0
    wrist_hits = 0
    for fr in frames:
        bb = fr.person_bbox
        if bb is not None:
            x0, y0, x1, y1 = bb
            if (x1 - x0) >= _MIN_BBOX_SIDE_PX and (y1 - y0) >= _MIN_BBOX_SIDE_PX:
                person_hits += 1
        kpts = fr.kpts
        if kpts is not None and kpts.shape[0] >= 6:
            for idx in (4, 5):
                if not np.isfinite(kpts[idx, :2]).all():
                    continue
                conf = float(kpts[idx, 2]) if kpts.shape[1] > 2 else 1.0
                if np.isfinite(conf) and conf >= 0.12:
                    wrist_hits += 1
                    break
    pf = person_hits / n
    wf = wrist_hits / n
    if pf < _MIN_PERSON_FRAC and wf < _MIN_WRIST_FRAC:
        status = "no_person"
    else:
        status = "ok"
    return {
        "status": status,
        "frames": n,
        "person_frac": round(pf, 3),
        "wrist_frac": round(wf, 3),
    }


def result_no_person_in_chunk(
    chunk_id: str,
    assess: dict[str, Any],
    *,
    export_fps: float,
    load_session_s: float,
    wall_s: float,
) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "filter": "theft_candidate_hoi_har_v3",
        "filter_version": "1.0.0",
        "chunk_id": chunk_id,
        "verdict": "indeterminate",
        "final": True,
        "reason": "no_person_in_chunk",
        "needs_next_chunk": False,
        "export_fps": export_fps,
        "har_v3": {
            "state": "unavailable",
            "source": "skipped_no_pose",
            "body_approach": None,
            "approach_events": [],
            "wrist_coverage": assess.get("wrist_frac", 0.0),
        },
        "hands": {
            "left": {
                "outcome": "SKIPPED",
                "reason": "no_person_in_chunk",
                "phases": [],
                "coverage": 0.0,
            },
            "right": {
                "outcome": "SKIPPED",
                "reason": "no_person_in_chunk",
                "phases": [],
                "coverage": 0.0,
            },
        },
        "pose_quality": assess,
        "limitations": [
            "hoi_does_not_track_object_identity",
            "confidence_not_calibrated",
            "har_hoi_skipped_no_pose",
        ],
        "timing": {
            "wall_s": round(wall_s, 3),
            "load_session_s": round(load_session_s, 3),
            "har_v3_s": 0.0,
            "hoi_analyze_alarm_s": 0.0,
            "hoi_infer_s": 0.0,
            "hoi_infer_calls": 0,
        },
        "exit_code": 0,
    }