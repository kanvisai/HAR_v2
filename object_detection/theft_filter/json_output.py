"""Shrink filter JSON for C3 / logs; full detail only when debugging."""
from __future__ import annotations

import os
from copy import deepcopy
from typing import Any, Literal

JsonDetail = Literal["minimal", "standard", "full"]

_VALID: frozenset[str] = frozenset({"minimal", "standard", "full"})


def normalize_json_detail(raw: str | None, *, default: JsonDetail = "minimal") -> JsonDetail:
    if not raw or not str(raw).strip():
        return default
    key = str(raw).strip().lower()
    if key in _VALID:
        return key  # type: ignore[return-value]
    return default


def json_detail_from_env(*, default: JsonDetail = "minimal") -> JsonDetail:
    return normalize_json_detail(os.environ.get("THEFT_FILTER_JSON_DETAIL"), default=default)


def slim_frame_trace(trace: dict[str, Any], *, detail: JsonDetail) -> dict[str, Any]:
    if detail == "full":
        return trace
    out: dict[str, Any] = {
        "schema": trace.get("schema"),
        "chunk_id": trace.get("chunk_id"),
        "lines": trace.get("lines"),
        "filter_result": trace.get("filter_result"),
    }
    if detail == "standard":
        out["frames"] = trace.get("frames")
    return out


def slim_lab_overlay(lab: dict[str, Any]) -> dict[str, Any]:
    """Drop per-frame pose tensors; replay uses JPEG + poses from disk."""
    out = dict(lab)
    frames_in = lab.get("frames")
    if not isinstance(frames_in, list):
        return out
    slim_frames: list[dict[str, Any]] = []
    for row in frames_in:
        if not isinstance(row, dict):
            continue
        slim = {k: v for k, v in row.items() if k not in ("kpts", "person_bbox")}
        slim_frames.append(slim)
    out["frames"] = slim_frames
    out["pose_included"] = False
    return out


def _slim_hand(h: dict[str, Any], *, detail: JsonDetail) -> dict[str, Any]:
    keys_min = (
        "outcome",
        "reason",
        "fp_confidence",
        "transition_confidence",
        "release_zone",
    )
    if detail == "minimal":
        return {k: h[k] for k in keys_min if k in h}
    if detail == "standard":
        out = {k: h[k] for k in keys_min if k in h}
        if "coverage" in h:
            out["coverage"] = h["coverage"]
        if "phases" in h:
            out["phases"] = h["phases"]
        return out
    return h


def _slim_har(har: dict[str, Any], *, detail: JsonDetail) -> dict[str, Any]:
    if detail == "full":
        return har
    keep = ("state", "body_approach", "approach_events", "source")
    out = {k: har[k] for k in keep if k in har}
    if detail == "standard":
        for k in ("wrist_coverage", "approach_timing_used"):
            if k in har:
                out[k] = har[k]
    return out


def _slim_timing(timing: dict[str, Any], *, detail: JsonDetail) -> dict[str, Any]:
    if detail == "full":
        return timing
    keys = ("wall_s", "hoi_infer_s", "frames_alarm", "hoi_infer_calls")
    if detail == "standard":
        keys = (
            "wall_s",
            "wall_s_excluding_hoi_worker_load",
            "load_session_s",
            "har_v3_s",
            "hoi_analyze_alarm_s",
            "hoi_analyze_next_s",
            "hoi_infer_s",
            "decide_s",
            "frames_alarm",
            "hoi_infer_calls",
            "hoi_ms_per_frame_wall",
        )
    return {k: timing[k] for k in keys if k in timing}


def apply_json_detail(body: dict[str, Any], detail: JsonDetail) -> dict[str, Any]:
    """Return a copy trimmed for wire size. ``full`` leaves body unchanged."""
    if detail == "full":
        return body
    out = deepcopy(body)
    hands = out.get("hands")
    if isinstance(hands, dict):
        out["hands"] = {
            side: _slim_hand(h, detail=detail)
            for side, h in hands.items()
            if isinstance(h, dict)
        }
    har = out.get("har_v3")
    if isinstance(har, dict):
        out["har_v3"] = _slim_har(har, detail=detail)
    timing = out.get("timing")
    if isinstance(timing, dict):
        out["timing"] = _slim_timing(timing, detail=detail)
    lab = out.get("lab_overlay")
    if isinstance(lab, dict):
        out["lab_overlay"] = slim_lab_overlay(lab)
    ft = out.get("frame_trace")
    if isinstance(ft, dict):
        out["frame_trace"] = slim_frame_trace(ft, detail=detail)
    if detail == "minimal":
        out.pop("parameters", None)
        out.pop("frame_trace", None)
        out.pop("frame_trace_log", None)
        out.pop("lab_overlay", None)
        if out.get("verdict") not in ("indeterminate",):
            out.pop("limitations", None)
        pq = out.get("pose_quality")
        if isinstance(pq, dict):
            out["pose_quality"] = {
                k: pq[k]
                for k in ("status", "frames", "person_frac", "wrist_frac")
                if k in pq
            }
    out["json_detail"] = detail
    return out


def viewer_json_digest(body: dict[str, Any] | None) -> dict[str, Any]:
    """JSON legible en el visor Tk: sin lab_overlay ni campos voluminosos."""
    if not body:
        return {}
    slim = apply_json_detail(body, "minimal")
    slim.pop("lab_overlay", None)
    keys = (
        "schema_version",
        "filter",
        "chunk_id",
        "verdict",
        "reason",
        "final",
        "confidence",
        "needs_next_chunk",
        "next_chunk",
        "event",
        "alarm_window",
        "hands",
        "har_v3",
        "pose_quality",
        "timing",
        "exit_code",
        "error",
        "limitations",
        "json_detail",
    )
    return {k: slim[k] for k in keys if k in slim}