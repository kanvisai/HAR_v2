"""Compact per-frame geometry for lab replay (MinIO viewer). Not for C3 production."""
from __future__ import annotations

from typing import Any

from handobj.pipeline import AnalyzedFrame, SessionAnalysis


def _hand_dict(af: AnalyzedFrame, side: str) -> dict[str, Any]:
    fused = getattr(af, side)
    roi = getattr(af, f"{side}_roi")
    out: dict[str, Any] = {
        "label": fused.label if fused else "unknown",
        "score": round(float(fused.score), 4) if fused else 0.0,
        "reason": (fused.reason if fused else "") or "",
        "roi": list(roi) if roi else None,
        "obj_bbox": (
            list(fused.obj_bbox_xyxy) if fused and fused.obj_bbox_xyxy else None
        ),
    }
    if fused and fused.judges:
        hoi = fused.judges.get("hoi_detr")
        if hoi is not None:
            extra = hoi.extra or {}
            raw_hand = extra.get("hand_box")
            if raw_hand and len(raw_hand) == 4:
                out["hand_box"] = [int(v) for v in raw_hand]
            contact = extra.get("contact_state")
            if contact:
                out["contact"] = str(contact)
    return out


def build_lab_overlay(
    analysis: SessionAnalysis,
    *,
    chunk_id: str,
    export_fps: float,
    har_v3_raw: Any,
    include_pose: bool = False,
) -> dict[str, Any]:
    """Serialize analyzed frames + HAR v3 display events for Tk replay."""
    har_events: list[dict[str, Any]] = []
    if isinstance(har_v3_raw, list):
        har_events = har_v3_raw
    frames: list[dict[str, Any]] = []
    for i, af in enumerate(analysis.frames):
        fr = af.frame
        kpts = None
        if fr.kpts is not None:
            kpts = fr.kpts.tolist()
        row: dict[str, Any] = {
            "i": i,
            "ts_s": round(fr.ts_ms / 1000.0, 4),
            "frame_idx": int(fr.frame_idx_global),
            "left": _hand_dict(af, "left"),
            "right": _hand_dict(af, "right"),
            "left_wrist_zone": str(af.left_wrist_zone),
            "right_wrist_zone": str(af.right_wrist_zone),
            "left_pocket": bool(af.left_pocket),
            "right_pocket": bool(af.right_pocket),
        }
        if include_pose:
            row["person_bbox"] = list(fr.person_bbox) if fr.person_bbox else None
            row["kpts"] = kpts
        frames.append(row)
    return {
        "schema": "kanvis_lab_overlay_v1",
        "chunk_id": chunk_id,
        "export_fps": float(export_fps),
        "har_v3_events": har_events,
        "pose_included": bool(include_pose),
        "frames": frames,
    }