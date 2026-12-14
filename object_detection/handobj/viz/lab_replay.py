"""Draw lab replay: same HOI overlay as hand_object_viewer + HAR v3 spans."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from handobj.geometry.body_contact import body_contact_hands_summary
from handobj.fusion.fuse import FusedHandFrame
from handobj.io.session_loader import FrameItem
from handobj.judges.base import JudgeResult
from handobj.pipeline import AnalyzedFrame
from handobj.viz.overlay import OverlayDrawOptions, draw_analyzed_frame

HAR_COLOR = (80, 120, 255)


def _har_active(ts_s: float, events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for ev in events:
        t0 = float(ev.get("from_s", ev.get("start_s", 0.0)))
        t1 = float(ev.get("to_s", ev.get("end_s", 0.0)))
        if t0 <= ts_s <= t1:
            out.append(ev)
    return out


def overlay_row_to_analyzed_frame(fr: FrameItem, row: dict[str, Any]) -> AnalyzedFrame:
    def _fused(side: str) -> FusedHandFrame | None:
        raw = row.get(side) or {}
        if not raw:
            return None
        extra: dict[str, Any] = {}
        if raw.get("hand_box"):
            extra["hand_box"] = raw["hand_box"]
        if raw.get("contact"):
            extra["contact_state"] = raw["contact"]
        judges: dict[str, JudgeResult] = {}
        if extra or raw.get("obj_bbox"):
            judges["hoi_detr"] = JudgeResult(
                judge="hoi_detr",
                label=str(raw.get("label", "unknown")),
                score=float(raw.get("score", 0.0)),
                obj_bbox_xyxy=tuple(raw["obj_bbox"]) if raw.get("obj_bbox") else None,
                extra=extra,
            )
        obj = tuple(raw["obj_bbox"]) if raw.get("obj_bbox") else None
        return FusedHandFrame(
            label=str(raw.get("label", "unknown")),
            score=float(raw.get("score", 0.0)),
            obj_bbox_xyxy=obj,
            judges=judges,
            reason=str(raw.get("reason", "")),
        )

    roi_l = tuple(row["left"]["roi"]) if (row.get("left") or {}).get("roi") else None
    roi_r = tuple(row["right"]["roi"]) if (row.get("right") or {}).get("roi") else None
    if fr.kpts is None and row.get("kpts"):
        fr.kpts = np.asarray(row["kpts"], dtype=np.float64)
    if fr.person_bbox is None and row.get("person_bbox"):
        bb = row["person_bbox"]
        fr.person_bbox = (int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
    return AnalyzedFrame(
        frame=fr,
        left=_fused("left"),
        right=_fused("right"),
        left_roi=roi_l,
        right_roi=roi_r,
        left_pocket=bool(row.get("left_pocket")),
        right_pocket=bool(row.get("right_pocket")),
        left_wrist_zone=str(row.get("left_wrist_zone", "unknown")),
        right_wrist_zone=str(row.get("right_wrist_zone", "unknown")),
    )


def draw_har_v3_banner(
    bgr: np.ndarray,
    *,
    ts_s: float,
    har_events: list[dict[str, Any]],
) -> None:
    active = _har_active(ts_s, har_events)
    if not active:
        return
    lines = []
    for ev in active:
        hand = ev.get("hand", "?")
        where = ev.get("where", "body")
        lines.append(f"HAR v3: {hand} @ {where}")
    text = " | ".join(lines)
    y0, y1 = 58, 98
    cv2.rectangle(bgr, (0, y0), (bgr.shape[1], y1), (25, 35, 70), -1)
    cv2.putText(
        bgr,
        text,
        (12, y1 - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        HAR_COLOR,
        2,
        cv2.LINE_AA,
    )


def draw_wrist_zones(
    bgr: np.ndarray,
    kpts: np.ndarray | None,
    *,
    left_zone: str,
    right_zone: str,
) -> None:
    if kpts is None or kpts.shape[0] < 6:
        return
    for idx, zone, side in ((4, left_zone, "L"), (5, right_zone, "R")):
        if not np.isfinite(kpts[idx, :2]).all():
            continue
        x, y = int(kpts[idx, 0]), int(kpts[idx, 1])
        if zone and zone != "unknown":
            cv2.putText(
                bgr,
                f"{side}:{zone[:12]}",
                (x + 6, y - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (180, 220, 255),
                1,
                cv2.LINE_AA,
            )


def body_contact_overlay_line(
    kpts: np.ndarray | None,
    ts_s: float,
    har_events: list[dict[str, Any]],
    *,
    use_har: bool = True,
) -> str:
    """
    Criterio principal: distancia muñeca–landmarks torso (por frame).
    HAR v3 solo como nota si contradice (tramos ≥1 s, a menudo FP al andar).
    """
    any_geom, geom_bits = body_contact_hands_summary(kpts)
    har_bits: list[str] = []
    if use_har and har_events:
        for ev in _har_active(ts_s, har_events):
            h = str(ev.get("hand", "?"))
            if h == "left":
                har_bits.append("izq.")
            elif h == "right":
                har_bits.append("der.")
            else:
                har_bits.append(h)

    if any_geom:
        return "Mano al cuerpo: SÍ (" + ", ".join(geom_bits) + ")"

    line = "Mano al cuerpo: no"
    if har_bits:
        line += " · HAR marca " + "+".join(har_bits) + " (geom. lejos)"
    return line


def draw_lab_replay_frame(
    bgr: np.ndarray,
    fr: FrameItem,
    row: dict[str, Any],
    *,
    har_events: list[dict[str, Any]],
    opts: OverlayDrawOptions | None = None,
    show_har: bool = True,
    show_zones: bool = True,
) -> np.ndarray:
    af = overlay_row_to_analyzed_frame(fr, row)
    ts_s = float(row.get("ts_s", fr.ts_ms / 1000.0))
    kpts = fr.kpts
    if kpts is None and row.get("kpts"):
        kpts = np.asarray(row["kpts"], dtype=np.float64)
    har_line = body_contact_overlay_line(
        kpts,
        ts_s,
        har_events,
        use_har=show_har,
    )
    out = draw_analyzed_frame(af, bgr, options=opts, har_body_line=har_line)
    if show_zones:
        draw_wrist_zones(
            out,
            fr.kpts,
            left_zone=str(row.get("left_wrist_zone", "")),
            right_zone=str(row.get("right_wrist_zone", "")),
        )
    return out