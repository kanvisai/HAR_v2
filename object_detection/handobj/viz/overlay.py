from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from handobj.pipeline import AnalyzedFrame
from handobj.viz.summary import frame_headline, hand_verdict_line


@dataclass
class OverlayDrawOptions:
    skeleton: bool = True
    person_bbox: bool = True
    hand_roi: bool = True
    obj_bbox: bool = True
    on_video_text: bool = True

COLORS = {
    "holding": (40, 180, 40),
    "empty": (140, 140, 140),
    "unknown": (60, 100, 220),
}


# Mismos tonos que har/har_actions/draw.py (lab Kanvis).
_SKELETON_BONE_BGR = (255, 210, 40)
_SKELETON_JOINT_BGR = (255, 140, 0)


def draw_skeleton(kpts: np.ndarray, frame: np.ndarray) -> None:
    edges = [(0, 2), (2, 4), (1, 3), (3, 5), (0, 1), (0, 6), (1, 7), (6, 7)]
    for a, b in edges:
        if not np.isfinite(kpts[a, :2]).all() or not np.isfinite(kpts[b, :2]).all():
            continue
        p1 = (int(kpts[a, 0]), int(kpts[a, 1]))
        p2 = (int(kpts[b, 0]), int(kpts[b, 1]))
        cv2.line(frame, p1, p2, _SKELETON_BONE_BGR, 2, cv2.LINE_AA)
    for j in range(8):
        if np.isfinite(kpts[j, :2]).all():
            cv2.circle(
                frame,
                (int(kpts[j, 0]), int(kpts[j, 1])),
                4,
                _SKELETON_JOINT_BGR,
                -1,
                cv2.LINE_AA,
            )


def draw_analyzed_frame(
    af: AnalyzedFrame,
    bgr: np.ndarray,
    *,
    options: OverlayDrawOptions | None = None,
    har_body_line: str | None = None,
) -> np.ndarray:
    opts = options or OverlayDrawOptions()
    out = bgr.copy()
    fr = af.frame
    if opts.skeleton and fr.kpts is not None:
        draw_skeleton(fr.kpts, out)
    if opts.person_bbox and fr.person_bbox is not None:
        x0, y0, x1, y1 = fr.person_bbox
        cv2.rectangle(out, (x0, y0), (x1, y1), (255, 160, 0), 1, cv2.LINE_AA)
    for side, roi, fused in (
        ("L", af.left_roi, af.left),
        ("R", af.right_roi, af.right),
    ):
        if fused is None:
            lab = "unknown"
        else:
            lab = fused.label
        color = COLORS.get(lab, (200, 200, 200))
        # El recuadro naranja "R: unknown" tapa el cuerpo y no aporta.
        # Basta el rectángulo azul de la mano y la caja del objeto si lo hay.
        if opts.hand_roi and roi is not None and lab != "unknown":
            x0, y0, x1, y1 = roi
            cv2.rectangle(out, (x0, y0), (x1, y1), color, 2, cv2.LINE_AA)
            if opts.on_video_text:
                roi_tag = f"{side}:{lab}"
                if fused is not None and lab == "holding" and fused.score > 0:
                    roi_tag += f" {fused.score:.0%}"
                cv2.putText(
                    out,
                    roi_tag,
                    (x0, max(20, y0 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    color,
                    2,
                    cv2.LINE_AA,
                )
        if opts.obj_bbox and fused:
            hoi = fused.judges.get("hoi_detr") if fused.judges else None
            hand_box = None
            if hoi is not None:
                raw_hand = (hoi.extra or {}).get("hand_box")
                if raw_hand and len(raw_hand) == 4:
                    hand_box = tuple(int(v) for v in raw_hand)
            if hand_box is not None:
                hx0, hy0, hx1, hy1 = hand_box
                cv2.rectangle(out, (hx0, hy0), (hx1, hy1), (220, 50, 32), 2, cv2.LINE_AA)
            if fused.obj_bbox_xyxy is not None:
                ox0, oy0, ox1, oy1 = fused.obj_bbox_xyxy
                cv2.rectangle(out, (ox0, oy0), (ox1, oy1), (0, 255, 255), 2, cv2.LINE_AA)
                if hoi is not None:
                    contact = (hoi.extra or {}).get("contact_state")
                    if contact:
                        cv2.putText(
                            out,
                            str(contact),
                            (ox0, min(out.shape[0] - 8, oy1 + 16)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.45,
                            (0, 255, 255),
                            1,
                            cv2.LINE_AA,
                        )
    show_top_panel = opts.on_video_text or bool(har_body_line)
    if not show_top_panel:
        return out
    ts = fr.ts_ms / 1000.0
    cv2.putText(
        out,
        f"{fr.chunk_id} f{fr.frame_idx_global} t={ts:.2f}s",
        (10, out.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    headline = frame_headline(
        af.left,
        af.right,
        left_roi_ok=af.left_roi is not None,
        right_roi_ok=af.right_roi is not None,
    )
    if "OBJETO EN" in headline and "SIN OBJETO" not in headline:
        hl_color = (60, 220, 80)
    elif "VACÍA" in headline and "NO EVALUABLE" not in headline:
        hl_color = (200, 200, 200)
    elif "NO VISIBLES" in headline or "SIN OBJETO AFIRMADO" in headline:
        hl_color = (120, 180, 255)
    else:
        hl_color = (80, 160, 255)
    panel_h = 130 if har_body_line else 56
    cv2.rectangle(out, (0, 0), (out.shape[1], panel_h), (20, 22, 28), -1)
    cv2.putText(
        out,
        headline,
        (12, 38),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.85,
        hl_color,
        2,
        cv2.LINE_AA,
    )
    line_h = 26
    y = 72
    hand_font = 0.58

    def _panel_line(text: str, color: tuple[int, int, int]) -> None:
        nonlocal y
        cv2.putText(
            out,
            text,
            (12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            hand_font,
            color,
            2,
            cv2.LINE_AA,
        )
        y += line_h

    if har_body_line:
        har_yes = "sí" in har_body_line.strip().lower().split(":", 1)[-1]
        har_color = (80, 120, 255) if har_yes else (150, 150, 150)
        _panel_line(har_body_line, har_color)

    for side, fused, roi in (
        ("left", af.left, af.left_roi),
        ("right", af.right, af.right_roi),
    ):
        short, _det = hand_verdict_line(side, fused, roi_missing=roi is None)
        c = COLORS.get(fused.label if fused else "unknown", (180, 180, 180))
        _panel_line(short, c)
    return out