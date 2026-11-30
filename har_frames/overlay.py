"""Dibujo esqueleto y bbox sobre frame BGR."""
from __future__ import annotations

import cv2
import numpy as np

from har_actions.pose import BONES, HIP_L, HIP_R, NAMES, SHOULDER_L, SHOULDER_R, WRIST_L, WRIST_R

BONE_COLOR = (40, 210, 255)
JOINT_COLOR = (0, 140, 255)
WRIST_COLOR = (80, 120, 255)
PERSON_BBOX_COLOR = (60, 255, 140)


def norm_to_px(
    xy: np.ndarray,
    *,
    w: int,
    h: int,
    aspect: float,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[int, int] | None:
    if not np.isfinite(xy).all():
        return None
    from pose_pixels import norm_to_pixel

    return norm_to_pixel(
        float(xy[0]),
        float(xy[1]),
        frame_w=w,
        frame_h=h,
        aspect=aspect,
        coord_mode=coord_mode,
        imgsz=imgsz,
    )


def person_bbox_xyxy(
    pose: np.ndarray,
    *,
    w: int,
    h: int,
    aspect: float,
    margin: float = 0.04,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[int, int, int, int] | None:
    pts = []
    for i in range(8):
        p = norm_to_px(
            pose[i], w=w, h=h, aspect=aspect, coord_mode=coord_mode, imgsz=imgsz
        )
        if p is not None:
            pts.append(p)
    if len(pts) < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx, my = int(margin * w), int(margin * h)
    x0 = max(0, min(xs) - mx)
    y0 = max(0, min(ys) - my)
    x1 = min(w - 1, max(xs) + mx)
    y1 = min(h - 1, max(ys) + my)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def draw_skeleton(
    frame: np.ndarray,
    pose: np.ndarray,
    *,
    aspect: float,
    show_labels: bool = False,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> None:
    h, w = frame.shape[:2]
    joints: list[tuple[int, tuple[int, int]]] = []
    for i in range(8):
        pt = norm_to_px(pose[i], w=w, h=h, aspect=aspect, coord_mode=coord_mode, imgsz=imgsz)
        if pt is not None:
            joints.append((i, pt))
    jmap = dict(joints)
    for a, b in BONES:
        if a not in jmap or b not in jmap:
            continue
        cv2.line(frame, jmap[a], jmap[b], BONE_COLOR, 2, cv2.LINE_AA)
    for i, pt in joints:
        color = WRIST_COLOR if i in (WRIST_L, WRIST_R) else JOINT_COLOR
        cv2.circle(frame, pt, 5 if i in (WRIST_L, WRIST_R) else 4, color, -1, cv2.LINE_AA)
        if show_labels:
            cv2.putText(
                frame,
                NAMES[i][:1].upper(),
                (pt[0] + 4, pt[1] - 4),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.35,
                (220, 220, 220),
                1,
                cv2.LINE_AA,
            )


def draw_person_bbox(frame: np.ndarray, bbox: tuple[int, int, int, int] | None) -> None:
    if bbox is None:
        return
    x0, y0, x1, y1 = bbox
    cv2.rectangle(frame, (x0, y0), (x1, y1), PERSON_BBOX_COLOR, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        "persona",
        (x0 + 4, max(14, y0 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        PERSON_BBOX_COLOR,
        1,
        cv2.LINE_AA,
    )