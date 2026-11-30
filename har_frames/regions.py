"""ROIs 2D bolsillo y mano a partir de poses (norm 0–1 + aspect)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pocket_filter.config import PocketConfig, load_pocket_config
from pocket_filter.evaluate import (
    ELBOW_L,
    ELBOW_R,
    SHOULDER_L,
    SHOULDER_R,
    WRIST_L,
    WRIST_R,
    _frame_geometry,
    _pocket_center,
)

ARM = {
    "left": dict(wrist=WRIST_L, elbow=ELBOW_L, shoulder=SHOULDER_L, hip_shoulder=SHOULDER_L),
    "right": dict(wrist=WRIST_R, elbow=ELBOW_R, shoulder=SHOULDER_R, hip_shoulder=SHOULDER_R),
}


@dataclass
class Box:
    """Rectángulo en píxeles xyxy."""

    x0: int
    y0: int
    x1: int
    y1: int
    side: str
    kind: str

    @property
    def area(self) -> int:
        return max(0, self.x1 - self.x0) * max(0, self.y1 - self.y0)

    def xyxy(self) -> tuple[int, int, int, int]:
        return self.x0, self.y0, self.x1, self.y1


@dataclass
class FrameRegions:
    ok: bool
    reason: str
    pockets: list[Box]
    hands: list[Box]
    overlaps: list[tuple[str, str, float]]  # hand_side, pocket_side, iou
    pocket_centers_px: list[tuple[int, int, str]]
    pocket_radii_px: list[tuple[int, str]]


def _norm_point_to_px(
    x: float,
    y: float,
    *,
    w: int,
    h: int,
    aspect: float,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[int, int]:
    from pose_pixels import norm_to_pixel

    return norm_to_pixel(
        x, y, frame_w=w, frame_h=h, aspect=aspect, coord_mode=coord_mode, imgsz=imgsz
    )


def _clip_box(x0: int, y0: int, x1: int, y1: int, w: int, h: int) -> tuple[int, int, int, int]:
    x0 = int(np.clip(x0, 0, w - 1))
    x1 = int(np.clip(x1, 0, w))
    y0 = int(np.clip(y0, 0, h - 1))
    y1 = int(np.clip(y1, 0, h))
    if x1 <= x0:
        x1 = min(w, x0 + 1)
    if y1 <= y0:
        y1 = min(h, y0 + 1)
    return x0, y0, x1, y1


def iou_boxes(a: Box, b: Box) -> float:
    x0 = max(a.x0, b.x0)
    y0 = max(a.y0, b.y0)
    x1 = min(a.x1, b.x1)
    y1 = min(a.y1, b.y1)
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    if inter <= 0:
        return 0.0
    union = a.area + b.area - inter
    return float(inter / max(union, 1))


def hand_box_from_pose(
    pose: np.ndarray,
    side: str,
    *,
    w: int,
    h: int,
    aspect: float,
    l_norm: float,
    cfg: PocketConfig,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> Box | None:
    ix = ARM[side]
    wpt = pose[ix["wrist"]]
    ept = pose[ix["elbow"]]
    if not np.isfinite(wpt).all():
        return None
    wx, wy = _norm_point_to_px(
        float(wpt[0]),
        float(wpt[1]),
        w=w,
        h=h,
        aspect=aspect,
        coord_mode=coord_mode,
        imgsz=imgsz,
    )
    radius = max(12, int(cfg.r_near * l_norm * h * 0.45))
    if np.isfinite(ept).all():
        ex, ey = _norm_point_to_px(
            float(ept[0]),
            float(ept[1]),
            w=w,
            h=h,
            aspect=aspect,
            coord_mode=coord_mode,
            imgsz=imgsz,
        )
        fore = float(np.hypot(wx - ex, wy - ey))
        radius = max(radius, int(fore * 0.55))
    x0, y0, x1, y1 = _clip_box(wx - radius, wy - radius, wx + radius, wy + radius, w, h)
    return Box(x0, y0, x1, y1, side=side, kind="hand")


def pocket_box_from_center(
    center: np.ndarray,
    *,
    l_norm: float,
    w: int,
    h: int,
    cfg: PocketConfig,
    side: str,
) -> tuple[Box, int, tuple[int, int]]:
    """Centro en espacio evaluate: x,y tras ``x *= aspect`` → píxel = (x·h, y·h)."""
    cx, cy = int(round(center[0] * h)), int(round(center[1] * h))
    rad_near = int(max(8, cfg.r_near * l_norm * h))
    half_w = int(max(10, rad_near * 1.15))
    half_h = int(max(12, rad_near * 0.95))
    x0, y0, x1, y1 = _clip_box(cx - half_w, cy - half_h, cx + half_w, cy + half_h, w, h)
    return Box(x0, y0, x1, y1, side=side, kind="pocket"), rad_near, (cx, cy)


def regions_for_frame(
    pose: np.ndarray,
    *,
    frame_w: int,
    frame_h: int,
    aspect: float,
    cfg: PocketConfig | None = None,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> FrameRegions:
    cfg = cfg or load_pocket_config()
    ok, reason, l_px, s, hc, u, hips, _ = _frame_geometry(
        pose, aspect, float(frame_h), cfg
    )
    if not ok or hips is None or u is None or s is None or hc is None:
        return FrameRegions(
            ok=False,
            reason=reason or "GEOM",
            pockets=[],
            hands=[],
            overlaps=[],
            pocket_centers_px=[],
            pocket_radii_px=[],
        )
    ln = float(np.linalg.norm(hc - s))
    hip_l, hip_r = hips
    pockets: list[Box] = []
    centers: list[tuple[int, int, str]] = []
    radii: list[tuple[int, str]] = []

    for hip_pt, side, hip_sh in (
        (hip_l, "left", SHOULDER_L),
        (hip_r, "right", SHOULDER_R),
    ):
        b = _pocket_center(hip_pt, u, ln, hip_sh, cfg)
        box, rad, (cx, cy) = pocket_box_from_center(
            b, l_norm=ln, w=frame_w, h=frame_h, cfg=cfg, side=side
        )
        pockets.append(box)
        centers.append((cx, cy, side))
        radii.append((rad, side))

    hands: list[Box] = []
    for side in ("left", "right"):
        hb = hand_box_from_pose(
            pose,
            side,
            w=frame_w,
            h=frame_h,
            aspect=aspect,
            l_norm=ln,
            cfg=cfg,
            coord_mode=coord_mode,
            imgsz=imgsz,
        )
        if hb is not None:
            hands.append(hb)

    overlaps: list[tuple[str, str, float]] = []
    for hand in hands:
        for pocket in pockets:
            ov = iou_boxes(hand, pocket)
            if ov > 0.01:
                overlaps.append((hand.side, pocket.side, round(ov, 4)))

    return FrameRegions(
        ok=True,
        reason="",
        pockets=pockets,
        hands=hands,
        overlaps=overlaps,
        pocket_centers_px=centers,
        pocket_radii_px=radii,
    )