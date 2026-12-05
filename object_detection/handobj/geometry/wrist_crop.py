"""Hands23-style wrist crop: square around the hand, black-padded, bicubic 768."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from handobj.geometry.visibility import hand_not_visible_reason

LE, RE, LW, RW = 2, 3, 4, 5


def _xy(kpts: np.ndarray | None, j: int, min_conf: float) -> np.ndarray | None:
    if kpts is None or j >= len(kpts):
        return None
    if not np.isfinite(kpts[j, :2]).all():
        return None
    conf = float(kpts[j, 2]) if kpts.shape[1] >= 3 else 1.0
    if conf < min_conf:
        return None
    return kpts[j, :2].astype(np.float64)


@dataclass
class WristCrop:
    side: str
    wrist_xy: tuple[float, float]
    origin_xy: tuple[int, int]
    side_px: int
    canvas_px: int
    image: np.ndarray
    roi_xyxy: tuple[int, int, int, int] | None
    carried: bool
    skip_reason: str | None = None


class WristHoldTracker:
    """Reuse last valid wrist for a few frames when the pose drops it."""

    def __init__(self, max_frames: int = 6, min_wrist_conf: float = 0.35) -> None:
        self.max_frames = max(0, int(max_frames))
        self.min_wrist_conf = float(min_wrist_conf)
        self._mem: dict[str, dict] = {
            "left": {"wrist": None, "elbow": None, "gap": 0},
            "right": {"wrist": None, "elbow": None, "gap": 0},
        }

    def resolve(
        self,
        kpts: np.ndarray | None,
        side: str,
        *,
        min_elbow_conf: float | None = None,
    ) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
        wi = LW if side == "left" else RW
        ei = LE if side == "left" else RE
        slot = self._mem[side]
        e_min = self.min_wrist_conf if min_elbow_conf is None else float(min_elbow_conf)
        wrist = _xy(kpts, wi, self.min_wrist_conf)
        elbow = _xy(kpts, ei, e_min)
        if wrist is not None:
            slot["wrist"] = wrist
            slot["elbow"] = elbow
            slot["gap"] = 0
            return wrist, elbow, False
        slot["gap"] = int(slot["gap"]) + 1
        if slot["wrist"] is not None and int(slot["gap"]) <= self.max_frames:
            return slot["wrist"], slot["elbow"], True
        return None, None, False


def crop_geometry(
    wrist: np.ndarray,
    elbow: np.ndarray | None,
    *,
    min_side_px: float = 256.0,
    forearm_scale: float = 2.5,
    palm_offset_frac: float = 0.20,
) -> tuple[np.ndarray, float]:
    """Center and side length of the square crop (full-frame pixels)."""
    if elbow is None:
        side = float(min_side_px)
        return wrist.copy(), side
    vec = wrist - elbow
    length = float(np.linalg.norm(vec))
    side = max(float(min_side_px), float(forearm_scale) * length)
    if length < 1e-6:
        return wrist.copy(), side
    direction = vec / length
    center = wrist + float(palm_offset_frac) * side * direction
    return center, side


def padded_square_crop(
    bgr: np.ndarray,
    center: np.ndarray,
    side: float,
) -> tuple[np.ndarray, int, int, int]:
    """Extract a square of `side` px; out-of-frame pixels stay black."""
    h, w = bgr.shape[:2]
    side_i = max(1, int(round(side)))
    x0 = int(round(float(center[0]) - side_i / 2.0))
    y0 = int(round(float(center[1]) - side_i / 2.0))
    canvas = np.zeros((side_i, side_i, 3), dtype=bgr.dtype)
    ix0, iy0 = max(0, x0), max(0, y0)
    ix1, iy1 = min(w, x0 + side_i), min(h, y0 + side_i)
    if ix1 > ix0 and iy1 > iy0:
        cx0, cy0 = ix0 - x0, iy0 - y0
        canvas[cy0 : cy0 + (iy1 - iy0), cx0 : cx0 + (ix1 - ix0)] = bgr[iy0:iy1, ix0:ix1]
    return canvas, x0, y0, side_i


def visible_roi(
    origin_x: int,
    origin_y: int,
    side_px: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int] | None:
    x0 = max(0, origin_x)
    y0 = max(0, origin_y)
    x1 = min(img_w - 1, origin_x + side_px)
    y1 = min(img_h - 1, origin_y + side_px)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def map_box_from_square(
    box_xyxy: tuple[float, float, float, float] | list[float],
    *,
    canvas_px: int,
    origin_x: int,
    origin_y: int,
    side_px: int,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    """Box in upscaled-crop pixels → original frame."""
    scale = float(side_px) / float(max(1, canvas_px))
    x1, y1, x2, y2 = (float(v) for v in box_xyxy)
    mapped = (
        origin_x + x1 * scale,
        origin_y + y1 * scale,
        origin_x + x2 * scale,
        origin_y + y2 * scale,
    )
    return (
        int(np.clip(round(mapped[0]), 0, img_w - 1)),
        int(np.clip(round(mapped[1]), 0, img_h - 1)),
        int(np.clip(round(mapped[2]), 0, img_w - 1)),
        int(np.clip(round(mapped[3]), 0, img_h - 1)),
    )


def build_wrist_crop(
    bgr: np.ndarray,
    kpts: np.ndarray | None,
    side: str,
    cfg: dict,
    tracker: WristHoldTracker,
) -> WristCrop | None:
    min_wrist = float(cfg.get("min_wrist_conf", 0.55))
    tracker.min_wrist_conf = min_wrist
    hidden = hand_not_visible_reason(kpts, side, cfg)
    if hidden is not None:
        tracker.resolve(None, side, min_elbow_conf=float(cfg.get("min_elbow_conf", 0.50)))
        return None
    allow_carry = int(cfg.get("wrist_hold_frames", 0)) > 0
    wrist, elbow, carried = tracker.resolve(
        kpts,
        side,
        min_elbow_conf=float(cfg.get("min_elbow_conf", 0.50)),
    )
    if wrist is None:
        return None
    if carried and not allow_carry:
        return None
    if bool(cfg.get("require_elbow", True)) and elbow is None:
        return None
    center, side_len = crop_geometry(
        wrist,
        elbow,
        min_side_px=float(cfg.get("min_side_px", 256)),
        forearm_scale=float(cfg.get("forearm_scale", 2.5)),
        palm_offset_frac=float(cfg.get("palm_offset_frac", 0.20)),
    )
    square, ox, oy, side_px = padded_square_crop(bgr, center, side_len)
    canvas_px = int(cfg.get("crop_px", 768))
    image = cv2.resize(
        square,
        (canvas_px, canvas_px),
        interpolation=cv2.INTER_CUBIC,
    )
    h_img, w_img = bgr.shape[:2]
    return WristCrop(
        side=side,
        wrist_xy=(float(wrist[0]), float(wrist[1])),
        origin_xy=(ox, oy),
        side_px=side_px,
        canvas_px=canvas_px,
        image=image,
        roi_xyxy=visible_roi(ox, oy, side_px, w_img, h_img),
        carried=carried,
    )
