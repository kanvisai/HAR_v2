"""320×160 dual-hand strip (left|right) for one VLM call per person/frame."""
from __future__ import annotations

import cv2
import numpy as np

from handobj.geometry.hand_roi import hand_roi


def _blank_patch(size: int) -> np.ndarray:
    return np.zeros((size, size, 3), dtype=np.uint8)


def hand_patch_160(
    bgr: np.ndarray,
    kpts: np.ndarray | None,
    side: str,
    cfg: dict,
    person_bbox: tuple[int, int, int, int] | None,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None]:
    """Square ROI from pose → fixed patch_px×patch_px (default 160)."""
    patch_px = int(cfg.get("patch_px", 160))
    h_img, w_img = bgr.shape[:2]
    roi = hand_roi(kpts, side, w_img, h_img, cfg, person_bbox)
    if roi is None:
        return _blank_patch(patch_px), None
    x0, y0, x1, y1 = roi
    crop = bgr[y0:y1, x0:x1]
    if crop.size == 0:
        return _blank_patch(patch_px), None
    patch = cv2.resize(
        crop,
        (patch_px, patch_px),
        interpolation=cv2.INTER_CUBIC,
    )
    return patch, roi


def build_dual_hand_strip(
    bgr: np.ndarray,
    kpts: np.ndarray | None,
    person_bbox: tuple[int, int, int, int] | None,
    cfg: dict,
) -> tuple[np.ndarray, tuple[int, int, int, int] | None, tuple[int, int, int, int] | None]:
    """Horizontal strip: left patch | right patch."""
    left_p, l_roi = hand_patch_160(bgr, kpts, "left", cfg, person_bbox)
    right_p, r_roi = hand_patch_160(bgr, kpts, "right", cfg, person_bbox)
    strip = np.hstack([left_p, right_p])
    return strip, l_roi, r_roi