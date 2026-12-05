#!/usr/bin/env python3
"""Geometry tests for Hands23-style wrist crops (no GPU / HOI-DETR)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.geometry.visibility import hand_is_visible, hand_not_visible_reason
from handobj.geometry.wrist_crop import (
    WristHoldTracker,
    crop_geometry,
    map_box_from_square,
    padded_square_crop,
    visible_roi,
)

_VIS_CFG = {
    "min_wrist_conf": 0.55,
    "min_elbow_conf": 0.50,
    "require_elbow": True,
    "reject_torso_occlusion": True,
    "torso_inset": 0.08,
}


def test_shift_along_forearm() -> None:
    wrist = np.array([100.0, 100.0])
    elbow = np.array([100.0, 200.0])
    center, side = crop_geometry(wrist, elbow, min_side_px=256, forearm_scale=2.5, palm_offset_frac=0.20)
    assert side == 256.0
    # elbow→wrist is up (negative y); hand sits beyond the wrist.
    assert center[0] == 100.0
    assert center[1] < wrist[1]


def test_pad_and_roundtrip_box() -> None:
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[100:180, 200:280] = (0, 255, 0)
    center = np.array([0.0, 0.0])
    square, ox, oy, side = padded_square_crop(img, center, 256)
    assert square.shape == (256, 256, 3)
    assert ox < 0 and oy < 0
    # A box covering the whole 768 canvas must map back to the square in the frame.
    mapped = map_box_from_square(
        (0, 0, 768, 768),
        canvas_px=768,
        origin_x=ox,
        origin_y=oy,
        side_px=side,
        img_w=1280,
        img_h=720,
    )
    roi = visible_roi(ox, oy, side, 1280, 720)
    assert roi is not None
    assert mapped[0] == roi[0]
    assert mapped[1] == roi[1]


def test_wrist_hold() -> None:
    tracker = WristHoldTracker(max_frames=2, min_wrist_conf=0.4)
    kpts = np.full((8, 3), np.nan)
    kpts[5] = [10.0, 20.0, 0.9]
    kpts[3] = [10.0, 40.0, 0.9]
    w, e, carried = tracker.resolve(kpts, "right")
    assert w is not None and not carried
    missing = np.full((8, 3), np.nan)
    w2, _e2, carried2 = tracker.resolve(missing, "right")
    assert carried2 and w2 is not None
    tracker.resolve(missing, "right")
    w3, _e3, _c3 = tracker.resolve(missing, "right")
    assert w3 is None


def _back_view_kpts() -> np.ndarray:
    k = np.ones((8, 3))
    k[0] = [400, 200, 0.9]
    k[1] = [500, 200, 0.9]
    k[2] = [390, 280, 0.8]
    k[3] = [510, 280, 0.8]
    k[4] = [430, 320, 0.7]
    k[5] = [490, 330, 0.7]
    k[6] = [410, 400, 0.9]
    k[7] = [490, 400, 0.9]
    return k


def test_back_view_hands_not_evaluated() -> None:
    k = _back_view_kpts()
    assert hand_not_visible_reason(k, "left", _VIS_CFG) == "wrist_occluded_by_torso"
    assert hand_not_visible_reason(k, "right", _VIS_CFG) == "wrist_occluded_by_torso"
    assert not hand_is_visible(k, "left", _VIS_CFG)


def test_extended_arm_is_visible() -> None:
    k = _back_view_kpts()
    k[4] = [280, 300, 0.9]
    k[5] = [640, 300, 0.9]
    k[2] = [340, 260, 0.9]
    k[3] = [560, 260, 0.9]
    assert hand_is_visible(k, "left", _VIS_CFG)
    assert hand_is_visible(k, "right", _VIS_CFG)


def test_missing_wrist() -> None:
    k = _back_view_kpts()
    k[4] = [np.nan, np.nan, 0.0]
    assert hand_not_visible_reason(k, "left", _VIS_CFG) == "hand_not_visible"


if __name__ == "__main__":
    test_shift_along_forearm()
    test_pad_and_roundtrip_box()
    test_wrist_hold()
    test_back_view_hands_not_evaluated()
    test_extended_arm_is_visible()
    test_missing_wrist()
    print("ok")
