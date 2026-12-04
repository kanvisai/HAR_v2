#!/usr/bin/env python3
"""Geometry tests for Hands23-style wrist crops (no GPU / HOI-DETR)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.geometry.wrist_crop import (
    WristHoldTracker,
    crop_geometry,
    map_box_from_square,
    padded_square_crop,
    visible_roi,
)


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


if __name__ == "__main__":
    test_shift_along_forearm()
    test_pad_and_roundtrip_box()
    test_wrist_hold()
    print("ok")
