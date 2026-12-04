from __future__ import annotations

import numpy as np

LS, RS, LH, RH = 0, 1, 6, 7


def torso_length(kpts: np.ndarray) -> float:
    pts = []
    for j in (LS, RS, LH, RH):
        if np.isfinite(kpts[j, :2]).all():
            pts.append(kpts[j, :2])
    if len(pts) < 2:
        return 80.0
    arr = np.asarray(pts)
    return float(max(40.0, np.linalg.norm(arr.max(0) - arr.min(0))))


def pocket_disk(
    kpts: np.ndarray, side: str, img_w: int, img_h: int
) -> tuple[tuple[float, float], float] | None:
    hip = LH if side == "left" else RH
    if not np.isfinite(kpts[hip, :2]).all():
        return None
    r = 0.22 * torso_length(kpts)
    return (float(kpts[hip, 0]), float(kpts[hip, 1])), r


def wrist_in_pocket(kpts: np.ndarray, side: str) -> bool:
    wrist = 4 if side == "left" else 5
    disk = pocket_disk(kpts, side, 0, 0)
    if disk is None or not np.isfinite(kpts[wrist, :2]).all():
        return False
    (cx, cy), r = disk
    wx, wy = kpts[wrist, 0], kpts[wrist, 1]
    return (wx - cx) ** 2 + (wy - cy) ** 2 <= r**2