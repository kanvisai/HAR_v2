from __future__ import annotations

import numpy as np

LS, RS, LE, RE, LW, RW, LH, RH = 0, 1, 2, 3, 4, 5, 6, 7

_WRIST_JOINT = {"left": LW, "right": RW}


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


def wrist_near_pocket_disk(
    kpts: np.ndarray, wrist_side: str, pocket_side: str
) -> bool:
    """Muñeca de `wrist_side` dentro del disco de cadera `pocket_side`."""
    wrist = _WRIST_JOINT[wrist_side]
    disk = pocket_disk(kpts, pocket_side, 0, 0)
    if disk is None or not np.isfinite(kpts[wrist, :2]).all():
        return False
    (cx, cy), r = disk
    wx, wy = kpts[wrist, 0], kpts[wrist, 1]
    return (wx - cx) ** 2 + (wy - cy) ** 2 <= r**2


def wrist_in_pocket(kpts: np.ndarray, side: str) -> bool:
    """Compat: misma muñeca y cadera del mismo lado."""
    return wrist_near_pocket_disk(kpts, side, side)


def torso_bbox(kpts: np.ndarray) -> tuple[float, float, float, float] | None:
    pts = []
    for j in (LS, RS, LH, RH):
        if np.isfinite(kpts[j, :2]).all():
            pts.append(kpts[j, :2])
    if len(pts) < 2:
        return None
    arr = np.asarray(pts)
    x0, y0 = arr.min(0)
    x1, y1 = arr.max(0)
    pad = 0.08 * torso_length(kpts)
    return float(x0 - pad), float(y0 - pad), float(x1 + pad), float(y1 + pad)


def wrist_in_torso(kpts: np.ndarray, wrist_side: str) -> bool:
    box = torso_bbox(kpts)
    wrist = _WRIST_JOINT[wrist_side]
    if box is None or not np.isfinite(kpts[wrist, :2]).all():
        return False
    x0, y0, x1, y1 = box
    wx, wy = kpts[wrist, 0], kpts[wrist, 1]
    return x0 <= wx <= x1 and y0 <= wy <= y1


def classify_wrist_zone(kpts: np.ndarray, wrist_side: str) -> str:
    """
    Zona coarse de la muñeca: left_pocket | right_pocket | torso | free | unknown.
    Prioridad: bolsillo del mismo brazo, bolsillo contrario, torso, libre.
    """
    wrist = _WRIST_JOINT[wrist_side]
    if not np.isfinite(kpts[wrist, :2]).all():
        return "unknown"
    if wrist_near_pocket_disk(kpts, wrist_side, wrist_side):
        return f"{wrist_side}_pocket"
    other = "right" if wrist_side == "left" else "left"
    if wrist_near_pocket_disk(kpts, wrist_side, other):
        return f"{other}_pocket"
    if wrist_in_torso(kpts, wrist_side):
        return "torso"
    return "free"