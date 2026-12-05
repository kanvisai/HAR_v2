"""Gate HOI-DETR: do not evaluate a hand whose wrist/palm is not visible."""
from __future__ import annotations

import numpy as np

LS, RS, LE, RE, LW, RW, LH, RH = range(8)


def _xy(kpts: np.ndarray | None, j: int, min_conf: float) -> np.ndarray | None:
    if kpts is None or j >= len(kpts):
        return None
    if not np.isfinite(kpts[j, :2]).all():
        return None
    conf = float(kpts[j, 2]) if kpts.shape[1] >= 3 else 1.0
    if conf < min_conf:
        return None
    return kpts[j, :2].astype(np.float64)


def point_in_poly(point: np.ndarray, poly: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(poly)
    j = n - 1
    for i in range(n):
        xi, yi = float(poly[i, 0]), float(poly[i, 1])
        xj, yj = float(poly[j, 0]), float(poly[j, 1])
        intersect = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) + 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def torso_quad(kpts: np.ndarray, min_conf: float) -> np.ndarray | None:
    pts = [_xy(kpts, j, min_conf) for j in (LS, RS, RH, LH)]
    if any(p is None for p in pts):
        return None
    return np.stack(pts, axis=0)


def scale_poly(poly: np.ndarray, inset: float) -> np.ndarray:
    """inset>0 shrinks toward centroid; inset<0 expands."""
    c = poly.mean(axis=0)
    return c + (1.0 - float(inset)) * (poly - c)


def palm_from_forearm(
    wrist: np.ndarray, elbow: np.ndarray, offset: float = 0.35
) -> np.ndarray:
    vec = wrist - elbow
    n = float(np.linalg.norm(vec))
    if n < 1e-6:
        return wrist.copy()
    return wrist + float(offset) * vec


def wrist_tucked_on_torso(
    kpts: np.ndarray,
    side: str,
    *,
    min_conf: float,
    max_lateral_frac: float = 0.55,
) -> bool:
    """Wrist between the shoulders, typical of a back-view hidden hand."""
    wrist = _xy(kpts, LW if side == "left" else RW, min_conf)
    ls, rs = _xy(kpts, LS, min_conf), _xy(kpts, RS, min_conf)
    lh, rh = _xy(kpts, LH, min_conf), _xy(kpts, RH, min_conf)
    if wrist is None or ls is None or rs is None:
        return wrist is None
    mid = 0.5 * (ls + rs)
    half_w = 0.5 * float(np.linalg.norm(rs - ls))
    if half_w < 8.0:
        return False
    lateral = abs(float(wrist[0] - mid[0]))
    if lateral >= float(max_lateral_frac) * half_w:
        return False
    y_lo = min(float(ls[1]), float(rs[1])) - 0.20 * half_w
    hip_ys = [p[1] for p in (lh, rh) if p is not None]
    y_hi = max(hip_ys) if hip_ys else float(wrist[1])
    y_hi = y_hi + 0.15 * half_w
    return y_lo <= float(wrist[1]) <= y_hi


def hand_not_visible_reason(kpts: np.ndarray | None, side: str, cfg: dict) -> str | None:
    """
    None → wrist looks evaluable (visible enough to run a hand-object model).
    Otherwise a stable reason string for fusion/UI.
    """
    min_w = float(cfg.get("min_wrist_conf", 0.55))
    min_e = float(cfg.get("min_elbow_conf", 0.50))
    require_elbow = bool(cfg.get("require_elbow", True))
    inset = float(cfg.get("torso_inset", 0.08))
    palm_off = float(cfg.get("palm_vis_offset", 0.35))
    wrist = _xy(kpts, LW if side == "left" else RW, min_w)
    if wrist is None:
        return "hand_not_visible"
    elbow = _xy(kpts, LE if side == "left" else RE, min_e)
    if require_elbow and elbow is None:
        return "hand_not_visible"
    if kpts is None:
        return "hand_not_visible"
    if bool(cfg.get("reject_torso_occlusion", True)):
        if wrist_tucked_on_torso(kpts, side, min_conf=min_w):
            return "wrist_occluded_by_torso"
        quad = torso_quad(kpts, min(min_w, min_e, 0.35))
        if quad is not None:
            body = scale_poly(quad, inset)
            if point_in_poly(wrist, body):
                return "wrist_occluded_by_torso"
            if elbow is not None:
                palm = palm_from_forearm(wrist, elbow, palm_off)
                if point_in_poly(palm, body):
                    return "wrist_occluded_by_torso"
    return None


def hand_is_visible(kpts: np.ndarray | None, side: str, cfg: dict) -> bool:
    return hand_not_visible_reason(kpts, side, cfg) is None
