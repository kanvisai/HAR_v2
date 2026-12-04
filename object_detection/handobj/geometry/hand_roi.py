from __future__ import annotations

import numpy as np

LE, RE, LW, RW = 2, 3, 4, 5


def _xy(kpts: np.ndarray, j: int) -> np.ndarray | None:
    if kpts is None or j >= len(kpts):
        return None
    if not np.isfinite(kpts[j, :2]).all():
        return None
    return kpts[j, :2].astype(np.float64)


def square_box(
    center: np.ndarray,
    size: float,
    *,
    img_w: int,
    img_h: int,
) -> tuple[int, int, int, int]:
    half = size / 2.0
    x0 = int(max(0, round(center[0] - half)))
    y0 = int(max(0, round(center[1] - half)))
    x1 = int(min(img_w - 1, round(center[0] + half)))
    y1 = int(min(img_h - 1, round(center[1] + half)))
    if x1 <= x0:
        x1 = min(img_w - 1, x0 + 1)
    if y1 <= y0:
        y1 = min(img_h - 1, y0 + 1)
    return x0, y0, x1, y1


def hand_roi(
    kpts: np.ndarray | None,
    side: str,
    img_w: int,
    img_h: int,
    cfg: dict,
    person_bbox: tuple[int, int, int, int] | None,
) -> tuple[int, int, int, int] | None:
    if kpts is None:
        return None
    ei = LE if side == "left" else RE
    wi = LW if side == "left" else RW
    E = _xy(kpts, ei)
    W = _xy(kpts, wi)
    if W is None:
        return None
    w_conf = float(kpts[wi, 2]) if kpts.shape[1] >= 3 else 1.0
    if w_conf < cfg.get("min_wrist_conf", 0.35):
        return None
    e_conf = float(kpts[ei, 2]) if kpts.shape[1] >= 3 else 1.0
    roi_min = float(cfg.get("roi_min_px", 48))
    roi_max = float(cfg.get("roi_max_px", 220))
    roi_scale = float(cfg.get("roi_scale", 2.5))
    palm_offset = float(cfg.get("palm_offset", 0.35))
    if E is not None and e_conf >= cfg.get("min_elbow_conf", 0.35):
        v = W - E
        L = float(np.linalg.norm(v)) + 1e-6
        center = W + palm_offset * v
        size = float(np.clip(roi_scale * L, roi_min, roi_max))
    else:
        if person_bbox is None:
            center = W
            size = roi_min
        else:
            _, y0, _, y1 = person_bbox
            H = max(1.0, y1 - y0)
            center = W
            size = float(
                np.clip(float(cfg.get("roi_scale_fallback", 0.18)) * H, roi_min, roi_max)
            )
    return square_box(center, size, img_w=img_w, img_h=img_h)


def context_crop(
    person_bbox: tuple[int, int, int, int] | None,
    img_w: int,
    img_h: int,
    expand: float = 0.20,
) -> tuple[int, int, int, int]:
    if person_bbox is None:
        return 0, 0, img_w - 1, img_h - 1
    x0, y0, x1, y1 = person_bbox
    bw, bh = x1 - x0, y1 - y0
    mx, my = expand * bw, expand * bh
    return (
        int(max(0, x0 - mx)),
        int(max(0, y0 - my)),
        int(min(img_w - 1, x1 + mx)),
        int(min(img_h - 1, y1 + my)),
    )


def map_box_to_full(
    box_xyxy: tuple[float, float, float, float],
    roi_xyxy: tuple[int, int, int, int],
) -> tuple[int, int, int, int]:
    """Box in upscaled hand-crop coords -> full frame."""
    rx0, ry0, rx1, ry1 = roi_xyxy
    rw = max(1, rx1 - rx0)
    rh = max(1, ry1 - ry0)
    x0, y0, x1, y1 = box_xyxy
    if max(x1, y1) <= 1.5:
        x0, y0, x1, y1 = x0 * rw, y0 * rh, x1 * rw, y1 * rh
    return (
        int(rx0 + x0),
        int(ry0 + y0),
        int(rx0 + x1),
        int(ry0 + y1),
    )