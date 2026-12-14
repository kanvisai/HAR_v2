"""Proyección pose C1 → píxeles JPEG (kanvis_pose_chunk_v1 + legacy)."""
from __future__ import annotations

from typing import Any

import numpy as np

SPACE_VIDEO = "video_normalized"
SPACE_LEGACY = "legacy_infer_xy_over_native_wh"
SCHEMA_V1 = "kanvis_pose_chunk_v1"


def _f(meta: dict[str, Any], key: str) -> float | None:
    v = meta.get(key)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pose_space_from_meta(
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
) -> str:
    """Lee pose_coordinate_space de meta.json o cabecera frames_meta."""
    for src in (chunk_meta, frames_meta_root or {}):
        raw = src.get("pose_coordinate_space")
        if isinstance(raw, str) and raw.strip():
            return raw.strip()
    return SPACE_LEGACY


def legacy_prep_to_native_scale(
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
    *,
    jpeg_w: int,
    jpeg_h: int,
) -> tuple[float, float]:
    """
    Escala norm legacy (infer/W_nativo) → video_normalized efectivo.

    px = x_norm * jpeg_w * sx  con sx = W_nat / W_prep (C1), y análogo en Y.
    """
    w_nat = _f(chunk_meta, "packet_frame_width") or _f(chunk_meta, "frame_width")
    h_nat = _f(chunk_meta, "packet_frame_height") or _f(chunk_meta, "frame_height")
    if w_nat is None and frames_meta_root:
        w_nat = _f(frames_meta_root, "jpeg_width") or _f(frames_meta_root, "frame_width")
    if h_nat is None and frames_meta_root:
        h_nat = _f(frames_meta_root, "frame_height")
    if w_nat is None or h_nat is None:
        w_nat = float(jpeg_w)
        h_nat = float(jpeg_h)

    w_prep = _f(chunk_meta, "inference_prepare_max_width") or 640.0
    h_prep = _f(chunk_meta, "inference_prepare_max_height") or 360.0
    if w_prep <= 0:
        w_prep = 640.0
    if h_prep <= 0:
        h_prep = 360.0
    sx = w_nat / w_prep
    sy = h_nat / h_prep
    return sx, sy


def apply_pose_xy_correction(
    xy: np.ndarray,
    *,
    space: str,
    sx: float,
    sy: float,
) -> np.ndarray:
    """Corrige x,y normalizados in-place lógica (devuelve copia 2-vector)."""
    out = np.asarray(xy, dtype=np.float64).copy()
    if not np.isfinite(out).all():
        return out
    if space == SPACE_LEGACY:
        out[0] *= sx
        out[1] *= sy
    return out


def norm_to_jpeg_pixels(
    x: float,
    y: float,
    jpeg_w: int,
    jpeg_h: int,
    *,
    space: str,
    legacy_sx: float,
    legacy_sy: float,
    video_space: bool,
    imgsz: int = 640,
) -> tuple[float, float] | None:
    """
    Unifica video_normalized (nuevo C1) y legacy_infer_xy_over_native_wh.
    """
    if not np.isfinite((x, y)).all():
        return None
    if space == SPACE_LEGACY:
        x = x * legacy_sx
        y = y * legacy_sy
    if video_space:
        return x * jpeg_w, y * jpeg_h
    scale = min(imgsz / max(jpeg_w, 1), imgsz / max(jpeg_h, 1))
    pad_x = (imgsz - int(round(jpeg_w * scale))) // 2
    pad_y = (imgsz - int(round(jpeg_h * scale))) // 2
    px = x * imgsz
    py = y * imgsz
    return (px - pad_x) / max(scale, 1e-9), (py - pad_y) / max(scale, 1e-9)