"""C1 ``pose_frame_link_v1.json``: fila de poses_full y tamaño real de cada JPEG."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_FILENAME = "pose_frame_link_v1.json"
RULE_VIDEO_NORMALIZED_V1 = "video_normalized_v1"
RULE_LEGACY_INFER_V1 = "legacy_infer_xy_over_native_wh_v1"


def link_json_path(chunk_dir: Path, chunk_meta: dict[str, Any] | None) -> Path | None:
    chunk_dir = chunk_dir.expanduser().resolve()
    name = DEFAULT_FILENAME
    if isinstance(chunk_meta, dict):
        ref = chunk_meta.get("pose_frame_link_v1")
        if isinstance(ref, str) and ref.strip():
            name = ref.strip()
    path = chunk_dir / name
    return path if path.is_file() else None


def load_pose_frame_link_by_file(
    chunk_dir: Path,
    chunk_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    path = link_json_path(chunk_dir, chunk_meta)
    if path is None:
        return {}, {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {}, {}
    frames = raw.get("frames")
    if not isinstance(frames, list):
        return {}, {}
    header = {k: v for k, v in raw.items() if k != "frames"}
    by_file: dict[str, Any] = {}
    for row in frames:
        if not isinstance(row, dict):
            continue
        fname = row.get("file")
        if fname:
            by_file[str(fname)] = row
    return header, by_file


def link_pose_row_index(row: dict[str, Any] | None) -> int | None:
    if not row:
        return None
    raw = row.get("poses_full_row_index", row.get("source_index"))
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def link_pose_usable(row: dict[str, Any] | None) -> bool | None:
    """``False`` si C1 marca la fila sin pose. ``None`` si no hay entrada."""
    if not row:
        return None
    if "pose_usable" in row:
        return bool(row["pose_usable"])
    if row.get("shoulder_left_xy") is None and "shoulder_left_xy" in row:
        return False
    fk = row.get("finite_kp_count")
    if fk is not None:
        try:
            return int(fk) >= 2
        except (TypeError, ValueError):
            return False
    return None


def link_prep_size(header: dict[str, Any] | None) -> tuple[float, float] | None:
    if not header:
        return None
    try:
        w = float(header.get("prep_width") or 0)
        h = float(header.get("prep_height") or 0)
    except (TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return w, h


def link_jpeg_size(row: dict[str, Any] | None) -> tuple[int, int] | None:
    if not row:
        return None
    try:
        w = int(row["jpeg_width"])
        h = int(row["jpeg_height"])
    except (KeyError, TypeError, ValueError):
        return None
    if w <= 0 or h <= 0:
        return None
    return w, h


def link_keypoints_px_to_kpts(row: dict[str, Any] | None) -> np.ndarray | None:
    """``keypoints_px`` del enlace: 8 joints en píxeles del bitmap (sin reescalar)."""
    if not row:
        return None
    raw = row.get("keypoints_px")
    if not isinstance(raw, list) or not raw:
        return None
    out = np.full((8, 3), np.nan, dtype=np.float64)
    for j, pt in enumerate(raw[:8]):
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, ValueError):
            continue
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        conf = 1.0
        if len(pt) >= 3:
            try:
                c = float(pt[2])
                if np.isfinite(c):
                    conf = c
            except (TypeError, ValueError):
                pass
        out[j, 0], out[j, 1], out[j, 2] = x, y, conf
    if not np.isfinite(out[:, :2]).any():
        return None
    return out
