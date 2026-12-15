"""C1 ``pose_frame_overlay_v1.json`` — solo consumidor (pintado / diagnose; no inferencia)."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEFAULT_FILENAME = "pose_frame_overlay_v1.json"


def overlay_json_path(chunk_dir: Path, chunk_meta: dict[str, Any] | None) -> Path | None:
    chunk_dir = chunk_dir.expanduser().resolve()
    name = DEFAULT_FILENAME
    if isinstance(chunk_meta, dict):
        ref = chunk_meta.get("pose_frame_overlay_v1")
        if isinstance(ref, str) and ref.strip():
            name = ref.strip()
    path = chunk_dir / name
    return path if path.is_file() else None


def load_pose_frame_overlay_by_file(
    chunk_dir: Path,
    chunk_meta: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Devuelve (header, index por nombre de JPEG).

    header puede incluir ``order_is_jpeg_slot_not_pose_row``, etc.
    """
    path = overlay_json_path(chunk_dir, chunk_meta)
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


def overlay_pose_usable(row: dict[str, Any] | None) -> bool | None:
    """``None`` si no hay fila overlay."""
    if not row:
        return None
    if "pose_usable" in row:
        return bool(row["pose_usable"])
    fk = row.get("finite_kp_count")
    if fk is not None:
        try:
            return int(fk) >= 2
        except (TypeError, ValueError):
            pass
    vm = row.get("valid_mask")
    if vm is not None and not bool(vm):
        return False
    return None