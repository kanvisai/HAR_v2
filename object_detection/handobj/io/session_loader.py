"""Load Kanvis session chunks (poses_full.npy + frames/) into a timeline."""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

# Reuse HAR pose I/O without importing production pipeline modules at runtime beyond io.
_ROOT = Path(__file__).resolve().parents[3]
_HAR = _ROOT / "har"
_FRAMES = _ROOT / "har_frames"
for p in (_HAR, _FRAMES):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from pocket_filter.io import load_poses_array  # noqa: E402
from hybrid_chunk_loader import (  # noqa: E402
    _ClipVideoCache,
    jpeg_video_frame_index,
    pose_global_sequence_id,
    resolve_overlay_for_frame,
)
from kanvis_sync import _inference_imgsz, _load_playback_poses  # noqa: E402

LS, RS, LE, RE, LW, RW, LH, RH = range(8)


@dataclass
class FrameItem:
    session_id: str
    chunk_id: str
    frame_idx_global: int
    ts_ms: float
    image_path: Path
    kpts: np.ndarray | None  # (8, 3) xy + conf (conf=1 if missing)
    person_bbox: tuple[int, int, int, int] | None
    pose_index: int = 0
    order_in_chunk: int = 0
    video_frame_index: int = 0


@dataclass
class SessionClip:
    session_id: str
    session_dir: Path
    frames: list[FrameItem]
    export_fps: float = 3.0
    dense_poses_by_chunk: dict[str, np.ndarray] = field(default_factory=dict)


def _chunk_sort(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def discover_chunks(session_dir: Path) -> list[Path]:
    return sorted(
        [p for p in session_dir.iterdir() if p.is_dir() and p.name.startswith("chunk_")],
        key=lambda p: _chunk_sort(p.name),
    )


def _read_json(path: Path) -> dict | list:
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _chunk_dense(chunk_meta: dict, fm: dict | None) -> bool:
    if chunk_meta.get("frames_uploaded_from_clip_dense"):
        return True
    if isinstance(fm, dict) and fm.get("frames_source") == "clip_buffer_dense_export":
        return True
    return False


def _norm_to_pixel(
    xy: np.ndarray, w: int, h: int, *, video_space: bool, imgsz: int = 640
) -> tuple[float, float] | None:
    if not np.isfinite(xy).all():
        return None
    x, y = float(xy[0]), float(xy[1])
    if video_space:
        return x * w, y * h
    scale = min(imgsz / max(w, 1), imgsz / max(h, 1))
    pad_x = (imgsz - int(round(w * scale))) // 2
    pad_y = (imgsz - int(round(h * scale))) // 2
    px = x * imgsz
    py = y * imgsz
    return (px - pad_x) / max(scale, 1e-9), (py - pad_y) / max(scale, 1e-9)


def _pose_row_to_kpts(
    row: np.ndarray,
    w: int,
    h: int,
    *,
    video_space: bool,
    imgsz: int = 640,
) -> np.ndarray:
    out = np.full((8, 3), np.nan, dtype=np.float64)
    for j in range(min(8, len(row))):
        p = row[j]
        if p.ndim == 0:
            continue
        if len(p) >= 3:
            conf = float(p[2])
        else:
            conf = 1.0 if np.isfinite(p).all() else 0.0
        pix = _norm_to_pixel(p[:2], w, h, video_space=video_space, imgsz=imgsz)
        if pix is None:
            continue
        out[j, 0], out[j, 1], out[j, 2] = pix[0], pix[1], conf
    return out


def person_bbox_from_kpts(kpts: np.ndarray, w: int, h: int, margin: float = 0.15):
    pts = []
    for j in range(8):
        if np.isfinite(kpts[j, :2]).all() and kpts[j, 2] >= 0.2:
            pts.append((kpts[j, 0], kpts[j, 1]))
    if len(pts) < 3:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    mx, my = margin * w, margin * h
    x0 = int(max(0, min(xs) - mx))
    y0 = int(max(0, min(ys) - my))
    x1 = int(min(w - 1, max(xs) + mx))
    y1 = int(min(h - 1, max(ys) + my))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def frame_ts_ms(
    entry: dict,
    chunk_meta: dict,
    fm_root: dict | None,
    *,
    export_fps: float,
    video_fps: float,
) -> float:
    """Monotonic session time in ms (clip timeline, not double-offset)."""
    clip_t = entry.get("clip_time_seconds")
    if clip_t is not None:
        return float(clip_t) * 1000.0
    vi = jpeg_video_frame_index(chunk_meta, entry, video_fps=video_fps)
    if vi >= 0:
        return vi * 1000.0 / max(video_fps, 1e-6)
    order = int(entry.get("order", 0))
    return order * (1000.0 / max(export_fps, 1e-6))


def _load_manifest(chunk_dir: Path) -> tuple[list[dict], float, dict | None]:
    p = chunk_dir / "frames_meta.json"
    if not p.is_file():
        frames_dir = chunk_dir / "frames"
        if not frames_dir.is_dir():
            return [], 3.0, None
        out = []
        for jpg in sorted(frames_dir.glob("*.jpg")):
            order = int(jpg.stem.split("_")[-1]) if "_" in jpg.stem else len(out)
            out.append({"file": jpg.name, "order": order, "source_index": order})
        return out, 3.0, None
    raw = _read_json(p)
    if isinstance(raw, list):
        return raw, 3.0, None
    fps = float(raw.get("export_fps") or raw.get("process_fps") or 3.0)
    return list(raw.get("frames") or []), fps, raw


def load_session(session_dir: Path, *, only_chunk: str | None = None) -> SessionClip:
    session_dir = session_dir.expanduser().resolve()
    session_id = session_dir.name
    chunks = discover_chunks(session_dir)
    if only_chunk:
        chunks = [c for c in chunks if c.name == only_chunk]
    if not chunks:
        raise FileNotFoundError(f"No chunk_* under {session_dir}")

    frames_out: list[FrameItem] = []
    dense_by_chunk: dict[str, np.ndarray] = {}
    export_fps = 3.0
    global_i = 0
    seen_keys: set[tuple[str, str]] = set()
    imgsz = _inference_imgsz(session_dir)
    playback, pb_valid = _load_playback_poses(session_dir)
    merged: np.ndarray | None = None
    merged_path = session_dir / "merged.npy"
    if merged_path.is_file():
        merged, _ = load_poses_array(merged_path)
    clip_cache = _ClipVideoCache(session_dir / "clip_buffer.mp4")

    for chunk_dir in chunks:
        poses_path = chunk_dir / "poses_full.npy"
        if not poses_path.is_file():
            continue
        poses, _ = load_poses_array(poses_path)
        dense_by_chunk[chunk_dir.name] = poses
        manifest, fps, fm_root = _load_manifest(chunk_dir)
        export_fps = fps
        chunk_meta = _read_json(chunk_dir / "meta.json")
        if not isinstance(chunk_meta, dict):
            chunk_meta = {}
        dense = _chunk_dense(chunk_meta, fm_root if isinstance(fm_root, dict) else None)
        video_fps = float((fm_root or {}).get("video_fps") or 12.0)

        for entry in sorted(manifest, key=lambda e: int(e.get("order", 0))):
            fname = entry.get("file")
            if not fname:
                continue
            jpg = chunk_dir / "frames" / str(fname)
            if not jpg.is_file():
                continue
            dedup_key = (chunk_dir.name, str(fname))
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            bgr = cv2.imread(str(jpg))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            si = int(entry.get("source_index", entry.get("order", 0)))
            si = int(np.clip(si, 0, len(poses) - 1))
            vi = jpeg_video_frame_index(chunk_meta, entry, video_fps=video_fps)
            pose_gi = pose_global_sequence_id(chunk_meta, si)
            overlay, _pose_source, coord_mode = resolve_overlay_for_frame(
                local_pose=poses[si],
                playback=playback,
                pb_valid=pb_valid,
                merged=merged,
                jpeg_video_i=vi,
                pose_global_i=pose_gi,
                dense_jpeg=dense,
                chunk_kmeta=chunk_meta,
                bgr=bgr,
                clip_cache=clip_cache,
            )
            video_space = coord_mode == "video"
            kpts = _pose_row_to_kpts(
                overlay, w, h, video_space=video_space, imgsz=imgsz
            )
            bbox = person_bbox_from_kpts(kpts, w, h)
            ts_ms = frame_ts_ms(
                entry,
                chunk_meta,
                fm_root if isinstance(fm_root, dict) else None,
                export_fps=export_fps,
                video_fps=video_fps,
            )
            frames_out.append(
                FrameItem(
                    session_id=session_id,
                    chunk_id=chunk_dir.name,
                    frame_idx_global=global_i,
                    ts_ms=ts_ms,
                    image_path=jpg,
                    kpts=kpts,
                    person_bbox=bbox,
                    pose_index=si,
                    order_in_chunk=int(entry.get("order", 0)),
                    video_frame_index=vi,
                )
            )
            global_i += 1

    clip_cache.close()
    frames_out.sort(
        key=lambda f: (
            f.ts_ms,
            _chunk_sort(f.chunk_id),
            f.order_in_chunk,
        )
    )
    for i, fr in enumerate(frames_out):
        fr.frame_idx_global = i

    return SessionClip(
        session_id=session_id,
        session_dir=session_dir,
        frames=frames_out,
        export_fps=export_fps,
        dense_poses_by_chunk=dense_by_chunk,
    )


def load_video_clip(video_path: Path) -> SessionClip:
    """Mp4 + poses_full.npy or merged.npy in the same folder (sparse fps)."""
    video_path = video_path.expanduser().resolve()
    parent = video_path.parent
    poses_path = parent / "poses_full.npy"
    if not poses_path.is_file():
        poses_path = parent / "merged.npy"
    if not poses_path.is_file():
        raise FileNotFoundError(f"No poses_full.npy or merged.npy next to {video_path}")
    poses, _ = load_poses_array(poses_path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video_path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 12.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(poses)
    frames_out: list[FrameItem] = []
    T = min(n, len(poses))
    for i in range(T):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        kpts = _pose_row_to_kpts(poses[i], w, h, video_space=True)
        bbox = person_bbox_from_kpts(kpts, w, h)
        frames_out.append(
            FrameItem(
                session_id=parent.name,
                chunk_id="video",
                frame_idx_global=i,
                ts_ms=i * 1000.0 / fps,
                image_path=video_path,
                kpts=kpts,
                person_bbox=bbox,
                pose_index=i,
            )
        )
    cap.release()
    return SessionClip(
        session_id=parent.name,
        session_dir=parent,
        frames=frames_out,
        export_fps=fps,
        dense_poses_by_chunk={"video": poses[:T]},
    )