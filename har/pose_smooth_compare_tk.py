#!/usr/bin/env python3
"""
Comparador original vs suavizado (tkinter).

Modo npy: izquierda original, derecha filtrado.
Abrir mp4: usa merged.npy (o poses_full) del mismo clip; derecha mediana + estabilización por defecto.

Uso:
  cd har
  .venv/bin/python3 pose_smooth_compare_tk.py
  .venv/bin/python3 pose_smooth_compare_tk.py /path/poses_full.npy

Espacio: pausa/play. Flechas / slider: frame. RePag/AvPág: marca gesto prev/sig.
  [ / ]: gesto prev/sig. Ir a frame npy en barra inferior. Ctrl+S / Q.

CLI sin ventana:
  .venv/bin/python3 pose_smooth_compare_tk.py clip/poses_full.npy --save
  .venv/bin/python3 pose_smooth_compare_tk.py clip/poses_full.npy --save /tmp/out.npy --window 7
"""
from __future__ import annotations

import argparse
import json
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from har_actions.pose import (
    BONES,
    clip_directory,
    content_frame_range,
    count_valid_joints,
    format_time,
    fps_and_video,
    frame_aspect,
    smooth_poses_pipeline,
)
from har_actions.pose_filters import smooth_poses as kalman_smooth_poses
from pocket_filter.io import load_poses_array

PANEL_W_DEFAULT = 640
PANEL_H_DEFAULT = 520
MIN_PANEL_W = 320
MIN_PANEL_H = 240
# Espacio reservado bajo los paneles (toolbars + slider + navegación + hint).
UI_CHROME_MIN_H = 340
BBOX_COLOR = (60, 255, 140)
HTB_GREEN = (50, 210, 100)
HTB_PANEL_MIN_W = 300
HTB_PANEL_MAX_W = 440
DEFAULT_BROWSE_DIR = Path(
    "/home/debian/Documentos/Kanvis/falsos positivos 28noviembre"
)
BG = (18, 18, 22)
BONE = (40, 210, 255)
JOINT = (0, 140, 255)
WRIST_JOINT = (255, 120, 80)
RAW_GHOST = (90, 70, 70)
RAW_WRIST_GHOST = (200, 60, 60)

LEGACY_ACTION_ES: dict[str, str] = {
    "walk": "Caminar",
    "stop": "Parado",
    "arm_swing": "Braceo",
    "carry": "Llevar",
    "hand_up": "Mano arriba",
    "turn_torso": "Giro torso",
    "hand_to_body": "HTB (legacy)",
}


def _shift_htb_detail_to_clip(detail: dict, t_offset_s: float) -> None:
    if t_offset_s <= 0:
        return
    for arm in detail.get("arms") or []:
        for key in ("approach_interval_s", "interval_s"):
            iv = arm.get(key)
            if not iv:
                continue
            arm[key] = [
                (float(iv[0]) + t_offset_s) if iv[0] is not None else None,
                (float(iv[1]) + t_offset_s) if iv[1] is not None else None,
            ]
        if arm.get("t_start_s") is not None:
            arm["t_start_s"] = float(arm["t_start_s"]) + t_offset_s
        if arm.get("t_end_s") is not None:
            arm["t_end_s"] = float(arm["t_end_s"]) + t_offset_s
    for ap in detail.get("arm_phases") or []:
        for key in ("t_extended_s", "t_tucked_s"):
            if ap.get(key) is not None:
                ap[key] = round(float(ap[key]) + t_offset_s, 3)


def _dialog_initial_dir(preferred: Path | None = None) -> str:
    if preferred is not None and preferred.is_dir():
        return str(preferred)
    if DEFAULT_BROWSE_DIR.is_dir():
        return str(DEFAULT_BROWSE_DIR)
    return str(Path.home())


def _sync_block(directory: Path) -> dict | None:
    meta_path = directory / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    block = meta.get("frontend_playback") or meta
    sync = block.get("sync")
    return sync if isinstance(sync, dict) else None


def _sync_float(sync: dict | None, key: str, default: float = 0.0) -> float:
    """meta.json puede traer claves con valor JSON ``null``."""
    if not sync:
        return default
    raw = sync.get(key, default)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _load_playback_poses(session_dir: Path) -> tuple[np.ndarray | None, dict]:
    """Una fila por frame de vídeo (playback_poses.json), alineado al mp4."""
    path = session_dir / "playback_poses.json"
    if not path.is_file():
        return None, {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None, {}
    frames = data.get("frames") or []
    out = np.full((len(frames), 8, 2), np.nan, dtype=np.float64)
    timeline_s = np.full(len(frames), np.nan, dtype=np.float64)
    valid_flags = np.ones(len(frames), dtype=bool)
    for index, frame in enumerate(frames):
        pt = frame.get("pose_timeline_time_s")
        if pt is not None:
            try:
                timeline_s[index] = float(pt)
            except (TypeError, ValueError):
                pass
        if "valid" in frame:
            valid_flags[index] = bool(frame.get("valid"))
        kps = frame.get("kps")
        if not kps:
            continue
        for joint, pt in enumerate(kps):
            if joint >= 8 or pt is None:
                continue
            try:
                x, y = pt[0], pt[1]
            except (TypeError, IndexError):
                continue
            if x is None or y is None:
                continue
            out[index, joint, 0] = float(x)
            out[index, joint, 1] = float(y)
    meta = {
        "frame_width": float(data.get("frame_width") or 0),
        "frame_height": float(data.get("frame_height") or 0),
        "coordinate_space": str(data.get("coordinate_space") or "normalized_0_1"),
        "frames_count": int(data.get("frames_count") or len(frames)),
        "pose_timeline_time_s": timeline_s,
        "valid_flags": valid_flags,
    }
    return out, meta


def _inference_imgsz(session_dir: Path) -> int:
    bundle = session_dir / "pose_bundle.json"
    if bundle.is_file():
        try:
            data = json.loads(bundle.read_text(encoding="utf-8"))
            return int(data.get("imgsz") or 640)
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass
    return 640


def _letterbox_params(frame_w: int, frame_h: int, imgsz: int) -> tuple[float, int, int]:
    scale = min(imgsz / max(frame_w, 1), imgsz / max(frame_h, 1))
    new_w = int(round(frame_w * scale))
    new_h = int(round(frame_h * scale))
    pad_x = (imgsz - new_w) // 2
    pad_y = (imgsz - new_h) // 2
    return scale, pad_x, pad_y


def _norm_to_pixel(
    x: float,
    y: float,
    *,
    frame_w: int,
    frame_h: int,
    aspect: float,
    coord_mode: str,
    imgsz: int,
    lb_scale: float,
    lb_pad_x: int,
    lb_pad_y: int,
) -> tuple[int, int]:
    if coord_mode == "har":
        return int(round(x * aspect * frame_h)), int(round(y * frame_h))
    if coord_mode == "letterbox":
        px = x * imgsz
        py = y * imgsz
        return (
            int(round((px - lb_pad_x) / max(lb_scale, 1e-9))),
            int(round((py - lb_pad_y) / max(lb_scale, 1e-9))),
        )
    return int(round(x * frame_w)), int(round(y * frame_h))


def _pose_to_pixels(
    pose: np.ndarray,
    frame_w: int,
    frame_h: int,
    *,
    aspect: float,
    coord_mode: str,
    imgsz: int,
) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    scale, pad_x, pad_y = _letterbox_params(frame_w, frame_h, imgsz)
    out = np.full_like(pose, np.nan)
    for index in range(pose.shape[0]):
        if not np.isfinite(pose[index]).all():
            continue
        x, y = float(pose[index, 0]), float(pose[index, 1])
        px, py = _norm_to_pixel(
            x,
            y,
            frame_w=frame_w,
            frame_h=frame_h,
            aspect=aspect,
            coord_mode=coord_mode,
            imgsz=imgsz,
            lb_scale=scale,
            lb_pad_x=pad_x,
            lb_pad_y=pad_y,
        )
        out[index, 0] = px
        out[index, 1] = py
    return out


def _bbox_xyxy_from_pose_pixels(pose_px: np.ndarray, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    valid = pose_px[np.isfinite(pose_px).all(axis=1)]
    if len(valid) < 2:
        return None
    x0 = int(max(0, np.min(valid[:, 0]) - 0.04 * frame_w))
    y0 = int(max(0, np.min(valid[:, 1]) - 0.04 * frame_h))
    x1 = int(min(frame_w - 1, np.max(valid[:, 0]) + 0.04 * frame_w))
    y1 = int(min(frame_h - 1, np.max(valid[:, 1]) + 0.04 * frame_h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def _find_poses_for_video(video: Path) -> Path | None:
    """Localiza merged.npy o poses_full.npy asociado al mp4 Kanvis."""
    directory = video.parent
    merged = directory / "merged.npy"
    if merged.is_file():
        return merged
    same_dir = directory / "poses_full.npy"
    if same_dir.is_file():
        return same_dir
    for candidate in sorted(directory.glob("chunk_*/poses_full.npy")):
        return candidate
    for candidate in sorted(directory.rglob("user_*/poses_full.npy")):
        return candidate
    return None


def _infer_dense_video_pose_index(
    poses: np.ndarray,
    raw_on_video: np.ndarray | None,
    poses_path: Path | None,
    session_dir: Path,
) -> bool:
    """merged.npy denso Kanvis: fila i = frame i del mp4 (no usar pose_offset)."""
    if poses_path is not None and poses_path.name == "merged.npy":
        meta_path = session_dir / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                meta = {}
            if meta.get("clip_dense_frame_coverage_complete"):
                return True
            if meta.get("triton_pose_extract_at_close"):
                return True
    if raw_on_video is None or len(raw_on_video) < 2:
        return False
    sample_idx = sorted(
        {
            i
            for i in (
                0,
                1,
                2,
                10,
                30,
                60,
                120,
                min(200, len(poses) - 1),
                len(poses) - 1,
            )
            if 0 <= i < len(poses) and i < len(raw_on_video)
        }
    )
    for vi in sample_idx:
        a = poses[vi, :, :2]
        b = raw_on_video[vi, :, :2]
        if a.shape != b.shape or not np.allclose(
            a, b, rtol=0.0, atol=5e-4, equal_nan=True
        ):
            return False
    return True


def _pose_index_for_video_frame(
    video_frame: int,
    *,
    video_fps: float,
    pose_fps: float,
    n_poses: int,
    sync: dict | None,
    one_to_one: bool,
    dense_video_index: bool = False,
) -> int | None:
    if dense_video_index:
        if video_frame < 0 or video_frame >= n_poses:
            return None
        return video_frame
    if one_to_one:
        if video_frame < 0 or video_frame >= n_poses:
            return None
        return video_frame
    offset = _sync_float(sync, "pose_offset_seconds", 0.0)
    t_pose = video_frame / max(video_fps, 1e-6) - offset
    pose_i = int(round(t_pose * pose_fps))
    if pose_i < 0 or pose_i >= n_poses:
        return None
    return pose_i


def _video_overlay_range(
    *,
    n_poses: int,
    n_video: int,
    video_fps: float,
    pose_fps: float,
    pose_first: int,
    pose_last: int,
    sync: dict | None,
    one_to_one: bool,
) -> tuple[int, int, bool]:
    """Rango del slider en frames de vídeo. ``index_is_video`` indica el eje del índice."""
    if one_to_one:
        last = min(n_poses, n_video) - 1
        return pose_first, max(pose_first, last), False
    offset = _sync_float(sync, "pose_offset_seconds", 0.0)
    start_s = _sync_float(sync, "overlay_start_video_time_s", offset)
    end_s = (sync or {}).get("overlay_end_video_time_s")
    vf0 = int(round(start_s * video_fps))
    if end_s is not None:
        vf1 = int(round(float(end_s) * video_fps))
    else:
        t_end = pose_last / max(pose_fps, 1e-6) + offset
        vf1 = int(round(t_end * video_fps))
    vf0 = int(np.clip(vf0, 0, max(0, n_video - 1)))
    vf1 = int(np.clip(vf1, vf0, max(0, n_video - 1)))
    return vf0, vf1, True


def _draw_skeleton_norm(
    image: np.ndarray,
    pose: np.ndarray,
    *,
    bone_color: tuple[int, int, int],
    joint_color: tuple[int, int, int],
    wrist_color: tuple[int, int, int],
    aspect: float,
    coord_mode: str,
    imgsz: int,
    bone_th: int = 3,
    joint_r: int = 5,
    wrist_r: int = 7,
    draw_bbox: bool = False,
) -> None:
    height, width = image.shape[:2]
    pose = np.asarray(pose, dtype=np.float64)
    if count_valid_joints(pose) < 2:
        return
    pix = _pose_to_pixels(pose, width, height, aspect=aspect, coord_mode=coord_mode, imgsz=imgsz)
    if draw_bbox:
        box = _bbox_xyxy_from_pose_pixels(pix, width, height)
        if box is not None:
            cv2.rectangle(image, (box[0], box[1]), (box[2], box[3]), BBOX_COLOR, 2, cv2.LINE_AA)
    _draw_skeleton(
        image,
        pix,
        bone_color=bone_color,
        joint_color=joint_color,
        wrist_color=wrist_color,
        bone_th=bone_th,
        joint_r=joint_r,
        wrist_r=wrist_r,
    )


def _letterbox_bgr(frame: np.ndarray, panel_w: int, panel_h: int) -> np.ndarray:
    height, width = frame.shape[:2]
    if width < 1 or height < 1:
        out = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
        out[:] = BG
        return out
    scale = min(panel_w / width, panel_h / height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    canvas[:] = BG
    x0 = (panel_w - new_w) // 2
    y0 = (panel_h - new_h) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def _render_on_video(
    frame_bgr: np.ndarray | None,
    pose: np.ndarray,
    *,
    title: str,
    frame: int,
    fps: float,
    panel_w: int,
    panel_h: int,
    aspect: float,
    coord_mode: str,
    imgsz: int,
    ghost: np.ndarray | None = None,
    footer_extra: str = "",
    show_video: bool = True,
    draw_bbox: bool = True,
) -> Image.Image:
    if show_video and frame_bgr is not None:
        canvas = frame_bgr.copy()
    else:
        h, w = (frame_bgr.shape[:2] if frame_bgr is not None else (720, 1280))
        canvas = np.zeros((h, w, 3), dtype=np.uint8)
        canvas[:] = BG
    if ghost is not None and count_valid_joints(ghost) >= 2:
        _draw_skeleton_norm(
            canvas,
            ghost,
            bone_color=RAW_GHOST,
            joint_color=(55, 55, 60),
            wrist_color=RAW_WRIST_GHOST,
            aspect=aspect,
            coord_mode=coord_mode,
            imgsz=imgsz,
            bone_th=2,
            joint_r=4,
            wrist_r=8,
            draw_bbox=False,
        )
    if count_valid_joints(pose) >= 2:
        _draw_skeleton_norm(
            canvas,
            pose,
            bone_color=BONE,
            joint_color=JOINT,
            wrist_color=WRIST_JOINT,
            aspect=aspect,
            coord_mode=coord_mode,
            imgsz=imgsz,
            draw_bbox=draw_bbox,
        )
    boxed = _letterbox_bgr(canvas, panel_w, panel_h)
    rgb = cv2.cvtColor(boxed, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = font
    draw.rectangle([0, 0, panel_w, 44], fill=(12, 12, 16))
    draw.text((12, 10), title, font=font, fill=(240, 240, 240))
    clock = format_time(frame / max(fps, 1e-6))
    foot = f"{clock}  frame vídeo {frame}"
    if footer_extra:
        foot += f"  |  {footer_extra}"
    draw.text((12, panel_h - 28), foot, font=small, fill=(200, 200, 200))
    if ghost is not None and count_valid_joints(pose) >= 2:
        draw.text((12, 48), "rojo=original  cian=filtrado", font=small, fill=(180, 140, 140))
    return pil


def _shift_pose_pair(
    primary: np.ndarray,
    secondary: np.ndarray | None = None,
    *,
    panel_w: int = PANEL_W_DEFAULT,
    panel_h: int = PANEL_H_DEFAULT,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Misma escala/zoom para comparar dos poses (coords normalizadas)."""
    primary = np.asarray(primary, dtype=np.float64)
    pts = []
    for p in (primary, secondary) if secondary is not None else (primary,):
        if p is None:
            continue
        v = p[np.isfinite(p).all(axis=1)]
        if len(v):
            pts.append(v)
    if not pts:
        return primary.copy(), None
    stacked = np.vstack(pts)
    x0, y0 = stacked.min(axis=0)
    x1, y1 = stacked.max(axis=0)
    dx = max(float(x1 - x0), 0.05)
    dy = max(float(y1 - y0), 0.05)
    margin = 0.1
    x0 -= dx * margin
    y0 -= dy * margin
    dx *= 1 + 2 * margin
    dy *= 1 + 2 * margin
    scale = min((panel_w - 36) / dx, (panel_h - 72) / dy)

    def _map(pose: np.ndarray) -> np.ndarray:
        out = pose.copy()
        out[:, 0] = (pose[:, 0] - x0) * scale + 18
        out[:, 1] = (pose[:, 1] - y0) * scale + 56
        return out

    sec = _map(secondary) if secondary is not None else None
    return _map(primary), sec


def _draw_skeleton(
    image: np.ndarray,
    shifted: np.ndarray,
    *,
    bone_color: tuple[int, int, int],
    joint_color: tuple[int, int, int],
    wrist_color: tuple[int, int, int],
    bone_th: int = 3,
    joint_r: int = 5,
    wrist_r: int = 7,
) -> None:
    wrist_ix = {4, 5}
    for a, b in BONES:
        if not (np.isfinite(shifted[a]).all() and np.isfinite(shifted[b]).all()):
            continue
        p1 = (int(shifted[a, 0]), int(shifted[a, 1]))
        p2 = (int(shifted[b, 0]), int(shifted[b, 1]))
        cv2.line(image, p1, p2, bone_color, bone_th, cv2.LINE_AA)
    for index, point in enumerate(shifted):
        if not np.isfinite(point).all():
            continue
        center = (int(point[0]), int(point[1]))
        if index in wrist_ix:
            color, radius = wrist_color, wrist_r
        else:
            color, radius = joint_color, joint_r
        cv2.circle(image, center, radius, color, -1, cv2.LINE_AA)


def _wrist_speed_rms(poses: np.ndarray, wrist: int = 5) -> float:
    d = np.diff(poses[:, wrist], axis=0)
    d = d[np.isfinite(d).all(axis=1)]
    if len(d) < 1:
        return 0.0
    return float(np.sqrt(np.mean(d**2)))


def _frame_max_delta(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a).all(axis=1) & np.isfinite(b).all(axis=1)
    if not np.any(m):
        return 0.0
    return float(np.max(np.linalg.norm(a[m] - b[m], axis=1)))


def _render_pose(
    pose: np.ndarray,
    *,
    title: str,
    frame: int,
    fps: float,
    panel_w: int,
    panel_h: int,
    ghost: np.ndarray | None = None,
    footer_extra: str = "",
) -> Image.Image:
    """Esqueleto con zoom al cuerpo; opcional fantasma (original) encima del filtrado."""
    pose = np.asarray(pose, dtype=np.float64)
    image = np.zeros((panel_h, panel_w, 3), dtype=np.uint8)
    image[:] = BG
    show_empty = count_valid_joints(pose) < 2 and (
        ghost is None or count_valid_joints(ghost) < 2
    )
    shifted, ghost_s = _shift_pose_pair(pose, ghost, panel_w=panel_w, panel_h=panel_h)
    if ghost_s is not None:
        _draw_skeleton(
            image,
            ghost_s,
            bone_color=RAW_GHOST,
            joint_color=(55, 55, 60),
            wrist_color=RAW_WRIST_GHOST,
            bone_th=2,
            joint_r=4,
            wrist_r=8,
        )
    _draw_skeleton(
        image,
        shifted,
        bone_color=BONE,
        joint_color=JOINT,
        wrist_color=WRIST_JOINT,
    )

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    from PIL import ImageDraw, ImageFont

    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
        small = font
    draw.rectangle([0, 0, panel_w, 44], fill=(12, 12, 16))
    draw.text((12, 10), title, font=font, fill=(240, 240, 240))
    clock = format_time(frame / max(fps, 1e-6))
    foot = f"{clock}  frame {frame}"
    if footer_extra:
        foot += f"  |  {footer_extra}"
    draw.text((12, panel_h - 28), foot, font=small, fill=(200, 200, 200))
    if show_empty:
        draw.text((panel_w // 2 - 80, panel_h // 2), "Sin datos", font=font, fill=(140, 140, 150))
    if ghost_s is not None and not show_empty:
        draw.text((12, 48), "rojo=original  cian=filtrado", font=small, fill=(180, 140, 140))
    return pil


def _smooth_poses(poses: np.ndarray, window: int, *, stabilize: bool) -> np.ndarray:
    return smooth_poses_pipeline(poses, window=window, stabilize=stabilize)


def _pack_for_save(smoothed_xy: np.ndarray, raw_file: np.ndarray) -> np.ndarray:
    """Conserva forma del archivo original (p. ej. conf en canal 3)."""
    if raw_file.ndim == 3 and raw_file.shape[2] >= 3 and raw_file.shape[:2] == smoothed_xy.shape[:2]:
        out = raw_file.astype(np.float64, copy=True)
        out[:, :, :2] = smoothed_xy
        return out
    return smoothed_xy.astype(np.float64, copy=False)


def _default_save_path(
    source: Path,
    window: int,
    *,
    stabilize: bool,
    method: str,
) -> Path:
    stem = source.stem
    if method.startswith("kalman"):
        tag = method
        name = f"{stem}_{tag}.npy" if stem != "poses_full" else f"poses_full_{tag}.npy"
        return source.with_name(name)
    wtag = "off" if window < 3 else str(window)
    stab = "_stab" if stabilize else ""
    if stem == "poses_full":
        name = f"poses_full_smoothed_w{wtag}{stab}.npy"
    else:
        name = f"{stem}_smoothed_w{wtag}{stab}.npy"
    return source.with_name(name)


def _filter_title(method: str) -> str:
    return {
        "median": "Mediana",
        "kalman_train": "Kalman train",
        "kalman_viz": "Kalman viz",
    }.get(method, method)


_WRIST_TINT = {
    "left": (255, 210, 175),
    "right": (175, 215, 255),
}


def _arm_phases_numbered(phase_rows: list[dict]) -> list[tuple[dict, int, int]]:
    by_wrist: dict[str, list[dict]] = {}
    for ap in phase_rows:
        w = str(ap.get("wrist", "?"))
        by_wrist.setdefault(w, []).append(ap)
    numbered: list[tuple[dict, int, int]] = []
    for wrist in sorted(by_wrist.keys(), key=lambda k: (0 if k == "right" else 1, k)):
        items = sorted(by_wrist[wrist], key=lambda a: int(a.get("frame_extended") or 0))
        total = len(items)
        for i, ap in enumerate(items, start=1):
            numbered.append((ap, i, total))
    return numbered


def _phase_active(
    ap: dict,
    *,
    current_t_s: float,
    current_frame: int | None,
    phase_now: str,
) -> str | None:
    fc = ap.get("frame_confirm", ap.get("frame_extended"))
    ft = ap.get("frame_tucked")
    te, tt = ap.get("t_extended_s"), ap.get("t_tucked_s")
    tc = ap.get("t_confirm_s")
    if current_frame is not None and fc is not None and ft is not None:
        cf = int(current_frame)
        if cf == int(ft):
            return "recogido"
        if cf == int(fc):
            return "extendido"
        if int(fc) < cf < int(ft):
            return "recogiendo"
    if tc is not None and tt is not None:
        t = float(current_t_s)
        dt = 1.0 / 30.0
        if abs(t - float(tc)) <= dt:
            return "extendido"
        if abs(t - float(tt)) <= dt:
            return "recogido"
        if float(tc) < t < float(tt):
            return "recogiendo"
    if phase_now == "retracting" and fc is not None and ft is not None:
        if current_frame is not None and int(fc) < int(current_frame) < int(ft):
            return "recogiendo"
        if tc is not None and tt is not None and float(tc) < current_t_s < float(tt):
            return "recogiendo"
    return None


def _render_htb_panel(
    detail: dict | None,
    *,
    panel_w: int,
    panel_h: int,
    current_t_s: float,
    at_playhead: dict | None,
    legacy_at: list | None = None,
    current_frame: int | None = None,
) -> Image.Image:
    from PIL import ImageDraw, ImageFont

    img = Image.new("RGB", (panel_w, panel_h), (14, 16, 18))
    draw = ImageDraw.Draw(img)
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 24)
        head_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 18)
        body_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
    except OSError:
        title_font = head_font = body_font = small_font = ImageFont.load_default()

    at_ph = at_playhead or {}
    phase_now = at_ph.get("phase", "none")
    phase_rows = (detail or {}).get("arm_phases") or []
    fsm_ph = (detail or {}).get("fsm_playhead") or {}
    phase_map = {"extended": "extendido", "retracting": "recogiendo", "tucked": "recogido"}
    now_active: str | None = phase_map.get(fsm_ph.get("phase")) if detail and detail.get("arm_reach_fsm") else None
    if now_active is None:
        for ap, _idx, _total in _arm_phases_numbered(phase_rows):
            act = _phase_active(
                ap, current_t_s=current_t_s, current_frame=current_frame, phase_now=phase_now
            )
            if act:
                now_active = act
                break
    if now_active is None and phase_now in ("extended", "retracting", "tucked"):
        now_active = phase_map.get(phase_now)

    y = 10
    title = "HAR2 · brazo" if detail and detail.get("arm_reach_fsm") else "HAR2"
    draw.text((14, y), title, font=title_font, fill=(200, 205, 215))
    y += 32
    if detail and detail.get("arm_reach_fsm") and fsm_ph.get("per_arm"):
        bits = []
        for arm in ("right", "left"):
            pa = fsm_ph["per_arm"].get(arm) or {}
            if pa.get("phase") not in (None, "", "none"):
                e = pa.get("E")
                e_s = f" E={e:.2f}" if e is not None else ""
                bits.append(f"{pa.get('state_name', '?')[:4]} {arm[0].upper()}{e_s}")
        if bits:
            draw.text((14, y), " ".join(bits), font=small_font, fill=(140, 175, 200))
            y += 20
    if detail is None:
        draw.text((14, y), "Abre merged/mp4.", font=body_font, fill=(150, 155, 165))
        y += 28
    elif now_active:
        lbl = {
            "extendido": "brazo extendido",
            "recogiendo": "recogiendo",
            "recogido": "brazo recogido",
        }.get(now_active, now_active)
        draw.rectangle([10, y, panel_w - 10, y + 36], fill=HTB_GREEN)
        draw.text((16, y + 8), f"Ahora: {lbl}", font=head_font, fill=(12, 18, 14))
        y += 44
    else:
        draw.text((14, y), "Sin gesto en este frame", font=body_font, fill=(130, 135, 145))
        y += 28
    if detail is not None and detail.get("arm_reach_fsm"):
        draw.text(
            (14, y),
            "Gestos en todo el clip (fila npy = frame vídeo si merged 1:1).",
            font=small_font,
            fill=(120, 140, 165),
        )
        y += 22
    if detail is not None and phase_rows:
        y += 4
        draw.line([(12, y), (panel_w - 12, y)], fill=(52, 56, 64), width=1)
        y += 12
        for ap, idx, total in _arm_phases_numbered(phase_rows):
            if y > panel_h - 130:
                draw.text((14, y), "…", font=body_font, fill=(110, 115, 125))
                break
            w_es = ap.get("wrist_es", ap.get("wrist", "?"))
            wrist = str(ap.get("wrist", ""))
            tint = _WRIST_TINT.get(wrist, (200, 200, 205))
            fe, fc, ft = (
                ap.get("frame_extended"),
                ap.get("frame_confirm", ap.get("frame_extended")),
                ap.get("frame_tucked"),
            )
            te, tc, tt = (
                ap.get("t_extended_s"),
                ap.get("t_confirm_s", ap.get("t_extended_s")),
                ap.get("t_tucked_s"),
            )
            open_end = bool(ap.get("open_end"))
            in_span = (
                current_frame is not None
                and fc is not None
                and ft is not None
                and int(fc) <= int(current_frame) <= int(ft)
            )
            header = f"{w_es} · gesto {idx}/{total}" if total > 1 else w_es
            if in_span:
                header += "  ◂ aquí"
            draw.text((14, y), header, font=head_font, fill=(255, 235, 140) if in_span else tint)
            y += 24

            active = _phase_active(
                ap, current_t_s=current_t_s, current_frame=current_frame, phase_now=phase_now
            )
            ext_fill = (255, 235, 120) if active == "extendido" or in_span else (185, 190, 198)
            rec_fill = (255, 235, 120) if active == "recogido" else (185, 190, 198)
            if active == "recogiendo" or (in_span and not open_end):
                ext_fill = rec_fill = (210, 225, 175)

            te_s = format_time(float(te)) if te is not None else "—"
            tc_s = format_time(float(tc)) if tc is not None else "—"
            tt_s = format_time(float(tt)) if tt is not None else "—"
            fe_s = f"f{fe}" if fe is not None else ""
            fc_s = f"f{fc}" if fc is not None else ""
            ft_s = f"f{ft}" if ft is not None else ""

            draw.text((18, y), "Movimiento (early)", font=body_font, fill=(150, 155, 165))
            draw.text(
                (panel_w - 14, y),
                f"{te_s}  {fe_s}".strip(),
                font=small_font,
                fill=(150, 155, 165),
                anchor="ra",
            )
            y += 20
            draw.text((18, y), "Confirmado extend.", font=body_font, fill=ext_fill)
            draw.text(
                (panel_w - 14, y),
                f"{tc_s}  {fc_s}".strip(),
                font=small_font,
                fill=ext_fill,
                anchor="ra",
            )
            y += 22
            tuck_lbl = "Recoge (hasta)" if not open_end else "Recoge (hasta)"
            rec_fill_row = rec_fill if not open_end else (150, 155, 170)
            draw.text((18, y), tuck_lbl, font=body_font, fill=rec_fill_row)
            if open_end:
                tail = f"{tt_s}  {ft_s}  · clip abierto".strip()
            else:
                tail = f"{tt_s}  {ft_s}".strip()
            draw.text(
                (panel_w - 14, y),
                tail,
                font=small_font,
                fill=rec_fill_row,
                anchor="ra",
            )
            y += 20
            draw.line([(22, y), (panel_w - 22, y)], fill=(42, 46, 54), width=1)
            y += 14
    elif detail is not None:
        draw.text((14, y), "Ningún gesto detectado en el clip.", font=body_font, fill=(130, 135, 145))
        y += 28

    y_legacy = panel_h - 120
    if y < y_legacy - 10:
        y = max(y + 12, y_legacy)
    draw.line([(14, y), (panel_w - 14, y)], fill=(45, 48, 56), width=1)
    y += 10
    draw.text((14, y), "HAR legacy (merged)", font=head_font, fill=(180, 200, 230))
    y += 28
    if not legacy_at:
        draw.text((14, y), "— sin acción en este frame —", font=body_font, fill=(130, 135, 145))
    else:
        for action in legacy_at[:5]:
            label = LEGACY_ACTION_ES.get(action.id, action.name or action.id)
            side = action.side if action.side not in ("", "both", "none") else ""
            side_txt = f" · {side}" if side else ""
            draw.text((14, y), f"• {label}{side_txt}", font=body_font, fill=(200, 210, 225))
            y += 22
            if y > panel_h - 24:
                break
    return img


class PoseCompareApp:
    def __init__(self, master: tk.Tk, poses_path: Path | None) -> None:
        self.master = master
        master.title("HAR — original vs suavizado")
        master.geometry("1680x920")
        master.minsize(1100, 620)
        master.configure(bg="#1a1a1e")

        self.poses_path: Path | None = None
        self.raw_file: np.ndarray | None = None
        self.raw: np.ndarray | None = None
        self.raw_on_video: np.ndarray | None = None
        self.smoothed: np.ndarray | None = None
        self.smoothed_on_video: np.ndarray | None = None
        self._playback_meta: dict = {}
        self._inference_imgsz = 640
        self.coord_mode_var = tk.StringVar(value="video")
        self.clip_fps = 12.0
        self.aspect = 16.0 / 9.0
        self.play_fps_var = tk.DoubleVar(value=12.0)
        self.method_var = tk.StringVar(value="median")
        self.overlay_var = tk.BooleanVar(value=True)
        self._clip_jitter_raw = 0.0
        self._clip_jitter_filt = 0.0
        self.content_first = 0
        self.content_last = 0
        self.range_var = tk.StringVar(value="")
        self.index = 0
        self.playing = False
        self._photo_left: ImageTk.PhotoImage | None = None
        self._photo_right: ImageTk.PhotoImage | None = None
        self._photo_htb: ImageTk.PhotoImage | None = None
        self._htb_detail: dict | None = None
        self._htb_live_pose_i: int = -1
        self._arm_reach: dict | None = None
        self._arm_phases_fsm: list[dict] = []
        self._legacy_actions: list = []
        self._row_mask: np.ndarray | None = None
        self._kp_conf: np.ndarray | None = None
        self._ts_array: np.ndarray | None = None
        self._after_id: str | None = None
        self.video_path: Path | None = None
        self._cap: cv2.VideoCapture | None = None
        self._video_read_idx = -1
        self._video_frame_cache: np.ndarray | None = None
        self._video_fps = 12.0
        self._video_frame_count = 0
        self._sync: dict | None = None
        self._one_to_one = False
        self._index_is_video = False
        self.video_var = tk.BooleanVar(value=False)
        self.hide_video_left_var = tk.BooleanVar(value=False)
        self.hide_video_right_var = tk.BooleanVar(value=False)
        self.use_playback_poses_var = tk.BooleanVar(value=False)
        self._resize_after: str | None = None
        self._last_panel_wh: tuple[int, int] = (0, 0)
        self._inferred_from_video = False
        self._dense_video_pose_index = False
        self._playback_pose_timeline_s: np.ndarray | None = None
        self._playback_valid: np.ndarray | None = None
        self._merged_valid_mask: np.ndarray | None = None

        top = ttk.Frame(master, padding=8)
        top.pack(fill=tk.X)
        ttk.Button(top, text="Abrir npy…", command=self.open_npy).pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="Abrir mp4…", command=self.open_mp4).pack(side=tk.LEFT, padx=4)
        self.path_var = tk.StringVar(value="(ningún archivo)")
        ttk.Label(top, textvariable=self.path_var, width=72).pack(side=tk.LEFT, padx=8)

        ctrl = ttk.Frame(master, padding=(8, 0))
        ctrl.pack(fill=tk.X)
        ttk.Label(ctrl, text="Filtro:").pack(side=tk.LEFT)
        for mid, label in (
            ("median", "Mediana"),
            ("kalman_train", "Kalman train"),
            ("kalman_viz", "Kalman viz"),
        ):
            ttk.Radiobutton(
                ctrl,
                text=label,
                value=mid,
                variable=self.method_var,
                command=self._recompute_smooth,
            ).pack(side=tk.LEFT, padx=2)
        ttk.Label(ctrl, text="Ventana mediana:").pack(side=tk.LEFT, padx=(12, 0))
        self.win_var = tk.IntVar(value=5)
        for w in (0, 3, 5, 7, 9, 11):
            ttk.Radiobutton(ctrl, text="off" if w == 0 else str(w), value=w, variable=self.win_var,
                            command=self._recompute_smooth).pack(side=tk.LEFT, padx=2)
        ctrl2 = ttk.Frame(master, padding=(8, 4))
        ctrl2.pack(fill=tk.X)
        self.stab_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            ctrl2,
            text="Estabilizar torso quieto (cadera/hombros; brazos sin cámara lenta)",
            variable=self.stab_var,
            command=self._recompute_smooth,
        ).pack(side=tk.LEFT)
        ttk.Label(ctrl2, text="FPS reproducción:").pack(side=tk.LEFT, padx=(16, 4))
        self.fps_spin = ttk.Spinbox(
            ctrl2,
            from_=1,
            to=60,
            increment=1,
            width=5,
            textvariable=self.play_fps_var,
        )
        self.fps_spin.pack(side=tk.LEFT)
        self.fps_spin.bind("<Return>", lambda _e: self._on_play_fps())
        self.fps_spin.bind("<FocusOut>", lambda _e: self._on_play_fps())
        self.meta_fps_var = tk.StringVar(value="")
        ttk.Label(ctrl2, textvariable=self.meta_fps_var).pack(side=tk.LEFT, padx=8)
        ttk.Label(ctrl2, textvariable=self.range_var).pack(side=tk.LEFT, padx=4)
        self.stats_var = tk.StringVar(value="")
        ttk.Checkbutton(
            ctrl2,
            text="Superponer original en panel derecho (rojo)",
            variable=self.overlay_var,
            command=self._draw_frame,
        ).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Checkbutton(
            ctrl2,
            text="Vista vídeo (clip + esqueleto)",
            variable=self.video_var,
            command=self._on_video_toggle,
        ).pack(side=tk.LEFT, padx=(8, 0))
        ctrl3 = ttk.Frame(master, padding=(8, 0))
        ctrl3.pack(fill=tk.X)
        ttk.Label(ctrl3, text="Coords overlay:").pack(side=tk.LEFT)
        for mode, label in (
            ("video", "vídeo 0–1"),
            ("har", "HAR (×aspect·h)"),
            ("letterbox", "YOLO letterbox"),
        ):
            ttk.Radiobutton(
                ctrl3,
                text=label,
                value=mode,
                variable=self.coord_mode_var,
                command=self._draw_frame,
            ).pack(side=tk.LEFT, padx=2)
        ttk.Checkbutton(
            ctrl3,
            text="Izq: solo esqueleto",
            variable=self.hide_video_left_var,
            command=self._draw_frame,
        ).pack(side=tk.LEFT, padx=(16, 4))
        ttk.Checkbutton(
            ctrl3,
            text="Der: solo esqueleto",
            variable=self.hide_video_right_var,
            command=self._draw_frame,
        ).pack(side=tk.LEFT, padx=4)
        ttk.Checkbutton(
            ctrl3,
            text="Esqueleto playback_poses.json",
            variable=self.use_playback_poses_var,
            command=self._draw_frame,
        ).pack(side=tk.LEFT, padx=(12, 4))
        ttk.Button(ctrl, text="Guardar npy suavizado…", command=self.save_smoothed).pack(side=tk.RIGHT, padx=4)
        self.play_btn = ttk.Button(ctrl, text="Play", command=self.toggle_play)
        self.play_btn.pack(side=tk.RIGHT, padx=8)

        ttk.Label(master, textvariable=self.stats_var, wraplength=900).pack(
            side=tk.TOP, fill=tk.X, padx=8, pady=(0, 2)
        )

        hint = (
            "HTB HAR2 y HAR legacy se calculan en vivo (ventana ~2.5 s, merged). No se usa p1.json. "
            "Esqueleto = merged salvo «playback_poses». Marcas = inicio extender / fin recoger (npy). Ctrl+S."
        )
        ttk.Label(master, text=hint, wraplength=900).pack(side=tk.BOTTOM, fill=tk.X, padx=8, pady=(0, 6))

        nav = ttk.Frame(master, padding=(8, 2))
        nav_btns = ttk.Frame(nav)
        nav_btns.pack(fill=tk.X)
        ttk.Button(nav_btns, text="◀ marca", command=lambda: self._step_arm_marker(-1)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(nav_btns, text="marca ▶", command=lambda: self._step_arm_marker(1)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(nav_btns, text="◀ gesto", command=lambda: self._step_arm_gesture(-1)).pack(
            side=tk.LEFT, padx=(12, 2)
        )
        ttk.Button(nav_btns, text="gesto ▶", command=lambda: self._step_arm_gesture(1)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(nav_btns, text="Ir ext.", command=self._goto_current_gesture_extend).pack(
            side=tk.LEFT, padx=(12, 2)
        )
        ttk.Button(nav_btns, text="Ir rec.", command=self._goto_current_gesture_tuck).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Label(nav_btns, text="npy:").pack(side=tk.LEFT, padx=(12, 2))
        self._goto_npy_var = tk.StringVar(value="")
        goto_entry = ttk.Entry(nav_btns, textvariable=self._goto_npy_var, width=7)
        goto_entry.pack(side=tk.LEFT)
        goto_entry.bind("<Return>", lambda _e: self._goto_npy_from_entry())
        ttk.Button(nav_btns, text="Ir", command=self._goto_npy_from_entry).pack(side=tk.LEFT, padx=4)
        ttk.Button(nav_btns, text="Inicio", command=self._goto_content_start).pack(
            side=tk.LEFT, padx=(8, 2)
        )
        ttk.Button(nav_btns, text="Fin", command=self._goto_content_end).pack(side=tk.LEFT, padx=2)
        self._nav_hint_var = tk.StringVar(value="Navegación por gestos: carga un npy con FSM.")
        ttk.Label(nav, textvariable=self._nav_hint_var).pack(anchor=tk.W, padx=4, pady=(2, 0))
        nav.pack(side=tk.BOTTOM, fill=tk.X)

        bottom = ttk.Frame(master, padding=(8, 4))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        self.frame_var = tk.IntVar(value=0)
        self.slider = ttk.Scale(
            bottom,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            command=self._on_slider,
        )
        self.slider.pack(fill=tk.X, padx=4)

        self.panels = ttk.Frame(master, padding=8)
        self.panels.pack(fill=tk.BOTH, expand=True)
        self.panels.columnconfigure(0, weight=1, uniform="video")
        self.panels.columnconfigure(1, weight=1, uniform="video")
        self.panels.columnconfigure(2, weight=0, minsize=HTB_PANEL_MIN_W)
        self.panels.rowconfigure(0, weight=1)
        self.canvas_left = tk.Label(self.panels, bg="#121216")
        self.canvas_left.grid(row=0, column=0, padx=4, sticky="n")
        self.canvas_right = tk.Label(self.panels, bg="#121216")
        self.canvas_right.grid(row=0, column=1, padx=4, sticky="n")
        self.canvas_htb = tk.Label(self.panels, bg="#0e1012")
        self.canvas_htb.grid(row=0, column=2, padx=(8, 4), sticky="n")
        self.panels.bind("<Configure>", self._on_panels_configure)

        master.bind("<space>", lambda e: self.toggle_play())
        master.bind("<Left>", lambda e: self.step(-1))
        master.bind("<Right>", lambda e: self.step(1))
        master.bind("<Prior>", lambda e: self._step_arm_marker(-1))
        master.bind("<Next>", lambda e: self._step_arm_marker(1))
        master.bind("<bracketleft>", lambda e: self._step_arm_gesture(-1))
        master.bind("<bracketright>", lambda e: self._step_arm_gesture(1))
        master.bind("<Control-s>", lambda e: self.save_smoothed())
        master.bind("<q>", lambda e: master.destroy())
        def _on_close() -> None:
            self._close_cap()
            master.destroy()

        master.protocol("WM_DELETE_WINDOW", _on_close)

        if poses_path and poses_path.is_file():
            self.load_path(poses_path)

    def _panel_size(self) -> tuple[int, int, int]:
        try:
            total_w = max(MIN_PANEL_W * 2 + HTB_PANEL_MIN_W, int(self.panels.winfo_width()))
            total_h = int(self.panels.winfo_height())
            master_h = max(int(self.master.winfo_height()), 620)
        except tk.TclError:
            return PANEL_W_DEFAULT, PANEL_H_DEFAULT, HTB_PANEL_MIN_W
        htb_w = int(
            np.clip(total_w // 4, HTB_PANEL_MIN_W, HTB_PANEL_MAX_W)
        )
        video_w = max(MIN_PANEL_W, (total_w - htb_w - 28) // 2)
        max_draw_h = max(MIN_PANEL_H, master_h - UI_CHROME_MIN_H)
        panel_h = int(
            np.clip(total_h - 8, MIN_PANEL_H, min(max_draw_h, PANEL_H_DEFAULT + 80))
        )
        return video_w, panel_h, htb_w

    def _current_playback_time_s(self) -> float:
        """Eje temporal del npy/pose (mismo que t_origen/t_entrada de HAR2)."""
        if self._video_pose_1to1() and self.video_var.get() and self.raw is not None:
            vi = int(
                np.clip(
                    self._video_index_at_ui(),
                    0,
                    max(
                        0,
                        (self._video_frame_count or len(self.raw)) - 1,
                    ),
                )
            )
            har_vi = min(vi, len(self.raw) - 1)
            return har_vi / max(float(self._video_fps or self.clip_fps), 1e-6)
        if self.video_var.get() and self.video_path is not None and self._index_is_video:
            vi = self._video_index_at_ui()
            pi = _pose_index_for_video_frame(
                vi,
                video_fps=self._video_fps,
                pose_fps=float(self.clip_fps),
                n_poses=len(self.raw) if self.raw is not None else 0,
                sync=self._sync,
                one_to_one=self._one_to_one,
                dense_video_index=self._video_pose_1to1(),
            )
            if pi is not None:
                return pi / max(float(self.clip_fps), 1e-6)
            offset = _sync_float(self._sync, "pose_offset_seconds", 0.0)
            return max(0.0, vi / max(self._video_fps, 1e-6) - offset)
        pose_i = self._pose_index_at_ui()
        if pose_i is not None:
            return pose_i / max(float(self.clip_fps), 1e-6)
        return self.index / max(float(self.clip_fps), 1e-6)

    def _reload_har_sidecars(self) -> None:
        self._kp_conf = None
        self._row_mask = None
        self._ts_array = None
        if self.raw_file is not None and self.raw_file.ndim == 3 and self.raw_file.shape[2] >= 3:
            self._kp_conf = self.raw_file[:, :, 2]
        elif self.poses_path is not None:
            _, self._kp_conf = load_poses_array(self.poses_path)
        self._merged_valid_mask = None
        if self.poses_path is not None:
            for vm_name in ("merged_valid_mask.npy", "valid_mask.npy"):
                vm = self.poses_path.with_name(vm_name)
                if vm.is_file():
                    self._row_mask = np.load(vm)
                    if vm_name == "merged_valid_mask.npy":
                        self._merged_valid_mask = self._row_mask
                    break
            for ts_name in ("merged_pose_timestamps.npy", "pose_frame_timestamps.npy"):
                ts_path = self.poses_path.with_name(ts_name)
                if ts_path.is_file():
                    self._ts_array = np.load(ts_path)
                    break

    def _har_frame_size(self) -> tuple[float, float | None]:
        fh = 1080.0
        fw = None
        if self.video_path is not None and self.video_path.is_file() and self._open_cap():
            fh = float(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) if self._cap else fh
            fw = float(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)) if self._cap else None
        return fh, fw

    def _refresh_legacy_actions(self) -> None:
        if self.raw is None:
            self._legacy_actions = []
            return
        from har_actions.detect import _features, _hand_to_body
        from har_actions.detect import detect_cotidian_actions
        from har_actions.pose import smooth

        sm = smooth(self.raw, window=3)
        acts = list(detect_cotidian_actions(sm, float(self.clip_fps), float(self.aspect)))
        feats = _features(sm, float(self.clip_fps), float(self.aspect))
        acts += _hand_to_body(feats)
        acts.sort(key=lambda a: (a.frame_start, a.frame_end, a.id, a.side))
        self._legacy_actions = acts

    def _legacy_at_pose(self, pose_i: int | None) -> list:
        if pose_i is None or not self._legacy_actions:
            return []
        from har_actions.detect import actions_at_frame

        return actions_at_frame(self._legacy_actions, int(pose_i))

    def _eval_htb_at_pose_index(self, pose_i: int | None) -> dict | None:
        if self.raw is None or pose_i is None or pose_i < 0:
            return None
        pose_i = int(np.clip(pose_i, 0, len(self.raw) - 1))
        if pose_i == self._htb_live_pose_i and self._htb_detail is not None:
            return self._htb_detail
        from pocket_filter.action_policy import evaluate_pocket_with_policy
        from pocket_filter.arm_reach_view import fsm_at_frame
        from pocket_filter.hand_to_body_detail import build_hand_to_body_detail
        from pocket_filter.temporal_eval import load_temporal_config

        fps = float(self.clip_fps)
        tcfg = load_temporal_config()
        window_s = float(tcfg.window_s)
        t_end = pose_i / max(fps, 1e-6)
        t_start = max(0.0, t_end - window_s)
        i0 = int(round(t_start * fps))
        i1 = pose_i + 1
        if i1 - i0 < max(4, int(fps * 0.35)):
            i0 = max(0, i1 - max(4, int(round(fps * 0.35))))
        slice_poses = self.raw[i0:i1]
        conf = self._kp_conf[i0:i1] if self._kp_conf is not None else None
        row_mask = self._row_mask[i0:i1] if self._row_mask is not None else None
        ts = self._ts_array[i0:i1] if self._ts_array is not None else None
        fh, fw = self._har_frame_size()
        try:
            result = evaluate_pocket_with_policy(
                slice_poses,
                fps=fps,
                aspect=float(self.aspect),
                frame_height=fh,
                frame_width=fw,
                timestamps=ts,
                row_mask=row_mask,
                keypoint_conf=conf,
                use_temporal=False,
            )
            detail = build_hand_to_body_detail(result)
            t_off = i0 / max(fps, 1e-6)
            _shift_htb_detail_to_clip(detail, t_off)
            detail["arm_phases"] = list(self._arm_phases_fsm)
            detail["arm_reach_fsm"] = self._arm_reach is not None
            detail["fsm_playhead"] = fsm_at_frame(
                self._arm_reach, pose_i, refined=False
            )
            fsm_hold = bool(detail["fsm_playhead"].get("any_hold"))
            detail["live_alarm"] = bool(result.hand_to_body) or fsm_hold
            detail["live_veto"] = result.context_veto
            detail["window_s"] = (t_start, t_end)
            if result.hand_to_body:
                detail["tier"] = "alert"
            elif fsm_hold:
                detail["tier"] = "alert"
                if not detail.get("motivo") or detail["motivo"] in ("", "SIN_ALARMA"):
                    detail["motivo"] = "ARM_REACH_FSM"
            else:
                detail["tier"] = "review" if result.hand_to_body_raw else "none"
        except Exception:
            return None
        self._htb_live_pose_i = pose_i
        self._htb_detail = detail
        return detail

    def _rebuild_arm_reach_batch(self) -> None:
        self._arm_reach = None
        self._arm_phases_fsm = []
        if self.raw is None:
            return
        try:
            from pocket_filter.arm_reach_fsm import ReachConfig, process_clip
            from pocket_filter.arm_reach_view import arm_phases_from_fsm
            from pocket_filter.arm_reach_veto import (
                _legacy_stop_ranges,
                vetoed_spans_for_clip,
            )

            poses_in: np.ndarray = self.raw
            if (
                self._kp_conf is not None
                and self._kp_conf.shape[:2] == self.raw.shape[:2]
            ):
                poses_in = np.concatenate([self.raw, self._kp_conf[..., None]], axis=-1)
            cfg = ReachConfig(fps=float(self.clip_fps), aspect=float(self.aspect))
            self._arm_reach = process_clip(poses_in, cfg)
            stops = _legacy_stop_ranges(
                self.raw[:, :, :2], float(self.clip_fps), float(self.aspect)
            )
            self._arm_reach["stop_ranges"] = stops
            veto_spans = vetoed_spans_for_clip(
                self._arm_reach,
                self.raw[:, :, :2],
                fps=float(self.clip_fps),
                aspect=float(self.aspect),
            )
            self._arm_reach["veto_spans"] = veto_spans
            self._arm_phases_fsm = arm_phases_from_fsm(
                self._arm_reach,
                float(self.clip_fps),
                refined=True,
                veto_spans=veto_spans,
                stop_ranges=stops,
            )
        except Exception:
            self._arm_reach = None
            self._arm_phases_fsm = []

    def _prepare_har_after_load(self) -> None:
        self._htb_live_pose_i = -1
        self._htb_detail = None
        self._rebuild_arm_reach_batch()
        self._reload_har_sidecars()
        self._refresh_legacy_actions()

    def _on_panels_configure(self, event: tk.Event) -> None:
        if event.widget is not self.panels:
            return
        w, h = int(event.width), int(event.height)
        if (
            abs(w - self._last_panel_wh[0]) < 12
            and abs(h - self._last_panel_wh[1]) < 12
        ):
            return
        self._last_panel_wh = (w, h)
        if self._resize_after is not None:
            self.master.after_cancel(self._resize_after)
        self._resize_after = self.master.after(120, self._draw_frame)

    def _video_poses_at(self, video_index: int) -> tuple[np.ndarray, np.ndarray] | None:
        if self.raw_on_video is not None and 0 <= video_index < len(self.raw_on_video):
            raw = self.raw_on_video[video_index]
            filt = (
                self.smoothed_on_video[video_index]
                if self.smoothed_on_video is not None
                else raw
            )
            return raw, filt
        return None

    def open_npy(self) -> None:
        path = filedialog.askopenfilename(
            title="poses_full.npy",
            initialdir=_dialog_initial_dir(
                self.poses_path.parent if self.poses_path else None
            ),
            filetypes=[("NumPy", "*.npy"), ("Todos", "*.*")],
        )
        if path:
            self.load_path(Path(path))

    def open_mp4(self) -> None:
        path = filedialog.askopenfilename(
            title="clip.mp4 / clip_buffer.mp4",
            initialdir=_dialog_initial_dir(
                self.video_path.parent if self.video_path else None
            ),
            filetypes=[("MP4", "*.mp4"), ("Todos", "*.*")],
        )
        if not path:
            return
        video = Path(path)
        poses_path = _find_poses_for_video(video)
        if poses_path is None:
            poses_path = filedialog.askopenfilename(
                title="merged.npy o poses_full.npy para este vídeo",
                initialdir=str(video.parent),
                filetypes=[("NumPy", "*.npy"), ("Todos", "*.*")],
            )
            if not poses_path:
                messagebox.showwarning(
                    "Sin poses",
                    "No se encontró merged.npy ni poses_full.npy junto al vídeo.",
                )
                return
            poses_path = Path(poses_path)
        self.load_video_bundle(video, poses_path)

    def _close_cap(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._video_read_idx = -1
        self._video_frame_cache = None

    def _open_cap(self) -> bool:
        if self.video_path is None or not self.video_path.is_file():
            return False
        if self._cap is not None and self._cap.isOpened():
            return True
        self._close_cap()
        self._cap = cv2.VideoCapture(str(self.video_path))
        if not self._cap.isOpened():
            self._cap = None
            return False
        self._video_fps = float(self._cap.get(cv2.CAP_PROP_FPS)) or float(self.clip_fps)
        self._video_frame_count = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        self._video_read_idx = -1
        return True

    def _read_video_frame(self, video_frame: int) -> np.ndarray | None:
        if not self._open_cap():
            return None
        assert self._cap is not None
        if video_frame == self._video_read_idx and self._video_frame_cache is not None:
            return self._video_frame_cache
        if video_frame != self._video_read_idx + 1:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, video_frame)
        ok, frame = self._cap.read()
        if not ok:
            return None
        self._video_read_idx = video_frame
        self._video_frame_cache = frame
        return frame

    def _configure_timeline(
        self,
        *,
        n_poses: int,
        pose_first: int,
        pose_last: int,
        enable_video: bool,
    ) -> None:
        self._one_to_one = (
            self.video_path is not None
            and self._video_frame_count > 0
            and abs(self._video_frame_count - n_poses) <= 2
        )
        if (
            enable_video
            and self.raw_on_video is not None
            and len(self.raw_on_video) > 0
            and self._video_frame_count > 0
        ):
            self._one_to_one = True
            self._index_is_video = True
            vf1 = max(
                0,
                min(self._video_frame_count, len(self.raw_on_video)) - 1,
            )
            self.content_first, self.content_last = 0, vf1
            n_slider = max(0, self._video_frame_count - 1)
            poses_hi = max(0, n_poses - 1)
            dur = (vf1 + 1) / max(self._playback_fps(), 1e-6)
            axis = "playback" if len(self.raw_on_video) != n_poses else "vídeo"
            self.range_var.set(
                f"contenido ({axis} 1:1): 0–{vf1} de {n_slider} "
                f"(npy 0–{poses_hi}) "
                f"(≈{dur:.2f}s @ {self._playback_fps():.0f} fps repro)"
            )
            return
        if self._dense_video_pose_index and enable_video and self._video_frame_count > 0:
            self._one_to_one = True
            self._index_is_video = True
            vf1 = max(0, self._video_frame_count - 1)
            self.content_first, self.content_last = 0, vf1
            n_slider = vf1
            poses_hi = max(0, n_poses - 1)
            dur = (vf1 + 1) / max(self._playback_fps(), 1e-6)
            self.range_var.set(
                f"contenido (vídeo 1:1 merged): 0–{vf1} de {n_slider} "
                f"(poses 0–{poses_hi}; sin esqueleto si frame ≥ {n_poses}) "
                f"(≈{dur:.2f}s @ {self._playback_fps():.0f} fps repro)"
            )
            return
        if enable_video and self.video_path is not None and self._open_cap():
            vf0, vf1, index_is_video = _video_overlay_range(
                n_poses=n_poses,
                n_video=self._video_frame_count,
                video_fps=self._video_fps,
                pose_fps=float(self.clip_fps),
                pose_first=pose_first,
                pose_last=pose_last,
                sync=self._sync,
                one_to_one=self._one_to_one,
            )
            self._index_is_video = index_is_video
            self.content_first, self.content_last = vf0, vf1
            n_slider = max(0, self._video_frame_count - 1)
            pfps = self._playback_fps()
            dur = (vf1 - vf0 + 1) / max(pfps, 1e-6)
            axis = "vídeo" if index_is_video else "pose"
            self.range_var.set(
                f"contenido ({axis}): {vf0}–{vf1} de {n_slider} "
                f"(≈{dur:.2f}s @ {pfps:.0f} fps repro)"
            )
        else:
            self._index_is_video = False
            self.content_first, self.content_last = pose_first, pose_last
            n_slider = max(0, n_poses - 1)
            dur = (pose_last - pose_first + 1) / max(self._playback_fps(), 1e-6)
            self.range_var.set(
                f"contenido: frames pose {pose_first}–{pose_last} de {n_slider} "
                f"(≈{dur:.2f}s @ {self._playback_fps():.0f} fps repro)"
            )

    def _video_pose_1to1(self) -> bool:
        """Fila i del npy = frame i del mp4; con playback_poses.json no usar pose_offset."""
        if self._dense_video_pose_index or self._inferred_from_video:
            return True
        return (
            self.raw_on_video is not None
            and len(self.raw_on_video) > 0
            and bool(self.video_var.get())
        )

    def _overlay_skeleton_allowed(self, video_frame: int) -> bool:
        """Pre-roll (pose_timeline < 0) y validez al final del clip."""
        if video_frame < 0:
            return False
        if (
            self._playback_pose_timeline_s is not None
            and video_frame < len(self._playback_pose_timeline_s)
        ):
            pt = self._playback_pose_timeline_s[video_frame]
            if np.isfinite(pt) and pt < -1e-6:
                return False
        elif self._sync and self._video_pose_1to1():
            offset = _sync_float(self._sync, "pose_offset_seconds", 0.0)
            if offset > 1e-6:
                t_vid = video_frame / max(self._video_fps, 1e-6)
                if t_vid < offset - 1e-9:
                    return False
        if self._playback_valid is not None and video_frame < len(self._playback_valid):
            if not bool(self._playback_valid[video_frame]):
                return False
        elif self._merged_valid_mask is not None and video_frame < len(self._merged_valid_mask):
            if not bool(self._merged_valid_mask[video_frame]):
                return False
        end_s = _sync_float(self._sync, "overlay_end_video_time_s", -1.0)
        if end_s >= 0:
            if video_frame / max(self._video_fps, 1e-6) > end_s + 1e-9:
                return False
        return True

    def _pose_index_at_ui(self) -> int | None:
        if self.raw is None:
            return None
        n = len(self.raw)
        if self.video_var.get() and self.video_path is not None:
            if self._index_is_video:
                dense = self._video_pose_1to1()
                return _pose_index_for_video_frame(
                    self.index,
                    video_fps=self._video_fps,
                    pose_fps=float(self.clip_fps),
                    n_poses=n,
                    sync=self._sync,
                    one_to_one=dense or self._one_to_one,
                    dense_video_index=dense,
                )
            return int(np.clip(self.index, 0, n - 1))
        return int(np.clip(self.index, 0, n - 1))

    def _video_index_at_ui(self) -> int:
        if not self.video_var.get() or self.video_path is None:
            return self.index
        if self._index_is_video:
            return self.index
        if self._one_to_one:
            return self.index
        pi = self.index
        offset = _sync_float(self._sync, "pose_offset_seconds", 0.0)
        t_video = pi / max(float(self.clip_fps), 1e-6) + offset
        return int(round(t_video * self._video_fps))

    def load_video_bundle(self, video: Path, poses_path: Path) -> None:
        self._close_cap()
        self.video_path = video
        if poses_path.name == "merged.npy":
            self.method_var.set("median")
            self.stab_var.set(True)
            if self.win_var.get() == 0:
                self.win_var.set(5)
        self.load_path(poses_path, video=video, force_video_view=True)

    def _on_video_toggle(self) -> None:
        if self.raw is None:
            self.video_var.set(False)
            return
        if self.video_var.get() and (self.video_path is None or not self.video_path.is_file()):
            self.video_var.set(False)
            messagebox.showinfo("Vista vídeo", "No hay clip.mp4 asociado a este npy.")
            return
        if self.raw is not None:
            pose_first, pose_last = content_frame_range(self.raw)
            self._configure_timeline(
                n_poses=len(self.raw),
                pose_first=pose_first,
                pose_last=pose_last,
                enable_video=bool(self.video_var.get()),
            )
            if self.video_var.get():
                self.index = self.content_first
            else:
                self.index = pose_first
            self.slider.configure(
                to=max(
                    0,
                    (self._video_frame_count - 1)
                    if self.video_var.get() and self._index_is_video
                    else len(self.raw) - 1,
                )
            )
            self.slider.set(self.index)
        self._draw_frame()

    def load_path(self, path: Path, *, video: Path | None = None, force_video_view: bool = False) -> None:
        self._close_cap()
        self._inferred_from_video = False
        self.raw_file = np.load(path).astype(np.float64)
        poses, _ = load_poses_array(path)
        self.poses_path = path
        self.raw = poses
        self.clip_fps, resolved_video = fps_and_video(path, video)
        self.video_path = video or resolved_video
        self._sync = _sync_block(clip_directory(path))
        if self.video_path is not None and self.video_path.parent != clip_directory(path):
            sync_local = _sync_block(self.video_path.parent)
            if sync_local is not None:
                self._sync = sync_local
        pose_fps = _sync_float(self._sync, "pose_fps", 0.0)
        if pose_fps > 0:
            self.clip_fps = pose_fps
        session_dir = (
            self.video_path.parent
            if self.video_path is not None and self.video_path.is_file()
            else clip_directory(path)
        )
        self.raw_on_video, self._playback_meta = _load_playback_poses(session_dir)
        self._playback_pose_timeline_s = None
        self._playback_valid = None
        if self._playback_meta:
            tl = self._playback_meta.get("pose_timeline_time_s")
            if tl is not None:
                self._playback_pose_timeline_s = np.asarray(tl, dtype=np.float64)
            vf = self._playback_meta.get("valid_flags")
            if vf is not None:
                self._playback_valid = np.asarray(vf, dtype=bool)
        self._dense_video_pose_index = _infer_dense_video_pose_index(
            poses, self.raw_on_video, self.poses_path, session_dir
        )
        self._inference_imgsz = _inference_imgsz(session_dir)
        self.smoothed_on_video = None
        self.aspect = float(frame_aspect(self.video_path))
        coord = (
            self._playback_meta.get("coordinate_space")
            if self._playback_meta
            else None
        )
        if (
            coord == "normalized_0_1"
            or self._dense_video_pose_index
            or self.raw_on_video is not None
        ):
            self.coord_mode_var.set("video")
        elif self._inference_imgsz == 640 and path.name != "merged.npy":
            self.coord_mode_var.set("letterbox")
        pose_first, pose_last = content_frame_range(poses)
        n = len(poses)
        if self.video_path is not None and self.video_path.is_file():
            self._open_cap()
        else:
            self._video_frame_count = 0
        self.video_var.set(bool(force_video_view))
        if self._video_frame_count > 0:
            self.play_fps_var.set(round(float(self._video_fps), 2))
        self._configure_timeline(
            n_poses=n,
            pose_first=pose_first,
            pose_last=pose_last,
            enable_video=bool(self.video_var.get()),
        )
        dur_pose = (pose_last - pose_first + 1) / max(self._playback_fps(), 1e-6)
        self.meta_fps_var.set(f"(meta pose {self.clip_fps:.1f} fps)")
        if self.video_path is not None:
            self.meta_fps_var.set(
                f"(pose {self.clip_fps:.1f} fps  vídeo {self._video_fps:.1f} fps)"
            )
        if not self.video_var.get():
            self.range_var.set(
                self.range_var.get()
                or (
                    f"contenido: frames {pose_first}–{pose_last} de {n - 1} "
                    f"(≈{dur_pose:.2f}s @ {self._playback_fps():.0f} fps repro)"
                )
            )
        label = str(path)
        if self.video_path is not None:
            label = f"{self.video_path.name}  +  {path.name}"
        if self.raw_on_video is not None:
            label += "  + playback_poses.json"
        if self._dense_video_pose_index or self.raw_on_video is not None:
            label += "  [vídeo fN = fila N poses]"
        self.path_var.set(label)
        self.index = self.content_first
        self.frame_var.set(self.index)
        slider_max = (
            max(0, self._video_frame_count - 1)
            if self.video_var.get() and self._index_is_video
            else max(0, n - 1)
        )
        self.slider.configure(to=slider_max)
        self.slider.set(self.index)
        self._prepare_har_after_load()
        self._update_nav_hint()
        self._recompute_smooth()

    def _clamp_index(self) -> None:
        if self.raw is None or len(self.raw) == 0:
            self.index = 0
            return
        if (
            self.video_var.get()
            and self._index_is_video
            and self._video_frame_count > 0
        ):
            last = self._video_frame_count - 1
        else:
            last = len(self.raw) - 1
        self.index = int(np.clip(self.index, 0, last))
        if self.content_last >= self.content_first:
            self.index = int(np.clip(self.index, self.content_first, self.content_last))

    def _filter_poses(self, poses: np.ndarray, raw_bundle: np.ndarray, method: str) -> np.ndarray:
        if method == "median":
            return _smooth_poses(
                poses, self.win_var.get(), stabilize=bool(self.stab_var.get())
            )
        profile = "viz" if method == "kalman_viz" else "train"
        bundle = raw_bundle
        if bundle.shape != poses.shape and poses.ndim == 3:
            bundle = poses.astype(np.float64, copy=False)
        out = kalman_smooth_poses(
            bundle,
            fps=float(self.clip_fps),
            profile=profile,
            method="kalman",
            aspect=float(self.aspect),
        )
        return out["filtered"]

    def _recompute_smooth(self) -> None:
        if self.raw is None or self.raw_file is None:
            return
        self._clamp_index()
        method = self.method_var.get()
        self.smoothed = self._filter_poses(self.raw, self.raw_file, method)
        if self.raw_on_video is not None:
            self.smoothed_on_video = self._filter_poses(
                self.raw_on_video, self.raw_on_video, method
            )
        else:
            self.smoothed_on_video = None
        jitter_src = self.raw_on_video if self.raw_on_video is not None else self.raw
        jitter_f = (
            self.smoothed_on_video if self.smoothed_on_video is not None else self.smoothed
        )
        self._clip_jitter_raw = _wrist_speed_rms(jitter_src)
        self._clip_jitter_filt = _wrist_speed_rms(jitter_f)
        self._htb_live_pose_i = -1
        self._update_stats_label(frame_delta=0.0)
        self._draw_frame()

    def _on_slider(self, _value: str) -> None:
        if self.raw is None:
            return
        self.index = int(round(float(_value)))
        self._clamp_index()
        self._draw_frame()
        self._update_nav_hint()

    def step(self, delta: int) -> None:
        if self.raw is None:
            return
        last = self.content_last if self.content_last >= self.content_first else len(self.raw) - 1
        if self.video_var.get() and self._index_is_video:
            last = max(last, self.content_last)
        self.index = int(np.clip(self.index + delta, self.content_first, last))
        self.slider.set(self.index)
        self._draw_frame()
        self._update_nav_hint()

    def _pause_playback(self) -> None:
        if not self.playing:
            return
        self.playing = False
        self.play_btn.configure(text="Play")
        if self._after_id is not None:
            self.master.after_cancel(self._after_id)
            self._after_id = None

    def _current_npy_frame(self) -> int:
        if self.raw is None:
            return 0
        pi = self._pose_index_at_ui()
        if pi is not None:
            return int(pi)
        return int(np.clip(self.index, 0, len(self.raw) - 1))

    def _ui_index_for_npy_frame(self, npy_frame: int) -> int:
        if self.raw is None:
            return 0
        npy_frame = int(np.clip(int(npy_frame), 0, len(self.raw) - 1))
        if not (self.video_var.get() and self.video_path is not None):
            return int(np.clip(npy_frame, self.content_first, self.content_last))
        if self._index_is_video:
            if self._video_pose_1to1():
                vi = npy_frame
            else:
                offset = _sync_float(self._sync, "pose_offset_seconds", 0.0)
                t_video = npy_frame / max(float(self.clip_fps), 1e-6) + offset
                vi = int(round(t_video * self._video_fps))
            return int(np.clip(vi, self.content_first, self.content_last))
        return int(np.clip(npy_frame, self.content_first, self.content_last))

    def _goto_ui_index(self, ui_index: int) -> None:
        if self.raw is None:
            return
        self._pause_playback()
        self.index = int(ui_index)
        self._clamp_index()
        self.slider.set(self.index)
        self._draw_frame()

    def _goto_npy_frame(self, npy_frame: int | None) -> None:
        if npy_frame is None or self.raw is None:
            return
        self._goto_ui_index(self._ui_index_for_npy_frame(int(npy_frame)))

    def _goto_npy_from_entry(self) -> None:
        if self.raw is None:
            return
        text = (self._goto_npy_var.get() or "").strip().lower()
        if text.startswith("f"):
            text = text[1:]
        if not text:
            return
        try:
            frame = int(text)
        except ValueError:
            messagebox.showwarning("Ir a frame", "Indica un número de fila npy (ej. 159 o f159).")
            return
        self._goto_npy_frame(frame)
        self._update_nav_hint()

    def _goto_content_start(self) -> None:
        self._goto_ui_index(self.content_first)

    def _goto_content_end(self) -> None:
        self._goto_ui_index(self.content_last)

    def _arm_nav_markers(self) -> list[tuple[int, str]]:
        out: list[tuple[int, str]] = []
        for ap in self._arm_phases_fsm:
            w = str(ap.get("wrist_es") or ap.get("wrist") or "?")
            fe, ft = ap.get("frame_extended"), ap.get("frame_tucked")
            if fe is not None:
                out.append((int(fe), f"ext {w}"))
            if ft is not None:
                out.append((int(ft), f"rec {w}"))
        out.sort(key=lambda x: (x[0], x[1]))
        return out

    def _arm_gestures_sorted(self) -> list[dict]:
        return sorted(
            self._arm_phases_fsm,
            key=lambda a: int(a.get("frame_extended") or 0),
        )

    def _gesture_index_at_npy(self, npy_frame: int) -> int:
        gs = self._arm_gestures_sorted()
        if not gs:
            return -1
        for i, ap in enumerate(gs):
            fe, ft = ap.get("frame_extended"), ap.get("frame_tucked")
            if fe is None or ft is None:
                continue
            if int(fe) <= npy_frame <= int(ft):
                return i
        for i, ap in enumerate(gs):
            if int(ap.get("frame_extended") or 0) > npy_frame:
                return max(0, i - 1)
        return len(gs) - 1

    def _step_arm_marker(self, delta: int) -> None:
        markers = self._arm_nav_markers()
        if not markers:
            return
        cf = self._current_npy_frame()
        frames = [m[0] for m in markers]
        if delta > 0:
            target = next((f for f in frames if f > cf), frames[-1])
        else:
            target = next((f for f in reversed(frames) if f < cf), frames[0])
        if delta > 0 and target <= cf and cf < frames[-1]:
            target = frames[-1]
        if delta < 0 and target >= cf and cf > frames[0]:
            target = frames[0]
        self._goto_npy_frame(target)
        self._update_nav_hint(marker=target)

    def _step_arm_gesture(self, delta: int) -> None:
        gs = self._arm_gestures_sorted()
        if not gs:
            return
        gi = self._gesture_index_at_npy(self._current_npy_frame()) + delta
        gi = int(np.clip(gi, 0, len(gs) - 1))
        fe = gs[gi].get("frame_extended")
        if fe is not None:
            self._goto_npy_frame(int(fe))
        self._update_nav_hint(gesture_i=gi)

    def _goto_current_gesture_extend(self) -> None:
        gi = self._gesture_index_at_npy(self._current_npy_frame())
        gs = self._arm_gestures_sorted()
        if gi < 0 or gi >= len(gs):
            return
        fe = gs[gi].get("frame_extended")
        if fe is not None:
            self._goto_npy_frame(int(fe))
            self._update_nav_hint(gesture_i=gi)

    def _goto_current_gesture_tuck(self) -> None:
        gi = self._gesture_index_at_npy(self._current_npy_frame())
        gs = self._arm_gestures_sorted()
        if gi < 0 or gi >= len(gs):
            return
        ft = gs[gi].get("frame_tucked")
        if ft is not None:
            self._goto_npy_frame(int(ft))
            self._update_nav_hint(gesture_i=gi)

    def _update_nav_hint(
        self,
        *,
        marker: int | None = None,
        gesture_i: int | None = None,
    ) -> None:
        if self.raw is None:
            self._nav_hint_var.set("Carga npy/mp4 para navegar.")
            return
        cf = self._current_npy_frame()
        parts = [f"npy f{cf}"]
        markers = self._arm_nav_markers()
        if marker is not None:
            lbl = next((t for f, t in markers if f == marker), "")
            parts.append(f"→ marca f{marker} {lbl}".strip())
        gs = self._arm_gestures_sorted()
        if gesture_i is not None and 0 <= gesture_i < len(gs):
            ap = gs[gesture_i]
            w = ap.get("wrist_es", ap.get("wrist", "?"))
            parts.append(f"gesto {w} f{ap.get('frame_extended')}–f{ap.get('frame_tucked')}")
        elif gs:
            gi = self._gesture_index_at_npy(cf)
            if 0 <= gi < len(gs):
                ap = gs[gi]
                parts.append(f"en gesto {ap.get('wrist_es', '?')}")
        self._nav_hint_var.set(" · ".join(parts))

    def _playback_fps(self) -> float:
        try:
            value = float(self.play_fps_var.get())
        except (tk.TclError, ValueError, TypeError):
            value = 12.0
        return float(np.clip(value, 1.0, 60.0))

    def _on_play_fps(self) -> None:
        fps = self._playback_fps()
        self.play_fps_var.set(round(fps, 2))
        if self.raw is not None:
            pose_first, pose_last = content_frame_range(self.raw)
            self._configure_timeline(
                n_poses=len(self.raw),
                pose_first=pose_first,
                pose_last=pose_last,
                enable_video=bool(self.video_var.get()),
            )
        self._draw_frame()

    def toggle_play(self) -> None:
        if self.raw is None:
            return
        self.playing = not self.playing
        self.play_btn.configure(text="Pause" if self.playing else "Play")
        if self.playing:
            if self.index >= self.content_last:
                self.index = max(0, self.content_first)
                self.slider.set(self.index)
            self._tick()
        elif self._after_id is not None:
            self.master.after_cancel(self._after_id)
            self._after_id = None

    def _tick(self) -> None:
        if not self.playing or self.raw is None:
            return
        if self.index >= self.content_last:
            self.playing = False
            self.play_btn.configure(text="Play")
            if self._after_id is not None:
                self.master.after_cancel(self._after_id)
                self._after_id = None
            return
        self.index += 1
        if self.index < self.content_first:
            self.index = self.content_first
        self.slider.set(self.index)
        self._draw_frame()
        delay = int(1000 / self._playback_fps())
        self._after_id = self.master.after(delay, self._tick)

    def save_smoothed(self) -> None:
        if self.smoothed is None or self.raw_file is None:
            messagebox.showinfo("Guardar", "Carga un mp4 o npy antes.")
            return
        window = self.win_var.get()
        method = self.method_var.get()
        if self.poses_path is not None:
            initial = _default_save_path(
                self.poses_path,
                window,
                stabilize=bool(self.stab_var.get()),
                method=method,
            )
        elif self.video_path is not None:
            stem = self.video_path.stem
            if method.startswith("kalman"):
                tag = method
                name = f"{stem}_yolo26_{tag}.npy"
            else:
                bits = [f"{stem}_yolo26_smoothed", f"w{window}"]
                if self.stab_var.get():
                    bits.append("stab")
                name = "_".join(bits) + ".npy"
            initial = self.video_path.with_name(name)
        else:
            messagebox.showinfo("Guardar", "Sin ruta de origen para nombrar el archivo.")
            return
        out_path = filedialog.asksaveasfilename(
            title="Guardar poses suavizadas",
            initialdir=_dialog_initial_dir(initial.parent),
            initialfile=initial.name,
            defaultextension=".npy",
            filetypes=[("NumPy", "*.npy")],
        )
        if not out_path:
            return
        payload = _pack_for_save(self.smoothed, self.raw_file)
        np.save(out_path, payload)
        messagebox.showinfo(
            "Guardado",
            f"Escrito:\n{out_path}\n\n"
            f"Shape: {payload.shape}  filtro: {_filter_title(method)}  "
            f"fps clip: {self.clip_fps:.2f}  aspect: {self.aspect:.3f}",
        )

    def _update_stats_label(self, *, frame_delta: float) -> None:
        method = self.method_var.get()
        med_note = ""
        if method != "median":
            med_note = " (ventana/estabilizar NO aplican)"
        jr, jf = self._clip_jitter_raw, self._clip_jitter_filt
        pct = (1.0 - jf / jr) * 100.0 if jr > 1e-9 else 0.0
        self.stats_var.set(
            f"Filtro activo: {_filter_title(method)}{med_note}  |  "
            f"Δ frame muñeca DER: {frame_delta * 1000:.2f} mils norm  |  "
            f"jitter clip R.muneca raw→filt: {jr:.4f}→{jf:.4f} ({pct:+.0f}%)"
        )

    def _draw_frame(self) -> None:
        if self.raw is None or self.smoothed is None:
            return
        self._clamp_index()
        panel_w, panel_h, htb_w = self._panel_size()
        coord_mode = self.coord_mode_var.get()
        from pocket_filter.hand_to_body_detail import detail_at_time

        pfps = self._playback_fps()
        use_video = bool(self.video_var.get()) and self.video_path is not None
        pose_i: int | None = None
        vi = 0
        pair = None
        if use_video and self._open_cap():
            vi = int(
                np.clip(
                    self._video_index_at_ui(),
                    0,
                    max(0, self._video_frame_count - 1),
                )
            )
            if self._video_pose_1to1():
                pose_i = vi if vi < len(self.raw) else None
            else:
                pose_i = self._pose_index_at_ui()
            pair = self._video_poses_at(vi)
            if pair is None and pose_i is not None:
                pair = (self.raw[pose_i], self.smoothed[pose_i])
        else:
            pose_i = self._pose_index_at_ui()
            if pose_i is None:
                pose_i = int(np.clip(self.index, 0, len(self.raw) - 1))

        if use_video:
            has_pose = pair is not None or pose_i is not None
            overlay_ok = has_pose and self._overlay_skeleton_allowed(vi)
        else:
            overlay_ok = pose_i is not None
        htb_pose_i = pose_i if overlay_ok else None
        htb_detail = self._eval_htb_at_pose_index(htb_pose_i)
        t_s = self._current_playback_time_s()
        if htb_detail and htb_detail.get("arm_reach_fsm") and htb_detail.get("fsm_playhead"):
            ph = htb_detail["fsm_playhead"]
            at_ph = {
                "t_s": round(t_s, 3),
                "wrists_at_t": ph.get("wrists_at_t") or [],
                "phase": ph.get("phase") or "none",
                "arms_at_t": [],
            }
        elif htb_detail:
            at_ph = detail_at_time(htb_detail, t_s)
        else:
            at_ph = None
        legacy_at = self._legacy_at_pose(htb_pose_i)
        footer = ""
        fd = 0.0
        if pair is not None and overlay_ok:
            fd = _frame_max_delta(pair[0], pair[1])
            footer = f"Δ={fd * 1000:.1f} mil" if fd > 1e-6 else "Δ≈0"
        elif pose_i is not None and overlay_ok:
            fd = _frame_max_delta(self.raw[pose_i], self.smoothed[pose_i])
            footer = f"Δ={fd * 1000:.1f} mil" if fd > 1e-6 else "Δ≈0"
        elif use_video and not overlay_ok:
            footer = "sin overlay (pre-roll / fin de clip)"
        sync_lbl = "1:1" if self._video_pose_1to1() else "offset"
        self._update_stats_label(frame_delta=fd)

        if use_video and self._open_cap():
            frame_bgr = self._read_video_frame(vi)
            if frame_bgr is None:
                messagebox.showerror("Vídeo", f"No se lee el frame {vi} de {self.video_path}")
                return
            if pair is not None and overlay_ok:
                pose_show, pose_filt = pair
            elif pose_i is not None and overlay_ok:
                pose_show = self.raw[pose_i]
                pose_filt = self.smoothed[pose_i]
            else:
                pose_show = np.full((8, 2), np.nan)
                pose_filt = np.full((8, 2), np.nan)
            pi_label = (
                f"vídeo f{vi}  npy pi={pose_i if pose_i is not None else '—'}  "
                f"sync={sync_lbl}  coords={coord_mode}"
            )
            ghost = (
                pose_show
                if (overlay_ok and pose_show is not None and self.overlay_var.get())
                else None
            )
            vfps = self._video_fps if self._index_is_video else pfps
            left = _render_on_video(
                frame_bgr,
                pose_show,
                title="Vídeo + YOLO26 (original)",
                frame=vi,
                fps=vfps,
                panel_w=panel_w,
                panel_h=panel_h,
                aspect=float(self.aspect),
                coord_mode=coord_mode,
                imgsz=self._inference_imgsz,
                footer_extra=pi_label,
                show_video=not self.hide_video_left_var.get(),
            )
            ghost_right = ghost if self.overlay_var.get() else None
            leg_short = ", ".join(
                LEGACY_ACTION_ES.get(a.id, a.id) for a in legacy_at[:2]
            )
            if leg_short:
                leg_short = f"legacy: {leg_short}"
            right = _render_on_video(
                frame_bgr,
                pose_filt,
                title=f"Vídeo + {_filter_title(self.method_var.get())}",
                frame=vi,
                fps=vfps,
                panel_w=panel_w,
                panel_h=panel_h,
                aspect=float(self.aspect),
                coord_mode=coord_mode,
                imgsz=self._inference_imgsz,
                ghost=ghost_right,
                footer_extra=f"{pi_label}  {footer}  {leg_short}".strip(),
                show_video=not self.hide_video_right_var.get(),
            )
        else:
            if pose_i is None:
                pose_i = int(np.clip(self.index, 0, len(self.raw) - 1))
            ghost = self.raw[pose_i] if self.overlay_var.get() else None
            left = _render_pose(
                self.raw[pose_i],
                title="Original",
                frame=pose_i,
                fps=pfps,
                panel_w=panel_w,
                panel_h=panel_h,
            )
            leg_short = ", ".join(
                LEGACY_ACTION_ES.get(a.id, a.id) for a in legacy_at[:2]
            )
            right = _render_pose(
                self.smoothed[pose_i],
                title=_filter_title(self.method_var.get()),
                frame=pose_i,
                fps=pfps,
                panel_w=panel_w,
                panel_h=panel_h,
                ghost=ghost,
                footer_extra=f"{footer}  legacy: {leg_short}".strip() if leg_short else footer,
            )
        htb_img = _render_htb_panel(
            htb_detail,
            panel_w=htb_w,
            panel_h=panel_h,
            current_t_s=t_s,
            at_playhead=at_ph,
            legacy_at=legacy_at,
            current_frame=htb_pose_i,
        )
        self._photo_left = ImageTk.PhotoImage(left)
        self._photo_right = ImageTk.PhotoImage(right)
        self._photo_htb = ImageTk.PhotoImage(htb_img)
        self.canvas_left.configure(image=self._photo_left)
        self.canvas_right.configure(image=self._photo_right)
        self.canvas_htb.configure(image=self._photo_htb)


def save_smoothed_cli(
    path: Path,
    *,
    window: int,
    out: Path | None,
    stabilize: bool,
    method: str = "median",
) -> Path:
    raw_file = np.load(path).astype(np.float64)
    xy, _ = load_poses_array(path)
    if method == "median":
        smoothed = _smooth_poses(xy, window, stabilize=stabilize)
    else:
        fps, video = fps_and_video(path)
        profile = "viz" if method == "kalman_viz" else "train"
        smoothed = kalman_smooth_poses(
            raw_file,
            fps=float(fps),
            profile=profile,
            method="kalman",
            aspect=float(frame_aspect(video)),
        )["filtered"]
    target = out or _default_save_path(path, window, stabilize=stabilize, method=method)
    np.save(target, _pack_for_save(smoothed, raw_file))
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Comparar poses npy original vs mediana temporal.")
    parser.add_argument("poses", type=Path, nargs="?", help="poses_full.npy (opcional)")
    parser.add_argument(
        "--save",
        nargs="?",
        const="",
        default=None,
        metavar="OUT.npy",
        help="Sin GUI: guardar y salir (ruta opcional → poses_full_smoothed_wN.npy junto al origen)",
    )
    parser.add_argument("--window", type=int, default=5, help="Ventana mediana al guardar (default 5)")
    parser.add_argument(
        "--stabilize",
        action="store_true",
        help="Solo con --filter median: anclaje de cadera + torso quieto",
    )
    parser.add_argument(
        "--filter",
        choices=("median", "kalman_train", "kalman_viz"),
        default="kalman_train",
        help="Filtro al guardar sin GUI (default kalman_train)",
    )
    args = parser.parse_args()

    if args.save is not None:
        if not args.poses or not args.poses.is_file():
            raise SystemExit("Indica poses_full.npy y --save")
        out = Path(args.save) if args.save else None
        target = save_smoothed_cli(
            args.poses,
            window=args.window,
            out=out,
            stabilize=args.stabilize,
            method=args.filter,
        )
        print(f"Guardado: {target}")
        return

    root = tk.Tk()
    try:
        style = ttk.Style()
        if "clam" in style.theme_names():
            style.theme_use("clam")
    except tk.TclError:
        pass
    PoseCompareApp(root, args.poses)
    root.mainloop()


if __name__ == "__main__":
    main()