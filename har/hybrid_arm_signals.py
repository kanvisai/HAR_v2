"""Señales híbridas brazo: FSM + eje torso + ROI imagen (movimiento)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

_FRAMES = Path(__file__).resolve().parent.parent / "har_frames"
if str(_FRAMES) not in sys.path:
    sys.path.insert(0, str(_FRAMES))

from har_actions.pose import frame_aspect
from kanvis_sync import SessionAlign
from pocket_filter.arm_reach_fsm import LS, RS, LE, RE, LW, RW, LH, RH, ReachConfig, process_clip
from pocket_filter.arm_reach_view import fsm_at_frame
from pocket_filter.evaluate import _wrist_axis_series
from pocket_filter.io import load_poses_array

try:
    from pose_pixels import norm_to_pixel
except ImportError:
    import sys
    from pathlib import Path as _P

    sys.path.insert(0, str(_P(__file__).resolve().parent.parent / "har_frames"))
    from pose_pixels import norm_to_pixel

WRIST = {"left": LW, "right": RW}
ARM_ES = {"left": "izquierdo", "right": "derecho"}


def _pixel(
    pose: np.ndarray,
    joint: int,
    w: int,
    h: int,
    *,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[float, float] | None:
    xy = pose[joint]
    if not np.isfinite(xy).all():
        return None
    px, py = norm_to_pixel(
        float(xy[0]),
        float(xy[1]),
        frame_w=w,
        frame_h=h,
        aspect=w / max(h, 1),
        coord_mode=coord_mode,
        imgsz=imgsz,
    )
    return float(px), float(py)


def torso_box(
    pose: np.ndarray,
    w: int,
    h: int,
    *,
    margin: float = 0.08,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[int, int, int, int] | None:
    idx = (LS, RS, LH, RH, LE, RE)
    pts = [
        _pixel(pose, i, w, h, coord_mode=coord_mode, imgsz=imgsz) for i in idx
    ]
    pts = [p for p in pts if p is not None]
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


def wrist_inside_torso(
    pose: np.ndarray,
    arm: str,
    w: int,
    h: int,
    *,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> bool:
    box = torso_box(
        pose, w, h, margin=0.12, coord_mode=coord_mode, imgsz=imgsz
    )
    wp = _pixel(pose, WRIST[arm], w, h, coord_mode=coord_mode, imgsz=imgsz)
    if box is None or wp is None:
        return False
    x0, y0, x1, y1 = box
    return x0 <= wp[0] <= x1 and y0 <= wp[1] <= y1


@dataclass
class FrameHybrid:
    extend: dict[str, bool]
    body: dict[str, bool]
    axis: dict[str, float]
    phase: dict[str, str]
    E: dict[str, float | None]
    wrist_in_torso: dict[str, bool]
    torso_motion: float


@dataclass
class HybridTrack:
    video: Path
    track: str
    n_frames: int
    fps: float
    video_fps: float
    align: SessionAlign
    fsm: dict
    axis_l: np.ndarray
    axis_r: np.ndarray
    torso_motion: np.ndarray
    frames: list[FrameHybrid]

    @classmethod
    def build(
        cls,
        video: Path,
        *,
        fps: float | None = None,
        axis_tuck: float = 0.26,
        motion_min: float = 0.012,
        progress: callable | None = None,
    ) -> "HybridTrack":
        poses_path = video.parent / "merged.npy"
        if not poses_path.is_file():
            raise FileNotFoundError(f"Falta merged.npy en {video.parent}")
        poses_merged, _ = load_poses_array(poses_path)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise OSError(f"No se abre vídeo: {video}")
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        vfps = float(cap.get(cv2.CAP_PROP_FPS)) or 12.0
        aspect = frame_aspect(video)
        align = SessionAlign.from_bundle(
            video, poses_merged, video_fps=vfps, pose_fps=12.0, n_video_frames=n_vid
        )
        poses_track = align.poses_playback if align.poses_playback is not None else poses_merged
        track = "playback" if align.poses_playback is not None else "merged"
        fps_pose = float(fps or align.pose_fps or vfps)
        cfg = ReachConfig(fps=fps_pose, aspect=aspect)
        fsm = process_clip(poses_track, cfg)
        T = min(n_vid, len(poses_track))
        axis_l = _wrist_axis_series(poses_track, LW, LS, LH, aspect)
        axis_r = _wrist_axis_series(poses_track, RW, RS, RH, aspect)
        motions = np.zeros(T, dtype=np.float32)
        prev_gray: np.ndarray | None = None
        frame_wh: tuple[int, int] | None = None

        for vi in range(T):
            if progress and vi % 40 == 0:
                progress(vi, T)
            cap.set(cv2.CAP_PROP_POS_FRAMES, vi)
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            frame_wh = (w, h)
            pose, _, coord_mode = align.pose_for_video_frame(vi)
            if pose is None:
                continue
            box = torso_box(
                pose,
                w,
                h,
                coord_mode=coord_mode,
                imgsz=align.inference_imgsz,
            )
            if box is not None:
                x0, y0, x1, y1 = box
                gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    motions[vi] = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0
                prev_gray = gray.copy()
        cap.release()

        frames: list[FrameHybrid] = []
        w, h = frame_wh or (1280, 720)
        for vi in range(T):
            pose, _, coord_mode = align.pose_for_video_frame(vi)
            motion = float(motions[vi])
            ph = fsm_at_frame(fsm, vi, veto_spans=fsm.get("veto_spans"))
            per = ph.get("per_arm") or {}
            ext: dict[str, bool] = {}
            bod: dict[str, bool] = {}
            axd: dict[str, float] = {}
            phd: dict[str, str] = {}
            Ed: dict[str, float | None] = {}
            ins: dict[str, bool] = {}
            if pose is None:
                for arm in ("left", "right"):
                    ext[arm] = bod[arm] = ins[arm] = False
                    axd[arm] = float("nan")
                    phd[arm] = "none"
                    Ed[arm] = None
            else:
                for arm in ("left", "right"):
                    ax = float(axis_l[vi] if arm == "left" else axis_r[vi])
                    pa = per.get(arm) or {}
                    phase = str(pa.get("phase") or "none")
                    st_name = str(pa.get("state_name") or "?")
                    E = pa.get("E")
                    Ef = float(E) if E is not None else None
                    inside = wrist_inside_torso(
                        pose,
                        arm,
                        w,
                        h,
                        coord_mode=coord_mode,
                        imgsz=align.inference_imgsz,
                    )
                    geom_near = np.isfinite(ax) and ax <= axis_tuck
                    img_near = inside and (geom_near or motion >= motion_min)
                    fsm_ext = phase == "extended" or st_name == "EXTENDED_HOLD"
                    hybrid_ext = fsm_ext or (Ef is not None and Ef >= cfg.th_enter * 0.9)
                    hybrid_body = img_near or (geom_near and inside)
                    ext[arm] = bool(hybrid_ext)
                    bod[arm] = bool(hybrid_body)
                    axd[arm] = ax
                    phd[arm] = phase
                    Ed[arm] = Ef
                    ins[arm] = inside
            frames.append(
                FrameHybrid(
                    extend=ext,
                    body=bod,
                    axis=axd,
                    phase=phd,
                    E=Ed,
                    wrist_in_torso=ins,
                    torso_motion=motion,
                )
            )
        if progress:
            progress(T, T)
        return cls(
            video=video,
            track=track,
            n_frames=T,
            fps=fps_pose,
            video_fps=vfps,
            align=align,
            fsm=fsm,
            axis_l=axis_l,
            axis_r=axis_r,
            torso_motion=motions,
            frames=frames,
        )


def runs_for_arm(frames: list[FrameHybrid], arm: str, key: str, min_len: int) -> list[tuple[int, int]]:
    mask = np.array([getattr(frames[i], key)[arm] for i in range(len(frames))], dtype=bool)
    out: list[tuple[int, int]] = []
    i, n = 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if j - i + 1 >= min_len:
            out.append((i, j))
        i = j + 1
    return out