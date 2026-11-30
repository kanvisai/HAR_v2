"""Load poses_full.npy and the geometry of the 8-point skeleton."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np

NAMES = (
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
)
SHOULDER_L, SHOULDER_R = 0, 1
ELBOW_L, ELBOW_R = 2, 3
WRIST_L, WRIST_R = 4, 5
HIP_L, HIP_R = 6, 7

BONES = (
    (SHOULDER_L, SHOULDER_R),
    (SHOULDER_L, ELBOW_L),
    (ELBOW_L, WRIST_L),
    (SHOULDER_R, ELBOW_R),
    (ELBOW_R, WRIST_R),
    (SHOULDER_L, HIP_L),
    (SHOULDER_R, HIP_R),
    (HIP_L, HIP_R),
)

ARM_SIDE = {
    "left": (SHOULDER_L, ELBOW_L, WRIST_L, HIP_L),
    "right": (SHOULDER_R, ELBOW_R, WRIST_R, HIP_R),
}

ROOT = Path(__file__).resolve().parents[1]
VIDEOS = Path("/home/ignacio/Escritorio/Company/videos")


def load_poses(path: Path) -> np.ndarray:
    """Return (frames, 8, 2) in normalized coordinates, y pointing down."""
    poses = np.load(path).astype(np.float64)
    if poses.ndim != 3 or poses.shape[1:] != (8, 2):
        raise ValueError(f"{path} has shape {poses.shape}. Expected (frames, 8, 2).")
    return poses


def clip_directory(poses_path: Path) -> Path:
    """Map videos/<cat>/<clip>/user_N/poses_full.npy to the clip folder."""
    parent = poses_path.parent
    if parent.name.startswith("user_"):
        clip = parent.parent
        if (clip / "meta.json").is_file() or (clip / "clip.mp4").is_file():
            return clip
    clip_name = parent.name
    set_dir = parent.parent
    if set_dir.name.endswith("_npy"):
        source = set_dir.parent / set_dir.name[: -len("_npy")] / clip_name
        if source.is_dir():
            return source
    return parent


def fps_and_video(poses_path: Path, video: Path | None = None) -> tuple[float, Path | None]:
    """Read fps from meta.json and locate clip.mp4 beside the source clip."""
    clip_dir = clip_directory(poses_path)
    meta_path = clip_dir / "meta.json"
    fps = 12.5
    meta_has_fps = False
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if "fps" in meta:
            fps = float(meta["fps"])
            meta_has_fps = True
        if video is None:
            name = meta.get("clip_video") or meta.get("clip_filename") or "clip.mp4"
            candidate = clip_dir / name
            if candidate.is_file():
                video = candidate
    if video is None:
        for name in ("clip.mp4", "clip_buffer.mp4"):
            candidate = clip_dir / name
            if candidate.is_file():
                video = candidate
                break
    if video is None:
        sibling = clip_dir.parent / f"{clip_dir.name}.mp4"
        if sibling.is_file():
            video = sibling
    if video is not None and video.is_file() and not meta_has_fps:
        import cv2

        capture = cv2.VideoCapture(str(video))
        read_fps = float(capture.get(cv2.CAP_PROP_FPS))
        capture.release()
        if read_fps > 1:
            fps = read_fps
    return fps, video


def frame_aspect(video: Path | None) -> float:
    """Width divided by height, so a horizontal arm is not measured short."""
    if video is not None and video.is_file():
        import cv2

        capture = cv2.VideoCapture(str(video))
        width = float(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = float(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        capture.release()
        if width > 0 and height > 0:
            return width / height
    return 16 / 9


def smooth(poses: np.ndarray, window: int = 3) -> np.ndarray:
    """Temporal median. A missing point stays missing; it is not filled in."""
    if window < 3 or window % 2 == 0:
        raise ValueError("window must be odd and >= 3")
    half = window // 2
    padded = np.pad(poses, ((half, half), (0, 0), (0, 0)), mode="constant", constant_values=np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(padded, window, axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(windows, axis=-1)


_CORE_JOINTS = (SHOULDER_L, SHOULDER_R, HIP_L, HIP_R)
MIN_JOINTS_VALID_FRAME = 4


def count_valid_joints(pose: np.ndarray) -> int:
    return sum(1 for k in range(pose.shape[0]) if np.isfinite(pose[k]).all())


def content_frame_range(
    poses: np.ndarray,
    *,
    min_joints: int = MIN_JOINTS_VALID_FRAME,
) -> tuple[int, int]:
    """Primer y último frame con al menos ``min_joints`` keypoints finitos."""
    if len(poses) == 0:
        return 0, 0
    first, last = 0, len(poses) - 1
    for t in range(len(poses)):
        if count_valid_joints(poses[t]) >= min_joints:
            first = t
            break
    for t in range(len(poses) - 1, -1, -1):
        if count_valid_joints(poses[t]) >= min_joints:
            last = t
            break
    if first > last:
        return 0, max(0, len(poses) - 1)
    return first, last


def mask_sequence_to_raw_validity(
    out: np.ndarray,
    raw: np.ndarray,
    *,
    min_joints: int = MIN_JOINTS_VALID_FRAME,
) -> np.ndarray:
    """No rellenar frames donde el npy original no tiene persona."""
    clipped = out.copy()
    n = min(len(clipped), len(raw))
    nan_row = np.full((clipped.shape[1], clipped.shape[2]), np.nan)
    for t in range(n):
        if count_valid_joints(raw[t]) < min_joints:
            clipped[t] = nan_row
    return clipped


def _hip_center_xy(pose: np.ndarray) -> np.ndarray | None:
    hl, hr = pose[HIP_L], pose[HIP_R]
    if np.isfinite(hl).all() and np.isfinite(hr).all():
        return (hl + hr) * 0.5
    if np.isfinite(hl).all():
        return hl.copy()
    if np.isfinite(hr).all():
        return hr.copy()
    return None


def ema_temporal(
    poses: np.ndarray,
    *,
    alpha: float = 0.4,
    min_joints: int = MIN_JOINTS_VALID_FRAME,
) -> np.ndarray:
    """EMA por keypoint; frame sin datos → NaN (no prolongar fantasma)."""
    joint_ids = tuple(range(poses.shape[1]))
    return ema_temporal_joints(
        poses, joint_ids, alpha=alpha, min_joints=min_joints
    )


def ema_temporal_joints(
    poses: np.ndarray,
    joint_ids: tuple[int, ...],
    *,
    alpha: float = 0.5,
    min_joints: int = MIN_JOINTS_VALID_FRAME,
) -> np.ndarray:
    """EMA solo en ``joint_ids``; el resto del frame queda sin retraso."""
    alpha = float(np.clip(alpha, 0.05, 1.0))
    out = poses.copy()
    state: dict[int, np.ndarray] = {}
    for t in range(len(poses)):
        frame = poses[t]
        if count_valid_joints(frame) < min_joints:
            continue
        for k in joint_ids:
            cur = frame[k]
            if not np.isfinite(cur).all():
                continue
            prev = state.get(k)
            if prev is None or not np.isfinite(prev).all():
                state[k] = cur.copy()
            else:
                state[k] = alpha * cur + (1.0 - alpha) * prev
            out[t, k] = state[k]
    return out


def correct_hip_drift(poses: np.ndarray, *, alpha: float = 0.18) -> np.ndarray:
    """Quita vibración global desplazando el esqueleto con la cadera suavizada."""
    alpha = float(np.clip(alpha, 0.05, 1.0))
    out = poses.copy()
    hip_smooth: np.ndarray | None = None
    for t in range(len(poses)):
        c = _hip_center_xy(poses[t])
        if c is None:
            continue
        if hip_smooth is None:
            hip_smooth = c.copy()
        else:
            hip_smooth = alpha * c + (1.0 - alpha) * hip_smooth
        shift = hip_smooth - c
        for k in range(poses.shape[1]):
            p = poses[t, k]
            if np.isfinite(p).all():
                out[t, k] = p + shift
    return out


def stabilize_when_quiet(
    poses: np.ndarray,
    *,
    move_thresh: float = 0.0065,
    release_thresh: float = 0.017,
    blend: float = 0.07,
    min_joints: int = MIN_JOINTS_VALID_FRAME,
) -> np.ndarray:
    """Si hombros/caderas apenas se mueven, el esqueleto casi queda fijo (histéresis al caminar)."""
    out = np.full_like(poses, np.nan)
    if len(poses) == 0:
        return out
    held: np.ndarray | None = None
    quiet = False
    for t in range(len(poses)):
        if count_valid_joints(poses[t]) < min_joints:
            quiet = False
            continue
        if held is None:
            held = poses[t].copy()
            out[t] = held
            continue
        peak = 0.0
        for k in _CORE_JOINTS:
            a, b = poses[t - 1, k], poses[t, k]
            if np.isfinite(a).all() and np.isfinite(b).all():
                peak = max(peak, float(np.linalg.norm(b - a)))
        if quiet:
            if peak >= release_thresh:
                quiet = False
        elif peak <= move_thresh:
            quiet = True

        out[t] = poses[t].copy()
        if quiet and held is not None:
            for k in _CORE_JOINTS:
                cur = poses[t, k]
                if not np.isfinite(cur).all():
                    continue
                if np.isfinite(held[k]).all():
                    held[k] = (1.0 - blend) * held[k] + blend * cur
                else:
                    held[k] = cur.copy()
                out[t, k] = held[k]
        else:
            held = poses[t].copy()
    return out


def smooth_poses_pipeline(
    poses: np.ndarray,
    *,
    window: int = 5,
    stabilize: bool = False,
) -> np.ndarray:
    """Mediana opcional + (si stabilize) cadera, EMA suave y modo quieto."""
    raw_ref = poses
    if window < 3:
        out = poses.copy()
    else:
        w = window if window % 2 == 1 else window + 1
        out = smooth(poses, window=w)
    if stabilize:
        out = correct_hip_drift(out, alpha=0.35)
        out = ema_temporal_joints(out, _CORE_JOINTS, alpha=0.58)
        out = stabilize_when_quiet(
            out,
            move_thresh=0.005,
            release_thresh=0.02,
            blend=0.22,
        )
    return mask_sequence_to_raw_validity(out, raw_ref)


def format_time(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:05.2f}"


def seen_pose(pose: np.ndarray) -> np.ndarray:
    """Copy of the pose. Points that were not seen are already NaN and are not invented."""
    return np.array(pose, dtype=np.float64, copy=True)


def _first_example_poses() -> Path | None:
    if not VIDEOS.is_dir():
        return None
    found = sorted(VIDEOS.glob("0/*/user_*/poses_full.npy"))
    return found[0] if found else None


EXAMPLE_POSES = _first_example_poses()
EXAMPLE_VIDEO = (
    clip_directory(EXAMPLE_POSES) / "clip.mp4" if EXAMPLE_POSES is not None else None
)
