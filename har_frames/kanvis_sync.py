"""Alineación vídeo ↔ poses Kanvis (playback, offset, valid_mask)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from har_actions.pose import content_frame_range, count_valid_joints


def _sync_float(sync: dict | None, key: str, default: float = 0.0) -> float:
    if not sync:
        return default
    raw = sync.get(key, default)
    if raw is None:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


def _load_sync_block(session_dir: Path) -> dict | None:
    meta = session_dir / "meta.json"
    if not meta.is_file():
        return None
    try:
        data = json.loads(meta.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    block = data.get("frontend_playback") or data
    sync = block.get("sync")
    return sync if isinstance(sync, dict) else None


def _load_playback_file(session_dir: Path) -> dict | None:
    path = session_dir / "playback_poses.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return data if isinstance(data, dict) else None


def _playback_sync_fields(data: dict) -> dict:
    keys = (
        "pose_offset_seconds",
        "overlay_start_video_time_s",
        "overlay_end_video_time_s",
        "pose_fps",
    )
    out: dict = {}
    for key in keys:
        if data.get(key) is not None:
            out[key] = data[key]
    return out


def _inference_imgsz(session_dir: Path) -> int:
    bundle = session_dir / "pose_bundle.json"
    if bundle.is_file():
        try:
            data = json.loads(bundle.read_text(encoding="utf-8"))
            return int(data.get("imgsz") or 640)
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass
    return 640


def _load_playback_poses(session_dir: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    data = _load_playback_file(session_dir)
    if not data:
        return None, None
    frames = data.get("frames") or []
    out = np.full((len(frames), 8, 2), np.nan, dtype=np.float64)
    valid = np.ones(len(frames), dtype=bool)
    for index, frame in enumerate(frames):
        if "valid" in frame:
            valid[index] = bool(frame.get("valid"))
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
    return out, valid


def pose_index_for_video_frame(
    video_frame: int,
    *,
    video_fps: float,
    pose_fps: float,
    n_poses: int,
    sync: dict | None,
    one_to_one: bool,
    dense_video_index: bool,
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


def video_overlay_range(
    *,
    n_poses: int,
    n_video: int,
    video_fps: float,
    pose_fps: float,
    sync: dict | None,
    one_to_one: bool,
    pose_first: int,
    pose_last: int,
) -> tuple[int, int]:
    if one_to_one and n_poses > 0 and n_video > 0:
        last = min(n_poses, n_video) - 1
        return max(0, pose_first), max(pose_first, last)
    offset = _sync_float(sync, "pose_offset_seconds", 0.0)
    start_s = _sync_float(sync, "overlay_start_video_time_s", offset)
    end_s = sync.get("overlay_end_video_time_s") if sync else None
    vf0 = int(round(start_s * video_fps))
    if end_s is not None:
        vf1 = int(round(float(end_s) * video_fps))
    else:
        t_end = pose_last / max(pose_fps, 1e-6) + offset
        vf1 = int(round(t_end * video_fps))
    vf0 = int(np.clip(vf0, 0, max(0, n_video - 1)))
    vf1 = int(np.clip(vf1, vf0, max(0, n_video - 1)))
    return vf0, vf1


@dataclass
class SessionAlign:
    session_dir: Path
    sync: dict | None
    video_fps: float
    pose_fps: float
    poses_merged: np.ndarray | None
    poses_playback: np.ndarray | None
    playback_valid: np.ndarray | None
    merged_valid_mask: np.ndarray | None
    dense_merged_index: bool
    one_to_one: bool
    content_v0: int
    content_v1: int
    pose_source: str
    coordinate_space: str
    inference_imgsz: int
    playback_ref_w: int
    playback_ref_h: int

    @classmethod
    def from_bundle(
        cls,
        video: Path,
        poses_merged: np.ndarray | None,
        *,
        video_fps: float,
        pose_fps: float,
        n_video_frames: int = 0,
    ) -> "SessionAlign":
        session = video.parent
        sync = _load_sync_block(session) or {}
        pb_file = _load_playback_file(session)
        if pb_file:
            sync = {**_playback_sync_fields(pb_file), **sync}
        playback, pb_valid = _load_playback_poses(session)
        imgsz = _inference_imgsz(session)
        coord_space = "normalized_0_1"
        ref_w, ref_h = 0, 0
        if pb_file:
            coord_space = str(pb_file.get("coordinate_space") or coord_space)
            ref_w = int(pb_file.get("frame_width") or 0)
            ref_h = int(pb_file.get("frame_height") or 0)
        merged_valid = None
        for name in ("merged_valid_mask.npy", "valid_mask.npy"):
            vm = session / name
            if vm.is_file():
                merged_valid = np.load(vm)
                break
        meta_dense = False
        meta_path = session / "meta.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                meta_dense = bool(
                    meta.get("clip_dense_frame_coverage_complete")
                    or meta.get("triton_pose_extract_at_close")
                )
            except (json.JSONDecodeError, OSError):
                pass
        n_poses = len(poses_merged) if poses_merged is not None else 0
        if playback is not None:
            n_video = len(playback)
        elif n_video_frames > 0:
            n_video = n_video_frames
        else:
            n_video = n_poses
        dense = bool(
            playback is not None
            or (poses_merged is not None and meta_dense and n_poses > 0)
        )
        one_to_one = bool(
            poses_merged is not None
            and playback is None
            and n_poses > 0
            and abs(n_poses - n_video) <= 2
        )
        if playback is not None:
            offset = _sync_float(sync, "pose_offset_seconds", 0.0)
            start_s = _sync_float(sync, "overlay_start_video_time_s", offset)
            end_s = sync.get("overlay_end_video_time_s") if sync else None
            v0 = int(round(start_s * video_fps))
            if end_s is not None:
                v1 = int(round(float(end_s) * video_fps))
            else:
                v1 = max(0, n_video - 1)
            v0 = int(np.clip(v0, 0, max(0, n_video - 1)))
            v1 = int(np.clip(v1, v0, max(0, n_video - 1)))
        else:
            pf, pl = (
                content_frame_range(poses_merged)
                if poses_merged is not None
                else (0, max(0, n_poses - 1))
            )
            v0, v1 = video_overlay_range(
                n_poses=n_poses,
                n_video=n_video,
                video_fps=video_fps,
                pose_fps=pose_fps,
                sync=sync,
                one_to_one=one_to_one or dense,
                pose_first=pf,
                pose_last=pl,
            )
        source = "playback_poses.json" if playback is not None else "merged.npy+sync"
        if playback is None and one_to_one:
            source = "merged 1:1"
        return cls(
            session_dir=session,
            sync=sync,
            video_fps=float(video_fps),
            pose_fps=float(pose_fps),
            poses_merged=poses_merged,
            poses_playback=playback,
            playback_valid=pb_valid,
            merged_valid_mask=merged_valid,
            dense_merged_index=bool(playback is None and dense and meta_dense),
            one_to_one=one_to_one,
            content_v0=v0,
            content_v1=v1,
            pose_source=source,
            coordinate_space=coord_space,
            inference_imgsz=imgsz,
            playback_ref_w=ref_w,
            playback_ref_h=ref_h,
        )

    def pose_for_video_frame(self, video_i: int) -> tuple[np.ndarray | None, str, str]:
        """Pose para el frame ``video_i`` del mp4. Devuelve (pose, nota, coord_mode)."""
        video_i = int(video_i)
        use_playback = self.poses_playback is not None
        if use_playback:
            if video_i < 0 or video_i >= len(self.poses_playback):
                pass
            else:
                pose = self.poses_playback[video_i]
                ok_valid = True
                if self.playback_valid is not None and video_i < len(self.playback_valid):
                    ok_valid = bool(self.playback_valid[video_i])
                if count_valid_joints(pose) >= 2 and ok_valid:
                    return pose, "playback f→f", "video"
                if count_valid_joints(pose) >= 5:
                    return pose, "playback f→f (valid=false)", "video"
            if (
                self.poses_merged is not None
                and 0 <= video_i < len(self.poses_merged)
            ):
                pose = self.poses_merged[video_i]
                if count_valid_joints(pose) >= 2:
                    return (
                        pose,
                        f"merged f{video_i} (playback no usable)",
                        "letterbox",
                    )
            return None, "playback: sin pose usable", "video"
        if self.merged_valid_mask is not None and video_i < len(self.merged_valid_mask):
            if not bool(self.merged_valid_mask[video_i]):
                return None, "merged_valid_mask=false", "letterbox"
        if self.poses_merged is None:
            return None, "sin npy", "letterbox"
        pi = pose_index_for_video_frame(
            video_i,
            video_fps=self.video_fps,
            pose_fps=self.pose_fps,
            n_poses=len(self.poses_merged),
            sync=self.sync,
            one_to_one=self.one_to_one,
            dense_video_index=self.dense_merged_index,
        )
        if pi is None:
            offset = _sync_float(self.sync, "pose_offset_seconds", 0.0)
            return None, f"sin pose (t_vid−{offset:.1f}s)", "letterbox"
        pose = self.poses_merged[pi]
        if count_valid_joints(pose) < 2:
            return None, f"merged pi={pi} vacío", "letterbox"
        coord = "video" if self.one_to_one and self.coordinate_space == "normalized_0_1" else "letterbox"
        return pose, f"merged pi={pi}", coord