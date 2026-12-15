"""Sesión Kanvis: chunks con frames/ JPEG + poses_full.npy por chunk."""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from har_actions.pose import count_valid_joints, frame_aspect
from hybrid_arm_signals import (
    FrameHybrid,
    HandNearConfig,
    finalize_body_confirmation,
    gait_peak_recent,
    hand_near_body,
    torso_box,
    wrist_body_zone,
    pose_pixel_kpts,
    wrist_inside_torso,
    wrist_visible,
)
from pocket_filter.arm_reach_fsm import LS, LH, LW, RH, RS, RW, ReachConfig, process_clip
from pocket_filter.evaluate import _wrist_axis_series
from pocket_filter.io import load_poses_array

try:
    from kanvis_sync import _inference_imgsz, _load_playback_poses
except ImportError:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "har_frames"))
    from kanvis_sync import _inference_imgsz, _load_playback_poses

OVERLAY_COORD = {
    "playback": "video",
    "merged": "letterbox",
    "chunk_npy": "letterbox",
}

# JPEG denso debe coincidir con clip_buffer[f]; si no, es live/sparse y va poses_full.
JPEG_CLIP_ALIGN_MSE_MAX = 130.0


class _ClipVideoCache:
    def __init__(self, mp4: Path) -> None:
        self._mp4 = mp4
        self._cap: cv2.VideoCapture | None = None

    def frame(self, index: int) -> np.ndarray | None:
        if not self._mp4.is_file():
            return None
        if self._cap is None:
            self._cap = cv2.VideoCapture(str(self._mp4))
            if not self._cap.isOpened():
                self._cap = None
                return None
        self._cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, bgr = self._cap.read()
        return bgr if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def jpeg_matches_clip_buffer(
    bgr: np.ndarray, clip_frame: np.ndarray | None
) -> bool | None:
    """True si el JPEG es el mismo frame que clip_buffer[i]; None si no comparable."""
    if clip_frame is None or bgr.shape != clip_frame.shape:
        return None
    mse = float(
        np.mean((bgr.astype(np.float32) - clip_frame.astype(np.float32)) ** 2)
    )
    return mse <= JPEG_CLIP_ALIGN_MSE_MAX


def _chunk_dense_jpeg(chunk_meta: dict, frames_meta: dict | None) -> bool:
    """JPEG = frame del clip_buffer (coords vídeo), no crop letterbox YOLO."""
    if chunk_meta.get("frames_uploaded_from_clip_dense"):
        return True
    if isinstance(frames_meta, dict) and (
        frames_meta.get("frames_source") == "clip_buffer_dense_export"
    ):
        return True
    return False


def overlay_coord_mode(
    pose_source: str,
    *,
    dense_jpeg: bool,
    materialized_from_dense: bool = False,
) -> str:
    if pose_source == "playback":
        return "video"
    if pose_source == "merged" and dense_jpeg:
        return "video"
    if (
        pose_source == "chunk_npy"
        and dense_jpeg
        and materialized_from_dense
    ):
        return "video"
    return OVERLAY_COORD.get(pose_source, "letterbox")


def _chunk_pose_coord_mode(dense_jpeg: bool, chunk_kmeta: dict) -> str:
    """Producción: poses_full del chunk + JPEG; sin merged/playback."""
    if dense_jpeg or chunk_kmeta.get("materialized_from_dense"):
        return "video"
    return "letterbox"


PosePolicy = str  # "chunk_only" | "session_hybrid"


def _read_chunk_meta(chunk_dir: Path) -> dict:
    meta = chunk_dir / "meta.json"
    if not meta.is_file():
        return {}
    try:
        return json.loads(meta.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


def _chunk_sequence_base(chunk_dir: Path) -> int:
    tm = _read_chunk_meta(chunk_dir).get("temporal_meta") or {}
    return int(tm.get("first_sequence_id") or 0)


def jpeg_video_frame_index(
    chunk_meta: dict,
    entry: dict,
    *,
    video_fps: float,
) -> int:
    """Índice del frame en clip_buffer al que apunta el JPEG exportado.

    ``source_index`` es la fila de pose (~12 Hz), no un frame de vídeo.
    No se suma a ``dense_slice_index_min``.
    """
    clip_fi = entry.get("clip_video_frame_index")
    if clip_fi is not None:
        try:
            return int(clip_fi)
        except (TypeError, ValueError):
            pass
    clip_t = entry.get("clip_time_seconds")
    if clip_t is not None:
        try:
            return int(round(float(clip_t) * max(float(video_fps), 1e-6)))
        except (TypeError, ValueError):
            pass
    si = int(entry.get("source_index", entry.get("order", 0)))
    base = int((chunk_meta.get("temporal_meta") or {}).get("first_sequence_id") or 0)
    if base == 0:
        return si
    return base + si


def pose_global_sequence_id(chunk_meta: dict, source_index: int) -> int:
    """Índice en merged / playback al que corresponde poses_full[source_index]."""
    base = int((chunk_meta.get("temporal_meta") or {}).get("first_sequence_id") or 0)
    return base + int(source_index)


def _overlay_pose(
    *,
    local_pose: np.ndarray,
    playback: np.ndarray | None,
    pb_valid: np.ndarray | None,
    merged: np.ndarray | None,
    jpeg_video_i: int,
    pose_global_i: int,
    dense_jpeg: bool = False,
    use_video_track: bool = False,
    allow_session_tracks: bool = False,
) -> tuple[np.ndarray, str]:
    """Elige fila de pose para dibujar sobre el JPEG.

    ``chunk_only`` deja ``allow_session_tracks`` en falso: solo ``poses_full``.
    playback/merged solo si la política es híbrida y el JPEG coincide con el clip.
    """
    if allow_session_tracks and dense_jpeg and use_video_track:
        if playback is not None and 0 <= jpeg_video_i < len(playback):
            p = playback[jpeg_video_i]
            if count_valid_joints(p) >= 2:
                return p, "playback"
        if merged is not None and 0 <= jpeg_video_i < len(merged):
            p = merged[jpeg_video_i]
            if count_valid_joints(p) >= 2:
                return p, "merged"
    if count_valid_joints(local_pose) >= 2:
        return local_pose, "chunk_npy"
    if (
        allow_session_tracks
        and merged is not None
        and 0 <= pose_global_i < len(merged)
    ):
        p = merged[pose_global_i]
        if count_valid_joints(p) >= 2:
            return p, "merged"
    return local_pose, "chunk_npy"


def resolve_overlay_for_frame(
    *,
    local_pose: np.ndarray,
    playback: np.ndarray | None,
    pb_valid: np.ndarray | None,
    merged: np.ndarray | None,
    jpeg_video_i: int,
    pose_global_i: int,
    dense_jpeg: bool,
    chunk_kmeta: dict,
    bgr: np.ndarray,
    clip_cache: _ClipVideoCache | None,
    allow_session_tracks: bool = False,
) -> tuple[np.ndarray, str, str]:
    use_video_track = False
    if allow_session_tracks and dense_jpeg:
        clip_bgr = clip_cache.frame(jpeg_video_i) if clip_cache else None
        match = jpeg_matches_clip_buffer(bgr, clip_bgr)
        use_video_track = match is True
    overlay, pose_source = _overlay_pose(
        local_pose=local_pose,
        playback=playback,
        pb_valid=pb_valid,
        merged=merged,
        jpeg_video_i=jpeg_video_i,
        pose_global_i=pose_global_i,
        dense_jpeg=dense_jpeg,
        use_video_track=use_video_track,
        allow_session_tracks=allow_session_tracks,
    )
    materialized = bool(chunk_kmeta.get("materialized_from_dense"))
    coord_mode = overlay_coord_mode(
        pose_source,
        dense_jpeg=dense_jpeg,
        materialized_from_dense=materialized,
    )
    return overlay, pose_source, coord_mode


@dataclass
class DisplaySlot:
    chunk_id: str
    chunk_dir: Path
    jpg: Path
    pose_index: int
    global_index: int
    pose_global_index: int
    jpeg_video_index: int
    jpeg_pose_aligned: bool
    dense_jpeg: bool
    sparse_seq_match: bool
    order_in_chunk: int
    pose_source: str
    coord_mode: str
    overlay_pose: np.ndarray
    label: str


def _chunk_sort_key(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def discover_chunk_dirs(session: Path) -> list[Path]:
    if not session.is_dir():
        return []
    od = Path(__file__).resolve().parents[1] / "object_detection"
    if str(od) not in sys.path:
        sys.path.insert(0, str(od))
    try:
        from handobj.io.chunk_resolve import discover_chunk_paths

        return discover_chunk_paths(session)
    except Exception:
        return sorted(
            [p for p in session.iterdir() if p.is_dir() and p.name.startswith("chunk_")],
            key=lambda p: _chunk_sort_key(p.name),
        )


class MultipleSessionsError(Exception):
    """Varias sesiones bajo la carpeta elegida; el usuario debe elegir una."""

    def __init__(self, parent: Path, candidates: list[Path]) -> None:
        self.parent = parent
        self.candidates = candidates
        names = ", ".join(p.name for p in candidates[:6])
        super().__init__(f"{len(candidates)} sesiones en {parent.name}: {names}")


def list_session_candidates(path: Path) -> list[Path]:
    path = path.expanduser().resolve()
    if not path.is_dir():
        return []
    if discover_chunk_dirs(path):
        return [path]
    subs = sorted(
        [c for c in path.iterdir() if c.is_dir() and discover_chunk_dirs(c)],
        key=lambda p: p.name,
    )
    if subs:
        return subs
    nested = path / "chunks"
    if nested.is_dir() and discover_chunk_dirs(nested):
        return [nested]
    return []


def resolve_session_root(path: Path) -> Path:
    """
    Carpeta de sesión Kanvis: chunk_* al mismo nivel que merged.npy.
    Si hay varias sesiones hijas, lanza MultipleSessionsError (elegir en UI).
    """
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"No es una carpeta: {path}")
    if discover_chunk_dirs(path):
        return path
    subs = sorted(
        [c for c in path.iterdir() if c.is_dir() and discover_chunk_dirs(c)],
        key=lambda p: p.name,
    )
    if len(subs) == 1:
        return subs[0]
    if len(subs) > 1:
        raise MultipleSessionsError(path, subs)
    nested = path / "chunks"
    if nested.is_dir() and discover_chunk_dirs(nested):
        return nested
    raise FileNotFoundError(
        f"No hay carpetas chunk_* en:\n  {path}\n\n"
        "Abre la carpeta de la sesión (merged.npy + chunk_001/…),\n"
        "no el contenedor «files_list» si tiene varias sesiones."
    )


def _load_frames_manifest(chunk_dir: Path) -> list[dict]:
    meta_path = chunk_dir / "frames_meta.json"
    if meta_path.is_file():
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(data, list):
                if data and isinstance(data[0], dict):
                    return data
            elif isinstance(data, dict):
                frames = data.get("frames") or []
                if frames:
                    return frames
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            pass
    frames_dir = chunk_dir / "frames"
    if not frames_dir.is_dir():
        return []
    out = []
    for jpg in sorted(frames_dir.glob("*.jpg")):
        order = int(jpg.stem.split("_")[-1]) if "_" in jpg.stem else len(out)
        out.append({"file": jpg.name, "order": order, "source_index": order})
    return out


@dataclass
class HybridChunkSession:
    """Timeline de JPEGs exportados (p. ej. 3/s) con pose poses_full[source_index]."""

    session_dir: Path
    slots: list[DisplaySlot]
    frames: list[FrameHybrid]
    chunk_pose_count: dict[str, int]
    fps: float
    aspect: float
    fsm_by_chunk: dict[str, dict]
    poses_by_chunk: dict[str, np.ndarray]
    n_frames: int
    inference_imgsz: int
    timeline_fps: float
    pose_policy: PosePolicy

    @classmethod
    def build(
        cls,
        session_dir: Path,
        *,
        near_cfg: HandNearConfig | None = None,
        progress: callable | None = None,
        pose_policy: PosePolicy = "chunk_only",
        only_chunk_id: str | None = None,
    ) -> "HybridChunkSession":
        cfg_htb = near_cfg or HandNearConfig()
        chunks = discover_chunk_dirs(session_dir)
        if not chunks:
            raise FileNotFoundError(f"No hay chunk_* en {session_dir}")
        if only_chunk_id is not None:
            chunks = [c for c in chunks if c.name == only_chunk_id]
            if not chunks:
                raise FileNotFoundError(
                    f"No está {only_chunk_id} en {session_dir}"
                )

        video = session_dir / "clip_buffer.mp4"
        aspect = frame_aspect(video) if video.is_file() else 16.0 / 9.0
        fps_default = 12.0
        imgsz = _inference_imgsz(session_dir)
        use_session = pose_policy == "session_hybrid"
        playback, pb_valid = _load_playback_poses(session_dir)
        merged: np.ndarray | None = None
        merged_path = session_dir / "merged.npy"
        if merged_path.is_file():
            merged, _ = load_poses_array(merged_path)
        axis_m_l = axis_m_r = axis_pb_l = axis_pb_r = None
        if use_session:
            if merged is not None and len(merged) > 0:
                axis_m_l = _wrist_axis_series(merged, LW, LS, LH, aspect)
                axis_m_r = _wrist_axis_series(merged, RW, RS, RH, aspect)
            if playback is not None and len(playback) > 0:
                axis_pb_l = _wrist_axis_series(playback, LW, LS, LH, aspect)
                axis_pb_r = _wrist_axis_series(playback, RW, RS, RH, aspect)

        slots: list[DisplaySlot] = []
        frames: list[FrameHybrid] = []
        fsm_by_chunk: dict[str, dict] = {}
        poses_by_chunk: dict[str, np.ndarray] = {}
        chunk_pose_count: dict[str, int] = {}
        frame_wh: tuple[int, int] = (1280, 720)
        timeline_fps = fps_default

        total_slots = 0
        clip_cache = _ClipVideoCache(video)
        for chunk_dir in chunks:
            manifest = _load_frames_manifest(chunk_dir)
            if not manifest:
                continue
            poses_path = chunk_dir / "poses_full.npy"
            if not poses_path.is_file():
                continue
            poses, _ = load_poses_array(poses_path)
            poses_by_chunk[chunk_dir.name] = poses
            chunk_pose_count[chunk_dir.name] = len(poses)

            chunk_meta = chunk_dir / "frames_meta.json"
            fps = fps_default
            video_fps_clip = fps_default
            if chunk_meta.is_file():
                try:
                    fm_data = json.loads(chunk_meta.read_text())
                    fps = float(fm_data.get("process_fps") or fps)
                    timeline_fps = float(fm_data.get("export_fps") or timeline_fps)
                    video_fps_clip = float(fm_data.get("video_fps") or fps)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                    pass

            cfg = ReachConfig(fps=fps, aspect=aspect)
            fsm = process_clip(poses, cfg)
            fsm_by_chunk[chunk_dir.name] = fsm
            axis_l = _wrist_axis_series(poses, LW, LS, LH, aspect)
            axis_r = _wrist_axis_series(poses, RW, RS, RH, aspect)

            prev_gray: np.ndarray | None = None
            chunk_kmeta = _read_chunk_meta(chunk_dir)
            fm_root: dict | None = None
            if chunk_meta.is_file():
                try:
                    raw_fm = json.loads(chunk_meta.read_text())
                    fm_root = raw_fm if isinstance(raw_fm, dict) else None
                except (json.JSONDecodeError, OSError):
                    fm_root = None
            dense_jpeg = _chunk_dense_jpeg(chunk_kmeta, fm_root)

            for entry in sorted(manifest, key=lambda e: int(e.get("order", 0))):
                fname = entry.get("file")
                if not fname:
                    continue
                jpg = chunk_dir / "frames" / fname
                if not jpg.is_file():
                    continue
                si = int(entry.get("source_index", entry.get("order", 0)))
                si = int(np.clip(si, 0, len(poses) - 1))
                jpeg_vi = jpeg_video_frame_index(
                    chunk_kmeta, entry, video_fps=video_fps_clip
                )
                pose_gi = pose_global_sequence_id(chunk_kmeta, si)
                sparse_seq_match = jpeg_vi == pose_gi
                bgr = cv2.imread(str(jpg))
                if bgr is None:
                    continue
                h, w = bgr.shape[:2]
                overlay, pose_source, coord_mode = resolve_overlay_for_frame(
                    local_pose=poses[si],
                    playback=playback,
                    pb_valid=pb_valid,
                    merged=merged,
                    jpeg_video_i=jpeg_vi,
                    pose_global_i=pose_gi,
                    dense_jpeg=dense_jpeg,
                    chunk_kmeta=chunk_kmeta,
                    bgr=bgr,
                    clip_cache=clip_cache,
                    allow_session_tracks=use_session,
                )
                if not use_session:
                    aligned = pose_source == "chunk_npy"
                elif dense_jpeg:
                    aligned = pose_source in ("playback", "merged") and (
                        coord_mode == "video"
                    )
                else:
                    aligned = pose_source == "chunk_npy"
                frame_wh = (w, h)
                motion = 0.0
                box = torso_box(
                    overlay,
                    w,
                    h,
                    coord_mode=coord_mode,
                    imgsz=imgsz,
                )
                if box is not None:
                    x0, y0, x1, y1 = box
                    gray = cv2.cvtColor(bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                    if prev_gray is not None and prev_gray.shape == gray.shape:
                        motion = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0
                    prev_gray = gray.copy()

                slot = DisplaySlot(
                    chunk_id=chunk_dir.name,
                    chunk_dir=chunk_dir,
                    jpg=jpg,
                    pose_index=si,
                    global_index=jpeg_vi,
                    pose_global_index=pose_gi,
                    jpeg_video_index=jpeg_vi,
                    jpeg_pose_aligned=aligned,
                    dense_jpeg=dense_jpeg,
                    sparse_seq_match=sparse_seq_match,
                    order_in_chunk=int(entry.get("order", 0)),
                    pose_source=pose_source,
                    coord_mode=coord_mode,
                    overlay_pose=overlay.copy(),
                    label=(
                        f"{chunk_dir.name} {fname}  jpg→f{jpeg_vi}  "
                        f"poses_full[{si}]→seq{pose_gi}  "
                        f"{'OK' if aligned else 'ROI dudoso'}  "
                        f"sparse={'=' if sparse_seq_match else f'f{jpeg_vi}!=seq{pose_gi}'}  "
                        f"[{pose_source}/{coord_mode}]"
                    ),
                )

                gait_arr = np.asarray(fsm["gait"], dtype=np.float64)
                gait_f = float(gait_arr[si]) if si < len(gait_arr) else 0.0
                gait_pk = gait_peak_recent(
                    gait_arr,
                    si,
                    fps=fps,
                    lookback_s=cfg_htb.gait_peak_lookback_s,
                )
                ext, bod, axd, phd, Ed, ins, vis, reasons, zones, conf = (
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {},
                    {"left": "—", "right": "—"},
                    {"left": False, "right": False},
                )
                kpts = None
                if cfg_htb.use_body_geom:
                    kpts = pose_pixel_kpts(
                        overlay, w, h, coord_mode=coord_mode, imgsz=imgsz
                    )
                for arm in ("left", "right"):
                    local_ax = float(axis_l[si] if arm == "left" else axis_r[si])
                    if not use_session:
                        ax = local_ax
                    elif pose_source == "playback" and axis_pb_l is not None:
                        if 0 <= jpeg_vi < len(axis_pb_l):
                            ax = float(
                                axis_pb_l[jpeg_vi]
                                if arm == "left"
                                else axis_pb_r[jpeg_vi]
                            )
                        else:
                            ax = local_ax
                    elif pose_source == "merged" and axis_m_l is not None:
                        gi_ax = jpeg_vi if dense_jpeg or sparse_seq_match else pose_gi
                        series_l, series_r = axis_m_l, axis_m_r
                        pick = gi_ax if 0 <= gi_ax < len(series_l) else pose_gi
                        if 0 <= pick < len(series_l):
                            ax = float(
                                series_l[pick] if arm == "left" else series_r[pick]
                            )
                        else:
                            ax = local_ax
                    else:
                        ax = local_ax
                    manifest_vis = entry.get(
                        "left_wrist_visible" if arm == "left" else "right_wrist_visible"
                    )
                    m_ok = None if manifest_vis is None else bool(manifest_vis)
                    vis[arm] = wrist_visible(overlay, arm, manifest_ok=m_ok)
                    inside = (
                        wrist_inside_torso(
                            overlay,
                            arm,
                            w,
                            h,
                            coord_mode=coord_mode,
                            imgsz=imgsz,
                            torso_margin=cfg_htb.torso_roi_margin,
                        )
                        if vis[arm]
                        else False
                    )
                    near, why = False, "sin_mano"
                    if vis[arm]:
                        if cfg_htb.use_body_geom and kpts is not None:
                            try:
                                _od = Path(__file__).resolve().parents[1] / "object_detection"
                                if str(_od) not in sys.path:
                                    sys.path.insert(0, str(_od))
                                from handobj.geometry.body_contact import (
                                    wrist_body_contact_strict,
                                )

                                near, why, _clr = wrist_body_contact_strict(
                                    kpts, arm
                                )
                            except Exception:
                                near, why = hand_near_body(
                                    pose=overlay,
                                    arm=arm,
                                    axis=ax,
                                    gait=gait_f,
                                    gait_peak=gait_pk,
                                    inside_torso=inside,
                                    torso_motion=motion,
                                    cfg=cfg_htb,
                                )
                        else:
                            near, why = hand_near_body(
                                pose=overlay,
                                arm=arm,
                                axis=ax,
                                gait=gait_f,
                                gait_peak=gait_pk,
                                inside_torso=inside,
                                torso_motion=motion,
                                cfg=cfg_htb,
                            )
                    ext[arm] = False
                    bod[arm] = near
                    zones[arm] = (
                        wrist_body_zone(
                            overlay,
                            arm,
                            w,
                            h,
                            coord_mode=coord_mode,
                            imgsz=imgsz,
                        )
                        if near and vis[arm]
                        else "—"
                    )
                    axd[arm] = ax
                    phd[arm] = "—"
                    Ed[arm] = None
                    ins[arm] = inside
                    reasons[arm] = why
                frames.append(
                    FrameHybrid(
                        extend=ext,
                        body=bod,
                        axis=axd,
                        phase=phd,
                        E=Ed,
                        wrist_in_torso=ins,
                        wrist_visible=vis,
                        body_reason=reasons,
                        body_zone=zones,
                        body_confirmed=conf,
                        gait=gait_f,
                        gait_peak=gait_pk,
                        torso_motion=motion,
                    )
                )
                slots.append(slot)
                total_slots += 1
                if progress and total_slots % 10 == 0:
                    progress(total_slots, total_slots + 1)

        clip_cache.close()
        if not slots:
            raise FileNotFoundError(
                f"Ningún JPEG en chunk_*/frames/ con poses_full.npy bajo {session_dir}"
            )
        finalize_body_confirmation(frames, timeline_fps)
        if progress:
            progress(len(slots), len(slots))

        return cls(
            session_dir=session_dir,
            slots=slots,
            frames=frames,
            chunk_pose_count=chunk_pose_count,
            fps=fps_default,
            aspect=aspect,
            fsm_by_chunk=fsm_by_chunk,
            poses_by_chunk=poses_by_chunk,
            n_frames=len(slots),
            inference_imgsz=imgsz,
            timeline_fps=float(timeline_fps),
            pose_policy=pose_policy,
        )

    def pose_at(self, display_i: int) -> np.ndarray | None:
        if display_i < 0 or display_i >= len(self.slots):
            return None
        return self.slots[display_i].overlay_pose

    def coord_mode_at(self, display_i: int) -> str:
        if display_i < 0 or display_i >= len(self.slots):
            return "video"
        return self.slots[display_i].coord_mode

    def read_bgr(self, display_i: int) -> np.ndarray | None:
        if display_i < 0 or display_i >= len(self.slots):
            return None
        return cv2.imread(str(self.slots[display_i].jpg))