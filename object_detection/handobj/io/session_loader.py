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
    jpeg_video_frame_index,
    pose_global_sequence_id,
)
from kanvis_sync import _inference_imgsz  # noqa: E402
from handobj.io.chunk_resolve import (  # noqa: E402
    discover_chunk_paths,
    is_span_chunk_id,
    logical_chunk_id_from_dirname,
    read_materialized_source_marker,
)
from handobj.io.pose_coords import (  # noqa: E402
    choose_manifest_pose_index,
    c1_norm_suspect_wrong_space,
    c1_shoulder_norm,
    manifest_pose_row_to_kpts,
    pose_projection_debug_line,
    pose_space_from_meta_detailed,
)
from handobj.io.pose_frame_link import (  # noqa: E402
    link_jpeg_size,
    link_keypoints_px_to_kpts,
    link_pose_row_index,
    link_pose_usable,
    link_prep_size,
    load_pose_frame_link_by_file,
)
from handobj.io.pose_frame_overlay import (  # noqa: E402
    load_pose_frame_overlay_by_file,
    overlay_pose_usable,
)


def _chunk_storage_name(chunk_dir: Path) -> str:
    """Nombre en MinIO o carpeta real (p. ej. chunk_001_fixed)."""
    marked = read_materialized_source_marker(chunk_dir)
    if marked:
        return marked.strip()
    return chunk_dir.name


LS, RS, LE, RE, LW, RW, LH, RH = range(8)


@dataclass
class FrameItem:
    session_id: str
    chunk_id: str
    frame_idx_global: int
    ts_ms: float
    image_path: Path
    kpts: np.ndarray | None  # (8, 3) xy + pose conf (NaN xy if missing)
    person_bbox: tuple[int, int, int, int] | None
    pose_index: int = 0
    order_in_chunk: int = 0
    video_frame_index: int = 0
    yolo_person_count: int | None = None  # solo si poses vienen de YOLO26
    pose_debug: str = ""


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
    """Rutas resueltas; ``chunk_NNN_fixed`` sustituye a ``chunk_NNN`` si existe."""
    return discover_chunk_paths(session_dir)


def _user_sort_key(name: str) -> int:
    m = re.search(r"(\d+)$", name)
    return int(m.group(1)) if m else 0


def discover_user_track_dirs(clip_dir: Path) -> list[Path]:
    return sorted(
        [
            p
            for p in clip_dir.iterdir()
            if p.is_dir() and p.name.startswith("user_")
            and (p / "poses_full.npy").is_file()
        ],
        key=lambda p: _user_sort_key(p.name),
    )


def is_triton_clip_dir(path: Path) -> bool:
    """Triton/datos_limpios: clip.mp4 + user_N/poses_full.npy (+ pose_bundle, meta)."""
    if not path.is_dir():
        return False
    has_video = (path / "clip.mp4").is_file() or (path / "clip_buffer.mp4").is_file()
    return has_video and bool(discover_user_track_dirs(path))


def _resolve_clip_video(clip_dir: Path) -> Path:
    meta = _read_json(clip_dir / "meta.json")
    if isinstance(meta, dict):
        name = meta.get("clip_video") or meta.get("clip_filename")
        if name:
            candidate = clip_dir / str(name)
            if candidate.is_file():
                return candidate
    for name in ("clip.mp4", "clip_buffer.mp4"):
        candidate = clip_dir / name
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(f"No clip.mp4 / clip_buffer.mp4 in {clip_dir}")


def _resolve_user_dir(clip_dir: Path, user_id: str | None) -> Path:
    users = discover_user_track_dirs(clip_dir)
    if not users:
        raise FileNotFoundError(f"No user_*/poses_full.npy under {clip_dir}")
    if user_id is None:
        return users[0]
    name = user_id if user_id.startswith("user_") else f"user_{user_id}"
    for candidate in (clip_dir / name, clip_dir / user_id):
        if candidate.is_dir() and (candidate / "poses_full.npy").is_file():
            return candidate
    raise FileNotFoundError(f"Track {user_id!r} not found under {clip_dir}")


def _load_valid_mask(user_dir: Path, n_poses: int) -> np.ndarray | None:
    for fname in ("valid_mask.npy", "valid_maskk.npy", "merged_valid_mask.npy"):
        p = user_dir / fname
        if not p.is_file():
            continue
        raw = np.load(p)
        if raw.ndim == 2:
            raw = raw.all(axis=1)
        mask = np.asarray(raw, dtype=bool).reshape(-1)
        if len(mask) >= n_poses:
            return mask[:n_poses]
        out = np.zeros(n_poses, dtype=bool)
        out[: len(mask)] = mask
        return out
    return None


def subsample_video_frame_indices(
    n_frames: int,
    video_fps: float,
    *,
    sample_fps: float | None,
) -> list[int]:
    """~sample_fps frames per second along [0, n_frames)."""
    if n_frames <= 0:
        return []
    if sample_fps is None or sample_fps <= 0 or sample_fps >= video_fps:
        return list(range(n_frames))
    stride = max(1, int(round(video_fps / sample_fps)))
    return list(range(0, n_frames, stride))


def _video_fps_from_meta(clip_dir: Path, cap: cv2.VideoCapture) -> float:
    meta = _read_json(clip_dir / "meta.json")
    if isinstance(meta, dict) and meta.get("fps") is not None:
        try:
            return float(meta["fps"])
        except (TypeError, ValueError):
            pass
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    return fps if fps > 1e-3 else 12.0


def load_clip_poses_video(
    video_path: Path,
    poses_path: Path,
    *,
    valid_mask: np.ndarray | None = None,
    session_id: str | None = None,
    chunk_id: str = "video",
    imgsz: int = 640,
    video_space: bool = True,
    video_sample_fps: float | None = 6.0,
) -> SessionClip:
    """Vídeo ↔ poses_full; opcionalmente subsamplea a ~video_sample_fps Hz."""
    video_path = video_path.expanduser().resolve()
    poses_path = poses_path.expanduser().resolve()
    parent = video_path.parent
    poses, kp_conf = load_poses_array(poses_path)
    yolo_n_persons: np.ndarray | None = None
    sidecar = video_path.parent / f"{video_path.stem}_yolo_n_persons.npy"
    if not sidecar.is_file():
        sidecar = poses_path.parent / f"{video_path.stem}_yolo_n_persons.npy"
    if sidecar.is_file():
        yolo_n_persons = np.load(sidecar)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open {video_path}")
    fps = _video_fps_from_meta(parent, cap)
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or len(poses)
    T = min(n_vid, len(poses))
    if valid_mask is not None and len(valid_mask) < T:
        valid_mask = None
    indices = subsample_video_frame_indices(T, fps, sample_fps=video_sample_fps)
    frames_out: list[FrameItem] = []
    sid = session_id or parent.name
    for i in indices:
        if valid_mask is not None and not bool(valid_mask[i]):
            continue
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        conf_row = None if kp_conf is None else kp_conf[i]
        pspace = SPACE_VIDEO if video_space else SPACE_LEGACY
        kpts = pose_row_to_kpts(
            poses[i],
            w,
            h,
            pose_space=pspace,
            video_space=video_space,
            chunk_meta={},
            frames_meta_root=None,
            imgsz=imgsz,
            conf_row=conf_row,
        )
        bbox = person_bbox_from_kpts(kpts, w, h)
        ypc: int | None = None
        if yolo_n_persons is not None and i < len(yolo_n_persons):
            ypc = int(yolo_n_persons[i])
        frames_out.append(
            FrameItem(
                session_id=sid,
                chunk_id=chunk_id,
                frame_idx_global=len(frames_out),
                ts_ms=i * 1000.0 / fps,
                image_path=video_path,
                kpts=kpts,
                person_bbox=bbox,
                pose_index=i,
                video_frame_index=i,
                yolo_person_count=ypc,
            )
        )
    cap.release()
    for j, fr in enumerate(frames_out):
        fr.frame_idx_global = j
    if not frames_out:
        raise RuntimeError(
            f"No frames with valid pose for {video_path.name} "
            f"(poses {len(poses)}, mask skipped all?)"
        )
    timeline_fps = (
        float(video_sample_fps)
        if video_sample_fps and video_sample_fps > 0 and video_sample_fps < fps
        else fps
    )
    return SessionClip(
        session_id=sid,
        session_dir=parent,
        frames=frames_out,
        export_fps=timeline_fps,
        dense_poses_by_chunk={chunk_id: poses[:T]},
    )


def load_triton_clip(
    clip_dir: Path,
    *,
    user_id: str | None = None,
    video_sample_fps: float | None = 6.0,
) -> SessionClip:
    """Dataset Triton: clip.mp4 + user_X/poses_full.npy."""
    clip_dir = clip_dir.expanduser().resolve()
    if not is_triton_clip_dir(clip_dir):
        raise FileNotFoundError(
            f"Not a Triton clip folder (need clip.mp4 + user_*/poses_full.npy): {clip_dir}"
        )
    user_dir = _resolve_user_dir(clip_dir, user_id)
    video = _resolve_clip_video(clip_dir)
    poses_path = user_dir / "poses_full.npy"
    poses, _ = load_poses_array(poses_path)
    mask = _load_valid_mask(user_dir, len(poses))
    imgsz = _inference_imgsz(clip_dir)
    chunk_id = user_dir.name
    return load_clip_poses_video(
        video,
        poses_path,
        valid_mask=mask,
        session_id=clip_dir.name,
        chunk_id=chunk_id,
        imgsz=imgsz,
        video_space=True,
        video_sample_fps=video_sample_fps,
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


def _jpeg_name_key(name: str) -> tuple:
    nums = tuple(int(part) for part in re.findall(r"\d+", Path(name).stem))
    return (nums, name)


def _entries_in_folder_order(chunk_dir: Path, manifest: list[dict]) -> list[dict]:
    """JPEG de ``frames/`` en orden de nombre, con la ficha del manifest de ese archivo.

    El ``order`` del manifest no manda: en un solape el primer archivo es la
    mitad del chunk anterior y un ``order`` más bajo puede ser el último frame
    del chunk previo.
    """
    by_file: dict[str, dict] = {}
    for entry in manifest:
        fname = entry.get("file")
        if not fname:
            continue
        by_file.setdefault(Path(str(fname)).name, entry)
    frames_dir = chunk_dir / "frames"
    names: list[str] = []
    if frames_dir.is_dir():
        names = sorted(
            (
                p.name
                for p in frames_dir.iterdir()
                if p.is_file() and p.suffix.lower() == ".jpg"
            ),
            key=_jpeg_name_key,
        )
    if not names:
        names = sorted(by_file, key=_jpeg_name_key)
    entries: list[dict] = []
    for i, name in enumerate(names):
        src = by_file.get(name)
        if src is None:
            nums = _jpeg_name_key(name)[0]
            idx = nums[-1] if nums else i
            entries.append(
                {"file": name, "order": i, "source_index": idx, "folder_index": i}
            )
            continue
        row = dict(src)
        row["file"] = name
        row["folder_index"] = i
        entries.append(row)
    return entries


def _overlap_pose_stride(entries: list[dict], n_poses: int) -> int:
    """Paso de fila de pose por cada JPEG del solape.

    El ``poses_full.npy`` del solape empieza en el primer JPEG, pero va más
    rápido que las fotos (p. ej. 12 Hz frente a 3 fps: ``source_index`` 0, 4, 8…).
    Usar el número de archivo deja el esqueleto atrás y lo mete en filas vacías.
    El salto se lee del ``source_index``; no se usa su origen si apunta a la
    mitad del array (índice del chunk padre).
    """
    if n_poses <= 1 or len(entries) <= 1:
        return 1
    indices: list[int] = []
    for entry in entries:
        raw = entry.get("source_index")
        if raw is None:
            return 1
        indices.append(int(raw))
    deltas = [b - a for a, b in zip(indices, indices[1:])]
    if not deltas or any(delta < 1 for delta in deltas):
        return 1
    step = deltas[0]
    if any(delta != step for delta in deltas):
        return 1
    if (len(entries) - 1) * step >= n_poses:
        return 1
    return step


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


def load_session(
    session_dir: Path,
    *,
    only_chunk: str | None = None,
    user_id: str | None = None,
    video_sample_fps: float | None = 6.0,
    strip_pose_low_conf: bool = True,
    respect_valid_mask: bool = True,
    pose_order_fallback_if_si_empty: bool = False,
) -> SessionClip:
    session_dir = session_dir.expanduser().resolve()
    session_id = session_dir.name
    chunks = discover_chunks(session_dir)
    if only_chunk:
        chunks = [
            c
            for c in chunks
            if (logical_chunk_id_from_dirname(c.name) or c.name) == only_chunk
        ]
    if not chunks:
        if is_triton_clip_dir(session_dir):
            return load_triton_clip(
                session_dir,
                user_id=user_id,
                video_sample_fps=video_sample_fps,
            )
        raise FileNotFoundError(
            f"No chunk_* and no Triton clip (clip.mp4 + user_*/poses_full.npy) in {session_dir}"
        )

    frames_out: list[FrameItem] = []
    dense_by_chunk: dict[str, np.ndarray] = {}
    export_fps = 3.0
    global_i = 0
    seen_keys: set[tuple[str, str]] = set()
    imgsz = _inference_imgsz(session_dir)

    for chunk_dir in chunks:
        logical_cid = logical_chunk_id_from_dirname(chunk_dir.name) or chunk_dir.name
        poses_path = chunk_dir / "poses_full.npy"
        if not poses_path.is_file():
            continue
        poses, chunk_conf = load_poses_array(
            poses_path,
            min_conf=0.5 if strip_pose_low_conf else None,
        )
        dense_by_chunk[logical_cid] = poses
        manifest, fps, fm_root = _load_manifest(chunk_dir)
        export_fps = fps
        chunk_meta = _read_json(chunk_dir / "meta.json")
        if not isinstance(chunk_meta, dict):
            chunk_meta = {}
        dense = _chunk_dense(chunk_meta, fm_root if isinstance(fm_root, dict) else None)
        fm_dict = fm_root if isinstance(fm_root, dict) else None
        storage_name = _chunk_storage_name(chunk_dir)
        pose_space, pose_space_explicit = pose_space_from_meta_detailed(
            chunk_meta, fm_dict, chunk_dir_name=storage_name
        )
        video_fps = float((fm_root or {}).get("video_fps") or 12.0)
        chunk_valid: np.ndarray | None = None
        vm_path = chunk_dir / "valid_mask.npy"
        if vm_path.is_file():
            chunk_valid = np.load(vm_path)
        _ov_header, overlay_by_file = load_pose_frame_overlay_by_file(
            chunk_dir, chunk_meta
        )
        link_header, link_by_file = load_pose_frame_link_by_file(
            chunk_dir, chunk_meta
        )
        link_rule = str(link_header.get("projection_rule_id") or "")
        link_prep = link_prep_size(link_header)

        ordered_entries = _entries_in_folder_order(chunk_dir, manifest)
        span = is_span_chunk_id(logical_cid)
        pose_stride = _overlap_pose_stride(ordered_entries, len(poses)) if span else 1
        use_pose_frame_link = bool(link_by_file)
        for entry in ordered_entries:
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
            link_row = link_by_file.get(str(fname))
            link_size = link_jpeg_size(link_row)
            if link_size is not None:
                w, h = link_size
            blank_kpts = np.full((8, 3), np.nan, dtype=np.float64)
            link_i = link_pose_row_index(link_row)
            if use_pose_frame_link:
                if link_row is None or link_i is None:
                    pi = 0
                    manifest_si = 0
                    row_note = "pose_frame_link missing entry"
                    kpts = blank_kpts.copy()
                    pose_source = "pose_frame_link"
                    projection = "missing"
                    row_si = poses[pi]
                else:
                    pi = int(np.clip(link_i, 0, len(poses) - 1))
                    manifest_si = pi
                    row_note = f"pose_frame_link row={link_i}"
                    if link_rule:
                        row_note = f"{row_note} {link_rule}"
                    conf_row = (
                        chunk_conf[pi]
                        if chunk_conf is not None and 0 <= pi < len(chunk_conf)
                        else None
                    )
                    kpts_px = link_keypoints_px_to_kpts(link_row)
                    if kpts_px is not None:
                        kpts = kpts_px
                        pose_source = "pose_frame_link"
                        projection = "keypoints_px"
                        conf_row = None
                        row_si = poses[pi]
                    else:
                        row_si = poses[pi]
                        kpts, pose_source, projection = manifest_pose_row_to_kpts(
                            row_si,
                            w,
                            h,
                            pose_space=pose_space,
                            pose_space_explicit=pose_space_explicit,
                            chunk_meta=chunk_meta,
                            frames_meta_root=fm_dict,
                            imgsz=imgsz,
                            conf_row=conf_row,
                            chunk_dir_name=storage_name,
                            projection_rule_id=link_rule,
                            prep_wh=link_prep,
                        )
            else:
                if span:
                    folder_i = int(entry.get("folder_index", 0))
                    pi = folder_i * pose_stride
                    if pi >= len(poses):
                        pi = len(poses) - 1
                    if pi < 0:
                        pi = 0
                    manifest_si = pi
                    row_note = f"overlap poses_full[jpeg*{pose_stride}]"
                else:
                    pi, manifest_si, row_note = choose_manifest_pose_index(
                        entry,
                        poses,
                        allow_order_fallback=pose_order_fallback_if_si_empty,
                    )
                conf_row = (
                    chunk_conf[pi]
                    if chunk_conf is not None and 0 <= pi < len(chunk_conf)
                    else None
                )
                row_si = poses[pi]
                kpts, pose_source, projection = manifest_pose_row_to_kpts(
                    row_si,
                    w,
                    h,
                    pose_space=pose_space,
                    pose_space_explicit=pose_space_explicit,
                    chunk_meta=chunk_meta,
                    frames_meta_root=fm_dict,
                    imgsz=imgsz,
                    conf_row=conf_row,
                    chunk_dir_name=storage_name,
                    projection_rule_id=link_rule,
                    prep_wh=link_prep,
                )
            vi = jpeg_video_frame_index(chunk_meta, entry, video_fps=video_fps)
            pose_gi = pose_global_sequence_id(chunk_meta, manifest_si)
            coord_mode = projection.replace("manifest_", "").replace("c1_", "")
            if projection == "c1_video":
                coord_mode = "video"
            ls_dbg = c1_shoulder_norm(row_si)
            dbg = pose_projection_debug_line(
                entry=entry,
                pose_space=pose_space,
                jpeg_w=w,
                jpeg_h=h,
                kpts=kpts,
                chunk_dir_name=storage_name,
                pose_source=pose_source,
                coord_mode=coord_mode,
                source_index=manifest_si,
                jpeg_video_i=vi,
                pose_global_i=pose_gi,
                projection=projection,
                shoulder_norm=ls_dbg,
                c1_data_suspect=(
                    c1_norm_suspect_wrong_space(ls_dbg[0], ls_dbg[1])
                    if ls_dbg[0] is not None
                    else False
                ),
                image_file=str(fname or ""),
                pose_row_note=f"row={pi} {row_note}",
            )
            if (
                respect_valid_mask
                and chunk_valid is not None
                and 0 <= pi < len(chunk_valid)
                and not bool(chunk_valid[pi])
                and pose_source == "chunk_npy"
                and projection != "keypoints_px"
            ):
                kpts = np.full((8, 3), np.nan, dtype=np.float64)
            if use_pose_frame_link:
                link_ok = link_pose_usable(link_row)
                if link_ok is False:
                    kpts = np.full((8, 3), np.nan, dtype=np.float64)
                    dbg = f"{dbg} pose_frame_link pose_usable=false"
            elif not span:
                ov_row = overlay_by_file.get(str(fname))
                usable = overlay_pose_usable(ov_row)
                if usable is False:
                    kpts = np.full((8, 3), np.nan, dtype=np.float64)
                    fk = ov_row.get("finite_kp_count") if ov_row else None
                    dbg = f"{dbg} overlay_v1 pose_usable=false finite_kp={fk}"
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
                    chunk_id=logical_cid,
                    frame_idx_global=global_i,
                    ts_ms=ts_ms,
                    image_path=jpg,
                    kpts=kpts,
                    person_bbox=bbox,
                    pose_index=pi,
                    order_in_chunk=int(entry.get("order", 0)),
                    video_frame_index=vi,
                    pose_debug=dbg,
                )
            )
            global_i += 1

    for i, fr in enumerate(frames_out):
        fr.frame_idx_global = i

    return SessionClip(
        session_id=session_id,
        session_dir=session_dir,
        frames=frames_out,
        export_fps=export_fps,
        dense_poses_by_chunk=dense_by_chunk,
    )


def load_video_clip(
    video_path: Path,
    *,
    video_sample_fps: float | None = 6.0,
    config: dict | None = None,
) -> SessionClip:
    """Mp4 + poses (npy, Triton, o YOLO26s on-demand según config pose_infer)."""
    video_path = video_path.expanduser().resolve()
    parent = video_path.parent
    if is_triton_clip_dir(parent):
        return load_triton_clip(parent, user_id=None, video_sample_fps=video_sample_fps)
    poses_path = parent / "poses_full.npy"
    if not poses_path.is_file():
        poses_path = parent / "merged.npy"
    if not poses_path.is_file():
        from handobj.io.pose_yolo26 import cache_paths_for_video, ensure_poses_for_mp4

        cached, _ = cache_paths_for_video(video_path, (config or {}).get("pose_infer"))
        if cached.is_file():
            poses_path = cached
        else:
            stem_npy = parent / f"{video_path.stem}_poses_full.npy"
            if stem_npy.is_file():
                poses_path = stem_npy
    if not poses_path.is_file():
        users = discover_user_track_dirs(parent)
        if users:
            return load_triton_clip(
                parent,
                user_id=users[0].name,
                video_sample_fps=video_sample_fps,
            )
        pose_cfg = (config or {}).get("pose_infer") or {}
        if bool(pose_cfg.get("enabled", True)):
            poses_path = ensure_poses_for_mp4(
                video_path,
                pose_cfg=pose_cfg,
            )
        else:
            raise FileNotFoundError(
                f"No poses for {video_path.name}; set pose_infer.enabled or add poses_full.npy"
            )
    imgsz = _inference_imgsz(parent)
    mask = _load_valid_mask(parent, int(np.load(poses_path, mmap_mode="r").shape[0]))
    return load_clip_poses_video(
        video_path,
        poses_path,
        valid_mask=mask,
        imgsz=imgsz,
        video_space=True,
        video_sample_fps=video_sample_fps,
    )