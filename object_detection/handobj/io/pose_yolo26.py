"""YOLO26s-pose on-demand for mp4-only clips (testset / zero-shot)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Callable

import numpy as np

_OBJ = Path(__file__).resolve().parents[2]
_HAR = _OBJ.parent / "har"
if str(_HAR) not in sys.path:
    sys.path.insert(0, str(_HAR))

from handobj.io.yolo_weights import (  # noqa: E402
    YOLO_ENGINE,
    YOLO_PT,
    weights_paths,
)
from pose_video_infer import infer_poses_from_video  # noqa: E402


def _pose_cfg(cfg: dict | None) -> dict:
    base = dict((cfg or {}).get("pose_infer") or {})
    if os.environ.get("YOLO_POSE_MODEL", "").strip():
        base.setdefault("model_pt", os.environ["YOLO_POSE_MODEL"].strip())
    if os.environ.get("YOLO_POSE_ENGINE", "").strip():
        base.setdefault("model_engine", os.environ["YOLO_POSE_ENGINE"].strip())
    if os.environ.get("HANDOBJ_POSE_CACHE_DIR", "").strip():
        base.setdefault("cache_dir", os.environ["HANDOBJ_POSE_CACHE_DIR"].strip())
    return base


def resolve_yolo_pt_path(pose_cfg: dict | None = None) -> Path:
    pc = _pose_cfg(pose_cfg)
    pt = str(pc.get("model_pt") or "").strip()
    if pt:
        p = Path(pt).expanduser()
        if p.is_file():
            return p.resolve()
    env = os.environ.get("YOLO_POSE_MODEL", "").strip()
    if env and Path(env).is_file():
        return Path(env).expanduser().resolve()
    pt, _, _ = weights_paths()
    if pt.is_file():
        return pt.resolve()
    return YOLO_PT.resolve()


def resolve_yolo_model_path(pose_cfg: dict | None = None) -> Path:
    pc = _pose_cfg(pose_cfg)
    eng = str(pc.get("model_engine") or "").strip()
    if eng:
        p = Path(eng).expanduser()
        if p.is_file():
            return p.resolve()
    pt_p = resolve_yolo_pt_path(pc)
    auto = str(pc.get("engine_auto_path") or "").strip()
    default_eng = Path(auto) if auto else YOLO_ENGINE
    if default_eng.is_file():
        return default_eng.resolve()
    pt_dir_eng = pt_p.with_suffix(".engine")
    if pt_dir_eng.is_file():
        return pt_dir_eng.resolve()
    if YOLO_ENGINE.is_file():
        return YOLO_ENGINE.resolve()
    return pt_p


def yolo_n_persons_path_for_video(
    video_path: Path, pose_cfg: dict | None = None
) -> Path:
    video_path = video_path.expanduser().resolve()
    pc = _pose_cfg(pose_cfg)
    cache_dir = str(pc.get("cache_dir") or "").strip()
    if cache_dir:
        base = Path(cache_dir).expanduser() / video_path.stem
    else:
        base = video_path.parent / video_path.stem
    return base.with_name(f"{video_path.stem}_yolo_n_persons.npy")


def cache_paths_for_video(video_path: Path, pose_cfg: dict | None = None) -> tuple[Path, Path]:
    video_path = video_path.expanduser().resolve()
    pc = _pose_cfg(pose_cfg)
    cache_dir = str(pc.get("cache_dir") or "").strip()
    if cache_dir:
        base = Path(cache_dir).expanduser() / video_path.stem
    else:
        base = video_path.parent / video_path.stem
    return base.with_name(f"{video_path.stem}_poses_full.npy"), base.with_name(
        f"{video_path.stem}_pose_yolo_meta.json"
    )


def export_tensorrt_engine(
    pt_path: Path,
    *,
    imgsz: int = 640,
    device: str | int = 0,
    half: bool = True,
    pose_cfg: dict | None = None,
) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics required: cd har && .venv/bin/pip install ultralytics"
        ) from exc
    pt_path = Path(pt_path).expanduser().resolve()
    if not pt_path.is_file():
        raise FileNotFoundError(pt_path)
    pc = _pose_cfg(pose_cfg)
    eng_out = Path(
        str(pc.get("engine_auto_path") or "").strip() or pt_path.with_suffix(".engine")
    )
    if eng_out.is_file():
        return eng_out.resolve()
    model = YOLO(str(pt_path))
    exported = model.export(
        format="engine",
        imgsz=int(imgsz),
        device=device,
        half=bool(half),
    )
    return Path(exported).resolve()


def ensure_poses_for_mp4(
    video_path: Path,
    *,
    pose_cfg: dict | None = None,
    force: bool = False,
    log: Callable[[str], None] | None = None,
) -> Path:
    """
    Crea o reutiliza poses_full-compatible npy junto al mp4 (o cache_dir).
    """
    pc = _pose_cfg(pose_cfg)
    if not bool(pc.get("enabled", True)):
        raise FileNotFoundError(
            f"No poses for {video_path.name}; pose_infer.enabled is false"
        )
    video_path = video_path.expanduser().resolve()
    npy_path, meta_path = cache_paths_for_video(video_path, pc)
    n_persons_path = yolo_n_persons_path_for_video(video_path, pc)
    npy_path.parent.mkdir(parents=True, exist_ok=True)
    model_path = resolve_yolo_model_path(pc)
    if npy_path.is_file() and n_persons_path.is_file() and not force:
        return npy_path
    if npy_path.is_file() and not n_persons_path.is_file():
        force = True

    if log:
        log(f"  YOLO pose infer: {video_path.name} → {npy_path.name}")
    imgsz = int(pc.get("imgsz", 640))
    device = pc.get("device")
    poses, fps, aspect, n_persons = infer_poses_from_video(
        video_path,
        model_path,
        imgsz=imgsz,
        device=device,
    )
    np.save(npy_path, poses.astype(np.float64))
    np.save(n_persons_path, n_persons.astype(np.int32))
    meta = {
        "video": str(video_path),
        "poses_npy": str(npy_path),
        "model": str(model_path),
        "fps": fps,
        "aspect": aspect,
        "shape": list(poses.shape),
        "imgsz": imgsz,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return npy_path


def yolo_pose_available(pose_cfg: dict | None = None) -> tuple[bool, str]:
    pc = _pose_cfg(pose_cfg)
    if not bool(pc.get("enabled", True)):
        return True, "pose_infer disabled (expects npy on disk)"
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        return False, "ultralytics not installed in HAR venv"
    model = resolve_yolo_model_path(pc)
    if not model.is_file():
        return False, f"YOLO model not found: {model}"
    return True, str(model)