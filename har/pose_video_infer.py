"""Inferencia YOLO26s-pose sobre un mp4 → (T, 8, 3) compatible con Kanvis/HAR."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

# COCO 5–12 → 8 keypoints Kanvis (hombros…caderas)
COCO_KANVIS = (5, 6, 7, 8, 9, 10, 11, 12)
MIN_KP_CONF = 0.5

DEFAULT_YOLO26S_POSE = Path(
    "/home/debian/dev/Proyectos/kanvis-triton-pose/model/weights/yolo26s-pose.pt"
)


def _count_persons(result) -> int:
    """Detecciones con bbox (pose model)."""
    if result.boxes is None:
        return 0
    return int(len(result.boxes))


def _pick_person(result) -> int | None:
    """Mayor área de bbox entre detecciones con keypoints."""
    if result.boxes is None or len(result.boxes) == 0:
        return None
    if result.keypoints is None:
        return None
    areas = []
    for box in result.boxes.xyxy.cpu().numpy():
        x0, y0, x1, y1 = box
        areas.append(max(0.0, (x1 - x0) * (y1 - y0)))
    if not areas:
        return None
    return int(np.argmax(areas))


def _frame_to_pose(result, person_i: int, width: int, height: int) -> np.ndarray:
    """Fila (8, 3): xy normalizadas 0–1, conf."""
    row = np.full((8, 3), np.nan, dtype=np.float64)
    if person_i is None:
        return row
    kps = result.keypoints
    if kps is None or kps.xy is None or len(kps.xy) <= person_i:
        return row
    xy = kps.xy[person_i].cpu().numpy()
    conf = None
    if kps.conf is not None and len(kps.conf) > person_i:
        conf = kps.conf[person_i].cpu().numpy()
    for out_j, coco_j in enumerate(COCO_KANVIS):
        if coco_j >= len(xy):
            continue
        x, y = float(xy[coco_j, 0]), float(xy[coco_j, 1])
        c = float(conf[coco_j]) if conf is not None and np.isfinite(conf[coco_j]) else 1.0
        if c < MIN_KP_CONF or not (np.isfinite(x) and np.isfinite(y)):
            continue
        row[out_j, 0] = x / max(width, 1)
        row[out_j, 1] = y / max(height, 1)
        row[out_j, 2] = c
    return row


def infer_poses_from_video(
    video: Path,
    model_path: Path,
    *,
    imgsz: int = 640,
    device: str | int | None = None,
    max_frames: int | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> tuple[np.ndarray, float, float, np.ndarray]:
    """
    Devuelve ``poses`` (T, 8, 3), ``fps``, ``aspect`` y ``n_persons`` (T,) int por frame.
    """
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Instala ultralytics en el venv:  cd har && .venv/bin/pip install ultralytics"
        ) from exc

    if not video.is_file():
        raise FileNotFoundError(video)
    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"No se abre: {video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 12.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    aspect = width / max(height, 1)

    model = YOLO(str(model_path))
    predict_kw = {"imgsz": imgsz, "verbose": False, "stream": False}
    if device is not None:
        predict_kw["device"] = device

    frames: list[np.ndarray] = []
    person_counts: list[int] = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if max_frames is not None and index >= max_frames:
            break
        results = model.predict(frame, **predict_kw)
        r0 = results[0]
        person_counts.append(_count_persons(r0))
        pose = _frame_to_pose(r0, _pick_person(r0), width, height)
        frames.append(pose)
        index += 1
        if progress is not None:
            denom = total if total > 0 else index
            progress(index, denom)
    cap.release()

    if not frames:
        raise RuntimeError(f"Sin frames leídos de {video}")

    poses = np.stack(frames, axis=0).astype(np.float64)
    n_persons = np.asarray(person_counts, dtype=np.int32)
    return poses, fps, aspect, n_persons