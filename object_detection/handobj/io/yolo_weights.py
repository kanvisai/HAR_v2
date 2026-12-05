"""Download yolo26s-pose.pt once and build ONNX + TensorRT engine under object_detection/model_weights/."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Callable

OBJ_DET_ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = OBJ_DET_ROOT / "model_weights"
YOLO_PT = WEIGHTS_DIR / "yolo26s-pose.pt"
YOLO_ONNX = WEIGHTS_DIR / "yolo26s-pose.onnx"
YOLO_ENGINE = WEIGHTS_DIR / "yolo26s-pose.engine"
ULTRALYTICS_NAME = "yolo26s-pose.pt"


def weights_paths() -> tuple[Path, Path, Path]:
    return YOLO_PT, YOLO_ONNX, YOLO_ENGINE


def _log_default(msg: str, log: Callable[[str], None] | None) -> None:
    if log:
        log(msg)
    else:
        print(msg, flush=True)


def _move_export_output(exported: str | Path, dest: Path) -> Path:
    src = Path(exported).resolve()
    dest = dest.resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src == dest:
        return dest
    if dest.is_file():
        dest.unlink()
    shutil.move(str(src), str(dest))
    return dest


def download_yolo_pt(
    dest: Path = YOLO_PT,
    *,
    log: Callable[[str], None] | None = None,
) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics required: cd har && .venv/bin/pip install -U ultralytics"
        ) from exc
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        _log_default(f"  weights OK: {dest}", log)
        return dest.resolve()
    _log_default(f"  Downloading {ULTRALYTICS_NAME} → {dest}", log)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    cwd = os.getcwd()
    try:
        os.chdir(WEIGHTS_DIR)
        model = YOLO(ULTRALYTICS_NAME)
        candidate = WEIGHTS_DIR / ULTRALYTICS_NAME
        if not candidate.is_file():
            ckpt = getattr(model, "ckpt_path", None) or getattr(model, "model", None)
            if ckpt is not None and Path(str(ckpt)).is_file():
                candidate = Path(str(ckpt))
            else:
                raise RuntimeError(
                    f"ultralytics did not place {ULTRALYTICS_NAME} in {WEIGHTS_DIR}"
                )
        if candidate.resolve() != dest.resolve():
            shutil.copy2(candidate, dest)
    finally:
        os.chdir(cwd)
    if not dest.is_file():
        raise FileNotFoundError(f"download failed: {dest}")
    return dest.resolve()


def export_onnx(
    pt_path: Path,
    onnx_path: Path = YOLO_ONNX,
    *,
    imgsz: int = 640,
    log: Callable[[str], None] | None = None,
) -> Path:
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics required") from exc
    if onnx_path.is_file() and onnx_path.stat().st_size > 100_000:
        _log_default(f"  ONNX OK: {onnx_path}", log)
        return onnx_path.resolve()
    _log_default(f"  Export ONNX {pt_path.name} → {onnx_path.name}", log)
    model = YOLO(str(pt_path))
    out = model.export(format="onnx", imgsz=int(imgsz), simplify=True)
    return _move_export_output(out, onnx_path)


def export_engine(
    pt_path: Path,
    engine_path: Path = YOLO_ENGINE,
    *,
    imgsz: int = 640,
    device: str | int = 0,
    half: bool = True,
    log: Callable[[str], None] | None = None,
) -> Path:
    """TensorRT export must use the .pt checkpoint (ultralytics no exporta engine desde .onnx)."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError("ultralytics required") from exc
    if engine_path.is_file() and engine_path.stat().st_size > 1_000_000:
        _log_default(f"  TensorRT engine OK: {engine_path}", log)
        return engine_path.resolve()
    _log_default(
        f"  Export TensorRT engine from {pt_path.name} (varios min, GPU {device})…",
        log,
    )
    model = YOLO(str(pt_path))
    out = model.export(
        format="engine",
        imgsz=int(imgsz),
        device=device,
        half=bool(half),
    )
    return _move_export_output(out, engine_path)


def ensure_yolo_pose_assets(
    *,
    imgsz: int = 640,
    device: str | int = 0,
    half: bool = True,
    force: bool = False,
    log: Callable[[str], None] | None = None,
) -> dict[str, str]:
    """Una sola vez: .pt → .onnx (artefacto) y .pt → .engine (inferencia) en model_weights/."""
    pt, onnx, eng = weights_paths()
    if force:
        for p in (eng, onnx):
            if p.is_file():
                p.unlink()
    _log_default(f"YOLO26 pose weights dir: {WEIGHTS_DIR}", log)
    download_yolo_pt(pt, log=log)
    export_onnx(pt, onnx, imgsz=imgsz, log=log)
    export_engine(pt, eng, imgsz=imgsz, device=device, half=half, log=log)
    return {
        "model_pt": str(pt),
        "model_onnx": str(onnx),
        "model_engine": str(eng),
    }