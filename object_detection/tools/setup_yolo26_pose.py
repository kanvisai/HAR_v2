#!/usr/bin/env python3
"""Una vez: descarga yolo26s-pose.pt y genera ONNX + TensorRT en model_weights/."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.io.yolo_weights import ensure_yolo_pose_assets


def main() -> int:
    p = argparse.ArgumentParser(description="Setup YOLO26s-pose weights (pt→onnx→engine)")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    dev: str | int = int(args.device) if str(args.device).isdigit() else args.device
    paths = ensure_yolo_pose_assets(
        imgsz=args.imgsz,
        device=dev,
        force=args.force,
    )
    for k, v in paths.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())