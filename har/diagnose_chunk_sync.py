#!/usr/bin/env python3
"""
Comprueba alineación JPEG ↔ clip_buffer ↔ índices de pose en una sesión Kanvis.

  cd har && .venv/bin/python3 diagnose_chunk_sync.py /ruta/carpeta_sesion/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hybrid_chunk_loader import (
    jpeg_video_frame_index,
    pose_global_sequence_id,
    resolve_session_root,
    _read_chunk_meta,
    discover_chunk_dirs,
)


def _load_manifest(chunk_dir: Path) -> tuple[list[dict], float]:
    p = chunk_dir / "frames_meta.json"
    if not p.is_file():
        return [], 12.0
    data = json.loads(p.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return data, 12.0
    fps = float(data.get("export_fps") or data.get("process_fps") or 12.0)
    return list(data.get("frames") or []), fps


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnóstico JPEG vs poses_full vs vídeo")
    parser.add_argument("session", type=Path)
    args = parser.parse_args()
    session = resolve_session_root(args.session.expanduser().resolve())
    video = session / "clip_buffer.mp4"
    cap = cv2.VideoCapture(str(video)) if video.is_file() else None
    n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap else 0

    print(f"Sesión: {session}\nVídeo: {video.name if video.is_file() else '—'}  ({n_vid} frames)\n")

    for chunk_dir in discover_chunk_dirs(session):
        meta = _read_chunk_meta(chunk_dir)
        manifest, exp_fps = _load_manifest(chunk_dir)
        if not manifest:
            print(f"{chunk_dir.name}: sin frames_meta")
            continue
        poses_path = chunk_dir / "poses_full.npy"
        n_pose = 0
        if poses_path.is_file():
            n_pose = int(np.load(poses_path, mmap_mode="r").shape[0])
        desfase = 0
        mses: list[float] = []
        for fr in manifest:
            si = int(fr.get("source_index", 0))
            jvi = jpeg_video_frame_index(meta, fr, video_fps=exp_fps)
            pgi = pose_global_sequence_id(meta, int(si))
            if jvi != pgi:
                desfase += 1
            jpg = chunk_dir / "frames" / str(fr.get("file", ""))
            if cap and jpg.is_file() and 0 <= jvi < n_vid:
                cap.set(cv2.CAP_PROP_POS_FRAMES, jvi)
                ok, vf = cap.read()
                bgr = cv2.imread(str(jpg))
                if ok and bgr is not None and bgr.shape == vf.shape:
                    mses.append(
                        float(np.mean((vf.astype(np.float32) - bgr.astype(np.float32)) ** 2))
                    )
        mse_med = float(np.median(mses)) if mses else float("nan")
        print(
            f"{chunk_dir.name}:  JPEGs={len(manifest)}  poses_full={n_pose}  "
            f"DESFASE jpg↔seq: {desfase}/{len(manifest)}  "
            f"MSE mediana JPEG vs vídeo[f]: {mse_med:.1f}"
        )
        if desfase:
            print(
                "  → El JPEG apunta al frame de vídeo jpg→f*, pero poses_full[source_index] "
                "sigue el eje sparse pose→seq*. Usar poses_full del chunk (letterbox), no merged/playback."
            )
    if cap:
        cap.release()


if __name__ == "__main__":
    main()