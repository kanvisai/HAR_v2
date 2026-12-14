#!/usr/bin/env python3
"""Diagnóstico pose↔JPEG para C1 / visor (una carpeta chunk local o materializada)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
_HAR = ROOT.parent / "har"
_FRAMES = ROOT.parent / "har_frames"
for p in (_HAR, _FRAMES):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from handobj.io.chunk_resolve import read_materialized_source_marker  # noqa: E402
from hybrid_arm_signals import pose_pixel_kpts  # noqa: E402
from handobj.io.pose_coords import (  # noqa: E402
    hybrid_pose_kpts_with_fallback,
    kpts_lower_right_glitch,
    pose_space_from_meta_detailed,
)
from hybrid_chunk_loader import (  # noqa: E402
    jpeg_video_frame_index,
    pose_global_sequence_id,
    resolve_overlay_for_frame,
    _ClipVideoCache,
    _chunk_dense_jpeg,
)
from kanvis_sync import _inference_imgsz, _load_playback_poses  # noqa: E402
from pocket_filter.io import load_poses_array  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("chunk_dir", type=Path, help="Ruta a chunk_001 o chunk_001_fixed")
    ap.add_argument("--frame", type=int, default=0, help="order/source_index a inspeccionar")
    args = ap.parse_args()
    chunk_dir = args.chunk_dir.expanduser().resolve()
    session_dir = chunk_dir.parent
    meta = {}
    mp = chunk_dir / "meta.json"
    if mp.is_file():
        meta = json.loads(mp.read_text(encoding="utf-8"))
    fm_path = chunk_dir / "frames_meta.json"
    fm_root = None
    manifest: list[dict] = []
    if fm_path.is_file():
        raw = json.loads(fm_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            fm_root = raw
            manifest = list(raw.get("frames") or [])
        else:
            manifest = list(raw)
    if not manifest:
        print("sin frames_meta / frames vacío", file=sys.stderr)
        return 1
    entry = None
    for e in manifest:
        o = int(e.get("order", e.get("source_index", -1)))
        si = int(e.get("source_index", o))
        if o == args.frame or si == args.frame:
            entry = e
            break
    if entry is None:
        entry = sorted(manifest, key=lambda x: int(x.get("order", 0)))[
            min(args.frame, len(manifest) - 1)
        ]
    fname = entry.get("file")
    jpg = chunk_dir / "frames" / str(fname)
    bgr = cv2.imread(str(jpg))
    if bgr is None:
        print(f"no lee {jpg}", file=sys.stderr)
        return 1
    h, w = bgr.shape[:2]
    poses, _ = load_poses_array(chunk_dir / "poses_full.npy", min_conf=None)
    si = int(entry.get("source_index", entry.get("order", 0)))
    si = int(np.clip(si, 0, len(poses) - 1))
    video_fps = float((fm_root or {}).get("video_fps") or 12.0)
    vi = jpeg_video_frame_index(meta, entry, video_fps=video_fps)
    pose_gi = pose_global_sequence_id(meta, si)
    storage = read_materialized_source_marker(chunk_dir) or chunk_dir.name
    space, explicit = pose_space_from_meta_detailed(
        meta, fm_root, chunk_dir_name=storage
    )
    dense = _chunk_dense_jpeg(meta, fm_root)
    row = poses[si]
    ls = row[0] if len(row) > 0 else np.array([np.nan, np.nan])
    print("=== chunk pose diagnose ===")
    print(f"chunk_dir: {chunk_dir.name}  minio_marker: {storage}")
    print(f"file: {fname}  si={si}  order={entry.get('order')}  clip_f{vi}  seq{pose_gi}")
    print(f"jpeg decode: {w}×{h}")
    print(f"dense_jpeg: {dense}")
    print(f"pose_coordinate_space: {space!r}  meta_explicit={explicit}")
    print(f"meta pose_coordinate_space field: {meta.get('pose_coordinate_space')!r}")
    print(f"frames_source: {(fm_root or {}).get('frames_source')!r}")
    print(f"left shoulder norm (poses_full[{si}]): {ls[:2]}")
    playback, pb_valid = _load_playback_poses(session_dir)
    merged_path = session_dir / "merged.npy"
    merged = np.load(merged_path) if merged_path.is_file() else None
    clip_cache = _ClipVideoCache(session_dir / "clip_buffer.mp4")
    imgsz = _inference_imgsz(session_dir)
    overlay, source, mode = resolve_overlay_for_frame(
        local_pose=poses[si],
        playback=playback,
        pb_valid=pb_valid,
        merged=merged,
        jpeg_video_i=vi,
        pose_global_i=pose_gi,
        dense_jpeg=dense,
        chunk_kmeta=meta,
        bgr=bgr,
        clip_cache=clip_cache,
    )
    clip_cache.close()
    kpts, mode_out = hybrid_pose_kpts_with_fallback(
        overlay, w, h, coord_mode=mode, imgsz=imgsz
    )
    kv = pose_pixel_kpts(overlay, w, h, coord_mode="video", imgsz=imgsz)
    glitch_v = kpts_lower_right_glitch(
        kv if kv is not None else np.zeros((8, 3)), w, h
    )
    print(f"overlay: [{source}/{mode}] → usado [{mode_out}]")
    if kpts is not None and np.isfinite(kpts[0, :2]).all():
        print(f"left shoulder px: ({kpts[0,0]:.0f}, {kpts[0,1]:.0f})")
    else:
        print("left shoulder px: (—)")
    print(f"corner_glitch_if_video_only: {glitch_v}")
    print()
    print("Interpretación:")
    print("  - norm hombro ~0.3–0.7 y px centrado → OK")
    print("  - norm >0.75 en ambos ejes + px esquina → coords letterbox con meta 'video' (C1)")
    print("  - píxeles ~w/2,h/2 sin multiplicar → export en px nativos")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())