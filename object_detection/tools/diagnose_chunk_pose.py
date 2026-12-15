#!/usr/bin/env python3
"""
Diagnóstico pose↔JPEG (C1 / visor).

Local:
  python3 tools/diagnose_chunk_pose.py /tmp/mat/chunk_001 --frame 32

MinIO (mismo .env que service/):
  python3 tools/diagnose_chunk_pose.py \\
    --session d3540ae587084c51a256f631be0b7c59 --chunk chunk_001 --frame 32
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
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

from handobj.io.chunk_resolve import (  # noqa: E402
    read_materialized_source_marker,
    resolve_chunk_dir,
)
from handobj.io.pose_frame_overlay import (  # noqa: E402
    load_pose_frame_overlay_by_file,
    overlay_json_path,
    overlay_pose_usable,
)
from handobj.io.pose_coords import (  # noqa: E402
    choose_manifest_pose_index,
    c1_shoulder_norm,
    chunk_pose_needs_prep_scale,
    kpts_lower_right_glitch,
    legacy_prep_to_native_scale,
    manifest_pose_row_to_kpts,
    pose_row_finite_count,
    pose_space_from_meta_detailed,
)
from hybrid_arm_signals import pose_pixel_kpts  # noqa: E402
from hybrid_chunk_loader import (  # noqa: E402
    _chunk_dense_jpeg,
    jpeg_video_frame_index,
    pose_global_sequence_id,
)
from kanvis_sync import _inference_imgsz  # noqa: E402
from pocket_filter.io import load_poses_array  # noqa: E402

_ENV_FILE = ROOT / "service" / ".env"


def _load_service_env() -> None:
    if not _ENV_FILE.is_file():
        return
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _manifest_entry(manifest: list[dict], frame: int) -> dict:
    for e in manifest:
        o = int(e.get("order", e.get("source_index", -1)))
        si = int(e.get("source_index", o))
        if o == frame or si == frame:
            return e
    return sorted(manifest, key=lambda x: int(x.get("order", 0)))[
        min(frame, len(manifest) - 1)
    ]


def diagnose_chunk_dir(chunk_dir: Path, *, frame: int = 0) -> int:
    chunk_dir = chunk_dir.expanduser().resolve()
    session_dir = chunk_dir.parent
    meta: dict = {}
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
    entry = _manifest_entry(manifest, frame)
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
    print(f"session_dir: {session_dir}")
    print(f"chunk_dir: {chunk_dir.name}  minio_marker: {storage}")
    print(f"file: {fname}  si={si}  order={entry.get('order')}  clip_f{vi}  seq{pose_gi}")
    print(f"jpeg decode: {w}×{h}")
    print(f"dense_jpeg: {dense}")
    print(f"pose_coordinate_space: {space!r}  meta_explicit={explicit}")
    print(f"meta pose_coordinate_space field: {meta.get('pose_coordinate_space')!r}")
    print(f"frames_source: {(fm_root or {}).get('frames_source')!r}")
    ov_path = overlay_json_path(chunk_dir, meta)
    if ov_path:
        ov_header, ov_by_file = load_pose_frame_overlay_by_file(chunk_dir, meta)
        ov_row = ov_by_file.get(str(fname))
        print(f"pose_frame_overlay_v1: {ov_path.name}")
        if ov_header.get("order_is_jpeg_slot_not_pose_row") is not None:
            print(
                "  header order_is_jpeg_slot_not_pose_row="
                f"{ov_header.get('order_is_jpeg_slot_not_pose_row')!r}"
            )
        if ov_row:
            print(
                "  overlay frame: "
                f"pose_usable={ov_row.get('pose_usable')!r} "
                f"finite_kp_count={ov_row.get('finite_kp_count')!r} "
                f"valid_mask={ov_row.get('valid_mask')!r} "
                f"clip_t={ov_row.get('clip_time_seconds')!r}"
            )
            if overlay_pose_usable(ov_row) is False:
                print(">>> overlay_v1 confirma pose_usable=false (sin overlay)")
    else:
        meta_ref = meta.get("pose_frame_overlay_v1")
        if meta_ref:
            print(f"meta pose_frame_overlay_v1={meta_ref!r} pero archivo ausente en chunk_dir")
    order = int(entry.get("order", si))
    order = int(np.clip(order, 0, len(poses) - 1))
    lo = poses[order][0] if order < len(poses) else np.array([np.nan, np.nan])
    print(f"left shoulder norm poses_full[{si}] (source_index): {ls[:2]}  finite_kp={pose_row_finite_count(poses[si])}")
    print(f"left shoulder norm poses_full[{order}] (order):       {lo[:2]}  finite_kp={pose_row_finite_count(poses[order])}")
    pi, _, row_note = choose_manifest_pose_index(
        entry, poses, allow_order_fallback=False
    )
    if pose_row_finite_count(poses[si]) < 2:
        print(
            ">>> pose_usable=false: finite_kp<2 en poses_full[source_index] "
            "→ sin overlay (no es desalineación de manifest; ver valid_mask)"
        )
    if np.isfinite(ls[:2]).all():
        px_c1 = float(ls[0]) * w
        py_c1 = float(ls[1]) * h
        print(f"C1 px test (x_norm*w, y_norm*h): ({px_c1:.0f}, {py_c1:.0f})  [decode {w}×{h}]")
        if float(ls[0]) > 0.72 and float(ls[1]) > 0.68 and space == "video_normalized":
            print(
                ">>> C1_DATA_SUSPECT: hombro alto en norm con video_normalized — "
                "revisar fix_session_chunk_pose_coords.py --force o republicación C1"
            )
    imgsz = _inference_imgsz(session_dir)
    sx, sy = legacy_prep_to_native_scale(meta, fm_root, jpeg_w=w, jpeg_h=h)
    prep_scale = (sx, sy) if chunk_pose_needs_prep_scale(poses, sx=sx, sy=sy) else None
    if prep_scale:
        print(
            f">>> npy en escala de inferencia (no video 0–1): "
            f"aplicar ×{sx:.2g},×{sy:.2g} antes de px=x*jpeg (sin modificar el .npy)"
        )
    else:
        print(f"prep_scale: no (sx={sx:.2g}, sy={sy:.2g}); proyección directa x*jpeg")
    kpts, source, mode_out = manifest_pose_row_to_kpts(
        poses[si],
        w,
        h,
        pose_space=space,
        pose_space_explicit=explicit,
        chunk_meta=meta,
        frames_meta_root=fm_root,
        imgsz=imgsz,
        prep_scale=prep_scale,
    )
    row_si = poses[si]
    kv = pose_pixel_kpts(row_si, w, h, coord_mode="video", imgsz=imgsz)
    kl = pose_pixel_kpts(row_si, w, h, coord_mode="letterbox", imgsz=imgsz)
    if vi != si:
        print(
            f">>> TEMP: clip_f{vi} != source_index {si} "
            "(correcto usar poses_full[si], no playback)"
        )
    glitch_v = kpts_lower_right_glitch(
        kv if kv is not None else np.zeros((8, 3)), w, h
    )
    glitch_l = kpts_lower_right_glitch(
        kl if kl is not None else np.zeros((8, 3)), w, h
    )
    print(f"manifest poses_full[{si}] → proyección [{mode_out}]")
    if kpts is not None and np.isfinite(kpts[0, :2]).all():
        print(f"left shoulder px (elegido): ({kpts[0,0]:.0f}, {kpts[0,1]:.0f})")
    else:
        print("left shoulder px (elegido): (—)")
    if kv is not None and np.isfinite(kv[0, :2]).all():
        print(f"  si solo video: ({kv[0,0]:.0f}, {kv[0,1]:.0f}) glitch={glitch_v}")
    if kl is not None and np.isfinite(kl[0, :2]).all():
        print(f"  si solo letterbox: ({kl[0,0]:.0f}, {kl[0,1]:.0f}) glitch={glitch_l}")
    print()
    print("Interpretación:")
    print("  - norm hombro ~0.3–0.7 y px centrado → OK")
    print("  - norm >0.75 en ambos ejes + glitch video → letterbox con meta 'video' (C1)")
    return 0


def materialize_from_minio(
    session_id: str,
    chunk_id: str,
    *,
    bucket: str | None = None,
) -> Path:
    from service.materialize import materialize_chunks, validate_chunk_id
    from service.session_resolve import resolve_session_prefix
    from service.store_from_env import store_from_env

    store = store_from_env()
    bucket = (bucket or os.environ.get("KANVIS_MINIO_BUCKET", "kanvis-chunks")).strip()
    session_prefix = resolve_session_prefix(store, bucket, session_id.strip())
    chunk_id = validate_chunk_id(chunk_id)
    dest = Path(tempfile.mkdtemp(prefix="kanvis_pose_diag_"))
    materialize_chunks(
        store,
        bucket=bucket,
        session_prefix=session_prefix,
        chunk_ids=[chunk_id],
        dest=dest,
    )
    chunk_dir = resolve_chunk_dir(dest, chunk_id)
    print(f"MinIO: s3://{bucket}/{session_prefix}  chunk lógico={chunk_id}", file=sys.stderr)
    print(f"Materializado en: {chunk_dir}", file=sys.stderr)
    return chunk_dir


def main() -> int:
    _load_service_env()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "chunk_dir",
        type=Path,
        nargs="?",
        help="Carpeta local chunk_001 (opcional si usas --session)",
    )
    ap.add_argument("--session", "-s", help="Session id o prefijo MinIO")
    ap.add_argument("--chunk", "-c", default="chunk_001", help="chunk_001, chunk_003, …")
    ap.add_argument("--bucket", "-b", help="KANVIS_MINIO_BUCKET (default: .env)")
    ap.add_argument("--frame", type=int, default=32, help="order o source_index")
    args = ap.parse_args()

    if args.session:
        chunk_dir = materialize_from_minio(
            args.session, args.chunk, bucket=args.bucket
        )
    elif args.chunk_dir:
        chunk_dir = args.chunk_dir
    else:
        ap.error("Indica chunk_dir o --session SESSION_ID")
    return diagnose_chunk_dir(chunk_dir, frame=args.frame)


if __name__ == "__main__":
    raise SystemExit(main())