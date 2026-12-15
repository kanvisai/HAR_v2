"""Proyección pose C1 → píxeles JPEG (kanvis_pose_chunk_v1 + legacy)."""
from __future__ import annotations

from typing import Any

import numpy as np

SPACE_VIDEO = "video_normalized"
SPACE_LEGACY = "legacy_infer_xy_over_native_wh"
SCHEMA_V1 = "kanvis_pose_chunk_v1"


def _f(meta: dict[str, Any], key: str) -> float | None:
    v = meta.get(key)
    if v is None:
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def pose_space_from_meta(
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
    *,
    chunk_dir_name: str = "",
) -> str:
    """Lee pose_coordinate_space de meta.json o cabecera frames_meta."""
    space, _ = pose_space_from_meta_detailed(
        chunk_meta, frames_meta_root, chunk_dir_name=chunk_dir_name
    )
    return space


def pose_space_from_meta_detailed(
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
    *,
    chunk_dir_name: str = "",
) -> tuple[str, bool]:
    """
    Devuelve (espacio, explícito_en_meta).

    El sufijo ``_fixed`` sin meta no cuenta como explícito (evita proyectar letterbox × WxH).
    """
    for src in (chunk_meta, frames_meta_root or {}):
        raw = src.get("pose_coordinate_space")
        if isinstance(raw, str) and raw.strip():
            return raw.strip(), True
        schema = src.get("pose_coordinate_space_schema")
        if schema == SCHEMA_V1:
            return SPACE_VIDEO, True
    # No inferir video_normalized solo por carpeta *_fixed (C1: meta puede mentir).
    _ = chunk_dir_name
    return SPACE_LEGACY, False


def jpeg_uses_native_video_pixels(
    pose_space: str,
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
) -> bool:
    """
    True → norm_to_jpeg_pixels con video_space (coords 0–1 del frame vídeo × decode WxH).

    Igual que hybrid ``overlay_coord_mode`` para ``chunk_npy`` + export denso real.
    """
    if pose_space == SPACE_VIDEO:
        return True
    if chunk_meta.get("materialized_from_dense"):
        return True
    if chunk_meta.get("frames_uploaded_from_clip_dense"):
        return True
    if isinstance(frames_meta_root, dict):
        if frames_meta_root.get("frames_source") == "clip_buffer_dense_export":
            return True
    return False


def kpts_lower_right_glitch(
    kpts: np.ndarray, jpeg_w: int, jpeg_h: int, *, min_joints: int = 3
) -> bool:
    """Síntoma clásico: letterbox tratado como vídeo nativo."""
    pts = []
    for j in range(min(8, kpts.shape[0])):
        if np.isfinite(kpts[j, :2]).all():
            pts.append((float(kpts[j, 0]), float(kpts[j, 1])))
    if len(pts) < min_joints:
        return False
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    return mx > 0.68 * jpeg_w and my > 0.68 * jpeg_h


def count_finite_kpts(kpts: np.ndarray) -> int:
    return sum(
        1
        for j in range(min(8, kpts.shape[0]))
        if np.isfinite(kpts[j, :2]).all()
    )


def chunk_pose_needs_prep_scale(
    poses: np.ndarray,
    *,
    sx: float,
    sy: float,
    min_rows: int = 4,
    majority: float = 0.8,
) -> bool:
    """
    True si ``poses_full`` sigue en espacio legacy (≈ x_nativo/W * W_prep/W).

    El JPEG denso es el frame completo, pero muchos ``.npy`` (también algunos
    etiquetados ``video_normalized``) guardan la coord. de inferencia sin
    multiplicar por ``W/W_prep`` (típico ×2 en 1280×720 vs prep 640×360).
    Proyectar ``x * jpeg_w`` deja el esqueleto a media escala, lejos del cuerpo.
    Si tras ×sx,×sy la mayoría de filas con torso visible sigue dentro de 0–1,
    hay que escalar. Si las cifras ya son video 0–1, ×sx se sale y devolvemos False.
    """
    if sx <= 1.05 and sy <= 1.05:
        return False
    arr = np.asarray(poses, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] < 2:
        return False
    ok = 0
    half = 0
    for row in arr:
        xy = row[:, :2]
        mask = np.isfinite(xy).all(axis=1)
        pts = xy[mask]
        if len(pts) < 3:
            continue
        ok += 1
        span = max(
            float(pts[:, 0].max() - pts[:, 0].min()),
            float(pts[:, 1].max() - pts[:, 1].min()),
        )
        if (
            span >= 0.08
            and float(pts[:, 0].max()) < 0.55
            and float(pts[:, 1].max()) < 0.55
            and float(pts[:, 0].min()) >= -0.02
            and float(pts[:, 1].min()) >= -0.02
            and float(pts[:, 0].max()) * sx <= 1.02
            and float(pts[:, 1].max()) * sy <= 1.02
        ):
            half += 1
    if ok < min_rows:
        return False
    return (half / ok) >= majority


def scale_pose_row_prep(
    row: np.ndarray,
    sx: float,
    sy: float,
    *,
    only_unit_interval: bool = True,
) -> np.ndarray:
    """Multiplica xy por la escala prep→nativo. No toca filas ya en píxeles."""
    out = np.array(row, dtype=np.float64, copy=True)
    for j in range(min(8, len(out))):
        p = out[j]
        if getattr(p, "ndim", 0) == 0 or len(p) < 2:
            continue
        if not np.isfinite(p[:2]).all():
            continue
        ax = max(abs(float(p[0])), abs(float(p[1])))
        if only_unit_interval and ax > 1.5:
            continue
        if ax > 50:
            continue
        p[0] = float(p[0]) * sx
        p[1] = float(p[1]) * sy
    return out


def chunk_npy_coord_mode(
    pose_space: str,
    pose_space_explicit: bool,
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
) -> str:
    """Modo para ``poses_full[source_index]`` (sin filas playback/merged)."""
    if pose_space_explicit and pose_space == SPACE_VIDEO:
        return "c1"
    return "video" if jpeg_uses_native_video_pixels(
        pose_space, chunk_meta, frames_meta_root
    ) else "letterbox"


def inference_prep_size(
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
) -> tuple[float, float]:
    """``inference_prepare_max_width/height``. Piloto sin campo: 640×360."""
    prep_w = _f(chunk_meta, "inference_prepare_max_width")
    prep_h = _f(chunk_meta, "inference_prepare_max_height")
    if frames_meta_root:
        if prep_w is None:
            prep_w = _f(frames_meta_root, "inference_prepare_max_width")
        if prep_h is None:
            prep_h = _f(frames_meta_root, "inference_prepare_max_height")
    if prep_w is None or prep_w <= 0:
        prep_w = 640.0
    if prep_h is None or prep_h <= 0:
        prep_h = 360.0
    return prep_w, prep_h


def chunk_uses_direct_video_scale(
    *,
    chunk_dir_name: str,
    pose_space: str,
    pose_space_explicit: bool,
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
) -> bool:
    """
    ``_fixed`` y el contrato ``kanvis_pose_chunk_v1`` ya están en 0–1 del JPEG.

    El chunk original de la ventana piloto guarda ``x_prep/native_w`` aunque
    el meta diga ``video_normalized``.
    """
    if chunk_dir_name.endswith("_fixed"):
        return True
    schema = chunk_meta.get("pose_coordinate_space_schema")
    if schema is None and frames_meta_root:
        schema = frames_meta_root.get("pose_coordinate_space_schema")
    return bool(
        pose_space_explicit
        and pose_space == SPACE_VIDEO
        and schema == SCHEMA_V1
    )


def legacy_prep_norm_to_jpeg_px(
    x: float,
    y: float,
    jpeg_w: int,
    jpeg_h: int,
    prep_w: float,
    prep_h: float,
) -> tuple[float, float] | None:
    """Fórmula C1 para el chunk original: ``x_prep/native`` → píxel del JPEG."""
    if not np.isfinite((x, y)).all():
        return None
    x_v = min(1.0, max(0.0, float(x) * jpeg_w / prep_w))
    y_v = min(1.0, max(0.0, float(y) * jpeg_h / prep_h))
    return x_v * jpeg_w, y_v * jpeg_h


def c1_legacy_infer_row_to_kpts(
    row: np.ndarray,
    jpeg_w: int,
    jpeg_h: int,
    prep_w: float,
    prep_h: float,
    *,
    conf_row: np.ndarray | None = None,
) -> np.ndarray:
    """``legacy_infer_xy_over_native_wh_v1``: clip(x * jpeg / prep) y luego × jpeg."""
    out = np.full((8, 3), np.nan, dtype=np.float64)
    for j in range(min(8, len(row))):
        p = row[j]
        if getattr(p, "ndim", 0) == 0:
            continue
        x, y = float(p[0]), float(p[1])
        pix = legacy_prep_norm_to_jpeg_px(x, y, jpeg_w, jpeg_h, prep_w, prep_h)
        if pix is None:
            continue
        if conf_row is not None and j < len(conf_row) and np.isfinite(conf_row[j]):
            conf = float(conf_row[j])
        elif len(p) >= 3 and np.isfinite(p[2]):
            conf = float(p[2])
        else:
            conf = 1.0
        out[j, 0], out[j, 1], out[j, 2] = pix[0], pix[1], conf
    return out


def manifest_pose_row_to_kpts(
    row: np.ndarray,
    jpeg_w: int,
    jpeg_h: int,
    *,
    pose_space: str,
    pose_space_explicit: bool,
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
    imgsz: int = 640,
    conf_row: np.ndarray | None = None,
    prep_scale: tuple[float, float] | None = None,
    chunk_dir_name: str = "",
    projection_rule_id: str = "",
    prep_wh: tuple[float, float] | None = None,
) -> tuple[np.ndarray, str, str]:
    """Proyecta ``poses_full[fila]`` con la regla del link, si viene."""
    _ = (
        pose_space,
        pose_space_explicit,
        chunk_meta,
        frames_meta_root,
        imgsz,
        prep_scale,
        chunk_dir_name,
    )
    rule = (projection_rule_id or "").strip()
    prep = prep_wh
    if (
        rule == "legacy_infer_xy_over_native_wh_v1"
        and prep is not None
        and prep[0] > 0
        and prep[1] > 0
    ):
        kpts = c1_legacy_infer_row_to_kpts(
            row,
            jpeg_w,
            jpeg_h,
            prep[0],
            prep[1],
            conf_row=conf_row,
        )
        return kpts, "chunk_npy", rule
    kpts = c1_video_normalized_row_to_kpts(
        row, jpeg_w, jpeg_h, conf_row=conf_row
    )
    return kpts, "chunk_npy", rule or "video_x_jpeg"


def hybrid_pose_kpts_with_fallback(
    overlay: np.ndarray,
    jpeg_w: int,
    jpeg_h: int,
    *,
    coord_mode: str,
    imgsz: int = 640,
) -> tuple[np.ndarray, str]:
    """
    ``pose_pixel_kpts`` con reintento letterbox↔video si el modo pedido
    apila la pose en la esquina (meta/chunk C1 incoherente).
    """
    from hybrid_arm_signals import pose_pixel_kpts

    import numpy as np

    def _proj(mode: str) -> np.ndarray | None:
        return pose_pixel_kpts(
            overlay, jpeg_w, jpeg_h, coord_mode=mode, imgsz=imgsz
        )

    kpts = _proj(coord_mode)
    blank = np.full((8, 3), np.nan, dtype=np.float64)
    if kpts is None:
        kpts = blank
    if not kpts_lower_right_glitch(kpts, jpeg_w, jpeg_h):
        return kpts, coord_mode
    alt = "letterbox" if coord_mode == "video" else "video"
    kpts_alt = _proj(alt)
    if kpts_alt is not None and not kpts_lower_right_glitch(kpts_alt, jpeg_w, jpeg_h):
        return kpts_alt, alt
    if kpts_alt is not None and count_finite_kpts(kpts_alt) > count_finite_kpts(kpts):
        return kpts_alt, f"{alt}?glitch"
    return kpts, coord_mode


def manifest_jpeg_size(entry: dict[str, Any]) -> tuple[int | None, int | None]:
    w = entry.get("jpeg_width")
    h = entry.get("jpeg_height")
    try:
        wi = int(w) if w is not None else None
        hi = int(h) if h is not None else None
        return wi, hi
    except (TypeError, ValueError):
        return None, None


def pose_row_finite_count(row: np.ndarray) -> int:
    n = 0
    for j in range(min(8, len(row))):
        p = row[j]
        if getattr(p, "ndim", 0) == 0:
            continue
        if np.isfinite(np.asarray(p, dtype=np.float64)[:2]).all():
            n += 1
    return n


def choose_manifest_pose_index(
    entry: dict[str, Any],
    poses: np.ndarray,
    *,
    allow_order_fallback: bool,
) -> tuple[int, int, str]:
    """
    Devuelve (índice_a_usar, source_index_manifest, nota).

    Contrato C1: siempre ``poses_full[source_index]`` (puede ≠ ``order`` con JPEG ~6 fps y pose ~12 Hz).
    Si esa fila no tiene KP finitos, **no** usar ``order`` como sustituto (desalinea tiempo JPEG↔pose).
    ``allow_order_fallback`` solo para depuración legacy; mantener en ``False`` en visor/filtro.
    """
    si = int(
        entry.get(
            "source_index",
            entry.get("poses_full_row_index", entry.get("order", 0)),
        )
    )
    si = int(np.clip(si, 0, len(poses) - 1))
    order = int(entry.get("order", si))
    order = int(np.clip(order, 0, len(poses) - 1))
    use = si
    note = "source_index"
    if (
        allow_order_fallback
        and order != si
        and pose_row_finite_count(poses[si]) < 2
        and pose_row_finite_count(poses[order]) >= 2
    ):
        use = order
        note = f"order_fallback(si={si}_empty)"
    return use, si, note


def pose_row_valid(row: np.ndarray, min_joints: int = 2) -> bool:
    n = 0
    for j in range(min(8, len(row))):
        p = row[j]
        if getattr(p, "ndim", 0) == 0:
            continue
        if np.isfinite(np.asarray(p, dtype=np.float64)[:2]).all():
            n += 1
    return n >= min_joints


def select_pose_row_and_video_space(
    *,
    dense_jpeg: bool,
    pose_space: str,
    chunk_dir_name: str,
    local_pose: np.ndarray,
    overlay_pose: np.ndarray,
    coord_mode: str,
    pose_source: str = "chunk_npy",
) -> tuple[np.ndarray, bool, str]:
    """
    Fila + video_space para norm_to_jpeg_pixels.

    C1 (video_normalized / *_fixed): poses_full[source_index] × decode WxH.
    Legacy denso: conserva pista playback/merged del visor híbrido (como antes).
    Legacy disperso: letterbox sobre overlay.
    """
    fixed = chunk_dir_name.endswith("_fixed")
    video_norm = pose_space == SPACE_VIDEO or fixed

    if video_norm:
        row = local_pose
        kind = "local"
        if not pose_row_valid(row) and pose_row_valid(overlay_pose):
            row, kind = overlay_pose, "overlay_fallback"
        return row, True, kind

    if pose_space == SPACE_LEGACY and not dense_jpeg:
        return overlay_pose, coord_mode == "video", "overlay"

    # Legacy + JPEG denso: misma fila que hybrid_chunk_loader (suele ser playback).
    return overlay_pose, coord_mode == "video", pose_source


def c1_shoulder_norm(row: np.ndarray) -> tuple[float | None, float | None]:
    if row is None or len(row) < 1:
        return None, None
    p = np.asarray(row[0], dtype=np.float64)
    if not np.isfinite(p[:2]).all():
        return None, None
    return float(p[0]), float(p[1])


def c1_norm_suspect_wrong_space(x_norm: float | None, y_norm: float | None) -> bool:
    """Hombro ~0,85/0,90 con sujeto no en el borde → datos o meta incoherentes (C1)."""
    if x_norm is None or y_norm is None:
        return False
    return x_norm > 0.72 and y_norm > 0.68


def c1_video_normalized_row_to_kpts(
    row: np.ndarray,
    jpeg_w: int,
    jpeg_h: int,
    *,
    conf_row: np.ndarray | None = None,
) -> np.ndarray:
    """px = x_norm * decode_w/h. Sin legacy ni inverse letterbox YOLO (C1 §3.1)."""
    out = np.full((8, 3), np.nan, dtype=np.float64)
    for j in range(min(8, len(row))):
        p = row[j]
        if getattr(p, "ndim", 0) == 0:
            continue
        x, y = float(p[0]), float(p[1])
        if not np.isfinite((x, y)).all():
            continue
        if (
            max(abs(x), abs(y)) > 1.5
            and abs(x) <= jpeg_w * 1.05
            and abs(y) <= jpeg_h * 1.05
        ):
            px, py = x, y
        else:
            px, py = x * jpeg_w, y * jpeg_h
        if conf_row is not None and j < len(conf_row) and np.isfinite(conf_row[j]):
            conf = float(conf_row[j])
        elif len(p) >= 3 and np.isfinite(p[2]):
            conf = float(p[2])
        else:
            conf = 1.0
        out[j, 0], out[j, 1], out[j, 2] = px, py, conf
    return out


def pose_row_to_kpts(
    row: np.ndarray,
    jpeg_w: int,
    jpeg_h: int,
    *,
    pose_space: str,
    video_space: bool,
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
    imgsz: int = 640,
    conf_row: np.ndarray | None = None,
) -> np.ndarray:
    """Proyección única: esqueleto, bbox y crops muñeca deben usar esto."""
    lsx, lsy = legacy_prep_to_native_scale(
        chunk_meta, frames_meta_root, jpeg_w=jpeg_w, jpeg_h=jpeg_h
    )
    if pose_space == SPACE_VIDEO:
        lsx, lsy = 1.0, 1.0
    out = np.full((8, 3), np.nan, dtype=np.float64)
    for j in range(min(8, len(row))):
        p = row[j]
        if p.ndim == 0:
            continue
        if conf_row is not None and j < len(conf_row) and np.isfinite(conf_row[j]):
            conf = float(conf_row[j])
        elif len(p) >= 3 and np.isfinite(p[2]):
            conf = float(p[2])
        else:
            conf = 1.0 if np.isfinite(p[:2]).all() else 0.0
        pix = norm_to_jpeg_pixels(
            float(p[0]),
            float(p[1]),
            jpeg_w,
            jpeg_h,
            space=pose_space,
            legacy_sx=lsx,
            legacy_sy=lsy,
            video_space=video_space,
            imgsz=imgsz,
        )
        if pix is None:
            continue
        out[j, 0], out[j, 1], out[j, 2] = pix[0], pix[1], conf
    return out


def pose_projection_debug_line(
    *,
    entry: dict[str, Any],
    pose_space: str,
    jpeg_w: int,
    jpeg_h: int,
    kpts: np.ndarray,
    chunk_dir_name: str,
    pose_source: str,
    coord_mode: str,
    source_index: int,
    jpeg_video_i: int | None = None,
    pose_global_i: int | None = None,
    projection: str = "",
    shoulder_norm: tuple[float | None, float | None] | None = None,
    c1_data_suspect: bool = False,
    image_file: str = "",
    pose_row_note: str = "",
) -> str:
    mw, mh = manifest_jpeg_size(entry)
    size_warn = ""
    if mw and mh and (mw != jpeg_w or mh != jpeg_h):
        size_warn = f" manifest≠decode({mw}×{mh})"
    nj = sum(
        1
        for j in range(min(8, kpts.shape[0]))
        if np.isfinite(kpts[j, :2]).all()
    )
    sh = kpts[0] if kpts.shape[0] > 0 else np.array([np.nan, np.nan])
    sh_px = (
        f"({sh[0]:.0f},{sh[1]:.0f})"
        if np.isfinite(sh[:2]).all()
        else "(—)"
    )
    fixed = " fixed" if chunk_dir_name.endswith("_fixed") else ""
    sync = ""
    if jpeg_video_i is not None:
        sync = f" clip_f{jpeg_video_i}"
        if jpeg_video_i != source_index:
            sync += f"≠si{source_index}"
        if pose_global_i is not None and jpeg_video_i != pose_global_i:
            sync += f"≠seq{pose_global_i}"
    proj = f" proj={projection}" if projection else ""
    sn = ""
    if shoulder_norm and shoulder_norm[0] is not None:
        sn = f" LS_norm=({shoulder_norm[0]:.3f},{shoulder_norm[1]:.3f})"
    warn = " C1_DATA_SUSPECT" if c1_data_suspect else ""
    img = f" {image_file}" if image_file else ""
    pnote = f" [{pose_row_note}]" if pose_row_note else ""
    return (
        f"pose:{pose_space}{fixed}{img}{pnote} src={pose_source}/{coord_mode}{proj}{sn}{warn} "
        f"si={source_index} ord={entry.get('order')}{sync} "
        f"decode={jpeg_w}×{jpeg_h}{size_warn} nj={nj} LS_px={sh_px}"
    )


def legacy_prep_to_native_scale(
    chunk_meta: dict[str, Any],
    frames_meta_root: dict[str, Any] | None,
    *,
    jpeg_w: int,
    jpeg_h: int,
) -> tuple[float, float]:
    """
    Escala norm legacy (infer/W_nativo) → video_normalized efectivo.

    px = x_norm * jpeg_w * sx  con sx = W_nat / W_prep (C1), y análogo en Y.
    """
    w_nat = _f(chunk_meta, "packet_frame_width") or _f(chunk_meta, "frame_width")
    h_nat = _f(chunk_meta, "packet_frame_height") or _f(chunk_meta, "frame_height")
    if w_nat is None and frames_meta_root:
        w_nat = _f(frames_meta_root, "jpeg_width") or _f(frames_meta_root, "frame_width")
    if h_nat is None and frames_meta_root:
        h_nat = _f(frames_meta_root, "frame_height")
    if w_nat is None or h_nat is None:
        w_nat = float(jpeg_w)
        h_nat = float(jpeg_h)

    w_prep = _f(chunk_meta, "inference_prepare_max_width") or 640.0
    h_prep = _f(chunk_meta, "inference_prepare_max_height") or 360.0
    if w_prep <= 0:
        w_prep = 640.0
    if h_prep <= 0:
        h_prep = 360.0
    sx = w_nat / w_prep
    sy = h_nat / h_prep
    return sx, sy


def apply_pose_xy_correction(
    xy: np.ndarray,
    *,
    space: str,
    sx: float,
    sy: float,
) -> np.ndarray:
    """Corrige x,y normalizados in-place lógica (devuelve copia 2-vector)."""
    out = np.asarray(xy, dtype=np.float64).copy()
    if not np.isfinite(out).all():
        return out
    if space == SPACE_LEGACY:
        out[0] *= sx
        out[1] *= sy
    return out


def norm_to_jpeg_pixels(
    x: float,
    y: float,
    jpeg_w: int,
    jpeg_h: int,
    *,
    space: str,
    legacy_sx: float,
    legacy_sy: float,
    video_space: bool,
    imgsz: int = 640,
) -> tuple[float, float] | None:
    """
    Unifica video_normalized (nuevo C1) y legacy_infer_xy_over_native_wh.
    """
    if not np.isfinite((x, y)).all():
        return None
    if space == SPACE_LEGACY:
        x = x * legacy_sx
        y = y * legacy_sy
    if video_space:
        # Ya en píxeles del vídeo (algunos exports antiguos).
        if max(abs(x), abs(y)) > 1.5:
            return float(x), float(y)
        return x * jpeg_w, y * jpeg_h
    scale = min(imgsz / max(jpeg_w, 1), imgsz / max(jpeg_h, 1))
    pad_x = (imgsz - int(round(jpeg_w * scale))) // 2
    pad_y = (imgsz - int(round(jpeg_h * scale))) // 2
    px = x * imgsz
    py = y * imgsz
    return (px - pad_x) / max(scale, 1e-9), (py - pad_y) / max(scale, 1e-9)