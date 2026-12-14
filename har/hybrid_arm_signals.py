"""Señales híbridas brazo: FSM + eje torso + ROI imagen (movimiento)."""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

_FRAMES = Path(__file__).resolve().parent.parent / "har_frames"
if str(_FRAMES) not in sys.path:
    sys.path.insert(0, str(_FRAMES))

from har_actions.pose import frame_aspect
from kanvis_sync import SessionAlign
from pocket_filter.arm_reach_fsm import LS, RS, LE, RE, LW, RW, LH, RH, ReachConfig, process_clip
from pocket_filter.evaluate import _wrist_axis_series
from pocket_filter.io import load_poses_array

try:
    from pose_pixels import norm_to_pixel
except ImportError:
    import sys
    from pathlib import Path as _P

    sys.path.insert(0, str(_P(__file__).resolve().parent.parent / "har_frames"))
    from pose_pixels import norm_to_pixel

WRIST = {"left": LW, "right": RW}
ARM_ES = {"left": "izquierdo", "right": "derecho"}

BODY_CONFIRM_DWELL_S = 1.0

ZONE_ES: dict[str, str] = {
    "pocket_l": "bolsillo izquierdo",
    "pocket_r": "bolsillo derecho",
    "pecho": "pecho",
    "vientre": "vientre/cadera",
    "torso": "torso",
    "pierna": "pierna",
    "—": "—",
}


def zone_label_es(code: str) -> str:
    return ZONE_ES.get(code, code)


def wrist_body_zone(
    pose: np.ndarray,
    arm: str,
    w: int,
    h: int,
    *,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> str:
    """
    Zona aproximada en la imagen (píxel de muñeca vs caja torso).
    Sin modelo extra: no distingue tejido, solo región geométrica.
    """
    box = torso_box(pose, w, h, margin=0.10, coord_mode=coord_mode, imgsz=imgsz)
    wp = _pixel(pose, WRIST[arm], w, h, coord_mode=coord_mode, imgsz=imgsz)
    if box is None or wp is None:
        return "—"
    x0, y0, x1, y1 = box
    wx, wy = wp
    bh = max(1, y1 - y0)
    if wy > y1 + 0.12 * bh:
        return "pierna"
    bw = max(1, x1 - x0)
    rx = (wx - x0) / bw
    ry = (wy - y0) / bh
    if ry < 0.40 and 0.22 < rx < 0.78:
        return "pecho"
    if ry >= 0.50:
        if rx < 0.40:
            return "pocket_l"
        if rx > 0.60:
            return "pocket_r"
        return "vientre"
    return "torso"


def wrist_pixel(
    pose: np.ndarray,
    arm: str,
    w: int,
    h: int,
    *,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[int, int] | None:
    p = _pixel(pose, WRIST[arm], w, h, coord_mode=coord_mode, imgsz=imgsz)
    if p is None:
        return None
    return int(round(p[0])), int(round(p[1]))


@dataclass(frozen=True)
class HandNearConfig:
    """
    Mano al torso sin exigir extensión previa.

    Dos bandas:
    · marcha clara (gait / pico reciente alto) → veto sin miramientos;
    · resto → reglas graduales para no perder gestos reales en parada o paso lento.
    """

    axis_tuck: float = 0.28
    axis_tuck_margin: float = 1.12
    axis_tuck_gray: float = 0.24
    axis_tuck_deep: float = 0.18
    axis_tuck_pocket_walk: float = 0.25
    gait_hard_veto: float = 0.50
    gait_soft_high: float = 0.30
    gait_peak_lookback_s: float = 0.65
    motion_min: float = 0.012
    motion_gait_max: float = 0.22
    # Muñeca dentro del rect de torso (menor = menos FP brazo colgando al andar).
    torso_roi_margin: float = 0.08
    # Si gait_peak >= esto, no contar roi+eje salvo tuck muy profundo (contacto).
    gait_roi_veto: float = 0.22
    # Usar handobj.body_contact (distancia muñeca–landmarks) en lugar de ROI+HAR legacy.
    use_body_geom: bool = False


def hand_near_config_from_env(base: HandNearConfig | None = None) -> HandNearConfig:
    """Overrides vía env en contenedor gRPC (piloto tienda)."""
    cfg = base or HandNearConfig()
    overrides: dict[str, float | bool] = {}

    def _f(key: str) -> float | None:
        raw = os.environ.get(key, "").strip()
        return float(raw) if raw else None

    for key, attr in (
        ("HAR_V3_GAIT_HARD_VETO", "gait_hard_veto"),
        ("HAR_V3_GAIT_SOFT_HIGH", "gait_soft_high"),
        ("HAR_V3_AXIS_TUCK", "axis_tuck"),
        ("HAR_V3_AXIS_TUCK_DEEP", "axis_tuck_deep"),
        ("HAR_V3_TORSO_ROI_MARGIN", "torso_roi_margin"),
        ("HAR_V3_GAIT_ROI_VETO", "gait_roi_veto"),
    ):
        v = _f(key)
        if v is not None:
            overrides[attr] = v
    raw = os.environ.get("HAR_V3_USE_BODY_GEOM", "").strip().lower()
    if raw in ("1", "true", "yes", "on"):
        overrides["use_body_geom"] = True
    if overrides:
        return replace(cfg, **overrides)
    return cfg


def gait_peak_recent(
    gait: np.ndarray,
    frame_i: int,
    *,
    fps: float,
    lookback_s: float,
) -> float:
    """Máximo gait en ventana causal (marcha reciente)."""
    if gait.size == 0:
        return 0.0
    w = max(1, int(round(lookback_s * max(fps, 1e-6))))
    i0 = max(0, int(frame_i) - w + 1)
    i1 = min(len(gait), int(frame_i) + 1)
    if i0 >= i1:
        return float(gait[min(frame_i, len(gait) - 1)])
    return float(np.nanmax(gait[i0:i1]))


def wrist_visible(pose: np.ndarray, arm: str, *, manifest_ok: bool | None = None) -> bool:
    if manifest_ok is False:
        return False
    j = WRIST[arm]
    return bool(np.isfinite(pose[j]).all())


def hand_near_body(
    *,
    pose: np.ndarray,
    arm: str,
    axis: float,
    gait: float,
    gait_peak: float,
    inside_torso: bool,
    torso_motion: float,
    cfg: HandNearConfig,
) -> tuple[bool, str]:
    """
    Devuelve (activo, motivo breve). Si la muñeca no es visible, (False, 'sin_mano').
    """
    if not wrist_visible(pose, arm):
        return False, "sin_mano"
    if not np.isfinite(axis):
        return False, "sin_eje"
    g = float(gait)
    gp = float(max(gait_peak, g))
    clear_march = gp >= cfg.gait_hard_veto
    ax = float(axis)

    if inside_torso and ax <= cfg.axis_tuck_deep:
        return True, "contacto_fuerte"
    if inside_torso and ax <= cfg.axis_tuck_pocket_walk:
        if clear_march:
            return True, "bolsillo_en_marcha"
        return True, "roi+eje"

    if clear_march:
        return False, "marcha_clara"

    gray = gp >= cfg.gait_soft_high or g >= cfg.gait_soft_high
    if gray:
        if inside_torso and ax <= cfg.axis_tuck_gray:
            return True, "gris_roi+eje"
        if inside_torso and ax <= cfg.axis_tuck_deep * 1.08:
            return True, "gris_tuck"
        return False, "gris_marcha"

    if inside_torso and ax <= cfg.axis_tuck:
        if gp >= cfg.gait_roi_veto and ax > cfg.axis_tuck_deep:
            return False, "marcha_roi"
        return True, "roi+eje"
    if inside_torso and ax <= cfg.axis_tuck * cfg.axis_tuck_margin:
        if gp >= cfg.gait_roi_veto and ax > cfg.axis_tuck_deep:
            return False, "marcha_roi"
        return True, "roi_proximo"
    if (
        inside_torso
        and ax <= cfg.axis_tuck
        and g < cfg.motion_gait_max
        and torso_motion >= cfg.motion_min
    ):
        return True, "roi+contacto_img"
    return False, "lejos"


def _pixel(
    pose: np.ndarray,
    joint: int,
    w: int,
    h: int,
    *,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[float, float] | None:
    xy = pose[joint]
    if not np.isfinite(xy).all():
        return None
    px, py = norm_to_pixel(
        float(xy[0]),
        float(xy[1]),
        frame_w=w,
        frame_h=h,
        aspect=w / max(h, 1),
        coord_mode=coord_mode,
        imgsz=imgsz,
    )
    return float(px), float(py)


def pose_pixel_kpts(
    pose: np.ndarray,
    w: int,
    h: int,
    *,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> np.ndarray | None:
    """Keypoints en píxeles de vídeo (mismo espacio que ``handobj.geometry.body_contact``)."""
    pose = np.asarray(pose, dtype=np.float64)
    if pose.ndim < 2 or pose.shape[0] < 8:
        return None
    n_j = pose.shape[0]
    out = np.full((n_j, 3), np.nan, dtype=np.float64)
    for j in range(n_j):
        p = _pixel(pose, j, w, h, coord_mode=coord_mode, imgsz=imgsz)
        if p is None:
            continue
        out[j, 0], out[j, 1] = p
        if pose.shape[1] > 2 and np.isfinite(pose[j, 2]):
            out[j, 2] = float(pose[j, 2])
        else:
            out[j, 2] = 1.0
    if not np.isfinite(out[:8, :2]).any():
        return None
    return out


def torso_box(
    pose: np.ndarray,
    w: int,
    h: int,
    *,
    margin: float = 0.08,
    coord_mode: str = "video",
    imgsz: int = 640,
) -> tuple[int, int, int, int] | None:
    idx = (LS, RS, LH, RH, LE, RE)
    pts = [
        _pixel(pose, i, w, h, coord_mode=coord_mode, imgsz=imgsz) for i in idx
    ]
    pts = [p for p in pts if p is not None]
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


def wrist_inside_torso(
    pose: np.ndarray,
    arm: str,
    w: int,
    h: int,
    *,
    coord_mode: str = "video",
    imgsz: int = 640,
    torso_margin: float = 0.12,
) -> bool:
    box = torso_box(
        pose, w, h, margin=torso_margin, coord_mode=coord_mode, imgsz=imgsz
    )
    wp = _pixel(pose, WRIST[arm], w, h, coord_mode=coord_mode, imgsz=imgsz)
    if box is None or wp is None:
        return False
    x0, y0, x1, y1 = box
    return x0 <= wp[0] <= x1 and y0 <= wp[1] <= y1


@dataclass
class FrameHybrid:
    extend: dict[str, bool]
    body: dict[str, bool]
    axis: dict[str, float]
    phase: dict[str, str]
    E: dict[str, float | None]
    wrist_in_torso: dict[str, bool]
    wrist_visible: dict[str, bool]
    body_reason: dict[str, str]
    body_zone: dict[str, str]
    body_confirmed: dict[str, bool]
    gait: float
    gait_peak: float
    torso_motion: float


@dataclass
class HybridTrack:
    video: Path
    track: str
    n_frames: int
    fps: float
    video_fps: float
    align: SessionAlign
    fsm: dict
    axis_l: np.ndarray
    axis_r: np.ndarray
    torso_motion: np.ndarray
    frames: list[FrameHybrid]

    @classmethod
    def build(
        cls,
        video: Path,
        *,
        fps: float | None = None,
        near_cfg: HandNearConfig | None = None,
        progress: callable | None = None,
    ) -> "HybridTrack":
        cfg_htb = near_cfg or HandNearConfig()
        poses_path = video.parent / "merged.npy"
        if not poses_path.is_file():
            raise FileNotFoundError(f"Falta merged.npy en {video.parent}")
        poses_merged, _ = load_poses_array(poses_path)
        cap = cv2.VideoCapture(str(video))
        if not cap.isOpened():
            raise OSError(f"No se abre vídeo: {video}")
        n_vid = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        vfps = float(cap.get(cv2.CAP_PROP_FPS)) or 12.0
        aspect = frame_aspect(video)
        align = SessionAlign.from_bundle(
            video, poses_merged, video_fps=vfps, pose_fps=12.0, n_video_frames=n_vid
        )
        poses_track = align.poses_playback if align.poses_playback is not None else poses_merged
        track = "playback" if align.poses_playback is not None else "merged"
        fps_pose = float(fps or align.pose_fps or vfps)
        cfg = ReachConfig(fps=fps_pose, aspect=aspect)
        fsm = process_clip(poses_track, cfg)
        T = min(n_vid, len(poses_track))
        axis_l = _wrist_axis_series(poses_track, LW, LS, LH, aspect)
        axis_r = _wrist_axis_series(poses_track, RW, RS, RH, aspect)
        motions = np.zeros(T, dtype=np.float32)
        prev_gray: np.ndarray | None = None
        frame_wh: tuple[int, int] | None = None

        for vi in range(T):
            if progress and vi % 40 == 0:
                progress(vi, T)
            cap.set(cv2.CAP_PROP_POS_FRAMES, vi)
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            frame_wh = (w, h)
            pose, _, coord_mode = align.pose_for_video_frame(vi)
            if pose is None:
                continue
            box = torso_box(
                pose,
                w,
                h,
                coord_mode=coord_mode,
                imgsz=align.inference_imgsz,
            )
            if box is not None:
                x0, y0, x1, y1 = box
                gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                if prev_gray is not None and prev_gray.shape == gray.shape:
                    motions[vi] = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0
                prev_gray = gray.copy()
        cap.release()

        frames: list[FrameHybrid] = []
        w, h = frame_wh or (1280, 720)
        gait_raw = fsm.get("gait")
        gait_arr = (
            np.asarray(gait_raw, dtype=np.float64)
            if gait_raw is not None
            else np.zeros(T, dtype=np.float64)
        )
        for vi in range(T):
            pose, _, coord_mode = align.pose_for_video_frame(vi)
            motion = float(motions[vi])
            gait_f = float(gait_arr[vi]) if vi < len(gait_arr) else 0.0
            gait_pk = gait_peak_recent(
                gait_arr,
                vi,
                fps=fps_pose,
                lookback_s=cfg_htb.gait_peak_lookback_s,
            )
            ext: dict[str, bool] = {}
            bod: dict[str, bool] = {}
            axd: dict[str, float] = {}
            phd: dict[str, str] = {}
            Ed: dict[str, float | None] = {}
            ins: dict[str, bool] = {}
            vis: dict[str, bool] = {}
            reasons: dict[str, str] = {}
            zones: dict[str, str] = {"left": "—", "right": "—"}
            conf: dict[str, bool] = {"left": False, "right": False}
            if pose is None:
                for arm in ("left", "right"):
                    ext[arm] = bod[arm] = ins[arm] = vis[arm] = False
                    axd[arm] = float("nan")
                    phd[arm] = "none"
                    Ed[arm] = None
                    reasons[arm] = "sin_pose"
            else:
                for arm in ("left", "right"):
                    vis[arm] = wrist_visible(pose, arm)
                    ax = float(axis_l[vi] if arm == "left" else axis_r[vi])
                    inside = (
                        wrist_inside_torso(
                            pose,
                            arm,
                            w,
                            h,
                            coord_mode=coord_mode,
                            imgsz=align.inference_imgsz,
                            torso_margin=cfg_htb.torso_roi_margin,
                        )
                        if vis[arm]
                        else False
                    )
                    near, why = hand_near_body(
                        pose=pose,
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
                            pose,
                            arm,
                            w,
                            h,
                            coord_mode=coord_mode,
                            imgsz=align.inference_imgsz,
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
        finalize_body_confirmation(frames, fps_pose)
        if progress:
            progress(T, T)
        return cls(
            video=video,
            track=track,
            n_frames=T,
            fps=fps_pose,
            video_fps=vfps,
            align=align,
            fsm=fsm,
            axis_l=axis_l,
            axis_r=axis_r,
            torso_motion=motions,
            frames=frames,
        )


def finalize_body_confirmation(
    frames: list[FrameHybrid],
    fps: float,
    *,
    dwell_s: float = BODY_CONFIRM_DWELL_S,
) -> None:
    """Marca body_confirmed solo en tramos con mano al cuerpo ≥ dwell_s."""
    min_len = max(1, int(round(dwell_s * max(float(fps), 1e-6))))
    n = len(frames)
    for arm in ("left", "right"):
        active = [False] * n
        for a, b in runs_for_arm(frames, arm, "body", min_len):
            for i in range(a, b + 1):
                active[i] = True
        for i, fh in enumerate(frames):
            fh.body_confirmed[arm] = active[i]


def confirmed_body_spans(
    frames: list[FrameHybrid],
    fps: float,
    *,
    dwell_s: float = BODY_CONFIRM_DWELL_S,
) -> list[tuple[str, int, int, str, float]]:
    """(arm, i0, i1, zone_code, duration_s)."""
    min_len = max(1, int(round(dwell_s * max(float(fps), 1e-6))))
    dt = 1.0 / max(float(fps), 1e-6)
    out: list[tuple[str, int, int, str, float]] = []
    for arm in ("left", "right"):
        for a, b in runs_for_arm(frames, arm, "body", min_len):
            zones = [
                fh.body_zone.get(arm, "—")
                for fh in frames[a : b + 1]
                if fh.body.get(arm)
            ]
            zone = max(set(zones), key=zones.count) if zones else "—"
            out.append((arm, a, b, zone, (b - a + 1) * dt))
    return out


def runs_for_arm(frames: list[FrameHybrid], arm: str, key: str, min_len: int) -> list[tuple[int, int]]:
    mask = np.array([getattr(frames[i], key)[arm] for i in range(len(frames))], dtype=bool)
    out: list[tuple[int, int]] = []
    i, n = 0, len(mask)
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if j - i + 1 >= min_len:
            out.append((i, j))
        i = j + 1
    return out