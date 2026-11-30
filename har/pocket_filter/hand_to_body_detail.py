"""Detalle temporal y por brazo de hand_to_body para HAR2 / C3 / UI."""
from __future__ import annotations

import numpy as np

from pocket_filter.confidence import MOTIVE_BASE, _evidence_strength
from pocket_filter.config import PocketConfig, load_pocket_config
from pocket_filter.evaluate import (
    ELBOW_L,
    ELBOW_R,
    HIP_L,
    HIP_R,
    SHOULDER_L,
    SHOULDER_R,
    WRIST_L,
    WRIST_R,
    _dist_series,
    _wrist_axis_series,
)
from pocket_filter.masks import frame_exportable_mask
from pocket_filter.types import PocketResult, PairEvidence

WRIST_ES = {"left": "izquierdo", "right": "derecho"}
SIDES_ES = {
    "none": "ninguno",
    "left": "izquierdo",
    "right": "derecho",
    "both": "ambos",
}


def pair_has_extension_arc(pair: PairEvidence, cfg: PocketConfig) -> bool:
    """
    Gesto HTB = brazo extendido (alejado) y luego recogido hacia el cuerpo.
    No basta con estar cerca del torso al caminar.
    """
    if pair.motivo == "CONTACTO_BOLSILLO":
        if pair.t_entrada is None:
            return False
        if pair.d_entrada is not None and float(pair.d_entrada) <= cfg.deep_contact_r:
            return True
        if pair.t_origen is None:
            return False
        if float(pair.t_entrada) <= float(pair.t_origen):
            return False
        if pair.d_origen is not None and float(pair.d_origen) < cfg.r_far:
            return False
        if pair.approach_delta is not None and float(pair.approach_delta) < cfg.delta_tuck_extra:
            return False
        return True

    if pair.t_origen is None or pair.t_entrada is None:
        return False
    if float(pair.t_entrada) <= float(pair.t_origen):
        return False

    if pair.motivo == "ACERCAMIENTO_EJE_TORSO":
        if pair.d_origen is None or float(pair.d_origen) < cfg.axis_extend_min:
            return False
        if pair.approach_delta is None or float(pair.approach_delta) < cfg.axis_delta_min:
            return False
        if pair.d_entrada is not None and float(pair.d_entrada) > cfg.axis_tuck_max:
            return False
        return True

    if pair.motivo == "APROXIMACION_OBSERVADA":
        if pair.d_origen is None or float(pair.d_origen) < cfg.r_far:
            return False
        if pair.approach_delta is None or float(pair.approach_delta) < cfg.delta_min:
            return False
        return True

    return False


def _pair_confidence(pair: PairEvidence, cfg: PocketConfig) -> float:
    base = MOTIVE_BASE.get(pair.motivo, 0.5)
    return round(max(0.0, min(1.0, base * _evidence_strength(pair, cfg))), 4)


def _pair_timings(
    pair: PairEvidence,
    *,
    clip_near_dwell_s: float,
    is_best: bool,
) -> tuple[float | None, float | None]:
    """(gesto extendido→cerca, tiempo cerca del cuerpo/bolsillo)."""
    gesture_s: float | None = None
    near_s: float | None = None
    if pair.t_origen is not None and pair.t_entrada is not None:
        gesture_s = max(0.0, float(pair.t_entrada) - float(pair.t_origen))
    if pair.t_entrada is not None and pair.t_retirada is not None:
        near_s = max(0.0, float(pair.t_retirada) - float(pair.t_entrada))
    elif is_best and clip_near_dwell_s > 0:
        near_s = float(clip_near_dwell_s)
    return gesture_s, near_s


def _shoulder_width(poses: np.ndarray, t: int, aspect: float) -> float:
    p = poses[t]
    if not np.isfinite(p[SHOULDER_L:SHOULDER_R + 1]).all():
        return np.nan
    a = p[SHOULDER_L].copy()
    b = p[SHOULDER_R].copy()
    a[0] *= aspect
    b[0] *= aspect
    return float(np.linalg.norm(b - a))


def _wrist_lateral_spread_series(
    poses: np.ndarray,
    wrist_ix: int,
    elbow_ix: int,
    aspect: float,
) -> np.ndarray:
    """
    Separación lateral muñeca–codo (|Δx|), normalizada por ancho de hombros.
    Sirve con brazo abajo, horizontal o arriba: en extensión la muñeca se aleja
  del codo en el plano de la imagen.
    """
    t = len(poses)
    spread = np.full(t, np.nan)
    for i in range(t):
        p = poses[i]
        if not np.isfinite(p[elbow_ix]).all() or not np.isfinite(p[wrist_ix]).all():
            continue
        sw = _shoulder_width(poses, i, aspect)
        if not np.isfinite(sw) or sw < 1e-6:
            continue
        el = p[elbow_ix].copy()
        wr = p[wrist_ix].copy()
        el[0] *= aspect
        wr[0] *= aspect
        spread[i] = float(abs(wr[0] - el[0]) / sw)
    return spread


def _elbow_angle_series(poses: np.ndarray, wrist_ix: int, aspect: float) -> np.ndarray:
    if wrist_ix == WRIST_L:
        s_ix, e_ix = SHOULDER_L, ELBOW_L
    else:
        s_ix, e_ix = SHOULDER_R, ELBOW_R
    t = len(poses)
    ang = np.full(t, np.nan)
    for i in range(t):
        p = poses[i]
        if not np.isfinite(p[s_ix:e_ix + 1]).all() or not np.isfinite(p[wrist_ix]).all():
            continue
        sh, el, wr = p[s_ix].copy(), p[e_ix].copy(), p[wrist_ix].copy()
        for v in (sh, el, wr):
            v[0] *= aspect
        u, v = sh - el, wr - el
        nu, nv = float(np.linalg.norm(u)), float(np.linalg.norm(v))
        if nu < 1e-8 or nv < 1e-8:
            continue
        cos = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
        ang[i] = float(np.degrees(np.arccos(cos)))
    return ang


def _runs_min_len(mask: np.ndarray, min_len: int) -> list[tuple[int, int]]:
    """Tramos consecutivos True con longitud ≥ min_len; devuelve (inicio, fin) inclusivos."""
    if min_len < 1:
        min_len = 1
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if not mask[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and mask[j + 1]:
            j += 1
        if j - i + 1 >= min_len:
            runs.append((i, j))
        i = j + 1
    return runs


def _wrist_kinematics(
    poses: np.ndarray,
    wrist_ix: int,
    pocket_ix: int,
    shoulder_ix: int,
    *,
    aspect: float,
    frame_height: float,
    cfg: PocketConfig,
    exportable: np.ndarray,
    keypoint_conf: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = len(poses)
    eval_mask = np.ones(t, dtype=bool)
    d, valid, _ln, _hip = _dist_series(
        poses,
        wrist_ix,
        pocket_ix,
        aspect,
        frame_height,
        cfg,
        eval_mask,
        exportable,
        keypoint_conf,
    )
    axis = _wrist_axis_series(poses, wrist_ix, shoulder_ix, pocket_ix, aspect)
    use = valid & np.isfinite(d) & np.isfinite(axis)
    return d, axis, use


def _episode_dict(
    *,
    wrist: str,
    motivo: str,
    i_ext: int,
    i_rec: int,
    d: np.ndarray,
    axis: np.ndarray,
    fps: float,
    t_offset_s: float,
) -> dict:
    t_ext = i_ext / max(fps, 1e-6) + t_offset_s
    t_rec = i_rec / max(fps, 1e-6) + t_offset_s
    return {
        "wrist": wrist,
        "wrist_es": WRIST_ES.get(wrist, wrist),
        "motivo": motivo,
        "frame_extended": i_ext,
        "frame_tucked": i_rec,
        "t_extended_s": round(t_ext, 3),
        "t_tucked_s": round(t_rec, 3),
        "action_duration_s": round(max(0.0, t_rec - t_ext), 3),
        "d_extended": round(float(d[i_ext]), 4),
        "d_tucked": round(float(d[i_rec]), 4),
        "axis_extended": round(float(axis[i_ext]), 4),
        "axis_tucked": round(float(axis[i_rec]), 4),
        "axis_delta": round(float(axis[i_ext]) - float(axis[i_rec]), 4),
        "d_delta": round(float(d[i_ext]) - float(d[i_rec]), 4),
    }


def _pocket_extend_tuck_episode(
    wrist: str,
    d: np.ndarray,
    axis: np.ndarray,
    use: np.ndarray,
    t: int,
    *,
    fps: float,
    cfg: PocketConfig,
    t_offset_s: float,
) -> dict | None:
    """Arco clásico: pico de distancia al bolsillo → pegado (d ≤ r_near)."""
    d_max = float(np.nanmax(d[use]))
    if d_max < cfg.r_far:
        return None
    peak_floor = max(cfg.r_far, 0.92 * d_max)
    peak_idx = np.where(use & (d >= peak_floor))[0]
    if len(peak_idx) == 0:
        return None
    i_ext = int(peak_idx[len(peak_idx) // 2])

    i_tuck: int | None = None
    need = max(1, int(cfg.contact_consecutive))
    for i in range(i_ext + need, t):
        if not use[i]:
            continue
        win = slice(i - need + 1, i + 1)
        if not use[win].all():
            continue
        if np.all(d[win] <= cfg.r_near) and np.all(axis[win] <= cfg.tuck_axis_max):
            i_tuck = i - need + 1
            break

    pocket_tuck = i_tuck is not None
    if i_tuck is None:
        tail = d.copy()
        tail[: i_ext + 1] = np.inf
        tail[~use] = np.inf
        if not np.isfinite(tail).any():
            return None
        i_tuck = int(np.argmin(tail))

    if i_tuck <= i_ext:
        return None

    motivo = "POCKET_EXTEND_TUCK" if pocket_tuck else "POCKET_EXTEND_NEAREST"
    return _episode_dict(
        wrist=wrist,
        motivo=motivo,
        i_ext=i_ext,
        i_rec=i_tuck,
        d=d,
        axis=axis,
        fps=fps,
        t_offset_s=t_offset_s,
    )


def _concat_extend_retract_episodes(
    wrist: str,
    poses: np.ndarray,
    d: np.ndarray,
    axis: np.ndarray,
    use: np.ndarray,
    t: int,
    *,
    fps: float,
    cfg: PocketConfig,
    t_offset_s: float,
    aspect: float,
) -> list[dict]:
    """
    Extensión + recogida sostenidas en el tiempo:

    - Extensión: muñeca claramente más lateral que el codo + alejamiento del eje torso.
    - Recogida: lateral y eje vuelven a reposo durante ``gesture_tuck_dwell_s``.
    """
    wrist_ix = WRIST_L if wrist == "left" else WRIST_R
    elbow_ix = ELBOW_L if wrist == "left" else ELBOW_R
    spread = _wrist_lateral_spread_series(poses, wrist_ix, elbow_ix, aspect)
    elbow_deg = _elbow_angle_series(poses, wrist_ix, aspect)
    use_k = use & np.isfinite(spread) & np.isfinite(elbow_deg) & np.isfinite(axis)

    ext_need = max(2, int(round(cfg.gesture_extend_dwell_s * fps)))
    tuck_need = max(2, int(round(cfg.gesture_tuck_dwell_s * fps)))
    min_total = max(cfg.gesture_min_total_s, cfg.gesture_extend_dwell_s + cfg.gesture_tuck_dwell_s * 0.5)
    min_sep = max(2, int(round(0.4 * fps)))
    win_after = max(ext_need, int(round(cfg.approach_window_s * fps)))

    extend_mask = (
        use_k
        & (spread >= cfg.wrist_lateral_extend_min)
        & (
            (axis >= cfg.axis_extend_min * 0.88)
            | (elbow_deg >= cfg.extend_elbow_deg_min)
        )
    )
    out: list[dict] = []
    last_start = -10_000
    for run_start, run_end in _runs_min_len(extend_mask, ext_need):
        if run_start - last_start < min_sep:
            continue
        win = slice(run_start, run_end + 1)
        spread_peak = float(np.nanmax(spread[win]))
        if spread_peak < cfg.wrist_lateral_extend_min:
            continue

        pre = max(0, run_start - int(0.6 * fps))
        pre_slice = spread[pre:run_start]
        pre_finite = pre_slice[np.isfinite(pre_slice)]
        baseline = float(np.median(pre_finite)) if len(pre_finite) else 0.0
        if spread_peak < baseline + cfg.wrist_lateral_extend_min * 0.5:
            continue

        tuck_level = max(cfg.wrist_lateral_tuck_max, spread_peak * 0.52)
        search_end = min(t - 1, run_end + win_after)
        tuck_local = use_k & (
            (spread <= tuck_level) | (axis <= cfg.axis_tuck_max)
        )
        tuck_local[: run_end + 1] = False
        tuck_local[search_end + 1 :] = False
        tuck_runs = _runs_min_len(tuck_local, tuck_need)
        tuck_runs = [r for r in tuck_runs if r[0] > run_end]
        if not tuck_runs:
            continue
        tuck_start, tuck_end = tuck_runs[0]

        axis_ext = float(np.nanmax(axis[win]))
        axis_tuck = float(np.nanmin(axis[tuck_start : tuck_end + 1]))
        spread_tuck = float(np.nanmin(spread[tuck_start : tuck_end + 1]))
        axis_drop = axis_ext - axis_tuck
        spread_drop = spread_peak - spread_tuck
        if axis_drop < cfg.axis_delta_min * 0.75 and spread_drop < cfg.wrist_lateral_extend_min * 0.45:
            continue

        total_s = (tuck_end - run_start + 1) / max(fps, 1e-6)
        if total_s < min_total:
            continue

        i_axis_peak = int(run_start + int(np.nanargmax(axis[win])))
        tuck_win = slice(tuck_start, tuck_end + 1)
        i_axis_low = int(tuck_start + int(np.nanargmin(axis[tuck_win])))
        ep = _episode_dict(
            wrist=wrist,
            motivo="CONCAT_EXTEND_RETRACT",
            i_ext=run_start,
            i_rec=tuck_end,
            d=d,
            axis=axis,
            fps=fps,
            t_offset_s=t_offset_s,
        )
        ep["lateral_peak"] = round(spread_peak, 4)
        ep["lateral_tucked"] = round(spread_tuck, 4)
        ep["frame_extended"] = run_start
        ep["frame_tucked"] = tuck_end
        ep["axis_extended"] = round(float(axis[i_axis_peak]), 4)
        ep["axis_tucked"] = round(float(axis[i_axis_low]), 4)
        ep["axis_delta"] = round(float(axis[i_axis_peak]) - float(axis[i_axis_low]), 4)
        ep["t_extended_s"] = round(run_start / max(fps, 1e-6) + t_offset_s, 3)
        ep["t_tucked_s"] = round(tuck_end / max(fps, 1e-6) + t_offset_s, 3)
        ep["action_duration_s"] = round(max(0.0, ep["t_tucked_s"] - ep["t_extended_s"]), 3)
        out.append(ep)
        last_start = run_start
    out.sort(key=lambda e: e["frame_extended"])
    return out


def _dedupe_episodes(episodes: list[dict], *, min_sep: int = 5) -> list[dict]:
    if len(episodes) <= 1:
        return episodes
    episodes = sorted(episodes, key=lambda e: (-(e.get("axis_delta") or 0), e["frame_extended"]))
    kept: list[dict] = []
    for ep in episodes:
        fe, ft = ep["frame_extended"], ep["frame_tucked"]
        overlap = False
        for k in kept:
            if not (ft < k["frame_extended"] - min_sep or fe > k["frame_tucked"] + min_sep):
                overlap = True
                break
        if not overlap:
            kept.append(ep)
    kept.sort(key=lambda e: e["frame_extended"])
    return kept


def concat_episode_at_frame(detail: dict, frame_i: int) -> list[dict]:
    """Episodios concat activos en el frame (extensión → recogida)."""
    out: list[dict] = []
    for ap in detail.get("arm_phases") or []:
        if ap.get("motivo") != "CONCAT_EXTEND_RETRACT":
            continue
        fe, ft = ap.get("frame_extended"), ap.get("frame_tucked")
        if fe is None or ft is None:
            continue
        if int(fe) <= int(frame_i) <= int(ft):
            out.append(ap)
    return out


def compute_arm_extend_tuck_phases(
    poses: np.ndarray,
    *,
    fps: float,
    aspect: float = 16.0 / 9.0,
    frame_height: float = 1080.0,
    cfg: PocketConfig | None = None,
    t_offset_s: float = 0.0,
    row_mask: np.ndarray | None = None,
    keypoint_conf: np.ndarray | None = None,
    include_concat: bool = True,
) -> list[dict]:
    """
    Fases del gesto por brazo:

    - **POCKET_***: pico de distancia al bolsillo y acercamiento (ideal: d ≤ r_near).
    - **CONCAT_EXTEND_RETRACT**: pico de eje (brazo extendido) y caída posterior
      dentro de ``approach_window_s`` (hand-to-body sin bolsillo en métrica ``d``).
    """
    if poses is None or len(poses) == 0:
        return []
    cfg = cfg or load_pocket_config()
    t = len(poses)
    exportable = frame_exportable_mask(t, row_mask)
    out: list[dict] = []

    for wrist, wrist_ix, pocket_ix, shoulder_ix in (
        ("left", WRIST_L, HIP_L, 0),
        ("right", WRIST_R, HIP_R, SHOULDER_R),
    ):
        d, axis, use = _wrist_kinematics(
            poses,
            wrist_ix,
            pocket_ix,
            shoulder_ix,
            aspect=aspect,
            frame_height=frame_height,
            cfg=cfg,
            exportable=exportable,
            keypoint_conf=keypoint_conf,
        )
        if use.sum() < 4:
            continue

        wrist_eps: list[dict] = []
        pocket_ep = _pocket_extend_tuck_episode(
            wrist, d, axis, use, t, fps=fps, cfg=cfg, t_offset_s=t_offset_s
        )
        if pocket_ep is not None and pocket_ep["motivo"] == "POCKET_EXTEND_TUCK":
            wrist_eps.append(pocket_ep)

        if include_concat:
            wrist_eps.extend(
                _concat_extend_retract_episodes(
                    wrist,
                    poses,
                    d,
                    axis,
                    use,
                    t,
                    fps=fps,
                    cfg=cfg,
                    t_offset_s=t_offset_s,
                    aspect=aspect,
                )
            )
        elif pocket_ep is not None:
            wrist_eps.append(pocket_ep)

        out.extend(_dedupe_episodes(wrist_eps))
    return out


def _sides_label(wrists: set[str]) -> str:
    if "left" in wrists and "right" in wrists:
        return "both"
    if "left" in wrists:
        return "left"
    if "right" in wrists:
        return "right"
    return "none"


def build_hand_to_body_detail(
    result: PocketResult,
    cfg: PocketConfig | None = None,
) -> dict:
    """
    Resumen por brazo con arco extensión→recogida. Solo esas parejas cuentan para UI/auditoría.
    """
    cfg = cfg or load_pocket_config()
    clip_conf = float(result.hand_to_body_confidence)
    arms: list[dict] = []
    seen_wrist: set[str] = set()

    for pair in result.pairs:
        if pair.verdict != "COMPATIBLE":
            continue
        has_arc = pair_has_extension_arc(pair, cfg)
        if has_arc and pair.wrist in seen_wrist:
            continue
        if has_arc:
            seen_wrist.add(pair.wrist)
        is_best = result.best_pair is not None and pair is result.best_pair
        gesture_s, near_s = _pair_timings(
            pair,
            clip_near_dwell_s=result.kin_near_dwell_s,
            is_best=is_best,
        )
        t0 = pair.t_origen if pair.t_origen is not None else pair.t_entrada
        t1 = pair.t_retirada if pair.t_retirada is not None else pair.t_entrada
        arms.append(
            {
                "wrist": pair.wrist,
                "wrist_es": WRIST_ES.get(pair.wrist, pair.wrist),
                "pocket": pair.pocket,
                "motivo": pair.motivo,
                "confidence": _pair_confidence(pair, cfg),
                "has_extension_arc": has_arc,
                "gesture_duration_s": None if gesture_s is None else round(gesture_s, 3),
                "near_body_duration_s": None if near_s is None else round(near_s, 3),
                "t_start_s": None if t0 is None else round(float(t0), 3),
                "t_end_s": None if t1 is None else round(float(t1), 3),
                "approach_interval_s": [
                    round(float(pair.t_origen), 3) if pair.t_origen is not None else None,
                    round(float(pair.t_entrada), 3) if pair.t_entrada is not None else None,
                ],
                "interval_s": [
                    round(float(t0), 3) if t0 is not None else None,
                    round(float(t1), 3) if t1 is not None else None,
                ],
                "d_origin": None if pair.d_origen is None else round(float(pair.d_origen), 4),
                "d_entry": None if pair.d_entrada is None else round(float(pair.d_entrada), 4),
            }
        )

    arc_arms = [a for a in arms if a["has_extension_arc"]]
    wrists = {a["wrist"] for a in arc_arms}
    has_valid_arc = len(arc_arms) > 0

    return {
        "active": bool(result.hand_to_body) and has_valid_arc,
        "raw": bool(result.hand_to_body_raw),
        "geom_only_near_body": bool(result.hand_to_body_raw) and not has_valid_arc,
        "tier": result.htb_tier,
        "sides": _sides_label(wrists),
        "sides_es": SIDES_ES.get(_sides_label(wrists), _sides_label(wrists)),
        "clip_confidence": round(clip_conf, 4),
        "motivo": result.motivo,
        "arms": arc_arms,
        "arms_rejected_near_only": [
            {k: a[k] for k in ("wrist", "motivo", "d_origin", "d_entry") if k in a}
            for a in arms
            if not a["has_extension_arc"]
        ],
    }


def arms_in_approach_at(detail: dict, t_s: float) -> list[dict]:
    """Brazos cuyo arco extensión→recogida incluye el instante ``t_s``."""
    out: list[dict] = []
    for arm in detail.get("arms") or []:
        iv = arm.get("approach_interval_s") or [None, None]
        start, end = iv[0], iv[1]
        if start is None or end is None:
            continue
        if float(start) <= t_s <= float(end):
            out.append(arm)
    return out


def arms_in_action_span_at(detail: dict, t_s: float) -> list[dict]:
    """Brazos entre ``t_extended`` y ``t_tucked`` (métrica por fases)."""
    out: list[dict] = []
    for ap in detail.get("arm_phases") or []:
        te, tt = ap.get("t_extended_s"), ap.get("t_tucked_s")
        if te is None or tt is None:
            continue
        if float(te) <= t_s <= float(tt):
            out.append(ap)
    return out


def detail_at_time(detail: dict, t_s: float) -> dict:
    """
    Fase en el instante: extendido / recogiendo / pegado / entre eventos.
    Prioriza ``arm_phases`` (fases puras); si no, el arco HAR2 ``arms``.
    """
    phase_arms = arms_in_action_span_at(detail, t_s)
    live = arms_in_approach_at(detail, t_s)
    active_now: list[str] = []
    phase = "none"

    for ap in detail.get("arm_phases") or []:
        wrist = ap.get("wrist")
        if not wrist:
            continue
        te, tt = ap.get("t_extended_s"), ap.get("t_tucked_s")
        dt = 1.0 / 24.0
        if te is not None and abs(t_s - float(te)) <= dt:
            phase = "extended"
            active_now.append(wrist)
        elif tt is not None and abs(t_s - float(tt)) <= dt:
            phase = "tucked"
            active_now.append(wrist)
        elif te is not None and tt is not None and float(te) < t_s < float(tt):
            phase = "retracting"
            if wrist not in active_now:
                active_now.append(wrist)

    if phase == "none" and phase_arms:
        phase = "retracting"
        active_now = [a.get("wrist") for a in phase_arms if a.get("wrist")]
    if phase == "none" and live:
        phase = "approach"
        active_now = [a["wrist"] for a in live]

    return {
        "t_s": round(t_s, 3),
        "wrists_at_t": active_now,
        "phase": phase,
        "arms_at_t": phase_arms or live,
    }