"""Vetos semánticos sobre episodios arm_reach_fsm (p. ej. cesta / arrastre)."""
from __future__ import annotations

from typing import Any

import numpy as np

from pocket_filter.arm_reach_fsm import LS, RS, LE, RE, LW, RW, LH, RH

_WRIST = {"left": LW, "right": RW}
_SHO = {"left": LS, "right": RS}


def _torso_center(xy: np.ndarray) -> np.ndarray | None:
    sh = (xy[LS] + xy[RS]) / 2.0
    hp = (xy[LH] + xy[RH]) / 2.0
    if not (np.isfinite(sh).all() and np.isfinite(hp).all()):
        return None
    return (sh + hp) / 2.0


def _wrist_torso_dist(xy: np.ndarray, arm: str) -> float | None:
    c = _torso_center(xy)
    w = xy[_WRIST[arm]]
    if c is None or not np.isfinite(w).all():
        return None
    return float(np.linalg.norm(w[:2] - c[:2]))


def episode_carry_veto(
    ep: dict,
    *,
    arm: str,
    arm_data: dict,
    poses: np.ndarray,
    gu_min: float = 0.82,
    gu_frac: float = 0.62,
    wrist_below_frac: float = 0.55,
    tuck_ratio: float = 0.96,
) -> tuple[bool, str]:
    """
    Veto «cesta / asa»: brazo recto sostenido, muñeca baja y sin acercamiento al torso al recoger.
    """
    confirm = int(ep.get("confirm", ep.get("t_cross", ep.get("extend_start", 0))))
    hold_end = ep.get("hold_end")
    if hold_end is None:
        hold_end = ep.get("retract_end")
    if hold_end is None:
        return False, ""
    hold_end = int(hold_end)
    i0 = max(0, confirm)
    i1 = min(len(poses), hold_end + 1)
    if i1 <= i0:
        return False, ""

    gu_arr = arm_data.get("gu")
    straight = 0
    low_wrist = 0
    n = 0
    for t in range(i0, i1):
        P = poses[t]
        if not np.isfinite(P[_WRIST[arm], :2]).all():
            continue
        n += 1
        if gu_arr is not None and np.isfinite(gu_arr[t]) and float(gu_arr[t]) >= gu_min:
            straight += 1
        wy = float(P[_WRIST[arm], 1])
        sy = float(P[_SHO[arm], 1])
        if wy > sy - 0.02:
            low_wrist += 1
    if n < max(3, int(0.25 * (i1 - i0))):
        return False, ""

    if straight / n < gu_frac or low_wrist / n < wrist_below_frac:
        return False, ""

    rs = ep.get("retract_end")
    rc = ep.get("retract_confirm")
    he = int(ep.get("hold_end", hold_end))
    if rs is None or rc is None:
        return True, "carry_no_retract_close"
    r0 = int(he)
    r1 = min(len(poses), int(rc) + 1)
    d0 = _wrist_torso_dist(poses[r0], arm)
    d1 = _wrist_torso_dist(poses[max(r0, r1 - 1)], arm)
    if d0 is None or d1 is None:
        return True, "carry_no_retract_close"
    if d1 >= d0 * tuck_ratio:
        return True, "carry_no_torso_approach"
    return False, ""


def vetoed_spans_for_clip(
    fsm_result: dict,
    poses: np.ndarray,
    *,
    fps: float = 12.0,
    aspect: float = 16.0 / 9.0,
    gu_min: float = 0.82,
    gu_frac: float = 0.62,
    wrist_below_frac: float = 0.55,
    tuck_ratio: float = 0.96,
    settle_s: float = 3.5,
) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    spans.extend(
        stop_settle_veto_spans(
            fsm_result, poses, fps=fps, aspect=aspect, settle_s=settle_s
        )
    )
    T = len(poses)
    for arm in ("left", "right"):
        arm_data = fsm_result["arms"][arm]
        seen: set[tuple[int, int]] = set()
        for ep in arm_data.get("episodes") or []:
            fe = int(ep.get("extend_start", 0))
            ft = ep.get("retract_confirm")
            if ft is None:
                ft = ep.get("retract_end")
            if ft is None:
                ft = ep.get("hold_end", T - 1)
            ft = int(ft)
            key = (fe, ft)
            if key in seen:
                continue
            seen.add(key)
            veto, reason = episode_carry_veto(
                ep,
                arm=arm,
                arm_data=arm_data,
                poses=poses,
                gu_min=gu_min,
                gu_frac=gu_frac,
                wrist_below_frac=wrist_below_frac,
                tuck_ratio=tuck_ratio,
            )
            if veto:
                spans.append(
                    dict(
                        arm=arm,
                        frame_start=fe,
                        frame_end=min(ft, T - 1),
                        reason=reason,
                        frame_confirm=int(ep.get("confirm", fe)),
                    )
                )
    return spans


def frame_vetoed(frame_i: int, arm: str, spans: list[dict[str, Any]] | None) -> bool:
    if not spans:
        return False
    for sp in spans:
        if sp.get("arm") != arm:
            continue
        if int(sp["frame_start"]) <= frame_i <= int(sp["frame_end"]):
            return True
    return False


def _legacy_stop_ranges(poses: np.ndarray, fps: float, aspect: float) -> list[tuple[int, int]]:
    try:
        from har_actions.detect import detect_cotidian_actions
        from har_actions.pose import smooth
    except ImportError:
        return []
    acts = detect_cotidian_actions(smooth(poses, window=3), float(fps), float(aspect))
    return [(int(a.frame_start), int(a.frame_end)) for a in acts if a.id == "stop"]


def _lateral_arm_at_side(arm_data: dict, t: int) -> bool:
    """Brazos colgando al costado (sin alcance hacia delante): |pv| bajo y ph alto."""
    try:
        pv = float(arm_data["pv"][t])
        ph = float(arm_data["ph"][t])
        gu = float(arm_data["gu"][t])
    except (TypeError, ValueError, IndexError):
        return False
    if not (np.isfinite(pv) and np.isfinite(ph) and np.isfinite(gu)):
        return False
    return abs(pv) < 0.24 and ph >= 0.54 and gu >= 0.75


def frame_stop_settle_veto(
    frame_i: int,
    arm: str,
    fsm_result: dict,
    *,
    stop_ranges: list[tuple[int, int]] | None,
    fps: float,
    settle_s: float = 3.5,
) -> bool:
    """Tras pasar de caminar a parado, ignora HOLD lateral los primeros settle_s."""
    if not stop_ranges:
        return False
    arm_data = fsm_result["arms"][arm]
    st = int(arm_data["state"][frame_i])
    if st not in (1, 2):  # EXTENDING / EXTENDED_HOLD
        return False
    if not _lateral_arm_at_side(arm_data, frame_i):
        return False
    for s0, s1 in stop_ranges:
        if s0 <= frame_i <= s1:
            if (frame_i - s0) / max(float(fps), 1e-6) < settle_s:
                return True
    return False


def stop_settle_confirm_frame(
    frame_i: int,
    stop_ranges: list[tuple[int, int]] | None,
    fps: float,
    settle_s: float = 3.5,
) -> int:
    extra = frame_i
    if not stop_ranges:
        return extra
    for s0, s1 in stop_ranges:
        if s0 <= frame_i <= s1:
            settle_f = int(round(s0 + settle_s * float(fps)))
            extra = max(extra, settle_f)
            break
    return extra


def stop_settle_veto_spans(
    fsm_result: dict,
    poses: np.ndarray,
    *,
    fps: float,
    aspect: float,
    settle_s: float = 3.5,
) -> list[dict[str, Any]]:
    """Spans donde un HOLD es brazo al lado justo después de parar."""
    stops = _legacy_stop_ranges(poses, fps, aspect)
    if not stops:
        return []
    spans: list[dict[str, Any]] = []
    T = len(poses)
    for arm in ("left", "right"):
        st = fsm_result["arms"][arm]["state"]
        t = 0
        while t < T:
            if int(st[t]) != 2:
                t += 1
                continue
            t0 = t
            while t + 1 < T and int(st[t + 1]) == 2:
                t += 1
            t1 = t
            for s0, s1 in stops:
                if t0 > s1 or t1 < s0:
                    continue
                settle_end = int(round(s0 + settle_s * fps))
                vend = min(t1, settle_end, s1)
                if vend >= t0:
                    lateral = sum(
                        1
                        for k in range(t0, vend + 1)
                        if _lateral_arm_at_side(fsm_result["arms"][arm], k)
                    )
                    if lateral >= max(2, (vend - t0 + 1) // 2):
                        spans.append(
                            dict(
                                arm=arm,
                                frame_start=t0,
                                frame_end=vend,
                                reason="stop_settle_lateral",
                                frame_confirm=t0,
                            )
                        )
            t += 1
    return spans