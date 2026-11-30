"""Vista batch (clip completo) del detector arm_reach_fsm para el visor."""
from __future__ import annotations

import numpy as np

from pocket_filter.arm_reach_fsm import State
from pocket_filter.arm_reach_veto import (
    frame_stop_settle_veto,
    frame_vetoed,
    stop_settle_confirm_frame,
)

WRIST_ES = {"left": "izquierdo", "right": "derecho"}

_STATE_LABEL = {
    int(State.REST): "none",
    int(State.EXTENDING): "extended",
    int(State.EXTENDED_HOLD): "extended",
    int(State.RETRACTING): "retracting",
    int(State.RETRACTED): "tucked",
    int(State.UNKNOWN): "none",
}

_STATE_NOW_ES = {
    int(State.EXTENDING): "extendido",
    int(State.EXTENDED_HOLD): "extendido",
    int(State.RETRACTING): "recogiendo",
    int(State.RETRACTED): "recogido",
}


def _runs_where(st: np.ndarray, pred) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    n = len(st)
    i = 0
    while i < n:
        if not pred(int(st[i])):
            i += 1
            continue
        j = i
        while j + 1 < n and pred(int(st[j + 1])):
            j += 1
        runs.append((i, j))
        i = j + 1
    return runs


def _episode_confirm_at(arm_data: dict, frame_i: int, *, fallback: int) -> int:
    for ep in arm_data.get("episodes") or []:
        fe = int(ep.get("extend_start", 0))
        ft = ep.get("retract_confirm")
        if ft is None:
            ft = ep.get("retract_end")
        if ft is None:
            ft = ep.get("hold_end", fe)
        ft = int(ft)
        if fe <= frame_i <= ft:
            return int(ep.get("confirm", ep.get("t_cross", fe)))
    return fallback


def arm_phases_from_fsm(
    fsm_result: dict,
    fps: float,
    *,
    refined: bool = True,
    veto_spans: list[dict] | None = None,
    stop_ranges: list[tuple[int, int]] | None = None,
    settle_s: float = 3.5,
) -> list[dict]:
    """Gesto = inicio extensión (refinado) → fin recogida o fin de clip."""
    key = "state_refined" if refined else "state"
    fps = max(float(fps), 1e-6)
    T = len(fsm_result["gait"])
    phases: list[dict] = []

    for arm in ("left", "right"):
        arm_data = fsm_result["arms"][arm]
        st = arm_data[key]
        added: list[tuple[int, int]] = []

        for ep in arm_data.get("episodes") or []:
            fe = int(ep.get("extend_start", ep.get("t_cross", 0)))
            fc = int(ep.get("confirm", fe))
            ft = ep.get("retract_confirm")
            if ft is None:
                ft = ep.get("retract_end")
            open_end = ft is None
            if open_end:
                ft = int(ep.get("hold_end", T - 1))
            else:
                ft = int(ft)
            phases.append(
                _phase_row(
                    arm,
                    fe,
                    ft,
                    fps,
                    confirm_frame=fc,
                    open_end=open_end,
                    peak=ep.get("peak"),
                )
            )
            added.append((fe, ft))

        gesture_mask = np.isin(st, [State.EXTENDING, State.EXTENDED_HOLD, State.RETRACTING, State.RETRACTED])
        for fe, ft in _runs_where(st, lambda s: s in (int(State.EXTENDING), int(State.EXTENDED_HOLD))):
            if _overlaps_any(fe, ft, added):
                continue
            tuck_runs = _runs_where(
                st[fe:],
                lambda s: s in (int(State.RETRACTING), int(State.RETRACTED)),
            )
            if tuck_runs:
                rel_end = fe + tuck_runs[0][1]
                open_end = False
            else:
                rel_end = ft
                open_end = True
            phases.append(
                _phase_row(arm, fe, rel_end, fps, confirm_frame=fe, open_end=open_end, peak=None)
            )
            added.append((fe, rel_end))

    phases.sort(key=lambda p: (0 if p["wrist"] == "right" else 1, p["frame_extended"]))
    phases = _dedupe_phases(phases)
    if stop_ranges:
        for p in phases:
            fc = int(p.get("frame_confirm", p["frame_extended"]))
            fc = stop_settle_confirm_frame(fc, stop_ranges, fps, settle_s=settle_s)
            p["frame_confirm"] = fc
            p["t_confirm_s"] = round(fc / max(float(fps), 1e-6), 3)
    if veto_spans:
        phases = [p for p in phases if not _phase_vetoed(p, veto_spans)]
    return phases


def _phase_vetoed(phase: dict, veto_spans: list[dict]) -> bool:
    arm = phase.get("wrist")
    fe = int(phase.get("frame_extended", 0))
    for sp in veto_spans:
        if sp.get("arm") != arm:
            continue
        if int(sp["frame_start"]) <= fe <= int(sp["frame_end"]):
            return True
    return False


def _overlaps_any(fe: int, ft: int, spans: list[tuple[int, int]]) -> bool:
    for a, b in spans:
        if not (ft < a or fe > b):
            return True
    return False


def _dedupe_phases(phases: list[dict]) -> list[dict]:
    """Quita gestos casi iguales en el mismo brazo (se queda el más largo)."""
    if not phases:
        return phases
    out: list[dict] = []
    for p in sorted(phases, key=lambda x: (-(x["frame_tucked"] - x["frame_extended"]), x["frame_extended"])):
        arm = p["wrist"]
        fe, ft = p["frame_extended"], p["frame_tucked"]
        drop = False
        for k in out:
            if k["wrist"] != arm:
                continue
            if not (ft < k["frame_extended"] or fe > k["frame_tucked"]):
                drop = True
                break
        if not drop:
            out.append(p)
    out.sort(key=lambda p: (0 if p["wrist"] == "right" else 1, p["frame_extended"]))
    return out


def _phase_row(
    arm: str,
    fe: int,
    ft: int,
    fps: float,
    *,
    confirm_frame: int,
    open_end: bool,
    peak: float | None,
) -> dict:
    return {
        "wrist": arm,
        "wrist_es": WRIST_ES.get(arm, arm),
        "motivo": "ARM_REACH_FSM",
        "frame_extended": fe,
        "frame_tucked": ft,
        "frame_confirm": confirm_frame,
        "t_extended_s": round(fe / fps, 3),
        "t_confirm_s": round(confirm_frame / fps, 3),
        "t_tucked_s": round(ft / fps, 3),
        "action_duration_s": round(max(0.0, (ft - fe) / fps), 3),
        "open_end": open_end,
        "peak_E": None if peak is None else round(float(peak), 4),
    }


def _playhead_phase_for_arm(
    fsm_result: dict,
    arm: str,
    st: int,
    frame_i: int,
    arm_data: dict,
    *,
    veto_spans: list[dict] | None,
) -> str:
    if veto_spans and frame_vetoed(frame_i, arm, veto_spans):
        return "none"
    confirm = _episode_confirm_at(arm_data, frame_i, fallback=frame_i)
    if st == int(State.EXTENDING):
        return "none"
    if st == int(State.EXTENDED_HOLD) and frame_i < confirm:
        return "none"
    if st == int(State.EXTENDED_HOLD):
        stop_ranges = fsm_result.get("stop_ranges") or []
        cfg = fsm_result.get("cfg")
        fps = float(cfg.fps) if cfg is not None else 12.0
        if frame_stop_settle_veto(
            frame_i,
            arm,
            fsm_result,
            stop_ranges=stop_ranges,
            fps=fps,
        ):
            return "none"
    return _STATE_LABEL.get(st, "none")


def fsm_at_frame(
    fsm_result: dict | None,
    frame_i: int,
    *,
    refined: bool = False,
    veto_spans: list[dict] | None = None,
) -> dict:
    """Playhead en vivo: estado **online**; «extendido» solo desde confirm del episodio."""
    if fsm_result is None or frame_i < 0:
        return {"t_frame": frame_i, "phase": "none", "wrists_at_t": [], "per_arm": {}, "any_hold": False}
    if veto_spans is None:
        veto_spans = fsm_result.get("veto_spans")
    key = "state_refined" if refined else "state"
    per: dict = {}
    wrists: list[str] = []
    phase = "none"
    rank = -1
    rank_map = {"extended": 3, "retracting": 2, "tucked": 1, "none": 0}

    def better(p: str, r: int) -> None:
        nonlocal phase, rank
        if r > rank:
            rank = r
            phase = p

    fi_clip = int(np.clip(frame_i, 0, len(fsm_result["gait"]) - 1))
    for arm in ("left", "right"):
        arm_data = fsm_result["arms"][arm]
        st_arr = arm_data[key]
        fi = int(np.clip(frame_i, 0, len(st_arr) - 1))
        st = int(st_arr[fi])
        Ef = float(arm_data["Ef"][fi]) if np.isfinite(arm_data["Ef"][fi]) else None
        ph = _playhead_phase_for_arm(
            fsm_result, arm, st, fi, arm_data, veto_spans=veto_spans
        )
        per[arm] = {
            "state": st,
            "state_name": State(st).name if st in State._value2member_map_ else "?",
            "phase": ph,
            "E": Ef,
        }
        if ph != "none":
            wrists.append(arm)
            better(ph, rank_map.get(ph, 0))

    any_hold = False
    fi = int(np.clip(frame_i, 0, len(fsm_result["gait"]) - 1))
    for a in ("left", "right"):
        arm_data = fsm_result["arms"][a]
        st = int(arm_data["state"][fi])
        if st != int(State.EXTENDED_HOLD):
            continue
        confirm = _episode_confirm_at(arm_data, fi, fallback=fi)
        if fi < confirm:
            continue
        if veto_spans and frame_vetoed(fi, a, veto_spans):
            continue
        stop_ranges = fsm_result.get("stop_ranges") or []
        cfg = fsm_result.get("cfg")
        fps = float(cfg.fps) if cfg is not None else 12.0
        if frame_stop_settle_veto(
            fi, a, fsm_result, stop_ranges=stop_ranges, fps=fps
        ):
            continue
        any_hold = True
        break

    return {
        "t_frame": fi_clip,
        "phase": phase,
        "wrists_at_t": wrists,
        "per_arm": per,
        "any_hold": any_hold,
    }


def fsm_now_label_es(
    fsm_result: dict | None,
    frame_i: int,
    *,
    refined: bool = False,
    veto_spans: list[dict] | None = None,
) -> str | None:
    if fsm_result is None:
        return None
    ph = fsm_at_frame(fsm_result, frame_i, refined=refined, veto_spans=veto_spans)
    lbl_map = {"extended": "extendido", "retracting": "recogiendo", "tucked": "recogido"}
    return lbl_map.get(ph.get("phase") or "none")