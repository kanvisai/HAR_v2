"""Gemini proposal, code copied verbatim from the attachment (only the module docstring added)."""
from enum import Enum
import math
import numpy as np


class ArmState(Enum):
    REST = 0
    EXTENDING = 1
    EXTENDED_HOLD = 2
    RETRACTING = 3
    RETRACTED = 4


def compute_frame_score(pose_frame, arm="right", aspect=16 / 9, L_ema=None):
    """
    Computes the raw extension score E_raw(t) and updates the stabilized torso scale L_ema.
    pose_frame: np.ndarray of shape (8, 2) with NaNs for invalid keypoints.
      0: L_sh, 1: R_sh, 2: L_el, 3: R_el, 4: L_wr, 5: R_wr, 6: L_hip, 7: R_hip
    """
    if arm == "left":
        i_s, i_e, i_w, i_h = 0, 2, 4, 6
    else:
        i_s, i_e, i_w, i_h = 1, 3, 5, 7

    pts = pose_frame.copy()
    pts[:, 0] *= aspect  # Aspect-ratio correction

    S, E, W, H = pts[i_s], pts[i_e], pts[i_w], pts[i_h]
    if np.isnan(S).any() or np.isnan(E).any() or np.isnan(W).any():
        return False, 0.0, L_ema

    # 1. Stabilized torso scale L_t
    S_L, S_R, H_L, H_R = pts[0], pts[1], pts[6], pts[7]
    sh_valid = not (np.isnan(S_L).any() or np.isnan(S_R).any())
    hip_valid = not (np.isnan(H_L).any() or np.isnan(H_R).any())

    w_sh = np.linalg.norm(S_R - S_L) if sh_valid else 0.0
    if sh_valid and hip_valid:
        l_torso = np.linalg.norm(0.5 * (S_L + S_R) - 0.5 * (H_L + H_R))
    elif not np.isnan(H).any():
        l_torso = np.linalg.norm(S - H)
    else:
        l_torso = 0.0

    L_raw = max(l_torso, 1.6 * w_sh, 1e-3)
    if L_raw <= 1e-3 and L_ema is None:
        return False, 0.0, L_ema
    L_curr = L_raw if L_ema is None else (0.15 * L_raw + 0.85 * L_ema)

    # 2. Normalized features
    s_t = abs(W[0] - E[0]) / L_curr
    r_t = np.linalg.norm(W - S) / L_curr

    # Perpendicular distance from W to torso segment (S -> H)
    if not np.isnan(H).any():
        axis_vec = H - S
        axis_len = max(np.linalg.norm(axis_vec), 1e-6)
        cross_2d = abs(axis_vec[0] * (W[1] - S[1]) - axis_vec[1] * (W[0] - S[0]))
        a_t = (cross_2d / axis_len) / L_curr
    else:
        a_t = abs(W[0] - S[0]) / L_curr

    # Elbow angle (degrees)
    v1, v2 = S - E, W - E
    denom = max(np.linalg.norm(v1) * np.linalg.norm(v2), 1e-6)
    cos_ang = np.clip(np.dot(v1, v2) / denom, -1.0, 1.0)
    elbow_deg = math.degrees(math.acos(cos_ang))

    # 3. Continuous extension score
    E_raw = 0.45 * s_t + 0.35 * a_t + 0.20 * max(0.0, r_t - 0.55)
    if elbow_deg < 105.0:
        E_raw *= 0.70

    return True, float(E_raw), float(L_curr)


def run_arm_fsm_online(poses, fps, arm="right", aspect=16 / 9, walk_mask=None):
    """
    poses: np.ndarray of shape (T, 8, 2) with NaNs for invalid keypoints.
    Returns:
      - states_out: list[ArmState] of length T (for immediate UI overlay)
      - events: list[tuple] of (event_type, t_extend_start, t_current) for Layer B
    """
    T = len(poses)
    N_ext = max(1, math.ceil(0.45 * fps))
    N_ret = max(1, math.ceil(0.35 * fps))
    N_rest = max(1, math.ceil(0.25 * fps))
    G_max = max(2, int(0.12 * fps))

    TH_HIGH_BASE = 0.32
    TH_LOW_BASE = 0.20

    state = ArmState.REST
    cnt_ext = cnt_ret = cnt_rest = gap_cnt = 0
    E_ema = 0.0
    E_peak = 0.0
    L_ema = None
    t_ext_start = None

    states_out = []
    events = []

    for t in range(T):
        valid, E_raw, L_ema = compute_frame_score(poses[t], arm, aspect, L_ema)

        # 1. Gap management
        if not valid:
            gap_cnt += 1
            if gap_cnt <= G_max:
                E_curr = E_ema  # LOCF: preserve score and active dwell counters
            else:
                state = ArmState.REST
                cnt_ext = cnt_ret = cnt_rest = 0
                E_curr = 0.0
                E_peak = 0.0
                states_out.append(state)
                continue
        else:
            gap_cnt = 0
            E_ema = 0.40 * E_raw + 0.60 * E_ema if t > 0 else E_raw
            E_curr = E_ema

        # 2. Walking veto threshold scaling
        is_walking = bool(walk_mask[t]) if walk_mask is not None else False
        th_high = TH_HIGH_BASE * (1.35 if is_walking else 1.0)
        th_low = TH_LOW_BASE * (1.20 if is_walking else 1.0)

        # 3. FSM transitions
        if state == ArmState.REST:
            if E_curr >= th_high:
                state = ArmState.EXTENDING
                cnt_ext = 1
                E_peak = E_curr
                t_ext_start = t

        elif state == ArmState.EXTENDING:
            E_peak = max(E_peak, E_curr)
            if E_curr >= th_high:
                cnt_ext += 1
                if cnt_ext >= N_ext:
                    state = ArmState.EXTENDED_HOLD
                    events.append(("EXTEND_START", t_ext_start, t))
            elif E_curr < th_low:
                state = ArmState.REST
                cnt_ext = 0
                E_peak = 0.0

        elif state == ArmState.EXTENDED_HOLD:
            E_peak = max(E_peak, E_curr)
            retract_th = max(th_low, 0.55 * E_peak)
            if E_curr <= retract_th:
                state = ArmState.RETRACTING
                cnt_ret = 1

        elif state == ArmState.RETRACTING:
            retract_th = max(th_low, 0.55 * E_peak)
            if E_curr <= retract_th:
                cnt_ret += 1
                if cnt_ret >= N_ret:
                    state = ArmState.RETRACTED
                    cnt_rest = 1
                    events.append(("RETRACT_END", t_ext_start, t))
            elif E_curr >= th_high:
                # Transient dip: return to active hold
                state = ArmState.EXTENDED_HOLD
                cnt_ret = 0

        elif state == ArmState.RETRACTED:
            cnt_rest += 1
            if cnt_rest >= N_rest:
                state = ArmState.REST
                cnt_ext = cnt_ret = cnt_rest = 0
                E_peak = 0.0

        states_out.append(state)

    return states_out, events
