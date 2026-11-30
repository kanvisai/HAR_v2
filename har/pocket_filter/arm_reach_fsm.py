"""
arm_reach_fsm.py -- online arm extend / retract detector (reference implementation)

Input : poses (T, 8, 2|3)  [LS, RS, LE, RE, LW, RW, LH, RH], normalised image coords,
        optional 3rd channel = confidence (<0.5 -> NaN).
Output: per-arm, per-frame state (online, causal) + events + episode descriptors.

Design (see the proposal document):
  * primary evidence uses ONLY shoulder + wrist in a torso-attached frame, so a
    missing elbow does not break the run (the "frame 166" problem);
  * scale = causal running MEDIAN of torso length (not shoulder width);
  * evidence E(t) = excursion of the wrist from the "hanging" anchor, in torso lengths,
    multiplied by a soft "arm is unfolded" gate built from the elbow (optional);
  * Schmitt-trigger FSM, dwell in SECONDS, short gaps bridged, long gaps -> UNKNOWN
    (retraction is never inferred from missing data), resume within tau_gap_resume;
  * walking context = soft multiplier on the entry threshold, never a hard veto.
Pure numpy, O(T), deterministic.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Optional

import numpy as np


class State(IntEnum):
    UNKNOWN = -1
    REST = 0
    EXTENDING = 1
    EXTENDED_HOLD = 2
    RETRACTING = 3
    RETRACTED = 4


LS, RS, LE, RE, LW, RW, LH, RH = range(8)
# (shoulder, elbow, wrist, ipsilateral hip)
ARM_IDX = {"left": (LS, LE, LW, LH), "right": (RS, RE, RW, RH)}


@dataclass
class ReachConfig:
    fps: float = 24.0
    aspect: float = 16.0 / 9.0
    conf_min: float = 0.5
    # ---- time constants [s] (converted to frames with ceil(tau * fps))
    tau_ext: float = 0.40          # dwell above th_enter that confirms EXTENDED_HOLD
    tau_exit: float = 0.12         # dwell below exit threshold that starts RETRACTING
    tau_ret: float = 0.30          # dwell below th_exit that confirms RETRACTED
    tau_rest: float = 0.25         # RETRACTED -> REST
    tau_ret_max: float = 1.50      # max time spent in RETRACTING before a forced decision
    tau_gap_bridge: float = 0.12   # gaps up to this are bridged (LOCF), min 2 frames
    tau_gap_resume: float = 1.00   # UNKNOWN may resume the previous state within this
    tau_scale: float = 3.00        # window of the running-median torso scale
    tau_level: float = 0.50        # time constant of the hold-level estimator
    # ---- thresholds, in torso lengths
    th_enter: float = 0.75         # theta_hi
    th_exit: float = 0.45          # theta_lo
    exit_frac: float = 0.60        # hold exits below max(th_exit, exit_frac * hold_level)
    reext_frac: float = 0.85       # RETRACTING -> HOLD when back above this * hold_level
    hi_frac: float = 0.70          # fraction of the dwell window that must be >= th_enter
    anchor_v: float = 1.10         # wrist-shoulder distance of a hanging arm / torso length
    rho_lo: float = 0.55           # unfold gate: |W-S| / (|S-E|+|E-W|)
    rho_hi: float = 0.80
    kappa: float = 1.2             # torso length ~= kappa * shoulder width (frontal fallback)
    # ---- gait context (soft)
    gait_v_lo: float = 0.4         # hip-centre speed [torso lengths / s]
    gait_v_hi: float = 1.2
    gait_gain: float = 0.35        # th_enter is multiplied by 1 + gain * gait
    gait_ema: float = 0.3
    # ---- plausibility gate (turns tracker glitches into gaps)
    plausibility: bool = True
    max_reach: float = 1.60        # |W-S| / L beyond this is anatomically impossible
    upper_floor: float = 0.95      # |S-E| / L upper bound floor
    fore_floor: float = 0.80       # |W-E| / L upper bound floor
    len_margin: float = 1.35       # times the running 90th percentile of the segment length
    # ---- bilateral annotation
    tau_bilateral: float = 0.50
    # ---- ablation switches (defaults = proposed design)
    use_gait: bool = True
    require_elbow: bool = False
    scale_mode: str = "torso_median"     # or "shoulder_width"
    gap_policy: str = "bridge_resume"    # or "reset"

    def n(self, tau: float, minimum: int = 1) -> int:
        return max(minimum, int(math.ceil(tau * self.fps - 1e-9)))


# --------------------------------------------------------------------------- torso
@dataclass
class TorsoInfo:
    L: Optional[float]
    v: np.ndarray          # unit vector, shoulders -> hips ("down" along the spine)
    h: np.ndarray          # unit vector orthogonal to v
    gait: float            # 0..1 walking evidence from hip-centre speed
    hip_speed: float


class TorsoTracker:
    def __init__(self, cfg: ReachConfig):
        self.cfg = cfg
        self.Lbuf = deque(maxlen=max(3, cfg.n(cfg.tau_scale)))
        self.v_last = np.array([0.0, 1.0])
        self.kc = cfg.n(0.25)
        self.cbuf: deque = deque(maxlen=self.kc + 1)
        self.gait = 0.0
        self.speed = 0.0
        self.L_last: Optional[float] = None

    @staticmethod
    def _ok(*pts) -> bool:
        return all(np.isfinite(p).all() for p in pts)

    def update(self, P: np.ndarray) -> TorsoInfo:
        cfg = self.cfg
        sl, sr, hl, hr = P[LS], P[RS], P[LH], P[RH]
        sh_ok, hp_ok = self._ok(sl, sr), self._ok(hl, hr)
        w_sh = float(np.linalg.norm(sr - sl)) if sh_ok else float("nan")
        v_vec = None
        if sh_ok and hp_ok:
            v_vec = 0.5 * (hl + hr) - 0.5 * (sl + sr)
        else:  # ipsilateral fallback(s)
            vs = [h - s for s, h in ((sl, hl), (sr, hr)) if self._ok(s, h)]
            if vs:
                v_vec = np.mean(vs, axis=0)
        L_raw = float(np.linalg.norm(v_vec)) if v_vec is not None else float("nan")
        if np.isfinite(L_raw) and L_raw > 1e-4:
            self.Lbuf.append(L_raw)
            self.v_last = v_vec / L_raw

        if cfg.scale_mode == "shoulder_width":
            L = cfg.kappa * w_sh if np.isfinite(w_sh) and w_sh > 1e-4 else self.L_last
        elif len(self.Lbuf):
            L = float(np.median(self.Lbuf))
        elif np.isfinite(w_sh) and w_sh > 1e-4:
            L = cfg.kappa * w_sh
        else:
            L = self.L_last
        if L is not None:
            self.L_last = L

        # hip-centre (fallback shoulder-centre) speed -> walking evidence
        c = None
        if hp_ok:
            c = 0.5 * (hl + hr)
        elif sh_ok:
            c = 0.5 * (sl + sr)
        self.cbuf.append(c)
        if L and c is not None and len(self.cbuf) == self.cbuf.maxlen and self.cbuf[0] is not None:
            self.speed = float(np.linalg.norm(c - self.cbuf[0])) / (self.kc / cfg.fps) / L
        g_t = float(np.clip((self.speed - cfg.gait_v_lo) / (cfg.gait_v_hi - cfg.gait_v_lo), 0, 1))
        self.gait += cfg.gait_ema * (g_t - self.gait)
        v = self.v_last
        return TorsoInfo(L, v, np.array([-v[1], v[0]]), self.gait, self.speed)


# --------------------------------------------------------------------------- arm FSM
class ArmFSM:
    def __init__(self, arm: str, cfg: ReachConfig):
        self.arm, self.cfg = arm, cfg
        self.iS, self.iE, self.iW, self.iH = ARM_IDX[arm]
        self.N_ext = cfg.n(cfg.tau_ext)
        self.N_exit = cfg.n(cfg.tau_exit, 2)
        self.N_ret = cfg.n(cfg.tau_ret)
        self.N_rest = cfg.n(cfg.tau_rest)
        self.N_ret_max = cfg.n(cfg.tau_ret_max)
        self.G_bridge = cfg.n(cfg.tau_gap_bridge, 2)
        self.N_resume = cfg.n(cfg.tau_gap_resume)
        self.alpha_level = 1.0 - math.exp(-1.0 / (cfg.fps * cfg.tau_level))
        self.state = State.REST
        self.prev_state = State.REST
        self.med = deque(maxlen=3)
        self.recent_hi = deque(maxlen=self.N_ext)
        self.last_Ef: Optional[float] = None
        self.last_feats: Optional[dict] = None
        self.last_gu = 1.0
        self.gap = 0
        self.n_el = self.n_low = self.n_exit = self.n_ret = self.n_reext = self.n_in_ret = self.n_rest = 0
        self.t_on = 0
        self.H = 0.0
        self.fl_hist = deque(maxlen=max(6, cfg.n(cfg.tau_scale)))
        self.ul_hist = deque(maxlen=max(6, cfg.n(cfg.tau_scale)))
        self.Ef_hist: list = []
        self.events: list = []
        self.episodes: list = []
        self._ep: Optional[dict] = None

    # ---- geometry --------------------------------------------------------
    def _features(self, S, E, W, tor: TorsoInfo) -> dict:
        cfg = self.cfg
        p = (W - S) / tor.L
        pv = float(p @ tor.v)
        ph = abs(float(p @ tor.h))
        D = math.hypot(pv - cfg.anchor_v, ph)
        if np.isfinite(E).all():
            a, b, c = np.linalg.norm(S - E), np.linalg.norm(W - E), np.linalg.norm(W - S)
            rho = c / max(a + b, 1e-9)
            self.last_gu = float(np.clip((rho - cfg.rho_lo) / (cfg.rho_hi - cfg.rho_lo), 0, 1))
        return dict(D=D, gu=self.last_gu, pv=pv, ph=ph, theta=math.degrees(math.atan2(ph, pv)),
                    r=math.hypot(pv, ph))

    def _plausible(self, S, E, W, L):
        """Drop elbow / wrist samples whose limb lengths are anatomically implausible (tracker glitches).
        Only UPPER bounds are used: genuine foreshortening can legitimately shrink a limb."""
        cfg = self.cfg
        if np.isfinite(S).all() and np.isfinite(E).all():
            u = float(np.linalg.norm(E - S)) / L
            ub = cfg.upper_floor
            if len(self.ul_hist) >= 6:
                ub = max(ub, cfg.len_margin * float(np.percentile(self.ul_hist, 90)))
            if u > ub:
                E = np.full(2, np.nan)
            else:
                self.ul_hist.append(u)
        if np.isfinite(W).all():
            bad = np.isfinite(S).all() and float(np.linalg.norm(W - S)) / L > cfg.max_reach
            if not bad and np.isfinite(E).all():
                f = float(np.linalg.norm(W - E)) / L
                ub = cfg.fore_floor
                if len(self.fl_hist) >= 6:
                    ub = max(ub, cfg.len_margin * float(np.percentile(self.fl_hist, 90)))
                if f > ub:
                    bad = True
                else:
                    self.fl_hist.append(f)
            if bad:
                W = np.full(2, np.nan)
        return E, W

    # ---- one frame -------------------------------------------------------
    def step(self, t: int, P: np.ndarray, tor: TorsoInfo, walk_prob: Optional[float] = None) -> dict:
        cfg = self.cfg
        S, E, W = P[self.iS], P[self.iE], P[self.iW]
        if cfg.plausibility and tor.L is not None:
            E, W = self._plausible(S, E, W, tor.L)
        core_ok = tor.L is not None and np.isfinite(S).all() and np.isfinite(W).all()
        if cfg.require_elbow:
            core_ok = core_ok and np.isfinite(E).all()
        imputed = False
        if core_ok:
            self.gap = 0
            f = self._features(S, E, W, tor)
            self.last_feats = f
            self.med.append(f["D"] * f["gu"])
            Ef = float(np.median(self.med))
            self.last_Ef = Ef
            if self.state == State.UNKNOWN:
                self.state = self.prev_state
                self.n_exit = 0
                self.events.append(dict(event="RESUMED", t=t))
        else:
            self.gap += 1
            if self.gap <= self.G_bridge and self.last_Ef is not None and cfg.gap_policy == "bridge_resume":
                Ef, f, imputed = self.last_Ef, self.last_feats, True
            else:
                self._on_long_gap(t)
                self.Ef_hist.append(float("nan"))
                return dict(state=self.state, Ef=float("nan"), feats=None, imputed=False, th_hi=float("nan"))

        gw = walk_prob if walk_prob is not None else (tor.gait if cfg.use_gait else 0.0)
        th_hi = cfg.th_enter * (1.0 + cfg.gait_gain * gw)
        th_lo = cfg.th_exit
        self.Ef_hist.append(Ef)
        self._transition(t, Ef, th_hi, th_lo, f)
        return dict(state=self.state, Ef=Ef, feats=f, imputed=imputed, th_hi=th_hi)

    # ---- gaps ------------------------------------------------------------
    def _on_long_gap(self, t: int):
        """Called for every invalid frame beyond the bridge length. Retraction is NEVER inferred from missing data."""
        cfg, st = self.cfg, self.state
        if st in (State.EXTENDED_HOLD, State.RETRACTING):
            if cfg.gap_policy == "bridge_resume":
                self.prev_state, self.state = st, State.UNKNOWN
                self.events.append(dict(event="STATE_UNKNOWN", t=t))
            else:                                   # ablation: legacy behaviour, reset
                self._close_episode(t, truncated=True)
                self.state = State.REST
                self.med.clear()
                self.recent_hi.clear()
        elif st == State.UNKNOWN:
            if self.gap > self.N_resume:            # too long to trust the old state
                self._close_episode(t, truncated=True)
                self.events.append(dict(event="EPISODE_TRUNCATED", t=t))
                self.state = State.REST
                self.med.clear()
                self.recent_hi.clear()
        elif st == State.EXTENDING:                 # unconfirmed -> drop
            self.state = State.REST
            self.recent_hi.clear()

    # ---- FSM -------------------------------------------------------------
    def _transition(self, t, Ef, th_hi, th_lo, f):
        cfg, s = self.cfg, self.state
        if s == State.REST or s == State.RETRACTED:
            if s == State.RETRACTED:
                self.n_rest += 1
                if Ef < th_hi and self.n_rest >= self.N_rest:
                    self.state = State.REST
            if Ef >= th_hi and self.state in (State.REST, State.RETRACTED):
                self.state = State.EXTENDING
                self.t_on, self.n_el, self.n_low = t, 1, 0
                self.recent_hi.clear()
                self.recent_hi.append(True)
        elif s == State.EXTENDING:
            self.n_el += 1
            self.recent_hi.append(Ef >= th_hi)
            self.n_low = self.n_low + 1 if Ef < th_lo else 0
            if self.n_low >= self.N_exit or self.n_el >= 3 * self.N_ext + self.N_exit:
                self.state = State.REST
            elif (self.n_el >= self.N_ext and len(self.recent_hi) == self.N_ext
                  and sum(self.recent_hi) >= cfg.hi_frac * self.N_ext and Ef >= th_lo):
                self.state = State.EXTENDED_HOLD
                lv = [x for x in self.Ef_hist[-self.N_ext:] if np.isfinite(x)]
                self.H = float(np.median(lv))
                self.n_exit = 0
                k = self.t_on                      # refine onset: walk back to the th_lo crossing
                while k > 0 and np.isfinite(self.Ef_hist[k - 1]) and self.Ef_hist[k - 1] >= th_lo:
                    k -= 1
                self._ep = dict(extend_start=k, t_cross=self.t_on, confirm=t, peak=self.H,
                                theta_peak=f["theta"], pv_peak=f["pv"], ph_peak=f["ph"])
                self.events.append(dict(event="EXTENDED_HOLD", t=t, extend_start=k, t_cross=self.t_on))
        elif s == State.EXTENDED_HOLD:
            exit_th = max(th_lo, cfg.exit_frac * self.H)
            if Ef >= exit_th:
                self.H += self.alpha_level * (Ef - self.H)
            if self._ep is not None and Ef > self._ep["peak"]:
                self._ep.update(peak=Ef, theta_peak=f["theta"], pv_peak=f["pv"], ph_peak=f["ph"])
            self.n_exit = self.n_exit + 1 if Ef < exit_th else 0
            if self.n_exit >= self.N_exit:
                self.state = State.RETRACTING
                self.n_ret = self.n_reext = self.n_in_ret = 0
                t0 = t - self.n_exit + 1
                self._ep["hold_end"] = t0
                self.events.append(dict(event="RETRACTING", t=t, t_start=t0))
        elif s == State.RETRACTING:
            self.n_in_ret += 1
            self.n_reext = self.n_reext + 1 if Ef >= max(th_hi, cfg.reext_frac * self.H) else 0
            self.n_ret = self.n_ret + 1 if Ef < th_lo else 0
            if self.n_reext >= self.N_exit:
                self.state, self.n_exit = State.EXTENDED_HOLD, 0
                self._ep.pop("hold_end", None)
                self.events.append(dict(event="REEXTENDED", t=t))
            elif self.n_ret >= self.N_ret:
                self.state, self.n_rest = State.RETRACTED, 0
                self._ep.update(retract_end=t - self.n_ret + 1, retract_confirm=t, end_pv=f["pv"], end_ph=f["ph"])
                self._close_episode(t)
                self.events.append(dict(event="RETRACTED", t=t))
            elif self.n_in_ret >= self.N_ret_max:
                if Ef >= th_hi:
                    self.state, self.n_exit, self.H = State.EXTENDED_HOLD, 0, Ef
                    self._ep.pop("hold_end", None)
                else:
                    self.state, self.n_rest = State.RETRACTED, 0
                    self._ep.update(retract_end=t, retract_confirm=t, partial=True, end_pv=f["pv"], end_ph=f["ph"])
                    self._close_episode(t)
                    self.events.append(dict(event="RETRACTED", t=t, partial=True))

    def _close_episode(self, t, truncated=False):
        if self._ep is None:
            return
        ep = self._ep
        ep.setdefault("hold_end", t)
        ep["truncated"] = truncated
        ep["arm"] = self.arm
        self.episodes.append(ep)
        self._ep = None


# --------------------------------------------------------------------------- clip API
def prepare(poses: np.ndarray, cfg: ReachConfig) -> np.ndarray:
    P = np.array(poses[..., :2], dtype=float)
    if poses.shape[-1] >= 3:
        P[poses[..., 2] < cfg.conf_min] = np.nan
    P[..., 0] *= cfg.aspect
    return P


def process_clip(poses: np.ndarray, cfg: Optional[ReachConfig] = None, walk_prob: Optional[np.ndarray] = None) -> dict:
    """Run both arms causally over a clip. Returns per-arm dict of arrays + events + episodes."""
    cfg = cfg or ReachConfig()
    P = prepare(poses, cfg)
    T = len(P)
    tracker = TorsoTracker(cfg)
    arms = {a: ArmFSM(a, cfg) for a in ("left", "right")}
    out = {a: dict(state=np.zeros(T, int), Ef=np.full(T, np.nan), D=np.full(T, np.nan), gu=np.full(T, np.nan),
                   pv=np.full(T, np.nan), ph=np.full(T, np.nan), theta=np.full(T, np.nan),
                   imputed=np.zeros(T, bool), th_hi=np.full(T, np.nan)) for a in arms}
    gait = np.zeros(T)
    Ls = np.full(T, np.nan)
    for t in range(T):
        tor = tracker.update(P[t])
        gait[t] = tor.gait
        Ls[t] = tor.L if tor.L else np.nan
        wp = None if walk_prob is None else float(walk_prob[t])
        for a, fsm in arms.items():
            r = fsm.step(t, P[t], tor, wp)
            o = out[a]
            o["state"][t] = int(r["state"])
            o["Ef"][t] = r["Ef"]
            o["imputed"][t] = r["imputed"]
            o["th_hi"][t] = r["th_hi"]
            if r["feats"]:
                for k in ("D", "gu", "pv", "ph", "theta"):
                    o[k][t] = r["feats"][k]
    for a, fsm in arms.items():
        out[a]["events"] = fsm.events
        out[a]["episodes"] = fsm.episodes
        out[a]["state_refined"] = refine_states(out[a]["state"], fsm.events, fsm.episodes, cfg)
    return dict(arms=out, gait=gait, L=Ls, cfg=cfg)


def refine_states(state_online: np.ndarray, events: list, episodes: list, cfg: ReachConfig) -> np.ndarray:
    """Retrospective (non-causal) labelling: back-date the hold to the moment the arm was
    clearly extended and the retraction to its first frame. Does not change the online output."""
    s = state_online.copy()
    for ep in episodes:
        a, c = ep["extend_start"], ep["confirm"]
        s[a:ep["t_cross"]] = State.EXTENDING
        s[ep["t_cross"]:c] = State.EXTENDED_HOLD
        he = ep.get("hold_end", None)
        re_ = ep.get("retract_end", None)
        if he is not None and re_ is not None and re_ > he:
            s[he:re_] = State.RETRACTING
    return s


def rising_edges(mask: np.ndarray) -> list:
    m = np.asarray(mask, bool)
    return [int(i) for i in np.flatnonzero(m & ~np.r_[False, m[:-1]])]


def bilateral_flag(result: dict, cfg: Optional[ReachConfig] = None) -> np.ndarray:
    """True where BOTH arms have been in EXTENDED_HOLD (or UNKNOWN-inside-hold) simultaneously for >= tau_bilateral.
    Typical of pushing a cart / carrying a large object, rarely of a unilateral shelf reach. Annotation only."""
    cfg = cfg or result["cfg"]
    both = np.ones(len(result["gait"]), bool)
    for a in ("left", "right"):
        st = result["arms"][a]["state"]
        both &= (st == State.EXTENDED_HOLD) | (st == State.UNKNOWN)
    n = cfg.n(cfg.tau_bilateral)
    out = np.zeros_like(both)
    run = 0
    for t, b in enumerate(both):
        run = run + 1 if b else 0
        if run >= n:
            out[t - run + 1:t + 1] = True
    return out


# --------------------------------------------------------------------------- CLI
def main(argv=None):
    """python arm_reach_fsm.py poses.npy --fps 24 [--aspect 1.7778] [--csv out.csv]"""
    import argparse
    import csv

    ap = argparse.ArgumentParser(description="Online arm extend/retract detector (reference implementation)")
    ap.add_argument("npy")
    ap.add_argument("--fps", type=float, required=True, help="EFFECTIVE pose sampling rate (check meta.json!)")
    ap.add_argument("--aspect", type=float, default=16.0 / 9.0, help="image width / height (1.0 if x,y already isotropic)")
    ap.add_argument("--csv", help="write per-frame features / states")
    a = ap.parse_args(argv)
    poses = np.load(a.npy)
    res = process_clip(poses, ReachConfig(fps=a.fps, aspect=a.aspect))
    for arm in ("left", "right"):
        r = res["arms"][arm]
        print(f"[{arm}] events:", [(e["event"], e["t"]) for e in r["events"]])
        for ep in r["episodes"]:
            print(f"[{arm}] episode:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in ep.items()})
    if a.csv:
        cols = ["frame", "arm", "state", "state_refined", "E", "D", "unfold_gate", "pv", "ph", "theta_deg",
                "imputed", "th_enter_used", "L", "gait"]
        with open(a.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(cols)
            for arm in ("left", "right"):
                r = res["arms"][arm]
                for t in range(len(res["gait"])):
                    w.writerow([t, arm, State(int(r["state"][t])).name, State(int(r["state_refined"][t])).name,
                                r["Ef"][t], r["D"][t], r["gu"][t], r["pv"][t], r["ph"][t], r["theta"][t],
                                int(r["imputed"][t]), r["th_hi"][t], res["L"][t], res["gait"][t]])


if __name__ == "__main__":
    main()
