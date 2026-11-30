"""bench.py -- synthetic stress test: proposed FSM vs Gemini's code (verbatim) vs v3-like mask."""
from __future__ import annotations

import json
import math
import sys
import time
from dataclasses import replace

import numpy as np

import arm_reach_fsm as arf
from arm_reach_fsm import ReachConfig, State, process_clip
import gemini_ref as gem
from synth import build_clip, ASPECT

ARMS = ("left", "right")


# ---------------------------------------------------------------- detectors -> dict(arm -> dict(hold, retracted))
def det_mine(poses, fps, **over):
    cfg = replace(ReachConfig(fps=fps), **over)
    res = process_clip(poses, cfg)
    return {a: dict(hold=res["arms"][a]["state"] == State.EXTENDED_HOLD,
                    hold_eff=(res["arms"][a]["state"] == State.EXTENDED_HOLD) | (res["arms"][a]["state"] == State.UNKNOWN),
                    hold_ref=res["arms"][a]["state_refined"] == State.EXTENDED_HOLD,
                    retr=res["arms"][a]["state"] == State.RETRACTED,
                    unknown=res["arms"][a]["state"] == State.UNKNOWN) for a in ARMS}


def det_gemini(poses, fps, walk_mask=None):
    out = {}
    for a in ARMS:
        st, _ = gem.run_arm_fsm_online(poses, fps, a, ASPECT, walk_mask)
        s = np.array([x.value for x in st])
        out[a] = dict(hold=s == 2, hold_eff=s == 2, retr=s == 4, hold_ref=s == 2, unknown=np.zeros(len(s), bool))
    return out


def det_legacy(poses, fps, lat_min=0.18, axis_min=0.38, elbow_min=118.0):
    """v3-like extension mask (formulas of section 5 of the master doc) + causal dwell of 0.5 s (consecutive)."""
    P = np.array(poses[..., :2], float)
    P[..., 0] *= ASPECT
    T = len(P)
    N = max(1, math.ceil(0.5 * fps))
    out = {}
    for a, (i_s, i_e, i_w, i_h) in (("left", (0, 2, 4, 6)), ("right", (1, 3, 5, 7))):
        S, E, W, H = P[:, i_s], P[:, i_e], P[:, i_w], P[:, i_h]
        wsh = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
        Lt = np.linalg.norm(0.5 * (P[:, 0] + P[:, 1]) - 0.5 * (P[:, 6] + P[:, 7]), axis=1)
        lat = np.abs(W[:, 0] - E[:, 0]) / wsh
        ax_vec = H - S
        alen = np.linalg.norm(ax_vec, axis=1)
        cross = np.abs(ax_vec[:, 0] * (W[:, 1] - S[:, 1]) - ax_vec[:, 1] * (W[:, 0] - S[:, 0]))
        axis = cross / alen / Lt
        v1, v2 = S - E, W - E
        cosang = np.sum(v1 * v2, 1) / (np.linalg.norm(v1, axis=1) * np.linalg.norm(v2, axis=1))
        ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        with np.errstate(invalid="ignore"):
            mask = (lat >= lat_min) & ((axis >= 0.88 * axis_min) | (ang >= elbow_min))
        mask = np.where(np.isnan(lat) | np.isnan(axis) | np.isnan(ang), False, mask)
        hold = np.zeros(T, bool)
        run = 0
        for t in range(T):
            run = run + 1 if mask[t] else 0
            hold[t] = run >= N
        out[a] = dict(hold=hold, hold_eff=hold, hold_ref=hold, retr=np.zeros(T, bool), unknown=np.zeros(T, bool))
    return out


# ---------------------------------------------------------------- metrics helpers
def segments(m):
    m = np.asarray(m, bool)
    d = np.diff(np.r_[False, m, False].astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def overlap(a, b):
    return min(a[1], b[1]) > max(a[0], b[0])


def eval_walk(out, T, fps):
    n = sum(len(segments(out[a]["hold_eff"])) for a in ARMS)
    return n, T / fps / 60.0


def eval_reach(out, gt):
    fps, arm = gt["fps"], gt["arm"]
    g0, g1 = gt["ext"]
    G = np.zeros(gt["T"], bool)
    G[g0:g1] = True

    def iou(h):
        u = (h | G).sum()
        return float((h & G).sum() / u) if u else 0.0

    h = out[arm]["hold"]
    he = out[arm]["hold_eff"]
    segs = segments(he)
    det = bool(h[g0:g1].any())
    lat = float(np.flatnonzero(h[g0:g1])[0] / fps) if det else None
    n_ov = sum(overlap(s, (g0, g1)) for s in segs)
    guard = int(0.5 * fps)
    spur = sum(1 for s in segs if not overlap(s, (g0 - guard, g1 + guard)))
    other = [a for a in ARMS if a != arm][0]
    spur += len(segments(out[other]["hold_eff"]))
    r = out[arm]["retr"]
    retr = bool(r[max(0, g1 - int(0.2 * fps)): g1 + int(2.5 * fps)].any())
    return dict(det=det, lat=lat, iou=iou(h), iou_eff=iou(he), iou_ref=iou(out[arm]["hold_ref"]),
                n_ov=n_ov, spur=spur, retr=retr, unk=int(out[arm]["unknown"].sum()))


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else float("nan")


def summarise(rows):
    if not rows:
        return {}
    return dict(n=len(rows), recall=mean([r["det"] for r in rows]),
                lat_med=float(np.nanmedian([r["lat"] if r["lat"] is not None else np.nan for r in rows])) if any(r["det"] for r in rows) else float("nan"),
                iou=mean([r["iou"] for r in rows]), iou_ref=mean([r["iou_ref"] for r in rows]),
                split=mean([r["n_ov"] > 1 for r in rows]),
                spur=mean([r["spur"] for r in rows]), retr=mean([r["retr"] for r in rows]))


# ---------------------------------------------------------------- experiments
def detectors(extra=None):
    d = {
        "proposed": lambda P, f, gt=None: det_mine(P, f),
        "gemini": lambda P, f, gt=None: det_gemini(P, f, None),
        "gemini+walkmask": lambda P, f, gt=None: det_gemini(P, f, (gt["e_walk"] > 0.5) if gt is not None else None),
        "legacy_v3like": lambda P, f, gt=None: det_legacy(P, f),
    }
    if extra:
        d.update(extra)
    return d


def run_walk(dets, n=24, seed=1, **swing_kw):
    rng = np.random.default_rng(seed)
    res = {k: {} for k in dets}
    for fps in (12.0, 24.0):
        for yaw in (0, 45, 90):
            for appr in (False,):
                clips = [build_clip(rng, fps, yaw, kind=None, walk_only=10.0, **swing_kw) for _ in range(n)]
                for k, f in dets.items():
                    cnt, mins = 0, 0.0
                    for c in clips:
                        out = f(c["poses"], fps, c["gt"])
                        a, b = eval_walk(out, c["gt"]["T"], fps)
                        cnt += a
                        mins += b
                    res[k][f"fps{int(fps)}_yaw{yaw}"] = (cnt, mins)
    return res


def run_reach(dets, n=10, seed=2, yaws=(0, 45, 80), kinds=("lateral", "fwd_lateral", "up", "low", "fwd_depth"),
              fpss=(12.0, 24.0), **bkw):
    rng = np.random.default_rng(seed)
    rows = {k: [] for k in dets}
    for fps in fpss:
        for yaw in yaws:
            for kind in kinds:
                for i in range(n):
                    arm = ("left", "right")[i % 2]
                    wp = 3.0 if (i // 2) % 2 == 0 else 0.0
                    c = build_clip(rng, fps, yaw, kind=kind, arm=arm, walk_pre=wp, **bkw)
                    g = c["gt"]
                    if g.get("ext") is None:
                        continue
                    for k, f in dets.items():
                        out = f(c["poses"], fps, g)
                        r = eval_reach(out, g)
                        r.update(kind=kind, yaw=yaw, fps=fps, obs=g["obs_disp"], walk_pre=wp)
                        rows[k].append(r)
    return rows


def run_gap(dets, n=30, seed=3):
    """Forced dropouts in the middle of the hold (no other noise dropouts)."""
    rng = np.random.default_rng(seed)
    res = {k: {} for k in dets}
    conds = {"elbow1": (3, 1), "elbow2": (3, 2), "wrist2": (5, 2), "wrist4": (5, 4), "elbow5": (3, 5)}
    for cname, (kp, d) in conds.items():
        for k in dets:
            res[k][cname] = []
        for i in range(n):
            arm = ("left", "right")[i % 2]
            kpi = kp if arm == "right" else kp - 1
            c0 = build_clip(rng, 24.0, 0, kind="lateral", arm=arm, noise=True, dropout=False, hold_s=1.6)
            g0, g1 = c0["gt"]["ext"]
            mid = (g0 + g1) // 2
            P = c0["poses"].copy()
            P[mid:mid + d, kpi] = np.nan
            for k, f in dets.items():
                out = f(P, 24.0, c0["gt"])
                r = eval_reach(out, c0["gt"])
                res[k][cname].append(r)
    return res


def run_neg(dets, n=20, seed=4):
    rng = np.random.default_rng(seed)
    res = {k: {} for k in dets}
    for kind in ("pocket", "phone"):
        for yaw in (0, 45, 90):
            clips = [build_clip(rng, 24.0, yaw, kind=kind, arm=("left", "right")[i % 2]) for i in range(n)]
            for k, f in dets.items():
                res[k][f"{kind}_yaw{yaw}"] = mean([any(out_[a]["hold"].any() for a in ARMS)
                                                   for out_ in (f(c["poses"], 24.0, c["gt"]) for c in clips)])
    for yaw in (45, 90):
        clips = [build_clip(rng, 24.0, yaw, kind=None, walk_only=8.0, cart=True) for _ in range(n)]
        for k, f in dets.items():
            res[k][f"cart_push_yaw{yaw}"] = mean([any(out_[a]["hold"].any() for a in ARMS)
                                                  for out_ in (f(c["poses"], 24.0, c["gt"]) for c in clips)])
    return res


if __name__ == "__main__":
    t0 = time.time()
    dets = detectors()
    W = run_walk(dets)
    print("== WALK false positives (HOLD activations per minute, pooled over arms) ==")
    for k in dets:
        tot = sum(v[0] for v in W[k].values()); mins = sum(v[1] for v in W[k].values())
        print(f"{k:18s} {tot:4d} FP / {mins:5.1f} min = {tot / mins:6.2f}/min")
        for c, (a, b) in W[k].items():
            print(f"      {c:28s} {a:3d} / {b:4.1f} min")
    print("time", time.time() - t0)
