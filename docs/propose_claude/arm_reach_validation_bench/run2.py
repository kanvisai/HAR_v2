"""run2.py -- operating-point sweep, noise/glitch stress, bilateral flag."""
import json, time
import numpy as np
from bench import det_mine, det_gemini, run_walk, run_reach, summarise, detectors
import arm_reach_fsm as arf
from synth import build_clip
from arm_reach_fsm import ReachConfig, process_clip, bilateral_flag

t0 = time.time()
R = {}
def thr(th, gain):
    return lambda P, f, gt=None: det_mine(P, f, th_enter=th, th_exit=0.6*th, gait_gain=gain)

sweep = {
  "th0.50/g0.9": thr(0.50, 0.9), "th0.60/g0.6": thr(0.60, 0.6), "th0.75/g0.35 (default)": thr(0.75, 0.35),
  "th0.90/g0.2": thr(0.90, 0.2), "th1.10/g0.0": thr(1.10, 0.0),
}
print("== OPERATING-POINT SWEEP of the entry threshold (theta_exit = 0.6 theta_enter; gait gain makes walking threshold = th*(1+gain))")
print(f"{'config':24s} {'walkFP nom':>10s} {'walkFP aggr':>11s} {'rec lateral':>11s} {'rec up':>7s} {'rec low':>8s} {'rec fwd_lat':>11s} {'IoU':>5s} {'spur':>5s}")
for name, f in sweep.items():
    d = {name: f}
    Wn = run_walk(d, n=24, seed=11, swing_deg=(10.0, 30.0))[name]; Wa = run_walk(d, n=24, seed=11, swing_deg=(25.0, 45.0))[name]
    rows = run_reach(d, n=10, seed=21)[name]
    fn = sum(v[0] for v in Wn.values())/sum(v[1] for v in Wn.values()); fa = sum(v[0] for v in Wa.values())/sum(v[1] for v in Wa.values())
    rec = {k: summarise([r for r in rows if r["kind"] == k and r["yaw"] != 80 or (r["kind"] == k and r["yaw"] == 80 and k not in ("lateral", "low"))])["recall"] for k in ("lateral", "up", "low", "fwd_lateral")}
    s = summarise([r for r in rows if r["obs"] >= 0.8])
    R[name] = dict(walk_nom=fn, walk_aggr=fa, **{"rec_" + k: v for k, v in rec.items()}, iou=s["iou"], spur=s["spur"])
    print(f"{name:24s} {fn:10.2f} {fa:11.2f} {rec['lateral']:11.2f} {rec['up']:7.2f} {rec['low']:8.2f} {rec['fwd_lateral']:11.2f} {s['iou']:5.2f} {s['spur']:5.2f}")

print("\n== NOISE / TRACKER-GLITCH STRESS (default config)")
cases = {
  "clean (sigma 2-5% L)":              dict(sigma=(0.02, 0.05), glitch_rate=0.0),
  "noisy (sigma 5-8% L)":              dict(sigma=(0.05, 0.08), glitch_rate=0.0),
  "very noisy (sigma 8-12% L)":        dict(sigma=(0.08, 0.12), glitch_rate=0.0),
  "glitches 0.1/s/kp (+ 2-5% L)":      dict(sigma=(0.02, 0.05), glitch_rate=0.1),
  "glitches 0.25/s/kp (+ 5-8% L)":     dict(sigma=(0.05, 0.08), glitch_rate=0.25),
}
dd = {"proposed": lambda P, f, gt=None: det_mine(P, f),
      "proposed(no plaus.)": lambda P, f, gt=None: det_mine(P, f, plausibility=False),
      "gemini": lambda P, f, gt=None: det_gemini(P, f, None)}
print(f"{'case':32s} " + " | ".join(f"{k:>22s}" for k in dd) + "      (walk FP/min ; reach recall ; spurious/clip)")
for cn, kw in cases.items():
    W = run_walk(dd, n=16, seed=51, swing_deg=(10.0, 30.0), **kw)
    Rr = run_reach(dd, n=6, seed=61, **kw)
    cells = []
    for k in dd:
        fp = sum(v[0] for v in W[k].values())/sum(v[1] for v in W[k].values())
        s = summarise([r for r in Rr[k] if r["obs"] >= 0.8])
        cells.append(f"{fp:6.2f} ; {s['recall']:.2f} ; {s['spur']:.2f}")
        R[f"stress|{cn}|{k}"] = dict(fp=fp, recall=s["recall"], spur=s["spur"], iou=s["iou"])
    print(f"{cn:32s} " + " | ".join(f"{c:>22s}" for c in cells))

print("\n== BILATERAL flag (both arms in HOLD >= 0.5 s): cart pushing vs unilateral shelf reach")
rng = np.random.default_rng(71)
cart = []; uni = []
for i in range(40):
    c = build_clip(rng, 24.0, [45, 90][i % 2], kind=None, walk_only=8.0, cart=True)
    r = process_clip(c["poses"], ReachConfig(fps=24.0)); cart.append(bilateral_flag(r).any())
    c = build_clip(rng, 24.0, [0, 45, 80][i % 3], kind="lateral", arm=("left", "right")[i % 2], walk_pre=3.0)
    r = process_clip(c["poses"], ReachConfig(fps=24.0)); uni.append(bilateral_flag(r).any())
print(f"  cart-push clips flagged: {np.mean(cart):.2f}   unilateral reach clips flagged: {np.mean(uni):.2f}")
R["bilateral"] = dict(cart=float(np.mean(cart)), unilateral=float(np.mean(uni)))

print("\n== PROPOSED refined (back-dated) vs online IoU, observable reaches")
rows = run_reach({"p": lambda P, f, gt=None: det_mine(P, f)}, n=10, seed=21)["p"]
s = summarise([r for r in rows if r["obs"] >= 0.8])
print(f"  online IoU {s['iou']:.2f} -> refined IoU {s['iou_ref']:.2f};  median latency {s['lat_med']:.2f} s")
R["refined"] = dict(online=s["iou"], refined=s["iou_ref"], lat=s["lat_med"])
json.dump(R, open("results2.json", "w"), default=float)
print("elapsed", round(time.time()-t0, 1))
