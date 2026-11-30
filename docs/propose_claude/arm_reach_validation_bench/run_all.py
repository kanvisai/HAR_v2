"""run_all.py -- full synthetic evaluation; prints tables and dumps results.json"""
import json
import time
import numpy as np
from bench import (detectors, run_walk, run_reach, run_gap, run_neg, summarise, ARMS)

t0 = time.time()
dets = detectors()
names = list(dets)
R = {}

# ---------------- walking FP (nominal and aggressive arm swing)
for tag, kw in (("nominal_swing_10-30deg", dict(swing_deg=(10.0, 30.0))),
                ("aggressive_swing_25-45deg", dict(swing_deg=(25.0, 45.0)))):
    W = run_walk(dets, n=24, seed=11, **kw)
    R["walk_" + tag] = {k: {c: list(v) for c, v in W[k].items()} for k in names}
    print(f"\n== WALK FP  [{tag}]  (HOLD activations / person-minute)")
    for k in names:
        tot = sum(v[0] for v in W[k].values()); mins = sum(v[1] for v in W[k].values())
        by_yaw = {y: (sum(v[0] for c, v in W[k].items() if f"yaw{y}" in c), sum(v[1] for c, v in W[k].items() if f"yaw{y}" in c)) for y in (0, 45, 90)}
        print(f"  {k:18s} total {tot:4d}/{mins:.0f} min = {tot/mins:6.2f}/min | " +
              " ".join(f"yaw{y}: {a/b:6.2f}" for y, (a, b) in by_yaw.items()))

# ---------------- reach detection
rows = run_reach(dets, n=10, seed=21)
R["reach_rows"] = {k: rows[k] for k in names}
print("\n== REACH detection (observable reaches only: image-plane wrist displacement >= 0.8 L)")
hdr = f"{'detector':18s} {'n':>4s} {'recall':>7s} {'lat_med[s]':>10s} {'IoU':>6s} {'split%':>7s} {'spur/clip':>9s} {'retr%':>6s}"
print(hdr)
for k in names:
    obs = [r for r in rows[k] if r["obs"] >= 0.8]
    s = summarise(obs)
    print(f"{k:18s} {s['n']:4d} {s['recall']:7.2f} {s['lat_med']:10.2f} {s['iou']:6.2f} {100*s['split']:7.1f} {s['spur']:9.2f} {100*s['retr']:6.0f}")

print("\n-- by yaw (observable only)  recall / IoU / spurious-per-clip")
for k in names:
    cells = []
    for y in (0, 45, 80):
        s = summarise([r for r in rows[k] if r["obs"] >= 0.8 and r["yaw"] == y])
        cells.append(f"yaw{y}: {s['recall']:.2f}/{s['iou']:.2f}/{s['spur']:.2f}")
    print(f"  {k:18s} " + "  ".join(cells))

print("\n-- by reach kind: recall over ALL reaches whose image-plane displacement is >= 0.8 L  [n]  (and over all reaches, any visibility)")
kinds = ("lateral", "fwd_lateral", "up", "low", "fwd_depth")
for k in names:
    cells = []
    for kd in kinds:
        sel = [r for r in rows[k] if r["kind"] == kd and r["obs"] >= 0.8]
        allk = [r for r in rows[k] if r["kind"] == kd]
        s_ = summarise(sel); sa = summarise(allk)
        cells.append(f"{kd}: {s_.get('recall', float('nan')):.2f}[{len(sel)}] (all {sa['recall']:.2f}[{len(allk)}])")
    print(f"  {k:18s} " + "  ".join(cells))

print("\n-- fraction of reaches that are NOT observable in the image plane (obs<0.8), by kind x yaw")
for kd in kinds:
    cells = []
    for y in (0, 45, 80):
        sel = [r for r in rows["proposed"] if r["kind"] == kd and r["yaw"] == y]
        cells.append(f"yaw{y}: {np.mean([r['obs'] < 0.8 for r in sel]):.2f}")
    print(f"  {kd:12s} " + "  ".join(cells))

print("\n-- proposed: latency by fps (observable, detected)")
for f in (12.0, 24.0):
    sel = [r["lat"] for r in rows["proposed"] if r["obs"] >= 0.8 and r["fps"] == f and r["det"]]
    print(f"  fps {int(f)}: median {np.median(sel):.2f} s  p90 {np.percentile(sel, 90):.2f} s  (n={len(sel)})")

print("\n-- proposed: reach right after walking vs from standing (observable)")
for wp in (3.0, 0.0):
    s = summarise([r for r in rows["proposed"] if r["obs"] >= 0.8 and r["walk_pre"] == wp])
    print(f"  walk_pre={wp}: recall {s['recall']:.2f}  IoU {s['iou']:.2f}  spurious/clip {s['spur']:.2f}")

# ---------------- gap robustness
G = run_gap(dets, n=30, seed=31)
R["gap"] = {k: {c: summarise(v) for c, v in G[k].items()} for k in names}
print("\n== GAP robustness: forced NaN in the middle of a 1.6 s hold (lateral reach, yaw 0, 24 Hz)")
print("   cell = hold-kept% / split% (HOLD|UNKNOWN fragmented in >1 segment) / IoU(strict HOLD)  [+ mean UNKNOWN frames for the proposed]")
print(f"   {'detector':18s} " + " ".join(f"{c:>18s}" for c in G[names[0]]))
for k in names:
    cells = []
    for c, v in G[k].items():
        cells.append(f"{100*np.mean([r['det'] for r in v]):4.0f}/{100*np.mean([r['n_ov'] > 1 for r in v]):3.0f}/{np.mean([r['iou'] for r in v]):4.2f}")
    print(f"   {k:18s} " + " ".join(f"{c:>18s}" for c in cells))

# ---------------- hard negatives
N = run_neg(dets, n=20, seed=41)
R["neg"] = N
print("\n== HARD NEGATIVES: fraction of clips with any EXTENDED_HOLD (lower is better)")
cols = list(N[names[0]])
print(f"   {'detector':18s} " + " ".join(f"{c:>14s}" for c in cols))
for k in names:
    print(f"   {k:18s} " + " ".join(f"{N[k][c]:14.2f}" for c in cols))

# ---------------- ablations of the proposed detector
from bench import det_mine
abl = {
    "full": lambda P, f, gt=None: det_mine(P, f),
    "no_gait": lambda P, f, gt=None: det_mine(P, f, use_gait=False),
    "require_elbow": lambda P, f, gt=None: det_mine(P, f, require_elbow=True),
    "shoulder_width_scale": lambda P, f, gt=None: det_mine(P, f, scale_mode="shoulder_width"),
    "gap_reset": lambda P, f, gt=None: det_mine(P, f, gap_policy="reset"),
    "no_unfold_gate": lambda P, f, gt=None: det_mine(P, f, rho_lo=-1.0, rho_hi=0.0),
    "no_dwell(0.1s)": lambda P, f, gt=None: det_mine(P, f, tau_ext=0.10),
}
an = list(abl)
Wa = run_walk(abl, n=24, seed=11, swing_deg=(10.0, 30.0))
Wb = run_walk(abl, n=24, seed=11, swing_deg=(25.0, 45.0))
Ra = run_reach(abl, n=10, seed=21)
Ga = run_gap(abl, n=30, seed=31)
Na = run_neg(abl, n=20, seed=41)
print("\n== ABLATIONS of the proposed detector")
print(f"   (elbow5 = 5-frame elbow dropout mid-hold; 'unk' = mean frames spent in UNKNOWN)")
print(f"   {'variant':22s} {'walkFP/min nom':>14s} {'walkFP/min aggr':>15s} {'reach recall':>12s} {'IoU':>5s} {'gap(elbow2) split%':>18s} {'gap(wrist4) split%':>18s} {'phone FP':>8s} {'pocket FP':>9s}")
AB = {}
for k in an:
    fa = sum(v[0] for v in Wa[k].values()) / sum(v[1] for v in Wa[k].values())
    fb = sum(v[0] for v in Wb[k].values()) / sum(v[1] for v in Wb[k].values())
    s = summarise([r for r in Ra[k] if r["obs"] >= 0.8])
    g2 = 100 * np.mean([r["n_ov"] > 1 for r in Ga[k]["elbow2"]])
    g4 = 100 * np.mean([r["n_ov"] > 1 for r in Ga[k]["wrist4"]])
    unk5 = np.mean([r["unk"] for r in Ga[k]["elbow5"]]); iou5 = np.mean([r["iou"] for r in Ga[k]["elbow5"]])
    ph = np.mean([Na[k][c] for c in Na[k] if c.startswith("phone")])
    po = np.mean([Na[k][c] for c in Na[k] if c.startswith("pocket")])
    AB[k] = dict(unk_elbow5=unk5, iou_elbow5=iou5, walk_nom=fa, walk_aggr=fb, recall=s["recall"], iou=s["iou"], split_elbow2=g2, split_wrist4=g4, phone=ph, pocket=po)
    print(f"   {k:22s} {fa:14.2f} {fb:15.2f} {s['recall']:12.2f} {s['iou']:5.2f} {g2:18.0f} {g4:18.0f} {ph:8.2f} {po:9.2f}   unk(elbow5)={unk5:4.1f} IoU(elbow5)={iou5:4.2f}")
R["ablation"] = AB
json.dump(R, open("results.json", "w"), default=lambda o: o.tolist() if hasattr(o, "tolist") else float(o))
print("\nelapsed", round(time.time() - t0, 1), "s")
