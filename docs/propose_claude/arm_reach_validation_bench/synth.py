"""
synth.py -- kinematic simulator of an 8-keypoint upper body (shoulders, elbows, wrists, hips).

Simplified 3D body (torso length = 1, anthropometric ratios from Drillis & Contini), orthographic
projection with a yaw angle between subject and camera. Produces normalised image coordinates
(x/aspect, y) with NaN dropouts, AR(1) jitter and rare outliers.

This is a LOGIC / STRESS test bench, not a validation: it encodes the same anthropometric priors
that the detector uses, so thresholds must still be calibrated on real labelled Kanvis clips.
"""
from __future__ import annotations

import numpy as np

D2R = np.pi / 180.0
U_LEN, F_LEN = 0.65, 0.51     # upper arm, forearm (torso length = 1)
SH_HALF, HIP_HALF = 0.45, 0.32
ASPECT = 16.0 / 9.0


def unit(v):
    return v / np.linalg.norm(v)


def slerp(a, b, w):
    om = np.arccos(np.clip(a @ b, -1, 1))
    if om < 1e-6:
        return a
    return (np.sin((1 - w) * om) * a + np.sin(w * om) * b) / np.sin(om)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def arm_dir(alpha_deg, beta_deg, sgn):
    """alpha: polar angle from straight-down; beta: azimuth (0 = forward, 90 = lateral-outward)."""
    a, b = alpha_deg * D2R, beta_deg * D2R
    return np.array([sgn * np.sin(a) * np.sin(b), np.cos(a), np.sin(a) * np.cos(b)])


def forearm_dir(d_u, eps_deg):
    z = np.array([0.0, 0.0, 1.0])
    f = z - (z @ d_u) * d_u
    if np.linalg.norm(f) < 1e-6:
        f = np.array([1.0, 0.0, 0.0])
    f = unit(f)
    e = eps_deg * D2R
    return np.cos(e) * d_u + np.sin(e) * f


REACH_TARGETS = {          # (alpha, beta, elbow flexion)   -- right arm convention, left mirrored
    "lateral":      (85.0, 80.0, 10.0),
    "fwd_lateral":  (75.0, 40.0, 15.0),
    "up":           (135.0, 70.0, 10.0),
    "low":          (45.0, 70.0, 10.0),
    "fwd_depth":    (80.0, 0.0, 15.0),
}
NEG_TARGETS = {            # hard negatives: not a reach toward an object
    "pocket":   (15.0, 60.0, 70.0),
    "phone":    (30.0, 0.0, 150.0),
}


def build_clip(rng, fps=24.0, yaw_deg=0.0, kind="lateral", arm="right", walk_pre=0.0, walk_only=0.0,
               hold_s=None, noise=True, dropout=True, cart=False,
               forced_gaps=None, ell=None, swing_deg=(10.0, 30.0), sigma=(0.02, 0.05), glitch_rate=0.0):
    """Returns dict(poses, gt) ; poses (T,8,2) normalised image coords with NaNs."""
    ell = ell or rng.uniform(0.09, 0.20)                 # torso length in image-height units
    T_s = rng.uniform(0.95, 1.25)                        # arm swing period
    A_sw = rng.uniform(*swing_deg) * D2R                 # arm-swing amplitude
    yaw = yaw_deg * D2R

    t_pre = walk_pre if kind else 0.0
    stand0 = 1.5
    ramp = rng.uniform(0.35, 0.6)
    hold = hold_s if hold_s is not None else rng.uniform(0.8, 2.0)
    ret = rng.uniform(0.35, 0.6)
    tail = 1.8
    if walk_only > 0:
        total = walk_only
        t_walk_end = walk_only
        t_r0 = t_r1 = t_r2 = t_r3 = None
    else:
        t_walk_end = t_pre
        t_r0 = t_pre + stand0 + (0.5 if t_pre > 0 else 0.0)
        t_r1 = t_r0 + ramp
        t_r2 = t_r1 + hold
        t_r3 = t_r2 + ret
        total = t_r3 + tail
    T = int(total * fps)
    t = np.arange(T) / fps

    # walking envelope (stops smoothly over 0.5 s)
    if walk_only > 0 or t_pre > 0:
        e_walk = np.where(t < t_walk_end, 1.0, np.clip(1.0 - (t - t_walk_end) / 0.5, 0.0, 1.0))
    else:
        e_walk = np.zeros(T)

    # reach weight w(t) for the chosen arm
    w = np.zeros(T)
    if t_r0 is not None and kind:
        w = np.where(t < t_r0, 0.0,
            np.where(t < t_r1, smoothstep((t - t_r0) / ramp),
            np.where(t < t_r2, 1.0, 1.0 - smoothstep((t - t_r2) / ret))))
    tgt_tbl = REACH_TARGETS if kind in REACH_TARGETS else NEG_TARGETS
    tgt = tgt_tbl.get(kind)

    # body motion
    # walking direction = facing direction (+- 25 deg): image translation ~ sin(yaw), depth change ~ cos(yaw)
    v_walk = rng.uniform(2.0, 2.8)                       # torso lengths / s
    off = rng.uniform(-25.0, 25.0)
    dsign = rng.choice([-1.0, 1.0])
    X = np.cumsum(dsign * v_walk * np.sin((yaw_deg + off) * D2R) * e_walk / fps)
    scale = 1.0 + np.cumsum(dsign * 0.03 * np.cos((yaw_deg + off) * D2R) * e_walk / fps)
    bob = 0.02 * e_walk * np.sin(2 * np.pi * 2 * t / T_s)
    sway = 0.03 * e_walk * np.sin(2 * np.pi * t / T_s)

    sg = {"left": -1.0, "right": 1.0}
    pts3 = np.zeros((T, 8, 3))
    ph0 = {"right": 0.0, "left": np.pi}
    jit_ph = rng.uniform(0, 2 * np.pi, 3)
    for k in range(T):
        for name, i_s, i_e, i_w in (("left", 0, 2, 4), ("right", 1, 3, 5)):
            s = sg[name]
            S = np.array([s * SH_HALF, bob[k], 0.0])
            ph = 2 * np.pi * t[k] / T_s + ph0[name]
            if cart:
                gam_dir = arm_dir(55.0, 0.0, s)
                base_u = gam_dir
                base_eps = 30.0
            else:
                gam = e_walk[k] * A_sw * np.sin(ph)
                base_u = unit(np.array([s * np.sin(0.12), np.cos(gam), np.sin(gam)]))
                base_eps = 15.0 + 15.0 * e_walk[k] * max(0.0, np.sin(ph))
            d_u, eps = base_u, base_eps
            if name == arm and tgt is not None and w[k] > 0:
                a_t, b_t, e_t = tgt
                if tgt_tbl is REACH_TARGETS:
                    a_t += 4.0 * np.sin(2 * np.pi * 1.3 * t[k] + jit_ph[0])
                    b_t += 6.0 * np.sin(2 * np.pi * 0.9 * t[k] + jit_ph[1])
                d_t = arm_dir(a_t, b_t, s)
                d_u = slerp(base_u, d_t, w[k])
                eps = (1 - w[k]) * base_eps + w[k] * e_t
            E = S + U_LEN * d_u
            W = E + F_LEN * forearm_dir(d_u, eps)
            pts3[k, i_s], pts3[k, i_e], pts3[k, i_w] = S, E, W
        pts3[k, 6] = np.array([-HIP_HALF, 1.0 + bob[k], 0.0])
        pts3[k, 7] = np.array([HIP_HALF, 1.0 + bob[k], 0.0])
    pts3[:, :, 0] += sway[:, None]

    # orthographic projection with yaw (isotropic units = torso lengths)
    xi = pts3[:, :, 0] * np.cos(yaw) + pts3[:, :, 2] * np.sin(yaw) + X[:, None]
    yi = pts3[:, :, 1]
    iso = np.stack([xi, yi], -1) * (ell * scale)[:, None, None]
    cx = 0.5 * ASPECT - X[-1] * ell / 2
    iso[..., 0] += cx
    iso[..., 1] += 0.35

    clean = iso.copy()
    P = iso.copy()
    if noise:
        sig = rng.uniform(*sigma) * ell * scale
        n = np.zeros((8, 2))
        phi = 0.5
        for k in range(T):
            n = phi * n + np.sqrt(1 - phi ** 2) * rng.standard_normal((8, 2)) * sig[k]
            P[k] += n
        out = rng.random((T, 8)) < 0.004
        ang = rng.uniform(0, 2 * np.pi, (T, 8))
        mag = rng.uniform(0.25, 0.6, (T, 8)) * ell * scale[:, None]
        P += out[..., None] * np.stack([np.cos(ang), np.sin(ang)], -1) * mag[..., None]
    if glitch_rate > 0:                                  # tracker glitches: wrist/elbow snaps away for 0.15-0.45 s
        for kp in (2, 3, 4, 5):
            k = 0
            while k < T:
                if rng.random() < glitch_rate / fps:
                    d = int(rng.uniform(0.15, 0.45) * fps)
                    ang0 = rng.uniform(0, 2 * np.pi)
                    mag0 = rng.uniform(0.5, 1.1) * ell * scale[k]
                    P[k:k + d, kp] += np.array([np.cos(ang0), np.sin(ang0)]) * mag0
                    k += d
                k += 1
    mask = np.zeros((T, 8), bool)
    if dropout:
        for kp in range(8):
            rate = 0.012 if kp in (2, 3, 4, 5) else 0.004
            k = 0
            while k < T:
                if rng.random() < rate:
                    d = rng.choice([1, 2, 3, 4, 5], p=[0.55, 0.25, 0.10, 0.05, 0.05])
                    mask[k:k + d, kp] = True
                    k += d
                k += 1
    if forced_gaps:
        for (fr, kp, d) in forced_gaps:
            mask[fr:fr + d, kp] = True
    P[mask] = np.nan
    P[..., 0] /= ASPECT                                  # back to normalised image coords

    gt = dict(arm=arm, kind=kind, fps=fps, yaw=yaw_deg, T=T, w=w, e_walk=e_walk, t=t,
              t_r=(t_r0, t_r1, t_r2, t_r3), clean=clean, ell=ell)
    if t_r0 is not None and kind:
        ext = np.flatnonzero(w >= 0.7)
        gt["ext"] = (int(ext[0]), int(ext[-1]) + 1) if len(ext) else None
        # observability: image-plane displacement of the true wrist w.r.t. its rest position
        iw, isd = {"left": (4, 0), "right": (5, 1)}[arm]
        rel = clean[:, iw] - clean[:, isd]                      # wrist relative to its shoulder (image plane)
        k0 = max(0, int(t_r0 * fps) - 1)
        disp = np.linalg.norm(rel - rel[k0], axis=1) / (ell * scale)
        gt["obs_disp"] = float(disp[ext].max()) if len(ext) else 0.0
    return dict(poses=P.astype(np.float32).astype(float), gt=gt)
