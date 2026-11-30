"""Unit / regression tests for arm_reach_fsm.py  (run: python -m pytest -q  or  python test_arm_reach_fsm.py)"""
import numpy as np

from arm_reach_fsm import ReachConfig, State, process_clip, bilateral_flag
from synth import build_clip

H = int(State.EXTENDED_HOLD)


def _clip(seed=0, fps=24.0, yaw=0, kind="lateral", arm="right", **kw):
    rng = np.random.default_rng(seed)
    return build_clip(rng, fps, yaw, kind=kind, arm=arm, noise=True, dropout=False, hold_s=1.6, **kw)


def test_hold_is_emitted_without_waiting_for_retraction():
    c = _clip(1)
    g0, g1 = c["gt"]["ext"]
    # cut the clip in the middle of the hold: the arm is still extended, no retraction has happened
    cut = (g0 + g1) // 2 + 3
    r = process_clip(c["poses"][:cut], ReachConfig(fps=24.0))
    assert (r["arms"]["right"]["state"][-3:] == H).all()
    assert r["arms"]["right"]["episodes"] == []          # no closed episode yet -> UI must not depend on it


def test_causality_prefix_invariance():
    c = _clip(2, walk_pre=3.0, yaw=45)
    full = process_clip(c["poses"], ReachConfig(fps=24.0))
    for cut in (60, 120, 150, 175, 200):
        part = process_clip(c["poses"][:cut], ReachConfig(fps=24.0))
        for a in ("left", "right"):
            assert (part["arms"][a]["state"] == full["arms"][a]["state"][:cut]).all(), (a, cut)


def test_single_and_double_frame_elbow_dropout_does_not_split_hold():
    for d in (1, 2, 5):
        c = _clip(3)
        g0, g1 = c["gt"]["ext"]
        P = c["poses"].copy()
        mid = (g0 + g1) // 2
        P[mid:mid + d, 3] = np.nan                    # right elbow (the "frame 166" case)
        r = process_clip(P, ReachConfig(fps=24.0))
        s = r["arms"]["right"]["state"]
        seg = np.diff(np.r_[0, (s == H).astype(int), 0])
        assert (seg == 1).sum() == 1, f"hold split by a {d}-frame elbow gap"


def test_long_wrist_gap_goes_unknown_and_never_infers_retraction():
    c = _clip(4)
    g0, g1 = c["gt"]["ext"]
    P = c["poses"].copy()
    mid = (g0 + g1) // 2
    P[mid:mid + 8, 5] = np.nan                        # 8 frames > bridge length, < resume window
    r = process_clip(P, ReachConfig(fps=24.0))
    s = r["arms"]["right"]["state"]
    assert (s[mid + 4:mid + 8] == State.UNKNOWN).all()
    assert State.RETRACTED not in s[mid:mid + 8] and State.RETRACTING not in s[mid:mid + 8]
    assert s[mid + 12] == H                           # resumed


def test_gap_longer_than_resume_window_truncates_episode():
    c = _clip(5)
    g0, g1 = c["gt"]["ext"]
    P = c["poses"].copy()
    mid = (g0 + g1) // 2
    P[mid:mid + 40, 5] = np.nan                       # > 1 s
    r = process_clip(P, ReachConfig(fps=24.0))
    ev = [e["event"] for e in r["arms"]["right"]["events"]]
    assert "EPISODE_TRUNCATED" in ev


def test_confidence_channel_is_masked():
    c = _clip(6)
    P = c["poses"]
    conf = np.ones(P.shape[:2])
    g0, g1 = c["gt"]["ext"]
    conf[g0 + 5:g0 + 7, 5] = 0.2
    P3 = np.concatenate([P, conf[..., None]], -1)
    P2 = P.copy()
    P2[g0 + 5:g0 + 7, 5] = np.nan
    a = process_clip(P3, ReachConfig(fps=24.0))["arms"]["right"]["Ef"]
    b = process_clip(P2, ReachConfig(fps=24.0))["arms"]["right"]["Ef"]
    assert np.allclose(a, b, equal_nan=True)


def test_dwell_is_in_seconds_not_frames():
    lat = {}
    for fps in (12.0, 24.0):
        rng = np.random.default_rng(7)
        c = build_clip(rng, fps, 0, kind="lateral", arm="right", noise=False, dropout=False, hold_s=1.6)
        g0, g1 = c["gt"]["ext"]
        s = process_clip(c["poses"], ReachConfig(fps=fps))["arms"]["right"]["state"]
        lat[fps] = (np.flatnonzero(s[g0:] == H)[0]) / fps
    assert abs(lat[12.0] - lat[24.0]) < 0.25, lat


def test_walking_alone_never_triggers_nominal_swing():
    rng = np.random.default_rng(8)
    for yaw in (0, 45, 90):
        c = build_clip(rng, 24.0, yaw, kind=None, walk_only=10.0)
        r = process_clip(c["poses"], ReachConfig(fps=24.0))
        for a in ("left", "right"):
            assert not (r["arms"][a]["state"] == H).any(), (yaw, a)


def test_unilateral_reach_is_not_bilateral():
    c = _clip(9)
    assert not bilateral_flag(process_clip(c["poses"], ReachConfig(fps=24.0))).any()


def test_determinism():
    c = _clip(10, yaw=45)
    a = process_clip(c["poses"], ReachConfig(fps=24.0))["arms"]["right"]["state"]
    b = process_clip(c["poses"], ReachConfig(fps=24.0))["arms"]["right"]["state"]
    assert (a == b).all()


if __name__ == "__main__":
    n = 0
    for k, v in list(globals().items()):
        if k.startswith("test_"):
            v()
            n += 1
            print("ok", k)
    print(n, "tests passed")
