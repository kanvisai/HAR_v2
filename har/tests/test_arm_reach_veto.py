"""Veto cesta + playhead desde confirm (clip 5 Kanvis)."""
from pathlib import Path

import numpy as np

from pocket_filter.arm_reach_fsm import ReachConfig, process_clip
from pocket_filter.arm_reach_view import arm_phases_from_fsm, fsm_at_frame
from pocket_filter.arm_reach_veto import vetoed_spans_for_clip
from pocket_filter.io import load_poses_array

CLIP5 = Path("/home/debian/Documentos/Kanvis/falsos positivos 28noviembre/5/merged.npy")


def test_clip5_f105_no_extended_banner():
    if not CLIP5.is_file():
        return
    poses, _ = load_poses_array(CLIP5)
    res = process_clip(poses, ReachConfig(fps=12.0))
    veto = vetoed_spans_for_clip(res, poses, fps=12.0)
    res["veto_spans"] = veto
    ph = fsm_at_frame(res, 105, refined=False, veto_spans=veto)
    assert ph["phase"] == "none"
    assert not ph["any_hold"]


def test_clip5_basket_episode_vetoed_from_list():
    if not CLIP5.is_file():
        return
    poses, _ = load_poses_array(CLIP5)
    res = process_clip(poses, ReachConfig(fps=12.0))
    veto = vetoed_spans_for_clip(res, poses, fps=12.0)
    phases = arm_phases_from_fsm(res, 12.0, veto_spans=veto)
    left = [p for p in phases if p["wrist"] == "left"]
    assert left == [] or not any(p["frame_extended"] <= 104 <= p["frame_tucked"] for p in left)


def test_clip5_f159_right_may_hold():
    if not CLIP5.is_file():
        return
    poses, _ = load_poses_array(CLIP5)
    res = process_clip(poses, ReachConfig(fps=12.0))
    from pocket_filter.arm_reach_veto import _legacy_stop_ranges

    res["stop_ranges"] = _legacy_stop_ranges(poses, 12.0, 16 / 9)
    veto = vetoed_spans_for_clip(res, poses, fps=12.0)
    ph = fsm_at_frame(res, 159, refined=False, veto_spans=veto)
    assert ph["phase"] in ("extended", "retracting", "none")


def test_clip5_stop_settle_not_extended_at_130():
    if not CLIP5.is_file():
        return
    poses, _ = load_poses_array(CLIP5)
    res = process_clip(poses, ReachConfig(fps=12.0))
    from pocket_filter.arm_reach_veto import _legacy_stop_ranges

    res["stop_ranges"] = _legacy_stop_ranges(poses, 12.0, 16 / 9)
    veto = vetoed_spans_for_clip(res, poses, fps=12.0)
    res["veto_spans"] = veto
    ph = fsm_at_frame(res, 130, refined=False, veto_spans=veto)
    assert ph["phase"] == "none"
    assert not ph["any_hold"]


def test_clip5_real_reach_after_settle():
    if not CLIP5.is_file():
        return
    poses, _ = load_poses_array(CLIP5)
    res = process_clip(poses, ReachConfig(fps=12.0))
    from pocket_filter.arm_reach_veto import _legacy_stop_ranges

    res["stop_ranges"] = _legacy_stop_ranges(poses, 12.0, 16 / 9)
    veto = vetoed_spans_for_clip(res, poses, fps=12.0)
    res["veto_spans"] = veto
    ph = fsm_at_frame(res, 168, refined=False, veto_spans=veto)
    assert ph["phase"] == "extended"