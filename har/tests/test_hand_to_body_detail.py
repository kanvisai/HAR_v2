from pathlib import Path

from pocket_filter.hand_to_body_detail import (
    build_hand_to_body_detail,
    compute_arm_extend_tuck_phases,
    detail_at_time,
    pair_has_extension_arc,
)
from pocket_filter.io import load_poses_array
from pocket_filter.config import load_pocket_config
from pocket_filter.types import PairEvidence, PocketResult


def test_detail_sides_and_timing():
    bp = PairEvidence(
        wrist="right",
        pocket="right",
        verdict="COMPATIBLE",
        motivo="APROXIMACION_OBSERVADA",
        t_origen=1.0,
        t_entrada=2.2,
        t_retirada=2.8,
        d_origen=0.55,
        d_entrada=0.18,
        approach_delta=0.20,
        valid_ratio=0.9,
        ipsilateral=True,
    )
    left = PairEvidence(
        wrist="left",
        pocket="left",
        verdict="COMPATIBLE",
        motivo="APROXIMACION_OBSERVADA",
        t_origen=0.5,
        t_entrada=1.5,
        t_retirada=2.0,
        d_origen=0.62,
        d_entrada=0.25,
        approach_delta=0.2,
        valid_ratio=0.85,
        ipsilateral=True,
    )
    result = PocketResult(
        resultado="COMPATIBLE",
        hand_to_body=True,
        filter_fp_safe=False,
        motivo="ACERCAMIENTO_EJE_TORSO",
        version="test",
        fps=12.0,
        n_frames=40,
        pairs=[left, bp],
        best_pair=bp,
        hand_to_body_raw=True,
        hand_to_body_confidence=0.66,
        kin_near_dwell_s=0.41,
    )
    detail = build_hand_to_body_detail(result)
    assert detail["sides"] == "both"
    assert len(detail["arms"]) == 2
    assert detail["arms"][0]["gesture_duration_s"] == 1.0
    assert detail["arms"][0]["near_body_duration_s"] == 0.5
    at = detail_at_time(detail, 1.0)
    assert "left" in at["wrists_at_t"]
    assert detail_at_time(detail, 2.5)["phase"] == "none"

    cfg = load_pocket_config()
    assert not pair_has_extension_arc(
        PairEvidence(
            wrist="right",
            pocket="right",
            verdict="COMPATIBLE",
            motivo="APROXIMACION_OBSERVADA",
            t_origen=1.0,
            t_entrada=2.0,
            d_origen=0.35,
            d_entrada=0.2,
            approach_delta=0.1,
        ),
        cfg,
    )


def test_arm_phases_extend_then_tuck():
    chunk = Path(
        "/home/debian/Documentos/Kanvis/falsos positivos 28noviembre/7/chunk_004/poses_full.npy"
    )
    if not chunk.is_file():
        return
    poses, conf = load_poses_array(chunk)
    phases = compute_arm_extend_tuck_phases(poses, fps=12.0, aspect=1280 / 720, keypoint_conf=conf)
    right = next(p for p in phases if p["wrist"] == "right")
    assert 42 <= right["frame_extended"] <= 56
    assert 62 <= right["frame_tucked"] <= 88
    assert 1.0 <= right["action_duration_s"] <= 3.0


def test_concat_extend_retract_merged_clip5():
    merged = Path(
        "/home/debian/Documentos/Kanvis/falsos positivos 28noviembre/5/merged.npy"
    )
    if not merged.is_file():
        return
    poses, conf = load_poses_array(merged)
    phases = compute_arm_extend_tuck_phases(
        poses, fps=24.0, aspect=16.0 / 9.0, keypoint_conf=conf
    )
    right_concat = [
        p
        for p in phases
        if p["wrist"] == "right" and p.get("motivo") == "CONCAT_EXTEND_RETRACT"
    ]
    assert right_concat
    main = next(p for p in right_concat if 155 <= p["frame_extended"] <= 190)
    assert 160 <= main["frame_extended"] <= 175
    assert main["frame_tucked"] >= 200
    assert main["axis_delta"] >= 0.10
    assert main.get("lateral_peak", 0) >= 0.18


def test_contact_deep_counts_as_arc_without_origin():
    cfg = load_pocket_config()
    assert pair_has_extension_arc(
        PairEvidence(
            wrist="left",
            pocket="left",
            verdict="COMPATIBLE",
            motivo="CONTACTO_BOLSILLO",
            t_entrada=0.5,
            d_entrada=cfg.deep_contact_r - 0.02,
        ),
        cfg,
    )