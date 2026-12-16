"""Distancia muñeca–torso para «mano al cuerpo»."""
from __future__ import annotations

import numpy as np

from handobj.geometry.body_contact import (
    body_contact_hands_summary,
    wrist_body_contact_strict,
    wrist_torso_clearance_norm,
)
from handobj.geometry.body_zones import LH, LW, LS, RH, RS, RW


def _kpts_base() -> np.ndarray:
    k = np.full((8, 3), np.nan, dtype=np.float64)
    k[LS] = [100, 80, 1]
    k[RS] = [200, 80, 1]
    k[LH] = [110, 200, 1]
    k[RH] = [190, 200, 1]
    return k


def test_arm_swing_far_from_body() -> None:
    k = _kpts_base()
    # Muñeca izq. colgando lejos del flank (como andando).
    k[LW] = [40, 170, 1]
    clr = wrist_torso_clearance_norm(k, "left")
    assert clr is not None and clr > 0.35
    ok, _, _ = wrist_body_contact_strict(k, "left")
    assert ok is False
    any_c, bits = body_contact_hands_summary(k)
    assert not any_c and not bits


def test_both_arms_hanging_while_walking() -> None:
    k = _kpts_base()
    k[LW] = [55, 165, 1]
    k[RW] = [245, 165, 1]
    any_c, bits = body_contact_hands_summary(k)
    assert not any_c


def test_hand_at_hip_pocket() -> None:
    k = _kpts_base()
    k[LW] = [108, 195, 1]
    ok, why, _ = wrist_body_contact_strict(k, "left")
    assert ok is True
    assert "bolsillo" in why or "dist" in why


def test_pocket_below_wrist_conf_does_not_count() -> None:
    k = _kpts_base()
    k[LW] = [108, 195, 0.49]
    ok, why, _ = wrist_body_contact_strict(k, "left")
    assert ok is False
    assert why == "muñeca_baja"
    k[LW, 2] = 0.50
    ok, why, _ = wrist_body_contact_strict(k, "left")
    assert ok is True