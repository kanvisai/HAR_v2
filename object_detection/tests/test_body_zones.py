import numpy as np

from handobj.geometry.body_zones import classify_wrist_zone, wrist_near_pocket_disk


def _kpts_base():
    k = np.full((8, 3), np.nan)
    k[0] = [200, 100, 1]  # LS
    k[1] = [300, 100, 1]  # RS
    k[6] = [210, 300, 1]  # LH
    k[7] = [290, 300, 1]  # RH
    k[4] = [215, 295, 1]  # LW near left hip
    k[5] = [350, 200, 1]  # RW away
    return k


def test_classify_same_side_pocket():
    k = _kpts_base()
    assert classify_wrist_zone(k, "left") == "left_pocket"


def test_classify_opposite_pocket():
    k = _kpts_base()
    k[4] = [285, 295, 1]  # left wrist on right hip disk
    assert wrist_near_pocket_disk(k, "left", "right")
    assert classify_wrist_zone(k, "left") == "right_pocket"