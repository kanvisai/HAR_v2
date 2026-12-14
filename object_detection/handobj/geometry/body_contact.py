"""Mano «en el cuerpo»: distancia muñeca–silueta torso (landmarks), no caja amplia."""
from __future__ import annotations

import numpy as np

from handobj.geometry.body_zones import (
    LS,
    LH,
    RS,
    RH,
    LE,
    RE,
    LW,
    RW,
    torso_length,
    wrist_in_pocket,
    wrist_near_pocket_disk,
)

_WRIST = {"left": LW, "right": RW}
_SHOULDER = {"left": LS, "right": RS}
_HIP = {"left": LH, "right": RH}
_ELBOW = {"left": LE, "right": RE}

# Distancia normalizada (÷ torso_length) por debajo de la cual cuenta contacto.
DEFAULT_MAX_CLEARANCE = 0.26
# Bolsillo: mismo disco que body_zones, un poco más estricto en borde.
POCKET_RADIUS_FRAC = 0.20


def _xy(kpts: np.ndarray, j: int) -> np.ndarray | None:
    if j < 0 or j >= kpts.shape[0] or not np.isfinite(kpts[j, :2]).all():
        return None
    return kpts[j, :2].astype(np.float64)


def _point_segment_dist(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-9:
        return float(np.linalg.norm(p - a))
    t = float(np.clip(np.dot(p - a, ab) / denom, 0.0, 1.0))
    proj = a + t * ab
    return float(np.linalg.norm(p - proj))


def wrist_torso_clearance_norm(kpts: np.ndarray, wrist_side: str) -> float | None:
    """
    Distancia mínima muñeca → contorno torso (segmentos hombro–cadera y hombro–codo).
    Normalizada por torso_length. Mayor = más alejada del cuerpo.
    """
    w = _xy(kpts, _WRIST[wrist_side])
    if w is None:
        return None
    tl = max(torso_length(kpts), 1e-6)
    dists: list[float] = []
    sh, hip, elbow = _SHOULDER[wrist_side], _HIP[wrist_side], _ELBOW[wrist_side]
    for j0, j1 in ((sh, hip), (sh, elbow), (elbow, hip)):
        a, b = _xy(kpts, j0), _xy(kpts, j1)
        if a is not None and b is not None:
            dists.append(_point_segment_dist(w, a, b))
    # Línea cintura hombros / caderas (muñeca cruzando frente al torso).
    for j0, j1 in ((LS, RS), (LH, RH)):
        a, b = _xy(kpts, j0), _xy(kpts, j1)
        if a is not None and b is not None:
            dists.append(_point_segment_dist(w, a, b))
    if not dists:
        return None
    return min(dists) / tl


def wrist_body_contact_strict(
    kpts: np.ndarray | None,
    wrist_side: str,
    *,
    max_clearance: float = DEFAULT_MAX_CLEARANCE,
) -> tuple[bool, str, float | None]:
    """
    True si muñeca en bolsillo o clearance al torso <= umbral.
    Devuelve (contacto, motivo corto, clearance_norm).
    """
    if kpts is None or kpts.shape[0] < 8:
        return False, "sin_pose", None
    if wrist_in_pocket(kpts, wrist_side):
        return True, "bolsillo", 0.0
    other = "right" if wrist_side == "left" else "left"
    if wrist_near_pocket_disk(kpts, wrist_side, other):
        return True, "bolsillo_contrario", 0.0
    clr = wrist_torso_clearance_norm(kpts, wrist_side)
    if clr is None:
        return False, "sin_muñeca", None
    if clr <= max_clearance:
        return True, f"dist≤{max_clearance:.2f}", clr
    return False, f"lejos({clr:.2f})", clr


def body_contact_hands_summary(
    kpts: np.ndarray | None,
    *,
    max_clearance: float = DEFAULT_MAX_CLEARANCE,
) -> tuple[bool, list[str]]:
    """(alguna mano en contacto, fragmentos 'izq. dist…')."""
    bits: list[str] = []
    for side in ("left", "right"):
        ok, why, clr = wrist_body_contact_strict(
            kpts, side, max_clearance=max_clearance
        )
        if ok:
            label = "izq." if side == "left" else "der."
            bits.append(f"{label} {why}")
    return bool(bits), bits