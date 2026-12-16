"""Mano «en el cuerpo»: distancia muñeca–costado torso, normalizada por tamaño corporal.

El umbral es adimensional: distancia en píxeles ÷ torso_length (span hombros/caderas en la
imagen). Así escala con la distancia a la cámara: persona lejos = esqueleto pequeño en px,
pero el cociente se mantiene para la misma postura 3D.

Solo 2D: se penaliza muñeca **fuera del trapecio** hombro–cadera (brazo colgando al andar).
"""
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

# Mismo corte que la pose (har.pocket_filter.io.MIN_CONF): por debajo, el punto no se usa.
WRIST_CONF_MIN = 0.50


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


def _flank_x_at_y(
    y: float, shoulder: np.ndarray, hip: np.ndarray
) -> float | None:
    dy = float(hip[1] - shoulder[1])
    if abs(dy) < 1e-6:
        return None
    t = float(np.clip((y - shoulder[1]) / dy, 0.0, 1.0))
    return float(shoulder[0] + t * (hip[0] - shoulder[0]))


def _wrist_outside_silhouette(
    w: np.ndarray,
    kpts: np.ndarray,
    wrist_side: str,
    *,
    tl: float,
) -> bool:
    """Muñeca más allá del costado del trapecio (típico brazo colgando en 2D)."""
    ls, rs, lh, rh = _xy(kpts, LS), _xy(kpts, RS), _xy(kpts, LH), _xy(kpts, RH)
    sh, hip = _xy(kpts, _SHOULDER[wrist_side]), _xy(kpts, _HIP[wrist_side])
    if ls is None or rs is None or lh is None or rh is None or sh is None or hip is None:
        return False
    flank_x = _flank_x_at_y(w[1], sh, hip)
    if flank_x is None:
        return False
    margin = 0.04 * tl
    if wrist_side == "left":
        other_flank = _flank_x_at_y(w[1], rs, rh)
        if other_flank is not None and w[0] > other_flank + margin:
            return True
        return w[0] < flank_x - margin
    other_flank = _flank_x_at_y(w[1], ls, lh)
    if other_flank is not None and w[0] < other_flank - margin:
        return True
    return w[0] > flank_x + margin


def wrist_torso_clearance_norm(kpts: np.ndarray, wrist_side: str) -> float | None:
    """
    Distancia perpendicular muñeca → segmento hombro–cadera (mismo lado), ÷ torso_length.
    Si la muñeca cuelga fuera del trapecio, se suma penalización (no cuenta como contacto).
    """
    w = _xy(kpts, _WRIST[wrist_side])
    if w is None:
        return None
    tl = max(torso_length(kpts), 1e-6)
    sh, hip = _xy(kpts, _SHOULDER[wrist_side]), _xy(kpts, _HIP[wrist_side])
    if sh is None or hip is None:
        return None
    d_perp = _point_segment_dist(w, sh, hip)
    clr = d_perp / tl
    if _wrist_outside_silhouette(w, kpts, wrist_side, tl=tl):
        clr += 0.55
    return clr


# Contacto al costado (no bolsillo): clearance adimensional ≤ esto (tras escala torso).
DEFAULT_MAX_CLEARANCE = 0.16


def wrist_confidence(kpts: np.ndarray | None, wrist_side: str) -> float | None:
    """Confianza del keypoint de muñeca. Sin canal de confianza se toma como 1."""
    if kpts is None or kpts.shape[0] < 8:
        return None
    j = _WRIST[wrist_side]
    if kpts.shape[1] < 3:
        return 1.0
    conf = float(kpts[j, 2])
    if not np.isfinite(conf):
        return None
    return conf


def wrist_body_contact_strict(
    kpts: np.ndarray | None,
    wrist_side: str,
    *,
    max_clearance: float = DEFAULT_MAX_CLEARANCE,
    min_wrist_conf: float = WRIST_CONF_MIN,
) -> tuple[bool, str, float | None]:
    """
    True si la muñeca está en el cuerpo: bolsillo, bolsillo contrario o abdomen
    (pegada al costado, dentro del trapecio).

    HOI-DETR no interviene aquí. Solo cuenta si la confianza de la muñeca
    llega al umbral de la pose.
    """
    if kpts is None or kpts.shape[0] < 8:
        return False, "sin_pose", None
    conf = wrist_confidence(kpts, wrist_side)
    if conf is None or conf < min_wrist_conf:
        return False, "muñeca_baja", conf
    if wrist_in_pocket(kpts, wrist_side):
        return True, "bolsillo", 0.0
    other = "right" if wrist_side == "left" else "left"
    if wrist_near_pocket_disk(kpts, wrist_side, other):
        return True, "bolsillo_contrario", 0.0
    clr = wrist_torso_clearance_norm(kpts, wrist_side)
    if clr is None:
        return False, "sin_muñeca", None
    w = _xy(kpts, _WRIST[wrist_side])
    outside = w is not None and _wrist_outside_silhouette(
        w, kpts, wrist_side, tl=max(torso_length(kpts), 1e-6)
    )
    if outside:
        return False, f"fuera({clr:.2f})", clr
    if clr <= max_clearance:
        return True, f"dist={clr:.2f}", clr
    return False, f"lejos({clr:.2f})", clr


def body_contact_hands_summary(
    kpts: np.ndarray | None,
    *,
    max_clearance: float = DEFAULT_MAX_CLEARANCE,
) -> tuple[bool, list[str]]:
    bits: list[str] = []
    for side in ("left", "right"):
        ok, why, _clr = wrist_body_contact_strict(
            kpts, side, max_clearance=max_clearance
        )
        if ok:
            label = "izq." if side == "left" else "der."
            bits.append(f"{label} {why}")
    return bool(bits), bits