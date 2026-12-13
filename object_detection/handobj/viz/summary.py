from __future__ import annotations

from handobj.fusion.fuse import FusedHandFrame

_REASON_ES: dict[str, str] = {
    "hand_not_visible": "Mano no visible — no se puede afirmar objeto ni vacía",
    "wrist_occluded_by_torso": "Muñeca tapada por el cuerpo — no se evalúa objeto en esa mano",
    "hand_in_pocket_not_evaluated": "Mano en bolsillo — no evaluable como «lleva objeto»",
    "hand_roi_too_blurry": "Imagen borrosa — no evaluable",
    "no_model_cannot_assert_holding": "Sin modelo: no se afirma objeto",
    "holding_below_threshold": "Señal débil — no se afirma objeto",
    "holding_score_without_bbox": "Sin caja de objeto fiable — no se afirma",
    "insufficient_evidence": "Sin prueba suficiente",
    "owlvit_holding_strict": "OWL con umbral alto",
    "owlvit_empty_strict": "OWL: mano vacía (umbral alto)",
    "zero_shot_holding_strict": "HOI-DETR/VLM/OWL con umbral alto",
    "zero_shot_empty_strict": "HOI-DETR/VLM/OWL: mano vacía (umbral alto)",
    "holding_pending_confirmation": "Objeto en 1 frame — esperando confirmación temporal",
    "empty_pending_confirmation": "Vacía en 1 frame — esperando confirmación temporal",
    "temporal_hold_confirmed": "Objeto confirmado (2+ frames @ 6 fps)",
    "temporal_empty_confirmed": "Mano vacía confirmada (2+ frames @ 6 fps)",
}


def _hand_name(side: str) -> str:
    return "IZQUIERDA" if side == "left" else "DERECHA"


def _score_pct(fused: FusedHandFrame | None) -> str:
    if fused is None:
        return ""
    sc = float(getattr(fused, "score", 0.0) or 0.0)
    if sc <= 0:
        return ""
    return f"{sc:.0%}"


def hand_verdict_line(
    side: str,
    fused: FusedHandFrame | None,
    *,
    roi_missing: bool,
) -> tuple[str, str]:
    name = _hand_name(side)
    if roi_missing or fused is None:
        why = "hand_not_visible"
        if fused is not None and getattr(fused, "reason", ""):
            why = fused.reason
        return (
            f"Mano {name}: NO EVALUABLE",
            _REASON_ES.get(why, _REASON_ES["hand_not_visible"]),
        )
    reason = getattr(fused, "reason", "") or ""
    lab = fused.label
    sc = fused.score

    if reason == "hand_not_visible":
        return f"Mano {name}: NO EVALUABLE", _REASON_ES["hand_not_visible"]

    if lab == "holding":
        pct = f" ({sc:.0%})" if sc > 0 else ""
        return (
            f"Mano {name}: CON OBJETO{pct}",
            f"Confianza {sc:.0%} · {_REASON_ES.get(reason, reason)}",
        )
    if lab == "empty":
        return (
            f"Mano {name}: VACÍA (confirmada)",
            f"Confianza {sc:.0%} · {_REASON_ES.get(reason, reason)}",
        )

    det = _REASON_ES.get(reason, reason or "sin conclusión")
    if sc > 0:
        det += f" (score {sc:.0%})"
    return f"Mano {name}: NO EVALUABLE", det


def frame_headline(
    left: FusedHandFrame | None,
    right: FusedHandFrame | None,
    *,
    left_roi_ok: bool,
    right_roi_ok: bool,
) -> str:
    def holding(f: FusedHandFrame | None, ok: bool) -> bool:
        return ok and f is not None and f.label == "holding"

    def confirmed_empty(f: FusedHandFrame | None, ok: bool) -> bool:
        return ok and f is not None and f.label == "empty"

    lh, rh = holding(left, left_roi_ok), holding(right, right_roi_ok)
    if lh and rh:
        pl, pr = _score_pct(left), _score_pct(right)
        bits = [b for b in (f"Izq. {pl}" if pl else "", f"Der. {pr}" if pr else "") if b]
        extra = f" — {' · '.join(bits)}" if bits else ""
        return f"OBJETO EN AMBAS MANOS{extra}"
    if lh:
        pct = _score_pct(left)
        return f"OBJETO EN MANO IZQUIERDA{f' ({pct})' if pct else ''}"
    if rh:
        pct = _score_pct(right)
        return f"OBJETO EN MANO DERECHA{f' ({pct})' if pct else ''}"

    if not left_roi_ok and not right_roi_ok:
        return "MANOS NO VISIBLES — SIN AFIRMAR OBJETO"
    if lh or rh:
        pass
    le = confirmed_empty(left, left_roi_ok)
    re = confirmed_empty(right, right_roi_ok)
    if le and re:
        return "MANOS VACÍAS (confirmadas)"
    if le and not right_roi_ok:
        return "IZQ. VACÍA CONFIRMADA · DER. NO EVALUABLE"
    if re and not left_roi_ok:
        return "DER. VACÍA CONFIRMADA · IZQ. NO EVALUABLE"

    return "SIN OBJETO AFIRMADO EN ESTE FRAME"