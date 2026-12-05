"""Per-action diagnostics for testset eval (visibility, HOI vs fusion, scene tags)."""
from __future__ import annotations

from collections import Counter
from typing import Any

HOI_HOLDING = "holding"
_SCENE_TAG_RULES = (
    ("high_unknown", lambda d: d["target_unknown_frac"] >= 0.45),
    (
        "torso_occlusion",
        lambda d: d["reason_counts"].get("wrist_occluded_by_torso", 0)
        >= max(3, 0.2 * d["n_frames"]),
    ),
    (
        "hand_not_visible",
        lambda d: d["reason_counts"].get("hand_not_visible", 0)
        >= max(3, 0.2 * d["n_frames"]),
    ),
    (
        "hoi_raw_strong_fused_weak",
        lambda d: d["hoi_raw_holding_frac"] >= 0.40
        and d["fused_holding_frac"] < 0.35
        and d["hoi_raw_holding_frac"] - d["fused_holding_frac"] >= 0.15,
    ),
    (
        "blur_or_pocket",
        lambda d: (
            d["reason_counts"].get("hand_roi_too_blurry", 0)
            + d["reason_counts"].get("hand_in_pocket_not_evaluated", 0)
        )
        >= max(2, 0.1 * d["n_frames"]),
    ),
    (
        "low_coverage_expected_hard",
        lambda d: not d["pass"]
        and d["coverage"] < 0.35
        and d["unknown_frac_both"] >= 0.35,
    ),
)


def target_hands_for_category(category_id: int) -> tuple[str, ...]:
    if category_id in (1, 10):
        return ("left",)
    if category_id in (2, 11):
        return ("right",)
    if category_id in (3, 12):
        return ("left", "right")
    return ("left", "right")


def _side_state(af, side: str) -> tuple[str, str, dict | None]:
    fused = getattr(af, side, None)
    if fused is None:
        return "unknown", "", None
    label = fused.label or "unknown"
    reason = str(getattr(fused, "reason", "") or "")
    hoi = (fused.judges or {}).get("hoi_detr")
    hoi_extra = hoi.extra if hoi is not None else None
    return label, reason, hoi_extra


def _hoi_judge_holding(af, side: str) -> bool:
    fused = getattr(af, side, None)
    if fused is None:
        return False
    hoi = (fused.judges or {}).get("hoi_detr")
    if hoi is None:
        return False
    return hoi.label == HOI_HOLDING


def summarize_action_analysis(
    analysis_frames: list,
    *,
    category_id: int,
    n_match: int,
    coverage: float,
    passed: bool,
) -> dict[str, Any]:
    """Build label/reason/HOI diagnostics for one action window."""
    n_frames = len(analysis_frames)
    targets = target_hands_for_category(category_id)
    label_counts: dict[str, Counter] = {s: Counter() for s in ("left", "right")}
    reason_counts: Counter = Counter()
    hoi_raw_holding = 0
    fused_holding_target = 0

    for af in analysis_frames:
        for side in ("left", "right"):
            lab, reason, _ = _side_state(af, side)
            label_counts[side][lab] += 1
        for side in targets:
            lab, reason, _ = _side_state(af, side)
            if reason:
                reason_counts[reason] += 1
            if _hoi_judge_holding(af, side):
                hoi_raw_holding += 1
            if lab == HOI_HOLDING:
                fused_holding_target += 1

    denom_tgt = max(1, n_frames * len(targets))
    unknown_tgt = sum(
        label_counts[s]["unknown"] for s in targets
    )
    unknown_both = label_counts["left"]["unknown"] + label_counts["right"]["unknown"]

    diag_base = {
        "n_frames": n_frames,
        "target_unknown_frac": unknown_tgt / denom_tgt,
        "unknown_frac_both": unknown_both / max(1, 2 * n_frames),
        "hoi_raw_holding_frac": hoi_raw_holding / denom_tgt,
        "fused_holding_frac": fused_holding_target / denom_tgt,
        "reason_counts": dict(reason_counts),
        "pass": passed,
        "coverage": coverage,
    }
    tags: list[str] = []
    for name, rule in _SCENE_TAG_RULES:
        try:
            if rule(diag_base):
                tags.append(name)
        except (KeyError, TypeError, ZeroDivisionError):
            continue

    def frac(side: str, lab: str) -> float:
        return label_counts[side][lab] / max(1, n_frames)

    return {
        "label_frac": {
            side: {
                "holding": round(frac(side, "holding"), 4),
                "empty": round(frac(side, "empty"), 4),
                "unknown": round(frac(side, "unknown"), 4),
            }
            for side in ("left", "right")
        },
        "reason_counts": dict(reason_counts.most_common()),
        "hoi_raw_holding_frac": round(hoi_raw_holding / denom_tgt, 4),
        "fused_holding_frac": round(fused_holding_target / denom_tgt, 4),
        "target_unknown_frac": round(unknown_tgt / denom_tgt, 4),
        "scene_tags": tags,
        "scene_tags_str": ",".join(tags) if tags else "",
        "interpretation_hints": _interpretation_hints(
            category_id, tags, diag_base, label_counts, n_frames
        ),
    }


def _interpretation_hints(
    category_id: int,
    tags: list[str],
    diag: dict,
    label_counts: dict[str, Counter],
    n_frames: int,
) -> list[str]:
    hints: list[str] = []
    hands = target_hands_for_category(category_id)
    for side in hands:
        u = label_counts[side]["unknown"] / max(1, n_frames)
        h = label_counts[side]["holding"] / max(1, n_frames)
        if u >= 0.4:
            hints.append(
                f"{side}: muchos frames unknown ({u:.0%}); revisar pose/recorte/oclusión"
            )
        if h >= 0.2 and diag["coverage"] < 0.35:
            hints.append(
                f"{side}: algo de holding ({h:.0%}) pero cobertura baja vs etiqueta"
            )
    if "hoi_raw_strong_fused_weak" in tags:
        hints.append(
            "HOI ve objeto en más frames de los que fusion confirma "
            "(torso/bolsillo/nitidez/temporal)"
        )
    if "torso_occlusion" in tags:
        hints.append("Muñeca/brazo marcados como ocluidos por torso (objeto pegado al cuerpo)")
    if category_id == 1 and label_counts["right"]["holding"] > label_counts["left"]["holding"]:
        hints.append(
            "Más holding en derecha que en izquierda; etiqueta cat=1 — ¿debería ser cat=3?"
        )
    return hints[:6]