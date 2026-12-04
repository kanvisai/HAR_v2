from __future__ import annotations

from dataclasses import dataclass

from handobj.judges.base import JudgeResult


def _primary_zero_shot(by_name: dict, cfg: dict) -> JudgeResult | None:
    pref = str(cfg.get("zero_shot_judge", "hoi_detr")).lower()
    named = {
        "hoi_detr": by_name.get("hoi_detr"),
        "vlm": by_name.get("vlm"),
        "owlvit": by_name.get("owlvit"),
    }
    order = [pref, "hoi_detr", "vlm", "owlvit"]
    seen: set[str] = set()
    for key in order:
        if key in seen:
            continue
        seen.add(key)
        hit = named.get(key)
        if hit is not None:
            return hit
    return None


@dataclass
class FusedHandFrame:
    label: str  # holding | empty | unknown
    score: float
    obj_bbox_xyxy: tuple[int, int, int, int] | None
    judges: dict[str, JudgeResult]
    reason: str = ""


def fuse_hand_frame(
    results: list[JudgeResult],
    *,
    cfg: dict,
    wrist_in_pocket: bool = False,
    hand_visible: bool = True,
    sharpness: float = 0.0,
) -> FusedHandFrame:
    """
    Very restrictive fusion (user policy):
    - Hand not visible → never holding, never “confident empty”; unknown only.
    - Holding only from HOI-DETR/VLM/OWL zero-shot with high score (+ bbox if configured).
    - Pocket / blur → unknown (no object claim).
    """
    by_name = {r.judge: r for r in results}
    o = _primary_zero_shot(by_name, cfg)

    if not hand_visible:
        return FusedHandFrame(
            "unknown",
            0.0,
            None,
            by_name,
            reason="hand_not_visible",
        )

    strict = bool(cfg.get("strict", True))
    min_sharp = float(cfg.get("min_sharpness", 25.0))
    if strict and sharpness < min_sharp:
        return FusedHandFrame(
            "unknown",
            0.0,
            None,
            by_name,
            reason="hand_roi_too_blurry",
        )

    if wrist_in_pocket:
        hold_override = float(cfg.get("pocket_override_min_score", 0.55))
        if not (
            o is not None
            and o.label == "holding"
            and o.score >= hold_override
            and (o.obj_bbox_xyxy is not None or not cfg.get("require_bbox_for_holding", True))
        ):
            return FusedHandFrame(
                "unknown",
                0.0,
                None,
                by_name,
                reason="hand_in_pocket_not_evaluated",
            )

    if o is not None and o.extra.get("reason") in (
        "no_torch_transformers",
        "hoi_detr_not_installed",
        "hoi_detr_worker_error",
    ):
        return FusedHandFrame(
            "unknown",
            0.0,
            None,
            by_name,
            reason="no_model_cannot_assert_holding",
        )

    hold_min = float(cfg.get("holding_min_score", 0.38))
    empty_min = float(cfg.get("empty_min_score", 0.32))
    need_bbox = bool(cfg.get("require_bbox_for_holding", True))

    if o is not None and o.label == "holding" and o.score >= hold_min:
        if need_bbox and o.obj_bbox_xyxy is None:
            return FusedHandFrame(
                "unknown",
                o.score,
                None,
                by_name,
                reason="holding_score_without_bbox",
            )
        return FusedHandFrame(
            "holding",
            o.score,
            o.obj_bbox_xyxy,
            by_name,
            reason="zero_shot_holding_strict",
        )

    if (
        strict
        and o is not None
        and o.label == "holding"
        and o.score < hold_min
    ):
        return FusedHandFrame(
            "unknown",
            o.score,
            None,
            by_name,
            reason="holding_below_threshold",
        )

    if o is not None and o.label == "empty" and o.score >= empty_min:
        return FusedHandFrame(
            "empty",
            o.score,
            None,
            by_name,
            reason="zero_shot_empty_strict",
        )

    if not strict:
        h = by_name.get("heuristic")
        if h is not None and h.label == "empty" and (o is None or o.label == "unknown"):
            return FusedHandFrame(
                "empty",
                h.score,
                None,
                by_name,
                reason="heuristic_empty_only",
            )

    return FusedHandFrame(
        "unknown",
        o.score if o else 0.0,
        None,
        by_name,
        reason="insufficient_evidence",
    )