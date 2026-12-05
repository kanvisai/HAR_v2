"""Per-hand temporal voting after per-frame fusion (reduces one-frame HOI flicker)."""
from __future__ import annotations

from typing import TYPE_CHECKING

from handobj.fusion.fuse import FusedHandFrame

if TYPE_CHECKING:
    from handobj.pipeline import AnalyzedFrame

_NON_EVAL = frozenset(
    {
        "hand_not_visible",
        "wrist_occluded_by_torso",
        "hand_in_pocket_not_evaluated",
        "hand_roi_too_blurry",
    }
)


def _is_candidate(f: FusedHandFrame | None, label: str) -> bool:
    if f is None or f.label != label:
        return False
    if f.reason in _NON_EVAL:
        return False
    return True


def _neutral(f: FusedHandFrame | None) -> bool:
    if f is None:
        return True
    if f.reason in _NON_EVAL:
        return True
    if f.label == "unknown":
        return True
    return False


def _copy_label(
    f: FusedHandFrame,
    *,
    label: str,
    reason: str,
    score: float | None = None,
    keep_bbox: bool = False,
) -> FusedHandFrame:
    bbox = f.obj_bbox_xyxy if keep_bbox and label == "holding" else None
    if label != "holding":
        bbox = None
    return FusedHandFrame(
        label=label,
        score=float(f.score if score is None else score),
        obj_bbox_xyxy=bbox,
        judges=f.judges,
        reason=reason,
    )


def apply_hand_temporal_policy(
    frames: list[AnalyzedFrame],
    cfg: dict | None = None,
) -> None:  # noqa: F821
    """
    Two-frame hysteresis at ~6 fps (~0.33 s to assert holding).

    - Enter holding: N consecutive frame-level holdings (after fusion thresholds).
    - Exit holding: M consecutive frames without holding (unknown/empty/neutral).
    - Confirmed empty: K consecutive empty frames while not in holding state.
    """
    cfg = cfg or {}
    if not bool(cfg.get("enabled", True)):
        return
    confirm = max(1, int(cfg.get("hold_confirm_frames", 2)))
    release = max(1, int(cfg.get("hold_release_frames", 2)))
    empty_k = max(1, int(cfg.get("empty_confirm_frames", 2)))

    for side in ("left", "right"):
        holding_on = False
        hold_run = 0
        release_run = 0
        empty_run = 0
        last_hold: FusedHandFrame | None = None

        for af in frames:
            raw: FusedHandFrame | None = getattr(af, side, None)
            if raw is None:
                out = FusedHandFrame(
                    "unknown",
                    0.0,
                    None,
                    {},
                    reason="hand_not_visible",
                )
                setattr(af, side, out)
                release_run += 1
                hold_run = 0
                empty_run = 0
                if holding_on and release_run >= release:
                    holding_on = False
                    last_hold = None
                continue

            if _is_candidate(raw, "holding"):
                hold_run += 1
                release_run = 0
                empty_run = 0
                last_hold = raw
                if not holding_on and hold_run >= confirm:
                    holding_on = True
            elif _neutral(raw):
                hold_run = 0
                release_run += 1
                empty_run = 0
                if holding_on and release_run >= release:
                    holding_on = False
                    last_hold = None
            elif _is_candidate(raw, "empty"):
                hold_run = 0
                release_run += 1
                empty_run += 1 if not holding_on else 0
                if holding_on and release_run >= release:
                    holding_on = False
                    last_hold = None
            else:
                hold_run = 0
                release_run += 1
                empty_run = 0
                if holding_on and release_run >= release:
                    holding_on = False
                    last_hold = None

            if holding_on and last_hold is not None:
                setattr(
                    af,
                    side,
                    _copy_label(
                        last_hold,
                        label="holding",
                        reason="temporal_hold_confirmed",
                        keep_bbox=True,
                    ),
                )
            elif (
                not holding_on
                and _is_candidate(raw, "empty")
                and empty_run >= empty_k
            ):
                setattr(
                    af,
                    side,
                    _copy_label(
                        raw,
                        label="empty",
                        reason="temporal_empty_confirmed",
                    ),
                )
            elif raw.reason in _NON_EVAL:
                setattr(af, side, raw)
            elif holding_on:
                setattr(
                    af,
                    side,
                    _copy_label(
                        last_hold or raw,
                        label="holding",
                        reason="temporal_hold_confirmed",
                        keep_bbox=True,
                    ),
                )
            elif _is_candidate(raw, "holding"):
                setattr(
                    af,
                    side,
                    _copy_label(
                        raw,
                        label="unknown",
                        reason="holding_pending_confirmation",
                        score=raw.score,
                    ),
                )
            elif _is_candidate(raw, "empty") and empty_run < empty_k:
                setattr(
                    af,
                    side,
                    _copy_label(
                        raw,
                        label="unknown",
                        reason="empty_pending_confirmation",
                        score=raw.score,
                    ),
                )
            else:
                setattr(af, side, raw)