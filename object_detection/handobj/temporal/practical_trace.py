"""Committed hand-object trace at 1 Hz + second-based hysteresis (prod + eval)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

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


@dataclass
class PracticalTraceSegment:
    hand: str
    state: str  # holding | empty
    start_ts_ms: float
    end_ts_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "hand": self.hand,
            "state": self.state,
            "start_s": round(self.start_ts_ms / 1000.0, 3),
            "end_s": round(self.end_ts_ms / 1000.0, 3),
            "start_ts_ms": self.start_ts_ms,
            "end_ts_ms": self.end_ts_ms,
        }


def _evaluable_label(fused) -> str | None:
    if fused is None:
        return None
    if getattr(fused, "reason", "") in _NON_EVAL:
        return None
    lab = getattr(fused, "label", None) or "unknown"
    if lab in ("holding", "empty"):
        return lab
    return None


def per_second_evidence(
    frames: list[AnalyzedFrame],
    side: str,
) -> dict[int, str]:
    """Map calendar second → holding | empty | none (≥1 frame evaluable en ese segundo)."""
    buckets: dict[int, list[str]] = {}
    for af in frames:
        ts = af.frame.ts_ms / 1000.0
        sec = int(ts // 1)
        lab = _evaluable_label(getattr(af, side, None))
        if lab is None:
            continue
        buckets.setdefault(sec, []).append(lab)
    out: dict[int, str] = {}
    for sec, labs in buckets.items():
        if "holding" in labs:
            out[sec] = "holding"
        elif "empty" in labs:
            out[sec] = "empty"
        else:
            out[sec] = "none"
    return out


def infer_hand_practical_trace(
    sec_evidence: dict[int, str],
    *,
    hand: str,
    hold_confirm_seconds: int = 2,
    release_seconds: int = 2,
) -> list[PracticalTraceSegment]:
    """
    - Entrada a holding: ``hold_confirm_seconds`` segundos seguidos con evidencia holding.
    - Salida a empty: ``release_seconds`` segundos seguidos sin holding (empty o none).
    """
    if not sec_evidence:
        return []
    confirm = max(1, int(hold_confirm_seconds))
    release = max(1, int(release_seconds))
    t_min, t_max = min(sec_evidence), max(sec_evidence)

    segments: list[PracticalTraceSegment] = []
    carrying = False
    seg_start_sec = t_min
    hold_run = 0
    miss_run = 0

    def flush(end_sec: int, state: str) -> None:
        nonlocal seg_start_sec
        end_ms = end_sec * 1000.0
        start_ms = seg_start_sec * 1000.0
        if end_ms > start_ms:
            segments.append(
                PracticalTraceSegment(hand, state, start_ms, end_ms)
            )
        seg_start_sec = end_sec

    for sec in range(t_min, t_max + 1):
        ev = sec_evidence.get(sec, "none")
        if not carrying:
            hold_run = hold_run + 1 if ev == "holding" else 0
            if hold_run >= confirm:
                flush(sec - confirm + 1, "empty")
                carrying = True
                seg_start_sec = sec - confirm + 1
                hold_run = 0
                miss_run = 0
        else:
            miss_run = 0 if ev == "holding" else miss_run + 1
            if miss_run >= release:
                flush(sec - release + 1, "holding")
                carrying = False
                seg_start_sec = sec - release + 1
                miss_run = 0
                hold_run = 0

    flush(t_max + 1, "holding" if carrying else "empty")
    return _merge_adjacent(segments)


def _merge_adjacent(
    segments: list[PracticalTraceSegment],
) -> list[PracticalTraceSegment]:
    if not segments:
        return []
    out: list[PracticalTraceSegment] = [segments[0]]
    for seg in segments[1:]:
        prev = out[-1]
        if (
            prev.hand == seg.hand
            and prev.state == seg.state
            and abs(seg.start_ts_ms - prev.end_ts_ms) < 50.0
        ):
            out[-1] = PracticalTraceSegment(
                prev.hand,
                prev.state,
                prev.start_ts_ms,
                seg.end_ts_ms,
            )
        else:
            out.append(seg)
    return out


def infer_session_practical_trace(
    frames: list[AnalyzedFrame],
    cfg: dict | None = None,
) -> list[PracticalTraceSegment]:
    cfg = cfg or {}
    hold_s = int(cfg.get("hold_confirm_seconds", 2))
    release_s = int(cfg.get("release_seconds", 2))
    all_segs: list[PracticalTraceSegment] = []
    for side in ("left", "right"):
        ev = per_second_evidence(frames, side)
        all_segs.extend(
            infer_hand_practical_trace(
                ev,
                hand=side,
                hold_confirm_seconds=hold_s,
                release_seconds=release_s,
            )
        )
    all_segs.sort(key=lambda s: (s.start_ts_ms, s.hand))
    return all_segs


def interval_overlap_ms(
    a0: float,
    a1: float,
    b0: float,
    b1: float,
) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def trace_overlap_fraction(
    segments: list[PracticalTraceSegment],
    *,
    hand: str,
    state: str,
    start_s: float,
    end_s: float,
) -> float:
    t0 = float(start_s) * 1000.0
    t1 = float(end_s) * 1000.0
    window = max(1e-6, t1 - t0)
    hit = 0.0
    for seg in segments:
        if seg.hand != hand or seg.state != state:
            continue
        hit += interval_overlap_ms(t0, t1, seg.start_ts_ms, seg.end_ts_ms)
    return hit / window


def action_trace_pass_stats(
    segments: list[PracticalTraceSegment],
    *,
    category_id: int,
    start_s: float,
    end_s: float,
    min_overlap: float = 0.45,
) -> dict[str, float | bool | str]:
    """¿La traza comprometida cubre la ventana GT como holding o empty?"""
    if category_id in (1, 10):
        hand, want = "left", "holding" if category_id == 1 else "empty"
        ov = trace_overlap_fraction(
            segments, hand=hand, state=want, start_s=start_s, end_s=end_s
        )
        wrong = trace_overlap_fraction(
            segments,
            hand=hand,
            state="empty" if want == "holding" else "holding",
            start_s=start_s,
            end_s=end_s,
        )
        passed = ov >= min_overlap and wrong < 0.25
        return {
            "trace_overlap": ov,
            "trace_overlap_wrong": wrong,
            "pass_trace": passed,
            "trace_detail": f"{hand}_{want}",
        }
    if category_id in (2, 11):
        hand, want = "right", "holding" if category_id == 2 else "empty"
        ov = trace_overlap_fraction(
            segments, hand=hand, state=want, start_s=start_s, end_s=end_s
        )
        wrong = trace_overlap_fraction(
            segments,
            hand=hand,
            state="empty" if want == "holding" else "holding",
            start_s=start_s,
            end_s=end_s,
        )
        passed = ov >= min_overlap and wrong < 0.25
        return {
            "trace_overlap": ov,
            "trace_overlap_wrong": wrong,
            "pass_trace": passed,
            "trace_detail": f"{hand}_{want}",
        }
    if category_id == 3:
        ol = trace_overlap_fraction(
            segments, hand="left", state="holding", start_s=start_s, end_s=end_s
        )
        or_ = trace_overlap_fraction(
            segments, hand="right", state="holding", start_s=start_s, end_s=end_s
        )
        ov = min(ol, or_)
        passed = ol >= min_overlap and or_ >= min_overlap
        return {
            "trace_overlap": ov,
            "trace_overlap_wrong": 0.0,
            "pass_trace": passed,
            "trace_detail": "both_holding",
        }
    if category_id == 12:
        el = trace_overlap_fraction(
            segments, hand="left", state="empty", start_s=start_s, end_s=end_s
        )
        er = trace_overlap_fraction(
            segments, hand="right", state="empty", start_s=start_s, end_s=end_s
        )
        ov = min(el, er)
        passed = el >= min_overlap and er >= min_overlap
        return {
            "trace_overlap": ov,
            "trace_overlap_wrong": 0.0,
            "pass_trace": passed,
            "trace_detail": "both_empty",
        }
    return {
        "trace_overlap": 0.0,
        "trace_overlap_wrong": 0.0,
        "pass_trace": False,
        "trace_detail": "unknown_cat",
    }