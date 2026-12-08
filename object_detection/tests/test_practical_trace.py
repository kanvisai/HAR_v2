from dataclasses import dataclass

from handobj.temporal.practical_trace import (
    action_trace_pass_stats,
    infer_hand_practical_trace,
)


@dataclass
class _F:
    label: str = "unknown"
    score: float = 0.0
    reason: str = ""


@dataclass
class _Fr:
    ts_ms: float


@dataclass
class _AF:
    frame: _Fr
    left: _F | None = None
    right: _F | None = None


def test_two_seconds_holding_then_release():
    ev = {
        0: "none",
        1: "holding",
        2: "holding",
        3: "holding",
        4: "none",
        5: "none",
    }
    segs = infer_hand_practical_trace(
        ev, hand="right", hold_confirm_seconds=2, release_seconds=2
    )
    hold = [s for s in segs if s.state == "holding"]
    assert len(hold) == 1
    assert hold[0].start_ts_ms <= 2000
    assert hold[0].end_ts_ms >= 3000


def test_trace_overlap_pass_for_right_holding():
    from handobj.temporal.practical_trace import PracticalTraceSegment

    segs = [
        PracticalTraceSegment(
            "right", "holding", 1000.0, 6000.0
        )
    ]
    st = action_trace_pass_stats(
        segs, category_id=2, start_s=1.0, end_s=5.0, min_overlap=0.45
    )
    assert st["pass_trace"] is True
    assert st["trace_overlap"] >= 0.9