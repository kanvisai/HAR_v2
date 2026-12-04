"""Simplified event inference from fused per-hand timeline."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from handobj.geometry.body_zones import wrist_in_pocket


@dataclass
class HandEvent:
    hand: str
    event_type: str
    start_ts_ms: float
    end_ts_ms: float
    confidence: float
    evidence: dict[str, Any]


def infer_session_events(
    timeline: list[dict],
    *,
    cfg: dict,
) -> list[HandEvent]:
    """timeline: list of {ts_ms, left, right FusedHandFrame-like dicts}."""
    events: list[HandEvent] = []
    n_miss = int(cfg.get("n_miss_frames", 3))
    for side in ("left", "right"):
        states = [fr.get(side, {}) for fr in timeline]
        i = 0
        while i < len(states):
            st = states[i].get("label", "unknown")
            if st != "holding":
                i += 1
                continue
            t0 = timeline[i]["ts_ms"]
            j = i + 1
            last_hold = i
            while j < len(states):
                if states[j].get("label") == "holding":
                    last_hold = j
                    j += 1
                    continue
                miss = 0
                k = j
                while k < len(states) and states[k].get("label") != "holding":
                    miss += 1
                    k += 1
                if miss >= n_miss:
                    break
                j = k
            t1 = timeline[last_hold]["ts_ms"]
            after_empty = 0
            for k in range(last_hold + 1, min(last_hold + 1 + int(cfg.get("n_after_frames", 6)), len(states))):
                if states[k].get("label") == "empty":
                    after_empty += 1
            pocket = any(
                timeline[k].get(f"{side}_pocket") for k in range(i, last_hold + 1)
            )
            if pocket and after_empty >= 2:
                ev_type = "concealed_probable"
            elif after_empty >= 2:
                ev_type = "returned_or_empty"
            else:
                ev_type = "still_in_hand"
            events.append(
                HandEvent(
                    hand=side,
                    event_type=ev_type,
                    start_ts_ms=t0,
                    end_ts_ms=t1,
                    confidence=float(states[last_hold].get("score", 0.5)),
                    evidence={"last_hold_idx": last_hold, "after_empty": after_empty},
                )
            )
            i = last_hold + n_miss
    return events