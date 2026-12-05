"""Event inference from fused per-hand timeline + pose wrist zones."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

_POCKET_ZONES = frozenset({"left_pocket", "right_pocket"})


@dataclass
class HandEvent:
    hand: str
    event_type: str
    start_ts_ms: float
    end_ts_ms: float
    confidence: float
    evidence: dict[str, Any]


def _zone_key(timeline_row: dict, hand: str) -> str:
    return str(timeline_row.get(f"{hand}_wrist_zone") or "unknown")


def _is_pocket_zone(zone: str) -> bool:
    return zone in _POCKET_ZONES


def _window_zones(
    timeline: list[dict],
    hand: str,
    start: int,
    end_exclusive: int,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for k in range(max(0, start), min(end_exclusive, len(timeline))):
        z = _zone_key(timeline[k], hand)
        out.append(
            {
                "timeline_idx": k,
                "frame_idx": timeline[k].get("frame_idx"),
                "ts_ms": timeline[k].get("ts_ms"),
                "wrist_zone": z,
            }
        )
    return out


def _majority_pocket(zones: list[str]) -> str | None:
    counts: dict[str, int] = {}
    for z in zones:
        if _is_pocket_zone(z):
            counts[z] = counts.get(z, 0) + 1
    if not counts:
        return None
    return max(counts, key=counts.get)


def find_raw_holding_segments(
    timeline: list[dict],
    side: str,
    *,
    n_miss: int,
) -> list[tuple[int, int]]:
    """Return (segment_start_idx, last_hold_idx) per contiguous holding run."""
    states = [fr.get(side, {}) for fr in timeline]
    segments: list[tuple[int, int]] = []
    i = 0
    while i < len(states):
        if states[i].get("label") != "holding":
            i += 1
            continue
        seg_start = i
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
        segments.append((seg_start, last_hold))
        i = last_hold + n_miss
    return segments


def group_holding_tracks(
    timeline: list[dict],
    segments: list[tuple[int, int]],
    *,
    max_gap_frames: int,
    max_gap_ms: float | None,
) -> list[tuple[int, int, list[tuple[int, int]], list[dict[str, Any]]]]:
    """
    Agrupa segmentos crudos en tracks de evaluación si el hueco es corto.
    Cada ítem: (track_start, track_end, raw_segments_en_track, huecos_puenteados).
    """
    if not segments:
        return []
    groups: list[
        tuple[int, int, list[tuple[int, int]], list[dict[str, Any]]]
    ] = []
    i = 0
    while i < len(segments):
        group = [segments[i]]
        bridged: list[dict[str, Any]] = []
        j = i + 1
        while j < len(segments):
            gap_frames = segments[j][0] - group[-1][1] - 1
            gap_ms = float(timeline[segments[j][0]]["ts_ms"]) - float(
                timeline[group[-1][1]]["ts_ms"]
            )
            gap_ok = gap_frames <= max_gap_frames
            if max_gap_ms is not None:
                gap_ok = gap_ms <= max_gap_ms
            if not gap_ok or gap_frames < 0:
                break
            bridged.append(
                {
                    "from_timeline_idx": group[-1][1],
                    "to_timeline_idx": segments[j][0],
                    "gap_frames": gap_frames,
                    "gap_ms": gap_ms,
                }
            )
            group.append(segments[j])
            j += 1
        groups.append((group[0][0], group[-1][1], group, bridged))
        i = j
    return groups


def _raw_segment_records(
    timeline: list[dict],
    segments: list[tuple[int, int]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for start, end in segments:
        out.append(
            {
                "segment_start_idx": start,
                "last_hold_idx": end,
                "start_frame_idx": timeline[start].get("frame_idx"),
                "last_frame_idx": timeline[end].get("frame_idx"),
                "start_ts_ms": timeline[start].get("ts_ms"),
                "end_ts_ms": timeline[end].get("ts_ms"),
            }
        )
    return out


def _build_track_event(
    timeline: list[dict],
    side: str,
    seg_start: int,
    last_hold: int,
    *,
    cfg: dict,
    raw_segments: list[tuple[int, int]],
    bridged_gaps: list[dict[str, Any]],
) -> HandEvent:
    states = [fr.get(side, {}) for fr in timeline]
    n_after = int(cfg.get("n_after_frames", 6))
    loss_window = int(cfg.get("loss_zone_window_frames", 3))
    empty_confirm = int(cfg.get("empty_confirm_after_loss", 2))

    t0 = float(timeline[seg_start]["ts_ms"])
    t1 = float(timeline[last_hold]["ts_ms"])
    disappearance_idx = min(last_hold + 1, len(timeline) - 1)

    after_empty = 0
    for k in range(
        last_hold + 1,
        min(last_hold + 1 + n_after, len(states)),
    ):
        if states[k].get("label") == "empty":
            after_empty += 1

    hold_zones = [_zone_key(timeline[k], side) for k in range(seg_start, last_hold + 1)]
    pocket_sides = sorted({z for z in hold_zones if _is_pocket_zone(z)})
    pocket_during_hold = bool(pocket_sides)

    loss_from = max(seg_start, last_hold - 1)
    loss_to = min(len(timeline), last_hold + 1 + max(1, loss_window))
    loss_sample = _window_zones(timeline, side, loss_from, loss_to)
    wrist_zone_at_last_sight = _zone_key(timeline[last_hold], side)
    wrist_zone_at_loss = _zone_key(timeline[disappearance_idx], side)
    wrist_zone_at_loss_dominant = _majority_pocket(
        [str(s["wrist_zone"]) for s in loss_sample]
    )

    after_loss_zones = _window_zones(
        timeline,
        side,
        last_hold + 1,
        last_hold + 1 + n_after,
    )

    last_hand = states[last_hold]
    last_bbox = last_hand.get("bbox")

    if pocket_during_hold or wrist_zone_at_loss_dominant:
        if after_empty >= empty_confirm:
            ev_type = "concealed_probable"
        else:
            ev_type = "still_in_hand"
    elif after_empty >= empty_confirm:
        ev_type = "returned_or_empty"
    else:
        ev_type = "still_in_hand"

    track_merged = len(raw_segments) > 1 or bool(bridged_gaps)

    evidence: dict[str, Any] = {
        "segment_start_idx": seg_start,
        "last_hold_idx": last_hold,
        "last_seen_frame_idx": timeline[last_hold].get("frame_idx"),
        "first_seen_frame_idx": timeline[seg_start].get("frame_idx"),
        "last_seen_ts_ms": t1,
        "first_seen_ts_ms": t0,
        "last_bbox": last_bbox,
        "last_wrist_zone": wrist_zone_at_last_sight,
        "disappearance_idx": disappearance_idx,
        "disappearance_frame_idx": timeline[disappearance_idx].get("frame_idx"),
        "wrist_zone_at_loss": wrist_zone_at_loss,
        "wrist_zone_at_loss_dominant": wrist_zone_at_loss_dominant,
        "wrist_zones_near_loss": loss_sample,
        "wrist_zones_after_loss": after_loss_zones,
        "pocket_during_hold": pocket_during_hold,
        "pocket_sides_during_hold": pocket_sides,
        "after_empty": after_empty,
        "object_track_merged": track_merged,
        "raw_holding_segments": _raw_segment_records(timeline, raw_segments),
        "bridged_internal_gaps": bridged_gaps,
    }

    return HandEvent(
        hand=side,
        event_type=ev_type,
        start_ts_ms=t0,
        end_ts_ms=t1,
        confidence=float(last_hand.get("score", 0.5)),
        evidence=evidence,
    )


def infer_session_events(
    timeline: list[dict],
    *,
    cfg: dict,
) -> list[HandEvent]:
    """Evaluación final: tracks fusionados por huecos cortos entre detecciones."""
    events: list[HandEvent] = []
    n_miss = int(cfg.get("n_miss_frames", 3))
    max_gap_frames = int(cfg.get("object_track_merge_gap_frames", 12))
    max_gap_ms = cfg.get("object_track_merge_gap_ms")
    max_gap_ms_f = float(max_gap_ms) if max_gap_ms is not None else None

    for side in ("left", "right"):
        raw = find_raw_holding_segments(timeline, side, n_miss=n_miss)
        if not raw:
            continue

        tracks = group_holding_tracks(
            timeline,
            raw,
            max_gap_frames=max_gap_frames,
            max_gap_ms=max_gap_ms_f,
        )
        for seg_start, last_hold, group, bridged in tracks:
            events.append(
                _build_track_event(
                    timeline,
                    side,
                    seg_start,
                    last_hold,
                    cfg=cfg,
                    raw_segments=group,
                    bridged_gaps=bridged,
                )
            )

    events.sort(key=lambda e: (e.start_ts_ms, e.hand))
    return events