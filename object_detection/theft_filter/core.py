"""Pure decision core. No I/O and no GPU.

Timeline labels are H (holding), E (visible empty, including at the body), U (unknown).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from theft_filter.config import FilterConfig

Label = Literal["H", "E", "U"]
HandName = Literal["left", "right"]


@dataclass
class Obs:
    t: float
    slot: float
    y: Label
    e: float = 0.0
    on_body: bool = False
    body_geom: bool = False
    wrist_visible: bool = False
    # Índice JPEG en orden de carpeta (0..N-1); la cadena de ocultación sigue esto, no clip_time.
    frame_i: int = 0


def observation_window_bounds(
    left: list[Obs],
    *,
    export_fps: float,
) -> tuple[float, float, dict[str, float | str]]:
    """Ventana del chunk para decide() y min_chunk_duration_s.

    Con cadena de ocultación, ``Obs.t`` es posición en la secuencia exportada
    (frame_i / export_fps), no clip_time del vídeo. Duración ≈ N/export_fps.
    """
    if not left:
        return 0.0, 0.0, {"clock_span_s": 0.0, "frame_span_s": 0.0, "duration_source": "empty"}
    t0 = min(o.t for o in left)
    t1 = max(o.t + o.slot for o in left)
    clock = t1 - t0
    n = len(left)
    frame_span = max(0, n - 1) / max(export_fps, 1e-6) if n > 1 else 0.0
    source = "clip_time"
    if frame_span > clock + 1e-3:
        t1 = t0 + frame_span
        source = "frame_count"
    meta: dict[str, float | str] = {
        "clock_span_s": round(clock, 4),
        "frame_span_s": round(frame_span, 4),
        "duration_source": source,
    }
    return t0, t1, meta


@dataclass
class Segment:
    y: Label
    start: float
    end: float
    evidence_s: float
    mean_e: float
    at_body_fraction: float
    confirm_t: float | None = None
    confirmed: bool = False

    def as_dict(self) -> dict[str, Any]:
        label = {"H": "holding", "E": "empty", "U": "unknown"}[self.y]
        return {
            "label": label,
            "start_s": round(self.start, 3),
            "end_s": round(self.end, 3),
            "evidence_s": round(self.evidence_s, 3),
            "mean_evidence": round(self.mean_e, 3),
            "at_body_fraction": round(self.at_body_fraction, 3),
            "confirmed": self.confirmed,
        }


@dataclass
class HandResult:
    hand: HandName
    outcome: str
    reason: str
    confidence: float
    segments: list[Segment] = field(default_factory=list)
    release_zone: str | None = None
    release_t: float | None = None
    empty_confirm_t: float | None = None
    hold_start: float | None = None
    hold_end: float | None = None
    c_hold: float = 0.0
    c_empty: float = 0.0
    coverage: float = 0.0
    phases: list[str] = field(default_factory=list)


@dataclass
class ApproachEvent:
    hand: str
    start_s: float
    end_s: float


@dataclass
class HarView:
    state: Literal["approach", "no_approach", "unavailable"]
    events: list[ApproachEvent] = field(default_factory=list)
    wrist_coverage: float = 1.0
    source: str = "har_v3"


def gate_label(
    hoi_label: str,
    *,
    p_hold: float | None,
    vis: float | None,
    cfg: FilterConfig,
    label_only: bool,
) -> tuple[Label, float]:
    """Map a fused HOI label to H/E/U plus evidence strength."""
    if hoi_label == "holding":
        ev = cfg.label_only_evidence if label_only or p_hold is None else float(p_hold)
        if ev >= cfg.frame_min_evidence:
            return "H", ev
        return "U", 0.0
    if hoi_label == "empty":
        if label_only or p_hold is None:
            ev = cfg.label_only_evidence
        else:
            v = 1.0 if vis is None else float(vis)
            ev = (1.0 - float(p_hold)) * v
            if ev < cfg.frame_min_evidence and vis is None:
                ev = float(p_hold) if p_hold else cfg.label_only_evidence
        if ev >= cfg.frame_min_evidence:
            return "E", ev
        return "U", 0.0
    return "U", 0.0


def _despeckle(frames: list[Obs], cfg: FilterConfig) -> list[Obs]:
    if not frames:
        return []
    out = [
        Obs(
            f.t,
            f.slot,
            f.y,
            f.e,
            f.on_body,
            f.body_geom,
            f.wrist_visible,
            f.frame_i,
        )
        for f in frames
    ]
    evaluable = [i for i, f in enumerate(out) if f.y != "U"]
    if len(evaluable) < 3:
        return out
    runs: list[tuple[int, int]] = []
    s = 0
    while s < len(evaluable):
        e = s
        lab = out[evaluable[s]].y
        while e + 1 < len(evaluable) and out[evaluable[e + 1]].y == lab:
            e += 1
        runs.append((s, e))
        s = e + 1
    for ri, (a, b) in enumerate(runs):
        if ri == 0 or ri == len(runs) - 1:
            continue
        idxs = evaluable[a : b + 1]
        dur = sum(out[i].slot for i in idxs)
        if dur > cfg.flicker_max_s + 1e-9:
            continue
        prev_lab = out[evaluable[runs[ri - 1][1]]].y
        next_lab = out[evaluable[runs[ri + 1][0]]].y
        lab = out[idxs[0]].y
        if prev_lab == next_lab and prev_lab != lab:
            peak = max(out[i].e for i in idxs)
            if (
                lab == "H"
                and cfg.single_frame_hold_min_score > 0
                and peak >= cfg.single_frame_hold_min_score
            ):
                continue
            for i in idxs:
                out[i] = Obs(
                    out[i].t,
                    out[i].slot,
                    "U",
                    0.0,
                    out[i].on_body,
                    out[i].body_geom,
                    out[i].wrist_visible,
                    out[i].frame_i,
                )
    return out


def _segments(frames: list[Obs], cfg: FilterConfig) -> list[Segment]:
    segs: list[Segment] = []
    i = 0
    n = len(frames)
    while i < n:
        if frames[i].y == "U":
            i += 1
            continue
        lab = frames[i].y
        group_idx = [i]
        j = i + 1
        while j < n:
            if frames[j].y == lab:
                prev = frames[group_idx[-1]]
                gap = frames[j].t - (prev.t + prev.slot)
                if gap <= cfg.unknown_bridge_max_s + 1e-9:
                    group_idx.append(j)
                    j += 1
                    continue
                break
            if frames[j].y == "U":
                k = j
                while k < n and frames[k].y == "U":
                    k += 1
                if k < n and frames[k].y == lab:
                    prev = frames[group_idx[-1]]
                    gap = frames[k].t - (prev.t + prev.slot)
                    if gap <= cfg.unknown_bridge_max_s + 1e-9:
                        j = k
                        continue
                break
            break
        group = [frames[k] for k in group_idx]
        ev = sum(f.slot for f in group)
        mean_e = sum(f.e for f in group) / max(1, len(group))
        body = 0.0
        if lab == "E":
            body = sum(1 for f in group if f.on_body) / len(group)
        segs.append(
            Segment(
                y=lab,
                start=group[0].t,
                end=group[-1].t + group[-1].slot,
                evidence_s=ev,
                mean_e=mean_e,
                at_body_fraction=body,
            )
        )
        i = group_idx[-1] + 1
    return segs


def _confirm(segs: list[Segment], cfg: FilterConfig) -> tuple[list[Segment], list[Segment]]:
    holds: list[Segment] = []
    releases: list[Segment] = []
    had_release = False
    for seg in segs:
        if seg.y == "H":
            thr = cfg.return_confirm_s if had_release else cfg.hold_confirm_s
            if cfg.meets(seg.evidence_s, thr) or cfg.single_frame_hold_ok(
                seg.mean_e, seg.evidence_s
            ):
                seg.confirmed = True
                seg.confirm_t = seg.start
                holds.append(seg)
        elif seg.y == "E" and holds and seg.start + 1e-6 >= holds[-1].end - cfg.time_eps_s:
            if not releases or seg.start >= holds[-1].end - cfg.time_eps_s:
                if cfg.meets(seg.evidence_s, cfg.empty_confirm_s):
                    # confirm time: start + threshold, capped at end
                    seg.confirmed = True
                    seg.confirm_t = min(seg.end, seg.start + cfg.empty_confirm_s)
                    releases.append(seg)
                    had_release = True
    return holds, releases


def _release_zone(frac: float, cfg: FilterConfig) -> str:
    if frac >= cfg.at_body_fraction_high:
        return "at_body"
    if frac <= cfg.at_body_fraction_low:
        return "off_body"
    return "mixed"


def _coverage(frames: list[Obs], t0: float, t1: float) -> tuple[float, float]:
    duration = max(1e-6, t1 - t0)
    evaluable = [f for f in frames if f.y != "U" and t0 - 1e-6 <= f.t < t1]
    ev_s = sum(f.slot for f in evaluable)
    # unobserved gaps including head and tail
    times = sorted(f.t for f in evaluable)
    gap = 0.0
    cursor = t0
    for t in times:
        gap = max(gap, t - cursor)
        cursor = t
    gap = max(gap, t1 - cursor)
    return ev_s / duration, gap


def _visible_empty_frames(frames: list[Obs], cfg: FilterConfig) -> list[Obs]:
    """Mano evaluable (muñeca ≥ umbral pose) y HOI sin objeto."""
    lo = cfg.concealment_visible_empty_min
    return [
        f
        for f in frames
        if f.wrist_visible and f.y == "E" and f.e >= lo
    ]


def classify_hand_concealment_chain(
    hand: HandName,
    frames: list[Obs],
    *,
    t0: float,
    t1: float,
    cfg: FilterConfig,
    alarm_end: float | None = None,
) -> HandResult:
    """
    Cadena piloto (misma mano X), en **orden de frame JPEG** (N frames/s exportados):

    1) ≥1 frame con objeto (HOI holding, score > 50 %).
    2) ≥1 frame posterior con muñeca al cuerpo (esqueleto).
    3) Al menos un frame **posterior** al de cuerpo (`frame_i` mayor): mano
       visible y sin objeto (HOI empty). Mismo frame bolsillo + vacío no vale.
       Si el chunk acaba en el bolsillo sin ese frame extra, no es robo.

    ``Obs.frame_i`` / ``Obs.t`` siguen el orden JPEG exportado (N/s).
    """
    alarm_end = t1 if alarm_end is None else alarm_end
    cleaned = _despeckle(frames, cfg)
    cov, gap = _coverage(cleaned, t0, t1)
    hold_min = cfg.single_frame_hold_min_score
    hold_frames = [f for f in cleaned if f.y == "H" and f.e >= hold_min]
    base = HandResult(
        hand=hand,
        outcome="UNRESOLVED",
        reason="insufficient_evidence",
        confidence=0.0,
        coverage=cov,
        phases=[],
    )
    if not hold_frames:
        if cov >= cfg.never_held_min_coverage and gap <= cfg.never_held_max_unobserved_gap_s + cfg.time_eps_s:
            base.outcome = "NEVER_HELD"
            base.reason = "never_held"
        return base

    first_hold_t = min(f.t for f in hold_frames)
    last_hold_i = max(f.frame_i for f in hold_frames)
    c_hold = max(f.e for f in hold_frames)
    base.hold_start = first_hold_t
    base.hold_end = max(f.t + f.slot for f in hold_frames)
    base.c_hold = c_hold
    base.phases = ["holding"]

    vis_empties_after_hold = [
        f for f in _visible_empty_frames(cleaned, cfg) if f.frame_i > last_hold_i
    ]
    bodies_after_hold = [
        f for f in cleaned if f.body_geom and f.frame_i >= last_hold_i
    ]
    first_vis_empty_i = (
        min(f.frame_i for f in vis_empties_after_hold) if vis_empties_after_hold else None
    )
    first_body_i = min(f.frame_i for f in bodies_after_hold) if bodies_after_hold else None

    if (
        first_vis_empty_i is not None
        and first_body_i is not None
        and first_vis_empty_i < first_body_i
    ):
        base.outcome = "OPEN_AFTER_HOLD"
        base.reason = "empty_before_body_same_hand"
        base.confidence = cfg.wrists_not_visible_confidence
        base.release_t = min(
            f.t for f in vis_empties_after_hold if f.frame_i == first_vis_empty_i
        )
        return base

    if not bodies_after_hold:
        base.outcome = "OPEN_AFTER_HOLD"
        base.reason = "no_body_approach_same_hand"
        base.confidence = cfg.wrists_not_visible_confidence
        base.release_t = base.hold_end
        return base

    body_i = first_body_i if first_body_i is not None else min(
        f.frame_i for f in bodies_after_hold
    )
    t_body = min(f.t for f in bodies_after_hold if f.frame_i == body_i)
    base.phases.append("body")

    releases_after_body = [
        f for f in vis_empties_after_hold if f.frame_i > body_i
    ]
    last_obs = max(cleaned, key=lambda f: f.frame_i)
    if last_obs.y == "H" and last_obs.e >= hold_min:
        releases_after_body = [
            f for f in releases_after_body if f.frame_i > last_obs.frame_i
        ]
    if releases_after_body:
        first_empty = min(releases_after_body, key=lambda f: f.t)
        c_empty = max(f.e for f in releases_after_body)
        base.outcome = "TRANSITION"
        base.reason = "holding_body_then_empty_same_hand"
        base.confidence = max(c_hold, c_empty)
        base.c_empty = c_empty
        base.release_t = t_body
        base.empty_confirm_t = first_empty.t + first_empty.slot
        base.phases.append("empty")
        on_body = sum(1 for f in releases_after_body if f.on_body) / len(
            releases_after_body
        )
        base.release_zone = _release_zone(on_body, cfg)
        if first_empty.t >= alarm_end - cfg.time_eps_s:
            base.reason = "holding_body_then_empty_same_hand_next_chunk"
        return base
    if last_obs.y == "H" and last_obs.e >= hold_min:
        base.outcome = "STILL_HOLDING"
        base.reason = "chunk_ended_still_holding"
        base.confidence = c_hold
        return base

    holds_after_body = [
        f
        for f in cleaned
        if f.y == "H" and f.e >= hold_min and f.frame_i > body_i
    ]
    if holds_after_body:
        base.outcome = "STILL_HOLDING"
        base.reason = "still_holding"
        base.confidence = c_hold
        return base

    last_i = max(f.frame_i for f in cleaned)
    if not releases_after_body and body_i >= last_i:
        base.outcome = "OPEN_AFTER_HOLD"
        base.reason = "chunk_ended_at_body_no_visible_empty"
        base.confidence = cfg.wrists_not_visible_confidence
        base.release_t = t_body
        return base

    base.outcome = "OPEN_AFTER_HOLD"
    base.reason = "empty_not_confirmed_after_body"
    base.confidence = cfg.wrists_not_visible_confidence
    base.release_t = t_body
    return base


def classify_hand(
    hand: HandName,
    frames: list[Obs],
    *,
    t0: float,
    t1: float,
    cfg: FilterConfig,
    alarm_end: float | None = None,
) -> HandResult:
    """Classify one hand on a timeline. alarm_end limits which later holds count as returns."""
    if cfg.concealment_chain:
        return classify_hand_concealment_chain(
            hand, frames, t0=t0, t1=t1, cfg=cfg, alarm_end=alarm_end
        )
    alarm_end = t1 if alarm_end is None else alarm_end
    cleaned = _despeckle(frames, cfg)
    # Drop next-chunk holding whose onset would fall outside the return window by
    # zeroing H frames that start a run after the onset window. Done after segments.
    segs = _segments(cleaned, cfg)
    onset_limit = alarm_end + cfg.next_return_onset_window_s
    for seg in segs:
        if seg.y == "H" and seg.start > alarm_end + 1e-6 and seg.start > onset_limit + 1e-6:
            seg.evidence_s = 0.0
    holds, releases = _confirm(segs, cfg)
    cov, gap = _coverage(cleaned, t0, t1)
    phases = []
    for seg in segs:
        if seg.confirmed:
            name = "holding" if seg.y == "H" else "empty"
            if not phases or phases[-1] != name:
                phases.append(name)

    base = HandResult(
        hand=hand,
        outcome="UNRESOLVED",
        reason="insufficient_evidence",
        confidence=0.0,
        segments=segs,
        coverage=cov,
        phases=phases,
    )

    if not holds:
        confirmed_empty = [s for s in segs if s.y == "E" and s.confirmed]
        # A confirmed empty without a prior hold is not produced by _confirm.
        # Positive empty evidence: any E segment long enough, even without a hold.
        empty_ok = [
            s
            for s in segs
            if s.y == "E" and cfg.meets(s.evidence_s, cfg.empty_confirm_s)
        ]
        if (
            empty_ok
            and cov >= cfg.never_held_min_coverage
            and gap <= cfg.never_held_max_unobserved_gap_s + cfg.time_eps_s
        ):
            e_frames = [f for f in cleaned if f.y == "E"]
            h_frames = [f for f in cleaned if f.y == "H"]
            c_e = sum(f.e for f in e_frames) / len(e_frames) if e_frames else 0.0
            e_s = sum(f.slot for f in e_frames)
            h_s = sum(f.slot for f in h_frames)
            purity = e_s / max(1e-6, e_s + h_s)
            factor = min(1.0, cov / cfg.never_held_full_coverage)
            base.outcome = "NEVER_HELD"
            base.reason = "never_held"
            base.confidence = c_e * factor * purity
            base.c_empty = c_e
            base.phases = ["empty"]
            return base
        base.outcome = "UNRESOLVED"
        base.reason = "insufficient_evidence"
        return base

    h_star = holds[-1]
    release_after = [r for r in releases if r.start + 1e-6 >= h_star.end - cfg.time_eps_s]
    base.hold_start = h_star.start
    base.hold_end = h_star.end
    base.c_hold = h_star.mean_e

    if release_after:
        rel = release_after[0]
        base.outcome = "TRANSITION"
        base.reason = "holding_then_visible_empty"
        base.c_empty = rel.mean_e
        base.confidence = min(h_star.mean_e, rel.mean_e)
        base.release_t = h_star.end
        base.empty_confirm_t = rel.confirm_t
        base.release_zone = _release_zone(rel.at_body_fraction, cfg)
        if rel.start >= alarm_end - 1e-6:
            base.reason = "holding_then_visible_empty_next_chunk"
        return base

    # Re-hold after an earlier release, still holding at the end.
    earlier_release = [r for r in releases if r.end <= h_star.start + cfg.time_eps_s]
    e_after = [
        f
        for f in cleaned
        if f.y == "E" and f.t + 1e-6 >= h_star.end
    ]
    tail = t1 - h_star.end
    if earlier_release and h_star.start >= alarm_end - 1e-6:
        base.outcome = "RETURNED_NEXT_CHUNK"
        base.reason = "holding_returns_next_chunk"
        base.confidence = h_star.mean_e
        return base
    if earlier_release and not e_after and tail <= cfg.still_holding_max_tail_gap_s + cfg.time_eps_s:
        base.outcome = "RETURNED_IN_CHUNK"
        base.reason = "holding_returns_in_chunk"
        base.confidence = h_star.mean_e
        return base
    if not e_after and tail <= cfg.still_holding_max_tail_gap_s + cfg.time_eps_s and not earlier_release:
        base.outcome = "STILL_HOLDING"
        base.reason = "still_holding"
        base.confidence = h_star.mean_e
        return base
    if e_after:
        ev = sum(f.slot for f in e_after)
        mean_e = sum(f.e for f in e_after) / len(e_after)
        if cfg.meets(ev, cfg.empty_confirm_after_hold_s) and mean_e >= cfg.frame_min_evidence:
            last_e = max(e_after, key=lambda f: f.t)
            base.outcome = "TRANSITION"
            base.reason = "holding_then_visible_empty"
            base.c_empty = mean_e
            base.confidence = min(h_star.mean_e, mean_e)
            base.release_t = h_star.end
            base.empty_confirm_t = last_e.t + last_e.slot
            on_body = sum(1 for f in e_after if f.on_body) / len(e_after)
            base.release_zone = _release_zone(on_body, cfg)
            return base
    base.outcome = "OPEN_AFTER_HOLD"
    base.reason = "wrists_not_visible"
    base.confidence = cfg.wrists_not_visible_confidence
    base.release_t = h_star.end
    return base


def _transfer(hands: dict[str, HandResult], frames: dict[str, list[Obs]], cfg: FilterConfig) -> None:
    for side, other in (("left", "right"), ("right", "left")):
        a = hands[side]
        b = hands[other]
        if a.outcome != "TRANSITION" or a.release_t is None:
            continue
        confirmed_holds = [s for s in b.segments if s.y == "H" and s.confirmed]
        onset = next(
            (
                s
                for s in confirmed_holds
                if abs(s.start - a.release_t) <= cfg.transfer_window_s
                and not any(p.end <= s.start + 1e-6 and p is not s for p in confirmed_holds)
            ),
            None,
        )
        if onset is None:
            continue
        before = [
            f
            for f in frames[other]
            if f.y == "E" and a.release_t - cfg.transfer_window_s <= f.t < onset.start
        ]
        if not before:
            continue
        if b.outcome in ("STILL_HOLDING", "RETURNED_IN_CHUNK", "RETURNED_NEXT_CHUNK"):
            a.outcome = "TRANSFER"
            a.reason = "hand_to_hand_transfer"
            a.confidence = min(a.c_hold, b.c_hold or b.confidence)


def _link_approach(hands: dict[str, HandResult], har: HarView, cfg: FilterConfig) -> bool:
    """Return True if timing was available and applied."""
    if not cfg.approach_causal_link or not har.events:
        return False
    tol = cfg.approach_link_tolerance_s
    for hand in hands.values():
        if hand.outcome != "TRANSITION" or hand.hold_start is None or hand.empty_confirm_t is None:
            continue
        linked = False
        for ev in har.events:
            if ev.end_s >= hand.hold_start - tol and ev.start_s <= hand.empty_confirm_t + tol:
                linked = True
                break
        if not linked:
            hand.outcome = "APPROACH_UNLINKED"
            hand.reason = "approach_not_linked_to_transition"
            hand.confidence = cfg.approach_unlinked_confidence
    return True


def _fp_reason_precedence(reason: str) -> int:
    order = [
        "holding_returns_next_chunk",
        "holding_returns_in_chunk",
        "hand_to_hand_transfer",
        "still_holding",
        "approach_not_linked_to_transition",
        "wrists_not_visible",
        "never_held",
        "no_body_approach",
    ]
    return order.index(reason) if reason in order else 99


def _is_fp_outcome(outcome: str) -> bool:
    return outcome in {
        "NEVER_HELD",
        "STILL_HOLDING",
        "RETURNED_IN_CHUNK",
        "RETURNED_NEXT_CHUNK",
        "TRANSFER",
        "APPROACH_UNLINKED",
        "WRISTS_NOT_VISIBLE",
    }


def _policy_reason(reason: str) -> bool:
    return reason in {"wrists_not_visible", "approach_not_linked_to_transition"}


def decide(
    *,
    left: list[Obs],
    right: list[Obs],
    t0: float,
    t1: float,
    har: HarView,
    cfg: FilterConfig | None = None,
    next_left: list[Obs] | None = None,
    next_right: list[Obs] | None = None,
    next_status: str = "not_needed",
    export_fps: float = 6.0,
    chunk_id: str = "",
    label_only: bool = False,
) -> dict[str, Any]:
    """Full verdict. next_* frames are absolute-time observations after t1."""
    cfg = cfg or FilterConfig()
    limitations = list(cfg.limitations_always)
    if label_only:
        limitations.append("label_only_confidence")
    duration = t1 - t0
    if duration < cfg.min_chunk_duration_s - cfg.time_eps_s:
        return _result(
            chunk_id,
            "indeterminate",
            "insufficient_duration",
            None,
            True,
            False,
            har,
            {},
            limitations,
            export_fps,
            next_status="not_needed",
        )
    if har.state == "unavailable":
        return _result(
            chunk_id,
            "indeterminate",
            "har_v3_unavailable",
            None,
            True,
            False,
            har,
            {},
            limitations,
            export_fps,
            next_status="not_needed",
        )

    alarm_end = t1
    hands = {
        "left": classify_hand("left", left, t0=t0, t1=t1, cfg=cfg, alarm_end=alarm_end),
        "right": classify_hand("right", right, t0=t0, t1=t1, cfg=cfg, alarm_end=alarm_end),
    }
    _transfer(hands, {"left": left, "right": right}, cfg)

    if har.state == "no_approach" and not cfg.concealment_chain:
        return _no_approach(chunk_id, hands, har, cfg, limitations, export_fps, t0, t1)

    if cfg.concealment_chain:
        limitations.append("concealment_chain_same_hand_geom")
        timing_used = False
    else:
        timing_used = _link_approach(hands, har, cfg)
    if har.state == "approach" and not har.events:
        limitations.append("approach_timing_unavailable")

    next_meta = {"status": "not_needed", "return_detected": False}
    if not cfg.concealment_chain:
        lookahead = [
            h
            for h, res in hands.items()
            if res.outcome in ("TRANSITION", "OPEN_AFTER_HOLD")
        ]
    else:
        lookahead = []
        limitations.append("concealment_chunk_isolated_no_lookahead")
    if lookahead:
        if next_status in ("not_ready", "auto"):
            thefts = [hands[h] for h in lookahead if hands[h].outcome == "TRANSITION"]
            if thefts and max(h.confidence for h in thefts) >= cfg.threshold - cfg.time_eps_s:
                best = max(thefts, key=lambda h: h.confidence)
                return _result(
                    chunk_id,
                    "tentative_theft",
                    best.reason,
                    best.confidence,
                    False,
                    True,
                    har,
                    hands,
                    limitations,
                    export_fps,
                    next_status="pending",
                    event=_event(best),
                )
            return _result(
                chunk_id,
                "indeterminate",
                "awaiting_next_chunk",
                None,
                False,
                True,
                har,
                hands,
                limitations,
                export_fps,
                next_status="pending",
            )
        if next_status in ("missing_on_disk", "invalid"):
            return _result(
                chunk_id,
                "indeterminate",
                "next_chunk_unavailable",
                None,
                False,
                True,
                har,
                hands,
                limitations,
                export_fps,
                next_status=next_status,
            )
        if next_status == "ready" and (next_left is not None or next_right is not None):
            merged = {
                "left": left + (next_left or []),
                "right": right + (next_right or []),
            }
            t_next_end = t1
            for seq in merged.values():
                if seq:
                    t_next_end = max(t_next_end, seq[-1].t + seq[-1].slot)
            for h in lookahead:
                hands[h] = classify_hand(
                    h,  # type: ignore[arg-type]
                    merged[h],
                    t0=t0,
                    t1=t_next_end,
                    cfg=cfg,
                    alarm_end=alarm_end,
                )
            _transfer(hands, merged, cfg)
            _link_approach(hands, har, cfg)
            next_meta = {
                "status": "examined",
                "return_detected": any(
                    hands[h].outcome == "RETURNED_NEXT_CHUNK" for h in lookahead
                ),
            }
        elif next_status == "session_ended":
            for h in lookahead:
                if hands[h].outcome == "OPEN_AFTER_HOLD":
                    hands[h].outcome = "WRISTS_NOT_VISIBLE"
                    hands[h].reason = "wrists_not_visible"
                    hands[h].confidence = cfg.wrists_not_visible_confidence
                elif hands[h].outcome == "TRANSITION":
                    limitations.append("next_chunk_veto_not_performed")
            next_meta = {"status": "session_ended", "return_detected": False}

    # Per-hand return does not kill the other hand's transition.
    returned = [
        h
        for h, res in hands.items()
        if res.outcome in ("RETURNED_NEXT_CHUNK", "RETURNED_IN_CHUNK")
    ]
    transitions = [res for res in hands.values() if res.outcome == "TRANSITION"]
    if returned and transitions:
        limitations.append("other_hand_returned_holding")
    if (
        cfg.return_veto_scope == "alarm"
        and any(res.outcome == "RETURNED_NEXT_CHUNK" for res in hands.values())
    ):
        ret = next(res for res in hands.values() if res.outcome == "RETURNED_NEXT_CHUNK")
        return _result(
            chunk_id,
            "false_positive",
            "holding_returns_next_chunk",
            ret.confidence,
            True,
            False,
            har,
            hands,
            limitations,
            export_fps,
            next_status=str(next_meta.get("status", "examined")),
            event=_event(ret),
        )

    if transitions:
        best = max(transitions, key=lambda h: h.confidence)
        if best.confidence >= cfg.threshold - cfg.time_eps_s:
            if (
                not cfg.concealment_chain
                and har.events
                and best.hand not in {e.hand for e in har.events}
            ):
                limitations.append("approach_hand_differs_from_transition_hand")
            return _result(
                chunk_id,
                "tentative_theft",
                best.reason,
                best.confidence,
                True,
                False,
                har,
                hands,
                limitations,
                export_fps,
                next_status=str(next_meta.get("status", "not_needed")),
                event=_event(best),
                timing_used=timing_used,
            )
        return _result(
            chunk_id,
            "indeterminate",
            "low_confidence",
            None,
            True,
            False,
            har,
            hands,
            limitations,
            export_fps,
        )

    block_outcomes = ("UNRESOLVED",)
    if not cfg.concealment_chain:
        block_outcomes = ("UNRESOLVED", "OPEN_AFTER_HOLD")
    if cfg.unresolved_hand_blocks_fp and any(
        h.outcome in block_outcomes for h in hands.values()
    ):
        return _result(
            chunk_id,
            "indeterminate",
            "insufficient_evidence",
            None,
            True,
            False,
            har,
            hands,
            limitations,
            export_fps,
        )

    fp_hands = [h for h in hands.values() if _is_fp_outcome(h.outcome)]
    if len(fp_hands) == 2:
        conf = min(h.confidence for h in fp_hands)
        reason = min(fp_hands, key=lambda h: _fp_reason_precedence(h.reason)).reason
        if _policy_reason(reason) or conf <= cfg.threshold:
            return _result(
                chunk_id,
                "indeterminate",
                reason if _policy_reason(reason) else "low_confidence",
                None,
                True,
                False,
                har,
                hands,
                limitations,
                export_fps,
                policy_fp_candidate=_policy_reason(reason),
            )
        return _result(
            chunk_id,
            "false_positive",
            reason,
            conf,
            True,
            False,
            har,
            hands,
            limitations,
            export_fps,
        )
    return _result(
        chunk_id,
        "indeterminate",
        "insufficient_evidence",
        None,
        True,
        False,
        har,
        hands,
        limitations,
        export_fps,
    )


def _no_approach(
    chunk_id: str,
    hands: dict[str, HandResult],
    har: HarView,
    cfg: FilterConfig,
    limitations: list[str],
    export_fps: float,
    t0: float,
    t1: float,
) -> dict[str, Any]:
    allowed = {"NEVER_HELD", "STILL_HOLDING", "RETURNED_IN_CHUNK", "TRANSFER"}
    fp_hands = [h for h in hands.values() if h.outcome in allowed]
    if len(fp_hands) == 2 and min(h.confidence for h in fp_hands) > cfg.threshold:
        reason = min(fp_hands, key=lambda h: _fp_reason_precedence(h.reason)).reason
        return _result(
            chunk_id,
            "false_positive",
            reason,
            min(h.confidence for h in fp_hands),
            True,
            False,
            har,
            hands,
            limitations + ["no_body_approach"],
            export_fps,
        )
    c_na = cfg.no_approach_base * min(1.0, har.wrist_coverage / cfg.no_approach_full_cov)
    if c_na > cfg.threshold:
        return _result(
            chunk_id,
            "false_positive",
            "no_body_approach",
            c_na,
            True,
            False,
            har,
            hands,
            limitations,
            export_fps,
        )
    return _result(
        chunk_id,
        "indeterminate",
        "har_v3_low_coverage",
        None,
        True,
        False,
        har,
        hands,
        limitations,
        export_fps,
    )


def _event(hand: HandResult) -> dict[str, Any] | None:
    if hand.release_t is None and hand.outcome not in (
        "TRANSITION",
        "RETURNED_NEXT_CHUNK",
        "RETURNED_IN_CHUNK",
    ):
        return None
    ev: dict[str, Any] = {"hand": hand.hand}
    if hand.release_zone:
        ev["release_zone"] = hand.release_zone
    if hand.release_t is not None:
        ev["release_time_s"] = round(hand.release_t, 3)
    if hand.empty_confirm_t is not None:
        ev["empty_confirmed_time_s"] = round(hand.empty_confirm_t, 3)
    return ev


def _result(
    chunk_id: str,
    verdict: str,
    reason: str,
    confidence: float | None,
    final: bool,
    needs_next: bool,
    har: HarView,
    hands: dict[str, HandResult],
    limitations: list[str],
    export_fps: float,
    *,
    next_status: str = "not_needed",
    event: dict[str, Any] | None = None,
    policy_fp_candidate: bool = False,
    timing_used: bool = False,
) -> dict[str, Any]:
    # unique limitations, stable order
    lim: list[str] = []
    for item in limitations:
        if item not in lim:
            lim.append(item)
    body: dict[str, Any] = {
        "schema_version": "1.0",
        "filter": "theft_candidate_hoi_har_v3",
        "filter_version": "1.0.0",
        "chunk_id": chunk_id,
        "verdict": verdict,
        "final": final,
        "reason": reason,
        "needs_next_chunk": needs_next,
        "export_fps": export_fps,
        "har_v3": {
            "state": har.state,
            "source": har.source,
            "body_approach": (
                True if har.state == "approach" else False if har.state == "no_approach" else None
            ),
            "approach_events": [
                {"hand": e.hand, "start_s": e.start_s, "end_s": e.end_s} for e in har.events
            ],
            "approach_timing_used": timing_used,
            "wrist_coverage": har.wrist_coverage,
        },
        "hands": {
            name: {
                "outcome": res.outcome,
                "reason": res.reason,
                "phases": res.phases,
                "fp_confidence": round(res.confidence, 3) if res.outcome != "TRANSITION" else None,
                "transition_confidence": (
                    round(res.confidence, 3) if res.outcome == "TRANSITION" else None
                ),
                "release_zone": res.release_zone,
                "segments": [s.as_dict() for s in res.segments if s.y in ("H", "E")],
                "coverage": round(res.coverage, 3),
            }
            for name, res in hands.items()
        },
        "next_chunk": {"status": next_status},
        "limitations": lim,
        "parameters": {
            "hold_confirm_s": 0.34,
            "single_frame_hold_min_score": 0.5,
            "empty_confirm_s": 0.6667,
            "frame_min_evidence": 0.45,
            "threshold": 0.50,
            "return_veto_scope": "hand",
        },
    }
    if event:
        body["event"] = event
    if policy_fp_candidate:
        body["policy_fp_candidate"] = True
    if verdict in ("false_positive", "tentative_theft") and confidence is not None:
        body["confidence"] = round(confidence, 3)
    return body
