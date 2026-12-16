"""Defaults from THEFT_CANDIDATE_FILTER_DESIGN_CLAUDE_v2, with frame_min_evidence 0.45."""
from __future__ import annotations

import os
from dataclasses import dataclass, field


@dataclass
class FilterConfig:
    threshold: float = 0.50
    # Fusion already accepts holding at 0.45. A second 0.50 cut drops those frames.
    frame_min_evidence: float = 0.45
    label_only_evidence: float = 0.75
    body_zone_unknown_counts_as_release: bool = False

    # ~2 frames @ 6 fps (piloto robos rápidos); diseño formal 1.0 s sigue disponible vía env.
    hold_confirm_s: float = 0.34
    # Si >0: un frame holding con mean_e >= umbral confirma hold (alternativa a ventana).
    single_frame_hold_min_score: float = 0.5
    empty_confirm_s: float = 0.6667
    # Tras un hold confirmado: suma de frames E (aunque haya U de espaldas en medio) para cerrar transición.
    empty_confirm_after_hold_s: float = 0.6667
    return_confirm_s: float = 0.6667
    flicker_max_s: float = 0.34
    unknown_bridge_max_s: float = 0.6667
    still_holding_max_tail_gap_s: float = 1.0
    min_chunk_duration_s: float = 2.0
    time_eps_s: float = 0.02

    never_held_min_coverage: float = 0.60
    never_held_full_coverage: float = 0.80
    never_held_max_unobserved_gap_s: float = 2.0

    next_return_onset_window_s: float = 1.3333
    unseen_resolve_window_s: float = 2.6667
    return_veto_scope: str = "hand"  # or "alarm"

    transfer_window_s: float = 1.0
    approach_causal_link: bool = True
    approach_link_tolerance_s: float = 1.0

    no_approach_base: float = 0.90
    no_approach_full_cov: float = 0.60

    wrists_not_visible_confidence: float = 0.50
    approach_unlinked_confidence: float = 0.50

    unresolved_hand_blocks_fp: bool = True
    at_body_fraction_high: float = 0.80
    at_body_fraction_low: float = 0.20

    # Piloto: objeto → cuerpo → vacío por chunk aislado (solape = carpeta chunk_XXX_YYY).
    concealment_chain: bool = True
    approach_causal_link_when_chain: bool = False
    # Paso 3: HOI empty con muñeca visible.
    concealment_visible_empty_min: float = 0.45

    limitations_always: tuple[str, ...] = field(
        default_factory=lambda: (
            "hoi_does_not_track_object_identity",
            "confidence_not_calibrated",
        )
    )

    def meets(self, duration_s: float, threshold_s: float) -> bool:
        return duration_s >= threshold_s - self.time_eps_s

    def single_frame_hold_ok(self, seg_mean_e: float, evidence_s: float) -> bool:
        thr = self.single_frame_hold_min_score
        return thr > 0 and seg_mean_e >= thr and evidence_s >= self.time_eps_s


def filter_config_from_env(base: FilterConfig | None = None) -> FilterConfig:
    """Optional overrides for lab / piloto (env on gRPC container)."""
    cfg = base or FilterConfig()

    def _f(key: str) -> float | None:
        raw = os.environ.get(key, "").strip()
        return float(raw) if raw else None

    v = _f("THEFT_FILTER_HOLD_CONFIRM_S")
    if v is not None:
        cfg.hold_confirm_s = v
    v = _f("THEFT_FILTER_SINGLE_FRAME_HOLD_MIN")
    if v is not None:
        cfg.single_frame_hold_min_score = v
    v = _f("THEFT_FILTER_EMPTY_CONFIRM_AFTER_HOLD_S")
    if v is not None:
        cfg.empty_confirm_after_hold_s = v
    v = _f("THEFT_FILTER_MIN_CHUNK_DURATION_S")
    if v is not None:
        cfg.min_chunk_duration_s = v
    raw = os.environ.get("THEFT_FILTER_CONCEALMENT_CHAIN", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        cfg.concealment_chain = False
    elif raw in ("1", "true", "yes", "on"):
        cfg.concealment_chain = True
    return cfg
