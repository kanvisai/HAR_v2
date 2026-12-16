"""Traza por frame para depurar el filtro (misma info que el overlay del visor)."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from handobj.geometry.body_contact import (
    body_contact_hands_summary,
    wrist_confidence,
)
from handobj.pipeline import SessionAnalysis
from handobj.viz.lab_replay import body_contact_overlay_line
from handobj.viz.summary import frame_headline, hand_verdict_line
from theft_filter.core import Obs

_log = logging.getLogger("theft_filter.frame_trace")


def _jpeg_name(fr) -> str:
    p = getattr(fr, "image_path", None)
    if p is None:
        return ""
    try:
        return Path(p).name
    except (TypeError, ValueError):
        return str(p)


def _wrist_conf_line(kpts: np.ndarray | None) -> tuple[str | None, str | None]:
    if kpts is None or kpts.shape[0] < 6:
        return None, None
    wl = wrist_confidence(kpts, "left")
    wr = wrist_confidence(kpts, "right")
    def fmt(c: float | None) -> str | None:
        if c is None:
            return None
        return f"{c:.0%}"
    return fmt(wl), fmt(wr)


def _obs_bits(o: Obs | None) -> dict[str, Any]:
    if o is None:
        return {}
    return {
        "y": o.y,
        "e": round(o.e, 3),
        "body_geom": bool(o.body_geom),
        "wrist_visible": bool(o.wrist_visible),
    }


def build_frame_trace(
    analysis: SessionAnalysis,
    left: list[Obs],
    right: list[Obs],
    *,
    chunk_id: str,
    har_v3_raw: Any,
    filter_summary: dict[str, Any] | None = None,
    filter_uses_playback_time: bool = False,
) -> dict[str, Any]:
    """Una línea legible por frame + filas estructuradas (visor + cadena del filtro)."""
    har_events: list[dict[str, Any]] = []
    if isinstance(har_v3_raw, list):
        har_events = har_v3_raw
    n = len(analysis.frames)
    lines: list[str] = []
    frames: list[dict[str, Any]] = []
    for i, af in enumerate(analysis.frames):
        fr = af.frame
        ts_s = round(float(fr.ts_ms) / 1000.0, 4)
        lo = left[i] if i < len(left) else None
        ro = right[i] if i < len(right) else None
        kpts = fr.kpts
        left_roi_ok = af.left_roi is not None
        right_roi_ok = af.right_roi is not None
        headline = frame_headline(
            af.left, af.right, left_roi_ok=left_roi_ok, right_roi_ok=right_roi_ok
        )
        l_title, l_det = hand_verdict_line(
            "left", af.left, roi_missing=not left_roi_ok
        )
        r_title, r_det = hand_verdict_line(
            "right", af.right, roi_missing=not right_roi_ok
        )
        body_line = body_contact_overlay_line(
            kpts, float(ts_s), har_events, use_har=True
        )
        wc_l, wc_r = _wrist_conf_line(kpts)
        row: dict[str, Any] = {
            "i": i,
            "n": n,
            "ts_s": ts_s,
            "file": _jpeg_name(fr),
            "headline": headline,
            "body_contact": body_line,
            "left": {
                "title": l_title,
                "detail": l_det,
                "hoi_label": (af.left.label if af.left else "unknown"),
                "hoi_score": round(float(af.left.score), 4) if af.left else 0.0,
                "hoi_reason": (af.left.reason if af.left else "") or "",
                "zone": str(af.left_wrist_zone),
                "pocket": bool(af.left_pocket),
                "wrist_conf": wc_l,
                "filter": _obs_bits(lo),
            },
            "right": {
                "title": r_title,
                "detail": r_det,
                "hoi_label": (af.right.label if af.right else "unknown"),
                "hoi_score": round(float(af.right.score), 4) if af.right else 0.0,
                "hoi_reason": (af.right.reason if af.right else "") or "",
                "zone": str(af.right_wrist_zone),
                "pocket": bool(af.right_pocket),
                "wrist_conf": wc_r,
                "filter": _obs_bits(ro),
            },
        }
        geom_ok, geom_bits = body_contact_hands_summary(kpts)
        row["body_geom_bits"] = geom_bits
        fl = row["left"]["filter"]
        frf = row["right"]["filter"]
        fi = lo.frame_i if lo is not None else (ro.frame_i if ro is not None else i)
        filt_t = lo.t if lo is not None else (ro.t if ro is not None else ts_s)
        if filter_uses_playback_time:
            t_note = f"f={fi} clip_t={ts_s}s seq_t={round(filt_t, 4)}s"
        else:
            t_note = f"t={ts_s}s"
        line = (
            f"[{i + 1}/{n}] {t_note} {_jpeg_name(fr)} | {headline} | {body_line} | "
            f"{l_title} · {r_title} | "
            f"filtro L={fl.get('y', '?')}/{fl.get('e', 0)} "
            f"geom={int(fl.get('body_geom', False))} vis={int(fl.get('wrist_visible', False))} | "
            f"R={frf.get('y', '?')}/{frf.get('e', 0)} "
            f"geom={int(frf.get('body_geom', False))} vis={int(frf.get('wrist_visible', False))} | "
            f"zonas L={row['left']['zone']} R={row['right']['zone']}"
        )
        if wc_l or wc_r:
            line += f" | muñeca conf izq={wc_l or '—'} der={wc_r or '—'}"
        lines.append(line)
        frames.append(row)

    out: dict[str, Any] = {
        "schema": "theft_filter_frame_trace_v1",
        "chunk_id": chunk_id,
        "filter_uses_playback_time": filter_uses_playback_time,
        "frames": frames,
        "lines": lines,
    }
    if filter_summary:
        out["filter_result"] = filter_summary
    return out


def write_frame_trace_log(path: Path, trace: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = [
        f"# theft_filter_frame_trace {trace.get('chunk_id', '')}",
        "",
    ]
    fr = trace.get("filter_result")
    if isinstance(fr, dict):
        header.append(
            f"# verdict={fr.get('verdict')} reason={fr.get('reason')} "
            f"confidence={fr.get('confidence')}"
        )
        hands = fr.get("hands")
        if isinstance(hands, dict):
            for side, h in hands.items():
                if isinstance(h, dict):
                    header.append(
                        f"# hand {side}: outcome={h.get('outcome')} reason={h.get('reason')}"
                    )
        header.append("")
    lines = trace.get("lines")
    if not isinstance(lines, list):
        lines = []
    path.write_text("\n".join(header + lines) + "\n", encoding="utf-8")


def emit_frame_trace(
    trace: dict[str, Any],
    *,
    chunk_dir: Path,
    log_path: Path | None = None,
) -> Path | None:
    """Escribe log en disco y vuelca líneas al logger INFO."""
    if log_path is None:
        log_path = chunk_dir / "theft_filter_frame_trace.log"
    try:
        write_frame_trace_log(log_path, trace)
    except OSError as exc:
        _log.warning("No se pudo escribir frame trace en %s: %s", log_path, exc)
        return None
    for line in trace.get("lines") or []:
        _log.info("%s", line)
    return log_path


def frame_trace_enabled() -> bool:
    import os

    raw = os.environ.get("THEFT_FILTER_FRAME_LOG", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")