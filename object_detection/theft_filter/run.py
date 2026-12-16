"""Run the filter on a Kanvis chunk directory (frames/ + poses_full.npy)."""
from __future__ import annotations

import json
import os
import re
import sys
import time
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from typing import Any

from theft_filter.config import FilterConfig, filter_config_from_env
from theft_filter.core import ApproachEvent, HarView, Obs, decide, gate_label
from handobj.io.chunk_resolve import (
    chunk_dir_usable,
    is_span_chunk_id,
    logical_chunk_id_from_dirname,
    read_materialized_source_marker,
    resolve_chunk_dir as resolve_session_chunk,
)
from theft_filter.json_output import JsonDetail, apply_json_detail, json_detail_from_env


def resolve_chunk_dir(path: Path) -> Path:
    path = path.expanduser().resolve()
    if chunk_dir_usable(path):
        return path
    lid = logical_chunk_id_from_dirname(path.name)
    if lid:
        try:
            return resolve_session_chunk(path.parent, lid)
        except FileNotFoundError:
            pass
    raise FileNotFoundError(
        f"{path} is not a chunk folder (expected frames/ and poses_full.npy)"
    )


def sibling_next_chunk(chunk_dir: Path) -> Path | None:
    logical = logical_chunk_id_from_dirname(chunk_dir.name) or chunk_dir.name
    if is_span_chunk_id(logical):
        return None
    match = re.search(r"(\d+)$", logical)
    if not match:
        return None
    nxt = int(match.group(1)) + 1
    width = len(match.group(1))
    name = logical[: match.start(1)] + f"{nxt:0{width}d}"
    try:
        return resolve_session_chunk(chunk_dir.parent, name)
    except FileNotFoundError:
        return None


def load_har_payload(chunk_dir: Path, har_json: Path | None) -> dict[str, Any]:
    if har_json is not None:
        return json.loads(har_json.expanduser().read_text(encoding="utf-8"))
    har_root = Path(__file__).resolve().parents[2] / "har"
    if str(har_root) not in sys.path:
        sys.path.insert(0, str(har_root))
    try:
        from har_v3_export import har_v3_chunk_report

        data = har_v3_chunk_report(chunk_dir)
        if isinstance(data, dict):
            return data
    except Exception:
        pass
    return {"har_v3": "none"}


def load_har(chunk_dir: Path, har_json: Path | None) -> HarView:
    data = load_har_payload(chunk_dir, har_json)
    if not isinstance(data, dict):
        return HarView(state="unavailable", source="none")
    return _har_from_json(data, source="har_v3")


def _har_from_json(data: dict, *, source: str) -> HarView:
    raw = data.get("har_v3", "none")
    if raw in ("none", None, [], ""):
        return HarView(state="no_approach", source=source, wrist_coverage=1.0)
    events = []
    for ev in raw:
        events.append(
            ApproachEvent(
                hand=str(ev.get("hand") or "right"),
                start_s=float(ev.get("from_s") or ev.get("start_s") or 0.0),
                end_s=float(ev.get("to_s") or ev.get("end_s") or 0.0),
            )
        )
    return HarView(state="approach", events=events, source=source, wrist_coverage=1.0)


def align_approaches(har: HarView, t0: float, t1: float) -> HarView:
    if not har.events:
        return har
    overlaps = any(not (ev.end_s < t0 or ev.start_s > t1) for ev in har.events)
    if overlaps:
        return har
    shifted = [
        ApproachEvent(ev.hand, ev.start_s + t0, ev.end_s + t0) for ev in har.events
    ]
    return HarView(
        state=har.state,
        events=shifted,
        wrist_coverage=har.wrist_coverage,
        source=har.source,
    )


def _obs_from_analysis(
    analysis,
    cfg: FilterConfig,
    *,
    label_only: bool,
    frame_offset: int = 0,
) -> tuple[list[Obs], list[Obs], bool]:
    from handobj.geometry.body_zones import classify_wrist_zone
    import numpy as np

    slot = 1.0 / max(float(analysis.clip.export_fps), 1e-6)
    # Cadena de ocultación: causalidad = orden JPEG (N frames/s), no clip_time.
    frame_sequence_time = bool(cfg.concealment_chain)
    left: list[Obs] = []
    right: list[Obs] = []
    for i, af in enumerate(analysis.frames):
        fi = frame_offset + i
        clip_t = float(af.frame.ts_ms) / 1000.0
        t = fi * slot if frame_sequence_time else clip_t
        for side, bucket in (("left", left), ("right", right)):
            fused = getattr(af, side, None)
            label = (fused.label if fused is not None else None) or "unknown"
            score = float(getattr(fused, "score", 0.0) or 0.0)
            kpts = af.frame.kpts
            on_body = False
            vis = None
            wrist_visible = False
            idx = 4 if side == "left" else 5
            if kpts is not None:
                zone = classify_wrist_zone(kpts, side)
                on_body = zone not in ("free", "unknown")
                if np.isfinite(kpts[idx, 2]):
                    vis = float(kpts[idx, 2])
                from handobj.geometry.body_contact import (
                    WRIST_CONF_MIN,
                    wrist_body_contact_strict,
                    wrist_confidence,
                )

                wconf = wrist_confidence(kpts, side)
                wrist_visible = (
                    wconf is not None
                    and wconf >= WRIST_CONF_MIN
                    and np.isfinite(kpts[idx, :2]).all()
                )
            body_geom = False
            if kpts is not None and cfg.concealment_chain:
                from handobj.geometry.body_contact import wrist_body_contact_strict

                body_geom, _, _ = wrist_body_contact_strict(kpts, side)
            if label == "holding":
                y, ev = gate_label(
                    "holding", p_hold=score, vis=vis, cfg=cfg, label_only=label_only
                )
            elif label == "empty":
                y, ev = gate_label(
                    "empty",
                    p_hold=0.0,
                    vis=max(score, vis or 0.0),
                    cfg=cfg,
                    label_only=label_only,
                )
            else:
                y, ev = "U", 0.0
            bucket.append(
                Obs(
                    t=t,
                    slot=slot,
                    y=y,
                    e=ev,
                    on_body=on_body,
                    body_geom=body_geom,
                    wrist_visible=wrist_visible,
                    frame_i=fi,
                )
            )
    return left, right, frame_sequence_time


def _analyze(clip, cfg_yaml: dict):
    from handobj.pipeline import analyze_session

    return analyze_session(
        clip,
        config=cfg_yaml,
        use_hoi_detr=True,
        use_vlm=False,
        use_owlvit=False,
    )


def _hoi_config() -> dict:
    import os

    from handobj.config import load_config

    cfg = deepcopy(load_config())
    cfg.setdefault("temporal", {})["enabled"] = False
    cfg.setdefault("practical_trace", {})["enabled"] = False
    cfg.setdefault("judges", {}).setdefault("heuristic", {})["enabled"] = False
    cfg.setdefault("judges", {}).setdefault("vlm", {})["enabled"] = False
    cfg.setdefault("judges", {}).setdefault("owlvit", {})["enabled"] = False
    hoi = cfg.setdefault("judges", {}).setdefault("hoi_detr", {})
    hoi["enabled"] = True
    hoi["wrist_hold_frames"] = 0
    for env_key, cfg_key in (
        ("HOI_DETR_ROOT", "repo_root"),
        ("HOI_DETR_PYTHON", "python_bin"),
        ("HOI_DETR_CHECKPOINT", "checkpoint"),
        ("HOI_DETR_DEVICE", "device"),
    ):
        val = os.environ.get(env_key, "").strip()
        if val:
            hoi[cfg_key] = val
    batch = os.environ.get("HOI_DETR_BATCH_SIZE", "24").strip()
    if batch.isdigit():
        hoi["batch_size"] = max(1, int(batch))
    hoi.setdefault("batch_size", 24)
    hoi.setdefault("async_pipeline", True)
    hoi.setdefault("in_flight_batches", 2)
    crop_px = os.environ.get("HOI_DETR_CROP_PX", "").strip()
    if crop_px.isdigit():
        px = max(384, min(768, int(crop_px)))
        hoi["crop_px"] = px
        cfg.setdefault("hand_roi", {})["crop_px"] = px
    stride = os.environ.get("HOI_DETR_FRAME_STRIDE", "1").strip()
    if stride.isdigit():
        hoi["frame_stride"] = max(1, int(stride))
    min_wrist = os.environ.get("HOI_DETR_MIN_WRIST_CONF", "").strip()
    if min_wrist:
        try:
            wconf = float(min_wrist)
            hoi["min_wrist_conf"] = wconf
            cfg.setdefault("hand_roi", {})["min_wrist_conf"] = wconf
        except ValueError:
            pass
    min_elbow = os.environ.get("HOI_DETR_MIN_ELBOW_CONF", "").strip()
    if min_elbow:
        try:
            econf = float(min_elbow)
            hoi["min_elbow_conf"] = econf
            cfg.setdefault("hand_roi", {})["min_elbow_conf"] = econf
        except ValueError:
            pass
    return cfg


def run_chunk(
    chunk_dir: Path,
    *,
    next_chunk_dir: Path | None = None,
    next_status: str | None = None,
    har_json: Path | None = None,
    cfg: FilterConfig | None = None,
    label_only: bool = False,
    lab_overlay: bool = False,
    json_detail: JsonDetail | None = None,
    concealment_chain: bool | None = None,
) -> dict[str, Any]:
    """Evaluate one alarm chunk. HOI runs here; the verdict itself is pure."""
    cfg = cfg or filter_config_from_env()
    if concealment_chain is not None:
        cfg = replace(cfg, concealment_chain=concealment_chain)
    detail = json_detail if json_detail is not None else json_detail_from_env()
    chunk_dir = resolve_chunk_dir(chunk_dir)
    logical_chunk = logical_chunk_id_from_dirname(chunk_dir.name) or chunk_dir.name
    from handobj.io.session_loader import load_session
    from handobj.judges import hoi_detr_judge

    wall_start = time.perf_counter()
    session_dir = chunk_dir.parent
    try:
        t0 = time.perf_counter()
        order_fb = os.environ.get("THEFT_FILTER_POSE_ORDER_FALLBACK", "").strip() in (
            "1",
            "true",
            "yes",
        )
        alarm_clip = load_session(
            session_dir,
            only_chunk=logical_chunk,
            video_sample_fps=None,
            pose_order_fallback_if_si_empty=order_fb,
        )
        load_session_s = time.perf_counter() - t0
    except Exception as exc:
        return _fail(logical_chunk, "input_invalid", str(exc), exit_code=10, json_detail=detail)
    if not alarm_clip.frames:
        return _fail(
            logical_chunk,
            "input_invalid",
            "no frames in chunk",
            exit_code=10,
            json_detail=detail,
        )

    from theft_filter.pose_gate import assess_clip_pose, result_no_person_in_chunk

    pose_assess = assess_clip_pose(alarm_clip)
    fps = float(alarm_clip.export_fps)
    if pose_assess.get("status") == "no_person":
        raw = result_no_person_in_chunk(
            logical_chunk,
            pose_assess,
            export_fps=fps,
            load_session_s=load_session_s,
            wall_s=time.perf_counter() - wall_start,
        )
        code = int(raw.pop("exit_code", 0))
        return {**apply_json_detail(raw, detail), "exit_code": code}

    hoi_cfg = _hoi_config()
    hoi_detr_judge.reset_infer_counters()
    try:
        t0 = time.perf_counter()
        alarm_analysis = _analyze(alarm_clip, hoi_cfg)
        hoi_analyze_s = time.perf_counter() - t0
    except Exception as exc:
        return _fail(logical_chunk, "hoi_failed", str(exc), exit_code=20, json_detail=detail)

    left, right, frame_sequence_time = _obs_from_analysis(
        alarm_analysis, cfg, label_only=label_only
    )
    if not left:
        return _fail(
            logical_chunk,
            "input_invalid",
            "no observations",
            exit_code=10,
            json_detail=detail,
        )
    from theft_filter.core import observation_window_bounds

    t0, t1, window_meta = observation_window_bounds(left, export_fps=fps)

    t0_har = time.perf_counter()
    har_payload = load_har_payload(chunk_dir, har_json)
    har = align_approaches(
        _har_from_json(har_payload, source="har_v3"), t0, t1
    )
    har_v3_s = time.perf_counter() - t0_har

    next_left: list[Obs] | None = None
    next_right: list[Obs] | None = None
    next_hoi_analyze_s = 0.0
    if cfg.concealment_chain:
        # Cada chunk / solape se evalúa solo; no HOI ni timeline del chunk N+1.
        status = "not_needed"
        next_dir = None
    else:
        status = next_status or "auto"
        next_dir = next_chunk_dir
        if status == "auto":
            found = sibling_next_chunk(chunk_dir)
            if found is not None:
                next_dir = found
                status = "ready"
            else:
                status = "not_ready"
        elif next_dir is not None and status in (None, "ready"):
            status = "ready"

    if status == "ready" and next_dir is not None and not cfg.concealment_chain:
        try:
            nxt = resolve_chunk_dir(next_dir)
            next_clip = load_session(nxt.parent, only_chunk=nxt.name, video_sample_fps=None)
            next_pose = assess_clip_pose(next_clip)
            cap = t1 + cfg.unseen_resolve_window_s + cfg.empty_confirm_s
            margin = 0.5 / max(fps, 1e-6)
            if next_pose.get("status") == "no_person":
                next_left, next_right = [], []
            else:
                t_hoi_next = time.perf_counter()
                next_analysis = _analyze(next_clip, hoi_cfg)
                next_hoi_analyze_s = time.perf_counter() - t_hoi_next
                nl, nr, _pb = _obs_from_analysis(
                    next_analysis,
                    cfg,
                    label_only=label_only,
                    frame_offset=len(left),
                )
                next_left = [o for o in nl if o.t > t1 - margin and o.t < cap]
                next_right = [o for o in nr if o.t > t1 - margin and o.t < cap]
        except Exception:
            status = "invalid"
            next_left = next_right = None

    # If neither hand will need lookahead, status is rewritten inside decide only when needed.
    # Passing not_ready when no sibling exists is correct if a transition needs the next chunk.
    if status == "not_ready" and next_dir is None and next_status is None:
        pass

    t0_decide = time.perf_counter()
    result = decide(
        left=left,
        right=right,
        t0=t0,
        t1=t1,
        har=har,
        cfg=cfg,
        next_left=next_left,
        next_right=next_right,
        next_status="not_needed" if cfg.concealment_chain else (
            status if status != "auto" else "not_ready"
        ),
        export_fps=fps,
        chunk_id=logical_chunk,
        label_only=label_only,
    )
    decide_s = time.perf_counter() - t0_decide
    n_frames = len(alarm_clip.frames)
    hoi_timing = hoi_detr_judge.infer_stats_snapshot()
    hoi_calls = int(hoi_timing.get("infer_calls") or 0)
    worker_load_req = float(hoi_timing.get("worker_ready_s_this_request") or 0.0)
    wall_total = time.perf_counter() - wall_start
    result["alarm_window"] = {
        "start_s": round(t0, 3),
        "end_s": round(t1, 3),
        "duration_s": round(t1 - t0, 3),
        "frames": len(left),
        "min_duration_required_s": round(cfg.min_chunk_duration_s, 3),
        "timeline": "frame_sequence" if frame_sequence_time else "clip_time",
        **window_meta,
    }
    src_marker = read_materialized_source_marker(session_dir / logical_chunk)
    if src_marker:
        result["chunk_pose_source"] = src_marker
    elif chunk_dir.name.endswith("_fixed"):
        result["chunk_pose_source"] = chunk_dir.name
    hoi_infer_s = float(hoi_timing.get("infer_wall_s") or 0.0)
    result["timing"] = {
        "wall_s": round(wall_total, 3),
        "wall_s_excluding_hoi_worker_load": round(max(0.0, wall_total - worker_load_req), 3),
        "load_session_s": round(load_session_s, 3),
        "har_v3_s": round(har_v3_s, 3),
        "hoi_analyze_alarm_s": round(hoi_analyze_s, 3),
        "hoi_analyze_next_s": round(next_hoi_analyze_s, 3),
        "hoi_infer_s": round(hoi_infer_s, 3),
        "decide_s": round(decide_s, 3),
        "frames_alarm": n_frames,
        "hoi_infer_calls": hoi_calls,
        "hoi_ms_per_frame_wall": round(1000.0 * hoi_infer_s / max(1, n_frames), 1),
        "hoi": {
            **hoi_timing,
            "frame_stride": int(
                ((hoi_cfg.get("judges") or {}).get("hoi_detr") or {}).get("frame_stride", 1)
            ),
            "min_wrist_conf": (
                ((hoi_cfg.get("judges") or {}).get("hoi_detr") or {}).get("min_wrist_conf")
            ),
        },
    }
    har_raw = har_payload.get("har_v3")
    if lab_overlay:
        from theft_filter.lab_overlay import build_lab_overlay

        result["lab_overlay"] = build_lab_overlay(
            alarm_analysis,
            chunk_id=chunk_dir.name,
            export_fps=fps,
            har_v3_raw=har_raw,
            include_pose=detail == "full",
        )
    from theft_filter.frame_trace import (
        build_frame_trace,
        emit_frame_trace,
        frame_trace_enabled,
    )

    trace_summary = {
        "verdict": result.get("verdict"),
        "reason": result.get("reason"),
        "confidence": result.get("confidence"),
        "hands": result.get("hands"),
        "alarm_window": result.get("alarm_window"),
    }
    frame_trace = build_frame_trace(
        alarm_analysis,
        left,
        right,
        chunk_id=logical_chunk,
        har_v3_raw=har_raw,
        filter_summary=trace_summary,
        filter_uses_playback_time=frame_sequence_time,
    )
    result["frame_trace"] = frame_trace
    if frame_trace_enabled():
        log_written = emit_frame_trace(frame_trace, chunk_dir=chunk_dir)
        if log_written is not None:
            result["frame_trace_log"] = str(log_written)
    result["exit_code"] = 0
    payload = apply_json_detail(result, detail)
    payload["exit_code"] = result["exit_code"]
    return payload


def _fail(
    chunk_id: str,
    reason: str,
    message: str,
    *,
    exit_code: int,
    json_detail: JsonDetail = "minimal",
) -> dict[str, Any]:
    raw = {
        "schema_version": "1.0",
        "filter": "theft_candidate_hoi_har_v3",
        "chunk_id": chunk_id,
        "verdict": "indeterminate",
        "final": True,
        "reason": reason,
        "needs_next_chunk": False,
        "limitations": ["hoi_does_not_track_object_identity", "confidence_not_calibrated"],
        "error": {"code": reason, "message": message, "retryable": reason == "hoi_failed"},
        "exit_code": exit_code,
    }
    out = apply_json_detail(raw, json_detail)
    out["exit_code"] = exit_code
    return out
