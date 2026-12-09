from __future__ import annotations

import json
import os
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from handobj.config import load_config
from handobj.fusion.fuse import FusedHandFrame, fuse_hand_frame
from handobj.geometry.body_zones import classify_wrist_zone, wrist_in_pocket
from handobj.geometry.dual_hand_strip import build_dual_hand_strip
from handobj.geometry.hand_roi import hand_roi
from handobj.io.session_loader import FrameItem, SessionClip
from handobj.io.video_frames import VideoFrameReader
from handobj.geometry.visibility import hand_not_visible_reason
from handobj.geometry.wrist_crop import WristCrop, WristHoldTracker, build_wrist_crop
from handobj.judges import heuristic_judge, hoi_detr_judge, owlvit_judge, vlm_judge
from handobj.quality.sharpness import laplacian_variance
from handobj.events.infer_events import infer_session_events
from handobj.temporal.practical_trace import infer_session_practical_trace
from handobj.temporal.smooth_hands import apply_hand_temporal_policy


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return obj


@dataclass
class AnalyzedFrame:
    frame: FrameItem
    left: FusedHandFrame | None = None
    right: FusedHandFrame | None = None
    left_roi: tuple[int, int, int, int] | None = None
    right_roi: tuple[int, int, int, int] | None = None
    sharp_left: float = 0.0
    sharp_right: float = 0.0
    left_pocket: bool = False
    right_pocket: bool = False
    left_wrist_zone: str = "unknown"
    right_wrist_zone: str = "unknown"


@dataclass
class SessionAnalysis:
    clip: SessionClip
    frames: list[AnalyzedFrame] = field(default_factory=list)
    events: list = field(default_factory=list)
    practical_trace: list = field(default_factory=list)

    def timeline_dict(self) -> list[dict]:
        out = []
        for af in self.frames:
            row: dict[str, Any] = {
                "ts_ms": af.frame.ts_ms,
                "frame_idx": af.frame.frame_idx_global,
                "chunk_id": af.frame.chunk_id,
            }
            for side, fused in (("left", af.left), ("right", af.right)):
                if fused is None:
                    row[side] = {"label": "unknown", "score": 0.0}
                else:
                    row[side] = {
                        "label": fused.label,
                        "score": fused.score,
                        "bbox": list(fused.obj_bbox_xyxy) if fused.obj_bbox_xyxy else None,
                    }
                row[f"{side}_pocket"] = bool(getattr(af, f"{side}_pocket", False))
                row[f"{side}_wrist_zone"] = str(
                    getattr(af, f"{side}_wrist_zone", "unknown")
                )
            out.append(row)
        return out


def _apply_hoi_stride_carry_forward(frames: list[AnalyzedFrame]) -> None:
    """After sparse HOI (frame_stride>1), copy last inferred label onto skip slots."""
    for side in ("left", "right"):
        last: FusedHandFrame | None = None
        for af in frames:
            fused = getattr(af, side)
            if fused is None:
                continue
            if fused.reason == "hoi_stride_skip":
                if last is not None:
                    setattr(
                        af,
                        side,
                        FusedHandFrame(
                            label=last.label,
                            score=last.score,
                            obj_bbox_xyxy=last.obj_bbox_xyxy,
                            judges=last.judges,
                            reason="hoi_stride_carried",
                        ),
                    )
                continue
            if fused.reason != "hand_not_visible":
                last = fused


@dataclass
class _HoiJob:
    af: AnalyzedFrame
    side: str
    bgr: np.ndarray
    crop: WristCrop
    roi: tuple[int, int, int, int]
    sharp: float
    in_pocket: bool


def _apply_hoi_results(
    jobs: list[_HoiJob],
    results: list,
    *,
    h_cfg: dict,
    fuse_vlm: dict,
) -> None:
    for job, hoi_jr in zip(jobs, results):
        judges = []
        if h_cfg.get("enabled", False):
            judges.append(heuristic_judge.run_heuristic(job.bgr, job.roi, cfg=h_cfg))
        judges.append(hoi_jr)
        fused = fuse_hand_frame(
            judges,
            cfg=fuse_vlm,
            wrist_in_pocket=job.in_pocket,
            hand_visible=True,
            sharpness=job.sharp,
        )
        setattr(job.af, job.side, fused)


def _flush_hoi_jobs(
    jobs: list[_HoiJob],
    *,
    hoi_cfg: dict,
    h_cfg: dict,
    fuse_vlm: dict,
) -> None:
    if not jobs:
        return
    results = hoi_detr_judge.run_hoi_detr_batch(
        [(j.bgr, j.crop) for j in jobs],
        cfg=hoi_cfg,
    )
    _apply_hoi_results(jobs, results, h_cfg=h_cfg, fuse_vlm=fuse_vlm)
    jobs.clear()


def _hoi_pipeline_async_enabled(hoi_cfg: dict) -> bool:
    raw = os.environ.get(
        "HOI_DETR_ASYNC_PIPELINE",
        str(hoi_cfg.get("async_pipeline", "1")),
    ).strip().lower()
    return raw not in {"0", "false", "no", "off"}


def _hoi_in_flight_limit(hoi_cfg: dict) -> int:
    raw = os.environ.get("HOI_DETR_IN_FLIGHT", str(hoi_cfg.get("in_flight_batches", 2))).strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 2


class _HoiAsyncBatcher:
    """Overlap frame decode/crops with GPU IPC (one HOI worker, queued batches)."""

    def __init__(
        self,
        *,
        hoi_cfg: dict,
        h_cfg: dict,
        fuse_vlm: dict,
        batch_cap: int,
        max_in_flight: int,
    ) -> None:
        self.hoi_cfg = hoi_cfg
        self.h_cfg = h_cfg
        self.fuse_vlm = fuse_vlm
        self.batch_cap = batch_cap
        self.max_in_flight = max_in_flight
        self._pending: list[_HoiJob] = []
        self._in_flight: deque[tuple[list[_HoiJob], Future]] = deque()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hoi-infer")

    def append(self, job: _HoiJob) -> None:
        self._pending.append(job)
        if len(self._pending) >= self.batch_cap:
            self._submit_pending()

    def _submit_pending(self) -> None:
        if not self._pending:
            return
        batch = self._pending
        self._pending = []
        items = [(j.bgr, j.crop) for j in batch]
        fut = self._executor.submit(
            hoi_detr_judge.run_hoi_detr_batch,
            items,
            cfg=self.hoi_cfg,
        )
        self._in_flight.append((batch, fut))
        while len(self._in_flight) > self.max_in_flight:
            self._drain_one()

    def _drain_one(self) -> None:
        if not self._in_flight:
            return
        batch, fut = self._in_flight.popleft()
        _apply_hoi_results(batch, fut.result(), h_cfg=self.h_cfg, fuse_vlm=self.fuse_vlm)

    def finish(self) -> None:
        self._submit_pending()
        while self._in_flight:
            self._drain_one()
        self._executor.shutdown(wait=True)


def analyze_session(
    clip: SessionClip,
    *,
    config: dict | None = None,
    progress: Callable[[int, int], None] | None = None,
    use_owlvit: bool | None = None,
    use_vlm: bool | None = None,
    use_hoi_detr: bool | None = None,
) -> SessionAnalysis:
    cfg = config or load_config()
    roi_cfg = cfg.get("hand_roi") or {}
    h_cfg = (cfg.get("judges") or {}).get("heuristic") or {}
    o_cfg = (cfg.get("judges") or {}).get("owlvit") or {}
    v_cfg = (cfg.get("judges") or {}).get("vlm") or {}
    hoi_cfg = (cfg.get("judges") or {}).get("hoi_detr") or {}
    if use_owlvit is not None:
        o_cfg = {**o_cfg, "enabled": use_owlvit}
    if use_vlm is not None:
        v_cfg = {**v_cfg, "enabled": use_vlm}
    if use_hoi_detr is not None:
        hoi_cfg = {**hoi_cfg, "enabled": use_hoi_detr}
    fuse_cfg = cfg.get("fusion") or {}
    temporal_cfg = cfg.get("temporal") or {}
    ptrace_cfg = cfg.get("practical_trace") or {}
    ev_cfg = cfg.get("events") or {}
    hoi_on = bool(hoi_cfg.get("enabled", False))
    hoi_batch_cap = max(1, int(hoi_cfg.get("batch_size", 8))) if hoi_on else 1
    hoi_frame_stride = max(1, int(hoi_cfg.get("frame_stride", 1))) if hoi_on else 1

    analyzed: list[AnalyzedFrame] = []
    hoi_jobs: list[_HoiJob] = []
    n = len(clip.frames)
    temporal_n = max(1, int(v_cfg.get("temporal_frames", 1)))
    strip_history: deque = deque(maxlen=temporal_n)
    vlm_dual = bool(v_cfg.get("dual_hands", True))
    roi_vlm = dict(roi_cfg)
    if v_cfg.get("palm_offset") is not None:
        roi_vlm["palm_offset"] = float(v_cfg["palm_offset"])
    fuse_vlm = dict(fuse_cfg)
    vlm_on = bool(v_cfg.get("enabled", False))
    if vlm_on and vlm_dual:
        if v_cfg.get("require_bbox_for_holding") is False:
            fuse_vlm["require_bbox_for_holding"] = False
        else:
            fuse_vlm.setdefault("require_bbox_for_holding", False)

    crop_cfg = {**roi_cfg, **hoi_cfg}
    wrist_tracker = WristHoldTracker(
        max_frames=int(hoi_cfg.get("wrist_hold_frames", 6)),
        min_wrist_conf=float(crop_cfg.get("min_wrist_conf", 0.35)),
    )

    frame_reader = VideoFrameReader()
    hoi_async = (
        _HoiAsyncBatcher(
            hoi_cfg=hoi_cfg,
            h_cfg=h_cfg,
            fuse_vlm=fuse_vlm,
            batch_cap=hoi_batch_cap,
            max_in_flight=_hoi_in_flight_limit(hoi_cfg),
        )
        if hoi_on and _hoi_pipeline_async_enabled(hoi_cfg)
        else None
    )
    prefetch_exec: ThreadPoolExecutor | None = None
    prefetch_fut: Future | None = None
    if hoi_async is not None:
        prefetch_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="frame-prefetch")

    def _read_frame(fr: FrameItem) -> np.ndarray | None:
        return frame_reader.read(fr.image_path, fr.pose_index)

    try:
        for i, fr in enumerate(clip.frames):
            if progress and i % 2 == 0:
                progress(i, n)
            if prefetch_fut is not None:
                bgr = prefetch_fut.result()
            else:
                bgr = _read_frame(fr)
            if prefetch_exec is not None and i + 1 < n:
                nxt = clip.frames[i + 1]
                prefetch_fut = prefetch_exec.submit(
                    _read_frame, nxt
                )
            else:
                prefetch_fut = None
            if bgr is None:
                analyzed.append(AnalyzedFrame(frame=fr))
                continue
            h_img, w_img = bgr.shape[:2]
            kpts = fr.kpts
            if kpts is not None:
                left_pocket = bool(wrist_in_pocket(kpts, "left"))
                right_pocket = bool(wrist_in_pocket(kpts, "right"))
                left_wrist_zone = classify_wrist_zone(kpts, "left")
                right_wrist_zone = classify_wrist_zone(kpts, "right")
            else:
                left_pocket = right_pocket = False
                left_wrist_zone = right_wrist_zone = "unknown"
            strip_cfg = {**roi_vlm, **v_cfg}
            crop_l = crop_r = None
            if hoi_on:
                crop_l = build_wrist_crop(bgr, kpts, "left", crop_cfg, wrist_tracker)
                crop_r = build_wrist_crop(bgr, kpts, "right", crop_cfg, wrist_tracker)
                l_roi = crop_l.roi_xyxy if crop_l is not None else None
                r_roi = crop_r.roi_xyxy if crop_r is not None else None
            elif vlm_on and vlm_dual:
                strip, l_roi, r_roi = build_dual_hand_strip(
                    bgr, kpts, fr.person_bbox, strip_cfg
                )
            else:
                l_roi = hand_roi(kpts, "left", w_img, h_img, roi_cfg, fr.person_bbox)
                r_roi = hand_roi(kpts, "right", w_img, h_img, roi_cfg, fr.person_bbox)
            af = AnalyzedFrame(
                frame=fr,
                left_roi=l_roi,
                right_roi=r_roi,
                sharp_left=laplacian_variance(bgr, l_roi),
                sharp_right=laplacian_variance(bgr, r_roi),
                left_pocket=left_pocket,
                right_pocket=right_pocket,
                left_wrist_zone=left_wrist_zone,
                right_wrist_zone=right_wrist_zone,
            )
            vlm_left = vlm_right = None
            if vlm_on and vlm_dual:
                strip_history.append(strip)
                strips = list(strip_history)
                vlm_left, vlm_right = vlm_judge.run_vlm_dual_hands(
                    strips,
                    left_visible=l_roi is not None,
                    right_visible=r_roi is not None,
                    cfg=strip_cfg,
                )
            for side, roi in (("left", l_roi), ("right", r_roi)):
                sharp = af.sharp_left if side == "left" else af.sharp_right
                in_pocket = bool(left_pocket if side == "left" else right_pocket)
                if roi is None:
                    why = "hand_not_visible"
                    if kpts is not None:
                        why = (
                            hand_not_visible_reason(kpts, side, crop_cfg)
                            or why
                        )
                    setattr(
                        af,
                        side,
                        FusedHandFrame(
                            "unknown",
                            0.0,
                            None,
                            {},
                            reason=why,
                        ),
                    )
                    continue
                judges = []
                if h_cfg.get("enabled", False):
                    judges.append(heuristic_judge.run_heuristic(bgr, roi, cfg=h_cfg))
                if o_cfg.get("enabled", False):
                    judges.append(
                        owlvit_judge.run_owlvit(bgr, roi, cfg={**o_cfg, **roi_cfg})
                    )
                if vlm_on:
                    if vlm_dual:
                        jr = vlm_left if side == "left" else vlm_right
                        if jr is not None:
                            judges.append(jr)
                    else:
                        judges.append(
                            vlm_judge.run_vlm(
                                bgr,
                                roi,
                                side=side,
                                person_bbox=fr.person_bbox,
                                cfg={**v_cfg, **roi_cfg},
                            )
                        )
                if hoi_on:
                    crop = crop_l if side == "left" else crop_r
                    if crop is not None and hoi_frame_stride > 1 and (i % hoi_frame_stride) != 0:
                        setattr(
                            af,
                            side,
                            FusedHandFrame(
                                "unknown",
                                0.0,
                                None,
                                {},
                                reason="hoi_stride_skip",
                            ),
                        )
                        continue
                    if crop is not None:
                        job = _HoiJob(
                            af=af,
                            side=side,
                            bgr=bgr,
                            crop=crop,
                            roi=roi,
                            sharp=sharp,
                            in_pocket=in_pocket,
                        )
                        if hoi_async is not None:
                            hoi_async.append(job)
                        else:
                            hoi_jobs.append(job)
                            if len(hoi_jobs) >= hoi_batch_cap:
                                _flush_hoi_jobs(
                                    hoi_jobs,
                                    hoi_cfg=hoi_cfg,
                                    h_cfg=h_cfg,
                                    fuse_vlm=fuse_vlm,
                                )
                        continue
                fused = fuse_hand_frame(
                    judges,
                    cfg=fuse_vlm,
                    wrist_in_pocket=in_pocket,
                    hand_visible=True,
                    sharpness=sharp,
                )
                setattr(af, side, fused)
            analyzed.append(af)
        if hoi_async is not None:
            hoi_async.finish()
        else:
            _flush_hoi_jobs(hoi_jobs, hoi_cfg=hoi_cfg, h_cfg=h_cfg, fuse_vlm=fuse_vlm)
    finally:
        if prefetch_exec is not None:
            prefetch_exec.shutdown(wait=True)
        frame_reader.close()
    if progress:
        progress(n, n)
    if hoi_on and hoi_frame_stride > 1:
        _apply_hoi_stride_carry_forward(analyzed)
    if hoi_on and bool(temporal_cfg.get("enabled", True)):
        apply_hand_temporal_policy(analyzed, temporal_cfg)
    timeline = SessionAnalysis(clip=clip, frames=analyzed).timeline_dict()
    events = infer_session_events(timeline, cfg=ev_cfg)
    ptrace = []
    if bool(ptrace_cfg.get("enabled", True)):
        ptrace = infer_session_practical_trace(analyzed, ptrace_cfg)
    return SessionAnalysis(
        clip=clip,
        frames=analyzed,
        events=events,
        practical_trace=ptrace,
    )


def export_json(analysis: SessionAnalysis, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "hand_object_summary.json"
    payload = {
        "session_id": analysis.clip.session_id,
        "n_frames": len(analysis.frames),
        "export_fps": analysis.clip.export_fps,
        "timeline": analysis.timeline_dict(),
        "events": [asdict(e) for e in analysis.events],
        "practical_trace": [s.to_dict() for s in analysis.practical_trace],
    }
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path