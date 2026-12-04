from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from handobj.config import load_config
from handobj.fusion.fuse import FusedHandFrame, fuse_hand_frame
from handobj.geometry.body_zones import wrist_in_pocket
from handobj.geometry.hand_roi import context_crop, hand_roi
from handobj.io.session_loader import FrameItem, SessionClip
from handobj.io.video_frames import VideoFrameReader
from handobj.judges import heuristic_judge, owlvit_judge, vlm_judge
from handobj.quality.sharpness import laplacian_variance
from handobj.events.infer_events import infer_session_events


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


@dataclass
class SessionAnalysis:
    clip: SessionClip
    frames: list[AnalyzedFrame] = field(default_factory=list)
    events: list = field(default_factory=list)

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
            out.append(row)
        return out


def analyze_session(
    clip: SessionClip,
    *,
    config: dict | None = None,
    progress: Callable[[int, int], None] | None = None,
    use_owlvit: bool | None = None,
    use_vlm: bool | None = None,
) -> SessionAnalysis:
    cfg = config or load_config()
    roi_cfg = cfg.get("hand_roi") or {}
    h_cfg = (cfg.get("judges") or {}).get("heuristic") or {}
    o_cfg = (cfg.get("judges") or {}).get("owlvit") or {}
    v_cfg = (cfg.get("judges") or {}).get("vlm") or {}
    if use_owlvit is not None:
        o_cfg = {**o_cfg, "enabled": use_owlvit}
    if use_vlm is not None:
        v_cfg = {**v_cfg, "enabled": use_vlm}
    fuse_cfg = cfg.get("fusion") or {}
    ev_cfg = cfg.get("events") or {}

    analyzed: list[AnalyzedFrame] = []
    n = len(clip.frames)
    frame_reader = VideoFrameReader()
    try:
        for i, fr in enumerate(clip.frames):
            if progress and i % 2 == 0:
                progress(i, n)
            bgr = frame_reader.read(fr.image_path, fr.pose_index)
            if bgr is None:
                analyzed.append(AnalyzedFrame(frame=fr))
                continue
            h_img, w_img = bgr.shape[:2]
            kpts = fr.kpts
            left_pocket = bool(wrist_in_pocket(kpts, "left")) if kpts is not None else False
            right_pocket = bool(wrist_in_pocket(kpts, "right")) if kpts is not None else False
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
            )
            for side, roi in (("left", l_roi), ("right", r_roi)):
                sharp = af.sharp_left if side == "left" else af.sharp_right
                in_pocket = bool(left_pocket if side == "left" else right_pocket)
                if roi is None:
                    setattr(
                        af,
                        side,
                        FusedHandFrame(
                            "unknown",
                            0.0,
                            None,
                            {},
                            reason="hand_not_visible",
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
                if v_cfg.get("enabled", True):
                    judges.append(
                        vlm_judge.run_vlm(
                            bgr,
                            roi,
                            side=side,
                            person_bbox=fr.person_bbox,
                            cfg={**v_cfg, **roi_cfg},
                        )
                    )
                fused = fuse_hand_frame(
                    judges,
                    cfg=fuse_cfg,
                    wrist_in_pocket=in_pocket,
                    hand_visible=True,
                    sharpness=sharp,
                )
                setattr(af, side, fused)
            analyzed.append(af)
    finally:
        frame_reader.close()
    if progress:
        progress(n, n)
    timeline = SessionAnalysis(clip=clip, frames=analyzed).timeline_dict()
    events = infer_session_events(timeline, cfg=ev_cfg)
    return SessionAnalysis(clip=clip, frames=analyzed, events=events)


def export_json(analysis: SessionAnalysis, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "hand_object_summary.json"
    payload = {
        "session_id": analysis.clip.session_id,
        "n_frames": len(analysis.frames),
        "export_fps": analysis.clip.export_fps,
        "timeline": analysis.timeline_dict(),
        "events": [asdict(e) for e in analysis.events],
    }
    path.write_text(
        json.dumps(_json_safe(payload), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path