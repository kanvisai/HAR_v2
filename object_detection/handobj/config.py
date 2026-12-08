from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

_DEFAULT: dict = {
    "loader": {"export_fps": 6.0, "video_sample_fps": 6.0},
    "pose_infer": {
        "enabled": True,
        "imgsz": 640,
        "device": 0,
        "model_pt": "",
        "model_engine": "",
        "engine_auto_path": "",
        "cache_dir": "",
        "max_persons_per_frame": 1,
    },
    "hand_roi": {
        "min_wrist_conf": 0.35,
        "min_elbow_conf": 0.35,
        "palm_offset": 0.35,
        "roi_scale": 2.5,
        "roi_scale_fallback": 0.18,
        "roi_min_px": 48,
        "roi_max_px": 220,
        "upscale": 3,
    },
    "judges": {
        "heuristic": {"enabled": True, "holding_edge_thresh": 0.042},
        "owlvit": {
            "enabled": False,
            "model_id": "google/owlv2-base-patch16-ensemble",
            "score_thresh": 0.12,
        },
        "vlm": {
            "enabled": False,
            "dual_hands": True,
            "patch_px": 160,
            "palm_offset": 0.22,
            "temporal_frames": 3,
            "model_id": "Qwen/Qwen2.5-VL-7B-Instruct",
            "min_confidence": 0.55,
            "require_bbox_for_holding": False,
        },
        "hoi_detr": {
            "enabled": True,
            "score_thr": 0.3,
            "crop_px": 768,
            "min_side_px": 256,
            "forearm_scale": 2.5,
            "palm_offset_frac": 0.20,
            "wrist_hold_frames": 0,
            "require_elbow": True,
            "reject_torso_occlusion": True,
            "torso_inset": 0.08,
            "min_wrist_conf": 0.55,
            "min_elbow_conf": 0.50,
            "associate_radius_frac": 0.375,
            "max_hand_box_px": 110,
            "max_obj_box_px": 220,
        },
    },
    "fusion": {
        "strict": True,
        "zero_shot_judge": "hoi_detr",
        "holding_min_score": 0.45,
        "empty_min_score": 0.50,
        "require_bbox_for_holding": True,
        "min_sharpness": 25.0,
    },
    "temporal": {
        "enabled": True,
        "hold_confirm_frames": 2,
        "hold_release_frames": 2,
        "empty_confirm_frames": 2,
    },
    "practical_trace": {
        "enabled": True,
        "hold_confirm_seconds": 2,
        "release_seconds": 2,
    },
    "events": {
        "n_miss_frames": 3,
        "n_after_frames": 6,
        "loss_zone_window_frames": 3,
        "empty_confirm_after_loss": 2,
        # 1 s @ 12 fps
        "object_track_merge_gap_frames": 12,
    },
}


def load_config(path: Path | None = None) -> dict:
    p = path or DEFAULT_CONFIG
    if not p.is_file():
        return dict(_DEFAULT)
    text = p.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        pass
    try:
        import json

        return json.loads(text)
    except json.JSONDecodeError:
        try:
            import yaml

            return yaml.safe_load(text)
        except ImportError:
            return dict(_DEFAULT)