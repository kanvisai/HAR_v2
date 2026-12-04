#!/usr/bin/env python3
"""Headless HOI-DETR pass over a Kanvis/Triton clip. Offline only; no Triton changes."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.config import load_config
from handobj.io.session_loader import load_session, load_video_clip
from handobj.judges import hoi_detr_judge
from handobj.pipeline import analyze_session, export_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, help="Session dir, Triton clip dir, or mp4")
    parser.add_argument("--config", type=Path, default=None)
    args = parser.parse_args()
    cfg = load_config(args.config)
    judges = cfg.setdefault("judges", {})
    hoi_cfg = judges.setdefault("hoi_detr", {})
    hoi_cfg["enabled"] = True
    judges.setdefault("vlm", {})["enabled"] = False
    judges.setdefault("owlvit", {})["enabled"] = False
    if not hoi_detr_judge.available(hoi_cfg):
        print(
            "HOI-DETR not installed. Set HOI_DETR_ROOT / HOI_DETR_PYTHON "
            "/ HOI_DETR_CHECKPOINT and run tools/setup_hoi_detr.sh",
            file=sys.stderr,
        )
        print(hoi_detr_judge.resolve_paths(hoi_cfg), file=sys.stderr)
        return 2
    path = args.path.expanduser().resolve()
    loader = cfg.get("loader") or {}
    sample = loader.get("video_sample_fps", 6.0)
    if path.is_file() and path.suffix.lower() == ".mp4":
        clip = load_video_clip(path, video_sample_fps=sample)
    else:
        clip = load_session(path, video_sample_fps=sample)
    print(f"frames={len(clip.frames)} session={clip.session_id}", flush=True)
    try:
        analysis = analyze_session(
            clip,
            config=cfg,
            use_hoi_detr=True,
            use_vlm=False,
            use_owlvit=False,
            progress=lambda i, n: print(f"\r{i}/{n}", end="", flush=True),
        )
    finally:
        print()
        hoi_detr_judge.shutdown()
    out = export_json(analysis, clip.session_dir / "outputs_handobj")
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
