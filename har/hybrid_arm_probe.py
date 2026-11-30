#!/usr/bin/env python3
"""
Prueba mano al cuerpo (consola / CSV). Para GUI: hybrid_arm_viewer_tk.py

  cd har && .venv/bin/python3 hybrid_arm_probe.py /ruta/clip_buffer.mp4
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FRAMES = ROOT.parent / "har_frames"
for p in (ROOT, FRAMES):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from hybrid_arm_signals import ARM_ES, HandNearConfig, HybridTrack, runs_for_arm


def main() -> None:
    parser = argparse.ArgumentParser(description="Probe mano al cuerpo (pose + ROI, veto marcha)")
    parser.add_argument("video", type=Path, help="clip_buffer.mp4")
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("-o", "--output", type=Path, default=None, help="CSV por frame")
    parser.add_argument("--gait-hard", type=float, default=0.50, help="Veto marcha clara")
    parser.add_argument("--gait-soft", type=float, default=0.30, help="Inicio zona gris")
    parser.add_argument("--axis-tuck", type=float, default=0.28)
    args = parser.parse_args()

    cfg = HandNearConfig(
        axis_tuck=args.axis_tuck,
        gait_hard_veto=args.gait_hard,
        gait_soft_high=args.gait_soft,
    )
    track = HybridTrack.build(args.video, fps=args.fps, near_cfg=cfg)

    if args.output:
        rows = []
        for i, fh in enumerate(track.frames):
            row = {
                "frame": i,
                "t_s": round(i / track.video_fps, 3),
                "gait": round(fh.gait, 4),
                "gait_peak": round(fh.gait_peak, 4),
                "torso_motion": fh.torso_motion,
            }
            for arm in ("left", "right"):
                p = arm[0]
                row[f"{p}_visible"] = int(fh.wrist_visible.get(arm, False))
                row[f"{p}_body"] = int(fh.body[arm])
                row[f"{p}_reason"] = fh.body_reason.get(arm, "")
                ax = fh.axis[arm]
                row[f"{p}_axis"] = round(ax, 3) if np.isfinite(ax) else ""
            rows.append(row)
        with args.output.open("w", newline="", encoding="utf-8") as f:
            wtr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wtr.writeheader()
            wtr.writerows(rows)
        print(f"CSV: {args.output} ({len(rows)} filas)")

    min_dwell = max(2, int(round(0.25 * track.fps)))
    print(f"\n══ Mano al cuerpo {track.video.name}  track={track.track}  frames={track.n_frames} ══\n")
    for arm in ("left", "right"):
        print(f"  Brazo {ARM_ES[arm]}:")
        for a, b in runs_for_arm(track.frames, arm, "body", min_dwell):
            print(f"    CUERPO  f{a}–f{b}  (~{(b - a + 1) / track.video_fps:.2f}s)")


if __name__ == "__main__":
    main()