"""
HAR v3 — mano en el cuerpo (resumen JSON para C3).

Un objeto por chunk, mínimo ruido:
  {"har_v3": "none"}
  {"har_v3": [{"hand": "right", "where": "chest", "duration_s": 1.2, "from_s": 2.0, "to_s": 3.2}]}

Uso CLI:
  .venv/bin/python3 har_v3_report.py /ruta/chunk_001
  .venv/bin/python3 har_v3_report.py /ruta/sesion/   # imprime un JSON por línea por chunk
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from hybrid_arm_signals import (
    BODY_CONFIRM_DWELL_S,
    HybridTrack,
    confirmed_body_spans,
    hand_near_config_from_env,
)

ARM_EN = {"left": "left", "right": "right"}

ZONE_EN: dict[str, str] = {
    "pocket_l": "left_pocket",
    "pocket_r": "right_pocket",
    "pecho": "chest",
    "vientre": "abdomen",
    "torso": "torso",
    "pierna": "leg",
    "—": "unknown",
}


def zone_label_en(code: str) -> str:
    return ZONE_EN.get(code, code.replace("—", "unknown"))
from hybrid_chunk_loader import HybridChunkSession, discover_chunk_dirs
from hybrid_sync_log import print_htb_sync_report


def _events_from_spans(
    spans: list[tuple[str, int, int, str, float]],
    fps: float,
    *,
    time_offset_s: float = 0.0,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for arm, a, b, zone, dur in spans:
        t0 = time_offset_s + a / max(fps, 1e-6)
        t1 = time_offset_s + (b + 1) / max(fps, 1e-6)
        events.append(
            {
                "hand": ARM_EN[arm],
                "where": zone_label_en(zone),
                "duration_s": round(float(dur), 2),
                "from_s": round(t0, 2),
                "to_s": round(t1, 2),
            }
        )
    return events


def har_v3_payload(events: list[dict[str, Any]]) -> dict[str, Any]:
    if not events:
        return {"har_v3": "none"}
    return {"har_v3": events}


def har_v3_from_track(track: HybridTrack) -> dict[str, Any]:
    spans = confirmed_body_spans(
        track.frames, track.fps, dwell_s=BODY_CONFIRM_DWELL_S
    )
    return har_v3_payload(_events_from_spans(spans, track.fps))


def har_v3_from_chunk_session(
    session: HybridChunkSession,
    chunk_id: str,
) -> dict[str, Any]:
    indices = [i for i, s in enumerate(session.slots) if s.chunk_id == chunk_id]
    if not indices:
        return {"chunk_id": chunk_id, "har_v3": "none"}
    frames = [session.frames[i] for i in indices]
    t0 = indices[0] / session.timeline_fps
    spans = confirmed_body_spans(
        frames, session.timeline_fps, dwell_s=BODY_CONFIRM_DWELL_S
    )
    events = _events_from_spans(
        spans, session.timeline_fps, time_offset_s=t0
    )
    return {"chunk_id": chunk_id, **har_v3_payload(events)}


def har_v3_session_reports(session_dir: Path) -> list[dict[str, Any]]:
    """Un dict por chunk_00X."""
    session = HybridChunkSession.build(
        session_dir, pose_policy="chunk_only"
    )
    chunk_ids = sorted({s.chunk_id for s in session.slots}, key=lambda x: x)
    return [har_v3_from_chunk_session(session, cid) for cid in chunk_ids]


def har_v3_chunk_report(chunk_dir: Path) -> dict[str, Any]:
    """
    Entrada C3: ruta a ``chunk_001/`` (o sesión con un solo chunk).
    """
    chunk_dir = chunk_dir.expanduser().resolve()
    if chunk_dir.name.startswith("chunk_"):
        session_dir = chunk_dir.parent
        session = HybridChunkSession.build(
            session_dir,
            pose_policy="chunk_only",
            only_chunk_id=chunk_dir.name,
            near_cfg=hand_near_config_from_env(),
        )
        print_htb_sync_report(session_dir, session)
        return har_v3_from_chunk_session(session, chunk_dir.name)
    if discover_chunk_dirs(chunk_dir):
        session = HybridChunkSession.build(
            chunk_dir,
            pose_policy="chunk_only",
            near_cfg=hand_near_config_from_env(),
        )
        print_htb_sync_report(chunk_dir, session)
        reports = [
            har_v3_from_chunk_session(session, cid)
            for cid in sorted({s.chunk_id for s in session.slots})
        ]
        if len(reports) == 1:
            return reports[0]
        return {"session": chunk_dir.name, "chunks": reports}
    raise FileNotFoundError(f"No es chunk_* ni sesión con chunks: {chunk_dir}")


def format_har_v3_reports(
    *,
    session: HybridChunkSession | None = None,
    track: HybridTrack | None = None,
) -> str:
    """JSON legible para el visor."""
    if session is not None:
        data = [
            har_v3_from_chunk_session(session, cid)
            for cid in sorted({s.chunk_id for s in session.slots})
        ]
        return json.dumps(data, ensure_ascii=False, indent=2)
    if track is not None:
        return json.dumps(
            {"clip": har_v3_from_track(track)},
            ensure_ascii=False,
            indent=2,
        )
    return json.dumps({"har_v3": "none"}, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="HAR v3 JSON por chunk (mano al cuerpo)")
    parser.add_argument(
        "path",
        type=Path,
        help="Carpeta chunk_00X o sesión (merged.npy + chunks)",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Escribir JSON a archivo (solo si un chunk o un objeto)",
    )
    args = parser.parse_args()
    out = har_v3_chunk_report(args.path)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.output:
        args.output.write_text(text + "\n", encoding="utf-8")
        print(args.output)
    else:
        print(text)


if __name__ == "__main__":
    main()