"""Informe de sincronización pose/JPEG para depuración (stdout)."""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from hybrid_chunk_loader import HybridChunkSession


def _chunk_stats(slots) -> dict[str, dict]:
    by_chunk: dict[str, dict] = {}
    for s in slots:
        c = s.chunk_id
        row = by_chunk.setdefault(
            c,
            {"n": 0, "aligned": 0, "sources": Counter(), "modes": Counter()},
        )
        row["n"] += 1
        if s.jpeg_pose_aligned:
            row["aligned"] += 1
        row["sources"][s.pose_source] += 1
        row["modes"][s.coord_mode] += 1
    return by_chunk


def print_frame_sync_line(
    session: HybridChunkSession,
    display_i: int,
    *,
    fh=None,
) -> None:
    """Una línea por frame (llamar al pulsar 'i' en el visor)."""
    i = max(0, min(display_i, session.n_frames - 1))
    slot = session.slots[i]
    parts = [
        f"[HTB sync] i={i}",
        slot.chunk_id,
        slot.jpg.name,
        f"jpg→f{slot.jpeg_video_index}",
        f"seq{slot.pose_global_index}",
        f"poses_full[{slot.pose_index}]",
        "overlay_OK" if slot.jpeg_pose_aligned else "overlay_BAD",
        f"dense={int(slot.dense_jpeg)} sparse_eq={int(slot.sparse_seq_match)}",
        f"pose={slot.pose_source}",
        f"coord={slot.coord_mode}",
    ]
    if fh is not None:
        for arm in ("left", "right"):
            ax = fh.axis.get(arm)
            ax_s = f"{ax:.3f}" if ax == ax else "nan"
            parts.append(
                f"{arm}:b={int(bool(fh.body.get(arm)))} "
                f"conf={int(bool(fh.body_confirmed.get(arm)))} "
                f"z={fh.body_zone.get(arm)} why={fh.body_reason.get(arm)} "
                f"roi={fh.wrist_in_torso.get(arm)} ax={ax_s} "
                f"mov={fh.torso_motion:.4f}"
            )
    print("  ".join(parts), flush=True)


def print_htb_sync_report(
    session_dir: Path,
    session: HybridChunkSession,
    *,
    max_desfase_examples: int = 12,
) -> None:
    """Resumen al cargar sesión o al generar HAR v3."""
    slots = session.slots
    n = len(slots)
    aligned = sum(1 for s in slots if s.jpeg_pose_aligned)
    sparse_ok = sum(1 for s in slots if s.sparse_seq_match)
    dense_n = sum(1 for s in slots if s.dense_jpeg)
    sources = Counter(s.pose_source for s in slots)
    modes = Counter(s.coord_mode for s in slots)
    has_pb = any(s.pose_source == "playback" for s in slots)
    pb_pct = 100.0 * sources.get("playback", 0) / max(n, 1)
    chunk_only = session.pose_policy == "chunk_only"
    chunk_n = sources.get("chunk_npy", 0)
    if chunk_only:
        pixel_ok = n > 0 and chunk_n >= n * 0.85
        reliable = "SI (poses_full del chunk)" if pixel_ok else "NO — algún slot no usa poses_full"
    else:
        pixel_ok = bool(sources.get("playback", 0)) and aligned >= n * 0.85
        reliable = (
            "SI (mayoria playback+sync)" if pixel_ok else "NO — revisar desfase / chunk_npy"
        )

    sep = "=" * 72
    print(sep, flush=True)
    print("HAR hand-to-body — sync report", flush=True)
    print(f"  session: {session_dir.resolve()}", flush=True)
    print(f"  pose_policy: {session.pose_policy}", flush=True)
    print(
        f"  JPEGs: {n}  timeline_fps: {session.timeline_fps}  "
        f"inference_imgsz: {session.inference_imgsz}",
        flush=True,
    )
    print(
        f"  overlay video-index OK: {aligned}/{n} ({100 * aligned / max(n, 1):.1f}%)",
        flush=True,
    )
    print(
        f"  sparse jpg_f == seq (informativo): {sparse_ok}/{n}  "
        f"dense JPEG chunks: {dense_n}/{n} slots",
        flush=True,
    )
    if dense_n and sparse_ok < n and not chunk_only:
        print(
            "  Nota: en export denso chunk_002+ suele verse f96!=seq85; "
            "no implica desfase visual si pose=playback/merged(video).",
            flush=True,
        )
    print(f"  pose_source: {dict(sources)}", flush=True)
    print(f"  coord_mode:  {dict(modes)}", flush=True)
    print(f"  ROI imagen + esqueleto fiables: {reliable}", flush=True)
    if not chunk_only and not has_pb:
        print(
            "  AVISO: sin playback en ningún slot (falta playback_poses.json?).",
            flush=True,
        )
    elif not chunk_only and pb_pct < 50:
        print(
            f"  AVISO: solo {pb_pct:.0f}% slots usan playback; resto letterbox chunk.",
            flush=True,
        )

    print("  per chunk:", flush=True)
    for cid, row in sorted(_chunk_stats(slots).items()):
        pct = 100.0 * row["aligned"] / max(row["n"], 1)
        src = dict(row["sources"])
        print(
            f"    {cid}: n={row['n']} aligned={pct:.0f}% sources={src}",
            flush=True,
        )

    desfase = [s for s in slots if not s.jpeg_pose_aligned]
    if desfase:
        print(f"  ejemplos DESFASE (max {max_desfase_examples}):", flush=True)
        for s in desfase[:max_desfase_examples]:
            print(
                f"    {s.chunk_id} {s.jpg.name}  jpg→f{s.jpeg_video_index}  "
                f"seq{s.pose_global_index}  poses_full[{s.pose_index}]  "
                f"[{s.pose_source}/{s.coord_mode}]",
                flush=True,
            )
        if len(desfase) > max_desfase_examples:
            print(f"    ... +{len(desfase) - max_desfase_examples} mas", flush=True)

    chunk_npy = [s for s in slots if s.pose_source == "chunk_npy"]
    if chunk_npy:
        print(
            f"  chunk_npy (letterbox en JPEG): {len(chunk_npy)} slots — "
            "esqueleto puede no coincidir con cuerpo",
            flush=True,
        )
    print("  visor: pulsa 'i' en un frame para log de ese instante", flush=True)
    print(sep, flush=True)


def print_htb_sync_report_from_path(session_dir: Path) -> HybridChunkSession:
    """Carga sesión y imprime informe (CLI)."""
    session = HybridChunkSession.build(session_dir)
    print_htb_sync_report(session_dir, session)
    return session


if __name__ == "__main__":
    from hybrid_chunk_loader import resolve_session_root

    if len(sys.argv) < 2:
        print("Uso: python3 hybrid_sync_log.py /ruta/sesion/", file=sys.stderr)
        sys.exit(2)
    root = resolve_session_root(Path(sys.argv[1]).expanduser().resolve())
    print_htb_sync_report_from_path(root)