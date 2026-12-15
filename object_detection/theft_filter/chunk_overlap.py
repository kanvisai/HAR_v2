"""Solape entre chunks Kanvis (meta en MinIO, sin JPEG). Para lab / visor Tk."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from service.store import ObjectStore


@dataclass
class ChunkTimeIndex:
    chunk_id: str
    export_fps: float
    frames: list[dict[str, Any]] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    times_s: list[float] = field(default_factory=list)
    t_start: float = 0.0
    t_end: float = 0.0

    @property
    def duration_s(self) -> float:
        return max(0.0, self.t_end - self.t_start)


@dataclass
class OverlapPair:
    chunk_id: str
    next_chunk_id: str
    overlap_s: float
    shared_jpeg_count: int
    shared_jpegs: list[str]
    tail_frames_in_next: int
    overlap_t_start: float | None
    overlap_t_end: float | None


def _read_json_bytes(raw: bytes) -> Any:
    return json.loads(raw.decode("utf-8"))


def fetch_chunk_time_index(
    store: ObjectStore,
    *,
    bucket: str,
    session_prefix: str,
    chunk_id: str,
) -> ChunkTimeIndex | None:
    """Solo frames_meta.json; no descarga frames/."""
    from handobj.io.chunk_resolve import minio_storage_chunk_prefix

    prefix = session_prefix.strip("/")
    storage = minio_storage_chunk_prefix(
        prefix, chunk_id, store=store, bucket=bucket
    )
    meta_key = f"{prefix}/{storage}/frames_meta.json"
    if not store.exists(bucket, meta_key):
        return None
    raw = _read_json_bytes(store.get(bucket, meta_key))
    export_fps = 3.0
    entries: list[dict[str, Any]]
    if isinstance(raw, list):
        entries = raw
    elif isinstance(raw, dict):
        export_fps = float(raw.get("export_fps") or raw.get("process_fps") or 3.0)
        entries = list(raw.get("frames") or [])
    else:
        return None

    files: list[str] = []
    times: list[float] = []
    for entry in sorted(entries, key=lambda e: int(e.get("order", 0))):
        fname = entry.get("file")
        if not fname:
            continue
        files.append(str(fname))
        clip_t = entry.get("clip_time_seconds")
        if clip_t is not None:
            times.append(float(clip_t))
        else:
            order = int(entry.get("order", 0))
            times.append(order / max(export_fps, 1e-6))

    if not files:
        return None
    t0, t1 = min(times), max(times)
    slot = 1.0 / max(export_fps, 1e-6)
    return ChunkTimeIndex(
        chunk_id=chunk_id,
        export_fps=export_fps,
        frames=entries,
        files=files,
        times_s=times,
        t_start=t0,
        t_end=t1 + slot,
    )


def compute_overlap_pair(a: ChunkTimeIndex, b: ChunkTimeIndex) -> OverlapPair:
    shared = sorted(set(a.files) & set(b.files))
    t_start = max(a.t_start, b.t_start)
    t_end = min(a.t_end, b.t_end)
    overlap_s = max(0.0, t_end - t_start)
    if shared and overlap_s <= 0.0:
        overlap_s = len(shared) / max(a.export_fps, b.export_fps, 1e-6)
    tail_in_next = sum(1 for t in a.times_s if b.t_start - 1e-6 <= t <= b.t_end + 1e-6)
    return OverlapPair(
        chunk_id=a.chunk_id,
        next_chunk_id=b.chunk_id,
        overlap_s=round(overlap_s, 3),
        shared_jpeg_count=len(shared),
        shared_jpegs=shared[:8],
        tail_frames_in_next=tail_in_next,
        overlap_t_start=t_start if overlap_s > 0 else None,
        overlap_t_end=t_end if overlap_s > 0 else None,
    )


def session_overlap_pairs(
    store: ObjectStore,
    *,
    bucket: str,
    session_prefix: str,
    chunk_ids: list[str],
) -> list[OverlapPair]:
    indices: dict[str, ChunkTimeIndex] = {}
    for cid in chunk_ids:
        idx = fetch_chunk_time_index(
            store, bucket=bucket, session_prefix=session_prefix, chunk_id=cid
        )
        if idx is not None:
            indices[cid] = idx
    pairs: list[OverlapPair] = []
    for i, cid in enumerate(chunk_ids):
        nxt = chunk_ids[i + 1] if i + 1 < len(chunk_ids) else ""
        if nxt and nxt in indices and cid in indices:
            pairs.append(compute_overlap_pair(indices[cid], indices[nxt]))
    return pairs


def _chunk_result_verdict(res: Any) -> str:
    if res is None:
        return ""
    if hasattr(res, "verdict"):
        return str(res.verdict or "")
    if isinstance(res, dict):
        return str(res.get("verdict") or "")
    return ""


def _chunk_result_body(res: Any) -> dict[str, Any] | None:
    if res is None:
        return None
    if hasattr(res, "filter_body"):
        body = res.filter_body
        return body if isinstance(body, dict) else None
    if isinstance(res, dict):
        fb = res.get("filter_body")
        return fb if isinstance(fb, dict) else res
    return None


def _release_time_s(body: dict[str, Any] | None) -> float | None:
    if not body:
        return None
    ev = body.get("event")
    if isinstance(ev, dict) and ev.get("release_time_s") is not None:
        try:
            return float(ev["release_time_s"])
        except (TypeError, ValueError):
            pass
    alarm = body.get("alarm_window") or {}
    try:
        return float(alarm.get("end_s"))
    except (TypeError, ValueError):
        return None


@dataclass
class OverlapDedupeNote:
    chunk_a: str
    chunk_b: str
    overlap_s: float
    verdict_a: str
    verdict_b: str
    same_physical_event: bool
    note: str


def dedupe_adjacent_thefts(
    results: dict[str, Any],
    pairs: list[OverlapPair],
    *,
    min_release_gap_s: float = 1.0,
) -> list[OverlapDedupeNote]:
    """C3: dos tentative_theft en solape → un solo evento físico."""
    notes: list[OverlapDedupeNote] = []
    for p in pairs:
        ra = results.get(p.chunk_id)
        rb = results.get(p.next_chunk_id)
        va = _chunk_result_verdict(ra)
        vb = _chunk_result_verdict(rb)
        gap_thr = max(p.overlap_s, min_release_gap_s)
        ta = _release_time_s(_chunk_result_body(ra))
        tb = _release_time_s(_chunk_result_body(rb))
        same = False
        note = ""
        if va == "tentative_theft" and vb == "tentative_theft":
            if ta is not None and tb is not None and abs(ta - tb) <= gap_thr:
                same = True
                note = f"Mismo evento probable (Δt={abs(ta - tb):.2f}s ≤ {gap_thr:.2f}s)"
            elif p.shared_jpeg_count > 0:
                same = True
                note = f"Dos robos en solape {p.overlap_s}s · {p.shared_jpeg_count} JPEG duplicados"
        elif va == "tentative_theft" or vb == "tentative_theft":
            note = "Un solo chunk marca robo en el par"
        else:
            note = "Sin doble robo en el par"
        notes.append(
            OverlapDedupeNote(
                chunk_a=p.chunk_id,
                chunk_b=p.next_chunk_id,
                overlap_s=p.overlap_s,
                verdict_a=va or "—",
                verdict_b=vb or "—",
                same_physical_event=same,
                note=note,
            )
        )
    return notes


def format_overlap_pair(p: OverlapPair) -> str:
    extra = ""
    if p.shared_jpeg_count:
        extra = f", {p.shared_jpeg_count} JPEG iguales"
    return (
        f"{p.chunk_id}→{p.next_chunk_id}: solape ~{p.overlap_s}s"
        f"{extra}, {p.tail_frames_in_next} frames de A caen en B"
    )


def format_dedupe_note(n: OverlapDedupeNote) -> str:
    flag = " [DEDUP]" if n.same_physical_event else ""
    return (
        f"{n.chunk_a}/{n.chunk_b}: {n.verdict_a} | {n.verdict_b}{flag} — {n.note}"
    )


def select_overlap_playback(
    times_a: list[float],
    times_b: list[float],
    *,
    t_start: float | None,
    t_end: float | None,
    tail_count: int,
    export_fps: float,
) -> list[tuple[int, int]]:
    """Índices (lado, posición) del solape, en orden de tiempo.

    Lado 0 es el chunk A y lado 1 el B. Si dos frames caen en el mismo
    instante se queda el de B.
    """

    def _in_window(times: list[float]) -> list[int]:
        if t_start is None or t_end is None or t_end <= t_start:
            return []
        return [
            i
            for i, t in enumerate(times)
            if t_start - 1e-3 <= t <= t_end + 1e-3
        ]

    ia = _in_window(times_a)
    ib = _in_window(times_b)
    if not ia and not ib:
        n = max(int(tail_count), 1)
        ia = list(range(max(0, len(times_a) - n), len(times_a)))
        ib = list(range(min(n, len(times_b))))
    seq = [(0, i, times_a[i]) for i in ia] + [(1, i, times_b[i]) for i in ib]
    seq.sort(key=lambda item: (item[2], item[0]))
    slot = 0.45 / max(float(export_fps), 1e-6)
    kept: list[tuple[int, int, float]] = []
    for side, idx, t in seq:
        if kept and abs(t - kept[-1][2]) <= slot:
            if side == 1 and kept[-1][0] == 0:
                kept[-1] = (side, idx, t)
            continue
        kept.append((side, idx, t))
    return [(side, idx) for side, idx, _t in kept]


def overlap_row_id(pair: OverlapPair) -> str:
    return f"olap:{pair.chunk_id}:{pair.next_chunk_id}"


def parse_overlap_row_id(iid: str) -> tuple[str, str] | None:
    if not iid.startswith("olap:"):
        return None
    parts = iid.split(":", 2)
    if len(parts) != 3:
        return None
    return parts[1], parts[2]


def _event_in_overlap(
    body: dict[str, Any] | None, pair: OverlapPair
) -> bool:
    if body is None or pair.overlap_t_start is None or pair.overlap_t_end is None:
        return False
    rel = _release_time_s(body)
    if rel is None:
        return False
    return pair.overlap_t_start - 1e-6 <= rel <= pair.overlap_t_end + 1e-6


def overlap_tree_columns(
    pair: OverlapPair,
    results: dict[str, Any],
) -> tuple[str, str, str, str, str, str]:
    """
    Fila del Treeview: (id, verdict, reason, olap, har, wall_s).
    Agrega veredictos de los dos chunks en la ventana de solape.
    """
    ra = results.get(pair.chunk_id)
    rb = results.get(pair.next_chunk_id)
    va = _chunk_result_verdict(ra) or "—"
    vb = _chunk_result_verdict(rb) or "—"
    ba = _chunk_result_body(ra)
    bb = _chunk_result_body(rb)
    notes = dedupe_adjacent_thefts(results, [pair])
    note = notes[0] if notes else None

    label = f"⇄{pair.chunk_id[-3:]}|{pair.next_chunk_id[-3:]}"
    olap = f"{pair.overlap_s}s"
    wall = ""

    theft_a = va == "tentative_theft"
    theft_b = vb == "tentative_theft"
    in_ov = _event_in_overlap(ba, pair) or _event_in_overlap(bb, pair)

    if theft_a and theft_b:
        verdict = "robo×2_dedup" if (note and note.same_physical_event) else "robo×2"
        reason = (note.note if note else "dos tentative_theft")[:42]
    elif theft_a or theft_b:
        verdict = "robo×1"
        who = pair.chunk_id if theft_a else pair.next_chunk_id
        reason = f"robó {who[-7:]}"[:42]
    elif in_ov:
        verdict = "evento_en_solape"
        reason = "release_time cae en ventana solape"[:42]
    elif va != "—" or vb != "—":
        verdict = "sin_robo"
        reason = f"{va[:12]} | {vb[:12]}"[:42]
    else:
        verdict = "—"
        reason = f"{pair.shared_jpeg_count} jpeg dup" if pair.shared_jpeg_count else "sin filtro aún"

    har = "!"
    if not (theft_a or theft_b or in_ov):
        har = "—"

    return label, verdict, reason, olap, har, wall


def overlap_summary_json(
    pair: OverlapPair,
    results: dict[str, Any],
) -> dict[str, Any]:
    """JSON corto para el panel al seleccionar una fila de solape."""
    from theft_filter.json_output import viewer_json_digest

    ra = results.get(pair.chunk_id)
    rb = results.get(pair.next_chunk_id)
    notes = dedupe_adjacent_thefts(results, [pair])
    note = notes[0] if notes else None
    return {
        "tipo": "solape_chunks",
        "chunk_a": pair.chunk_id,
        "chunk_b": pair.next_chunk_id,
        "overlap_s": pair.overlap_s,
        "shared_jpeg_count": pair.shared_jpeg_count,
        "overlap_t_start": pair.overlap_t_start,
        "overlap_t_end": pair.overlap_t_end,
        "chunk_a_filter": viewer_json_digest(_chunk_result_body(ra)),
        "chunk_b_filter": viewer_json_digest(_chunk_result_body(rb)),
        "dedupe": {
            "same_physical_event": note.same_physical_event if note else None,
            "note": note.note if note else "",
        },
    }