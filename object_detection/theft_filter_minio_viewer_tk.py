#!/usr/bin/env python3
"""
Replayer / lab: sesión en MinIO → HAR v3 + filtro HOI-DETR por chunk (vía gRPC kanvis-harhoi).

  cd object_detection
  # Sin dependencias en el host (recomendado):
  ./run_theft_viewer_docker.sh          # requiere ./service/deploy.sh up + DISPLAY (VNC)
  # o: cd service && ./deploy.sh theft-viewer-client [--build]

  # Dev en host:
  pip install grpcio minio pillow opencv-python-headless
  python3 theft_filter_minio_viewer_tk.py

Túnel desde portátil: ssh -L 55551:127.0.0.1:55551 angel@wudalkot -p 65322
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import tkinter as tk
from dataclasses import dataclass
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import grpc
import numpy as np
from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from handobj.io.session_loader import load_session  # noqa: E402
from theft_filter.chunk_overlap import (  # noqa: E402
    OverlapPair,
    dedupe_adjacent_thefts,
    format_dedupe_note,
    format_overlap_pair,
    overlap_row_id,
    overlap_summary_json,
    overlap_tree_columns,
    parse_overlap_row_id,
    select_overlap_playback,
    session_overlap_pairs,
)
from theft_filter.json_output import viewer_json_digest  # noqa: E402
from handobj.io.chunk_resolve import (  # noqa: E402
    chunk_ids_from_object_keys,
    is_span_chunk_id,
    minio_storage_chunk_prefix,
    read_materialized_source_marker,
    sequence_chunk_ids,
    span_chunk_id,
)
from handobj.io.video_frames import VideoFrameReader  # noqa: E402
from handobj.viz.lab_replay import _har_active, draw_lab_replay_frame  # noqa: E402
from handobj.viz.overlay import OverlayDrawOptions  # noqa: E402
from service import kanvis_hand_pb2 as pb  # noqa: E402
from service import kanvis_hand_pb2_grpc as pb_grpc  # noqa: E402
from service.materialize import materialize_chunks, rpc_session_ref  # noqa: E402
from service.store_from_env import store_from_env  # noqa: E402
from service.session_resolve import resolve_session_prefix  # noqa: E402

_ENV_FILE = ROOT / "service" / ".env"


def _load_service_env() -> None:
    if not _ENV_FILE.is_file():
        return
    for line in _ENV_FILE.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _list_chunk_ids(store, bucket: str, session_prefix: str) -> list[str]:
    keys = store.list_prefix(bucket, session_prefix)
    return chunk_ids_from_object_keys(keys, session_prefix)


@dataclass
class ChunkResult:
    chunk_id: str
    har_exit: int = -1
    filter_exit: int = -1
    verdict: str = ""
    reason: str = ""
    final: bool | None = None
    wall_s: float | None = None
    hoi_infer_s: float | None = None
    har_approach: bool | None = None
    har_body: dict | None = None
    filter_body: dict | None = None
    error: str = ""
    overlap_next: OverlapPair | None = None


def _grpc_target(host: str, port: int) -> str:
    return f"{host.strip()}:{int(port)}"


def _run_har_filter(
    stub: pb_grpc.HandInferenceStub,
    *,
    bucket: str,
    session_prefix: str,
    chunk_id: str,
    next_chunk_status: str,
    next_chunk_id: str = "",
) -> ChunkResult:
    out = ChunkResult(chunk_id=chunk_id)
    try:
        har = stub.RunHarV3(
            pb.ChunkRequest(
                bucket=bucket,
                session_prefix=session_prefix,
                chunk_id=chunk_id,
            ),
            timeout=120,
        )
        out.har_exit = har.exit_code
        out.har_body = json.loads(har.json) if har.json else {}
        if har.exit_code != 0:
            out.error = f"HAR exit {har.exit_code}"
            return out
        flt_req = pb.TheftFilterRequest(
            bucket=bucket,
            session_prefix=session_prefix,
            chunk_id=chunk_id,
            har_json=har.json,
            next_chunk_status=next_chunk_status,
            lab_overlay=True,
            json_detail="minimal",
        )
        if next_chunk_id:
            flt_req.next_chunk_id = next_chunk_id
        flt = stub.RunTheftFilter(flt_req, timeout=600)
        out.filter_exit = flt.exit_code
        body = json.loads(flt.json) if flt.json else {}
        out.filter_body = body
        out.verdict = str(body.get("verdict") or "")
        out.reason = str(body.get("reason") or "")
        out.final = body.get("final")
        timing = body.get("timing") or {}
        out.wall_s = timing.get("wall_s")
        out.hoi_infer_s = timing.get("hoi_infer_s")
        har_v3 = body.get("har_v3") or {}
        out.har_approach = bool(har_v3.get("body_approach"))
        if flt.exit_code != 0:
            err = body.get("error") or {}
            out.error = str(err.get("message") or f"filter exit {flt.exit_code}")[:200]
    except grpc.RpcError as exc:
        out.error = f"gRPC {exc.code().name}: {exc.details()}"[:240]
    except Exception as exc:
        out.error = str(exc)[:240]
    return out


def _har_v3_summary(filter_body: dict | None, har_body: dict | None) -> str:
    har = (filter_body or {}).get("har_v3") if filter_body else None
    if not isinstance(har, dict):
        har = {}
    approach = har.get("body_approach")
    events = list(har.get("approach_events") or [])
    if not events and isinstance(har_body, dict):
        raw = har_body.get("har_v3")
        if isinstance(raw, list):
            events = raw
    lines: list[str] = []
    if approach is True:
        lines.append("HAR v3 · mano al cuerpo (hand-to-body): SÍ")
    elif approach is False:
        lines.append("HAR v3 · mano al cuerpo: no")
    else:
        lines.append("HAR v3 · mano al cuerpo: — (no evaluado)")
    for ev in events:
        if not isinstance(ev, dict):
            continue
        hand = ev.get("hand", "?")
        t0 = ev.get("start_s", ev.get("from_s"))
        t1 = ev.get("end_s", ev.get("to_s"))
        where = ev.get("where", "body")
        try:
            seg = f"{float(t0):.2f}–{float(t1):.2f} s"
        except (TypeError, ValueError):
            seg = "?"
        lines.append(f"  · {hand}: {seg} ({where})")
    return "\n".join(lines)


def _hands_summary(body: dict | None) -> str:
    if not body:
        return ""
    lines = []
    for side in ("left", "right"):
        h = (body.get("hands") or {}).get(side) or {}
        lines.append(
            f"{side}: {h.get('outcome', '—')} ({h.get('reason', '')})"
        )
    return "\n".join(lines)


def _har_tree_cell(res: ChunkResult) -> str:
    if res.har_approach is True:
        return "body"
    if res.har_approach is False:
        return "no"
    return "—"


def _chunk_playback_times(
    fr,
    frames: list,
    *,
    export_fps: float,
) -> tuple[float, float, float]:
    """Segundos dentro del chunk, sesión absoluta, duración estimada del chunk."""
    if not frames:
        return 0.0, fr.ts_ms / 1000.0, 0.0
    t0_ms = frames[0].ts_ms
    t_sess = fr.ts_ms / 1000.0
    t_chunk = max(0.0, (fr.ts_ms - t0_ms) / 1000.0)
    slot = 1.0 / max(export_fps, 1e-6)
    dur = max(slot, (frames[-1].ts_ms - t0_ms) / 1000.0 + slot)
    return t_chunk, t_sess, dur


class TheftFilterMinioViewer:
    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        master.title("Kanvis — HAR v3 + filtro HOI (MinIO → gRPC)")
        master.geometry("1360x880")
        master.minsize(1024, 640)
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._session_prefix = ""
        self._chunks: list[str] = []
        self._results: dict[str, ChunkResult] = {}
        self._overlap_by_chunk: dict[str, OverlapPair] = {}
        self._overlap_pairs: list[OverlapPair] = []
        self._overlap_dedupe_lines: list[str] = []
        self._chunk_minio_source: dict[str, str] = {}
        self._mat_root: Path | None = None
        self._clip_frames: dict[str, list] = {}
        self._clip_export_fps: dict[str, float] = {}
        self._overlap_rows: dict[str, list] = {}
        self._overlap_src: dict[str, list[str]] = {}
        self._frame_reader = VideoFrameReader()
        self._video_chunk = ""
        self._video_index = 0
        self._video_playing = False
        self._video_after: str | None = None
        self._photo: ImageTk.PhotoImage | None = None
        self.var_show_pose = tk.BooleanVar(value=True)
        self.var_show_hoi = tk.BooleanVar(value=True)
        self.var_show_har = tk.BooleanVar(value=True)
        self._overlay_hint_shown = False
        self._mat_worker: threading.Thread | None = None

        self.var_session = tk.StringVar(
            value=os.environ.get(
                "KANVIS_VIEWER_SESSION",
                "f816bee88ac84ca5ac44701a280c43a2",
            )
        )
        self.var_bucket = tk.StringVar(
            value=os.environ.get("KANVIS_MINIO_BUCKET", "kanvis-chunks")
        )
        in_docker = Path("/.dockerenv").is_file()
        # Mismo contenedor kanvis-harhoi: 50051. Imagen viewer + --network host: KANVIS_HAND_PORT=55551.
        env_port = (
            os.environ.get("KANVIS_HAND_PORT")
            or os.environ.get("KANVIS_HARHOI_PORT")
        )
        if env_port:
            default_port = str(env_port)
        elif in_docker:
            default_port = "50051"
        else:
            default_port = "55551"
        self.var_grpc_host = tk.StringVar(
            value=os.environ.get("KANVIS_HAND_HOST", "127.0.0.1")
        )
        self.var_grpc_port = tk.StringVar(value=str(default_port))
        self.status_var = tk.StringVar(
            value="Listar = solo nombres en MinIO. Filtro = gRPC (HAR+HOI en el servidor). "
            "Vídeo = JPEGs aparte, botón «Cargar vídeo»."
        )

        self._build_ui()
        master.bind("<space>", lambda _e: self._toggle_video_play())
        master.bind("<Left>", lambda _e: self._video_step(-1))
        master.bind("<Right>", lambda _e: self._video_step(1))

    def _build_ui(self) -> None:
        top = ttk.Frame(self.master, padding=8)
        top.pack(fill=tk.X)
        ttk.Label(top, text="Sesión (id o prefijo MinIO):").grid(row=0, column=0, sticky="w")
        ttk.Entry(top, textvariable=self.var_session, width=72).grid(
            row=0, column=1, columnspan=4, sticky="ew", padx=4
        )
        ttk.Label(top, text="Bucket:").grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(top, textvariable=self.var_bucket, width=18).grid(row=1, column=1, sticky="w")
        ttk.Label(top, text="gRPC host:").grid(row=1, column=2, sticky="e", padx=(12, 4))
        ttk.Entry(top, textvariable=self.var_grpc_host, width=16).grid(row=1, column=3, sticky="w")
        ttk.Label(top, text="puerto:").grid(row=1, column=4, sticky="e", padx=4)
        ttk.Entry(top, textvariable=self.var_grpc_port, width=6).grid(row=1, column=5, sticky="w")
        top.columnconfigure(1, weight=1)

        split = ttk.Panedwindow(self.master, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        left = ttk.Frame(split, padding=4)
        split.add(left, weight=1)

        pipe = ttk.LabelFrame(left, text="Pipeline (sin descargar vídeo)", padding=6)
        pipe.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(
            pipe,
            text="① Listar chunks en MinIO",
            command=self.load_session,
        ).pack(fill=tk.X, pady=2)
        ttk.Button(
            pipe,
            text="② HAR + HOI — TODOS (incl. lookahead solape → chunk N+1)",
            command=self.run_all,
        ).pack(fill=tk.X, pady=2)
        ttk.Button(
            pipe,
            text="② HAR + HOI — chunk seleccionado",
            command=self.run_selected,
        ).pack(fill=tk.X, pady=2)
        ttk.Button(
            pipe,
            text="③ Calcular solapes (frames_meta MinIO, local)",
            command=self.refresh_overlap_meta,
        ).pack(fill=tk.X, pady=2)
        ttk.Button(pipe, text="Detener filtro", command=self.stop_run).pack(fill=tk.X, pady=2)

        self.var_pose_src = tk.StringVar(
            value="Poses MinIO: (pulsa ① Listar para ver origen por chunk)"
        )
        ttk.Label(
            left,
            textvariable=self.var_pose_src,
            wraplength=420,
            font=("DejaVu Sans", 9, "bold"),
        ).pack(fill=tk.X, pady=(4, 2))

        ttk.Label(left, text="Veredictos", font=("", 10, "bold")).pack(anchor="w")
        cols = ("chunk", "src", "verdict", "reason", "olap", "har", "wall_s")
        self._tree_cols = cols
        tree_wrap = ttk.Frame(left)
        tree_wrap.pack(fill=tk.X, pady=(2, 6))
        self.tree = ttk.Treeview(
            tree_wrap, columns=cols, show="headings", height=11, selectmode="browse"
        )
        self.tree.tag_configure("overlap", foreground="#ffb347")
        self.tree.tag_configure("overlap_theft", foreground="#ff6b6b")
        self.tree.tag_configure("chunk_fixed", foreground="#7cfc7c")
        self.tree.tag_configure(
            "tentative_theft",
            foreground="#ff6b6b",
            background="#2a1518",
        )
        widths = {
            "chunk": 72,
            "src": 44,
            "verdict": 92,
            "reason": 96,
            "olap": 48,
            "har": 36,
            "wall_s": 40,
        }
        headings = {
            "chunk": "fila",
            "src": "datos",
            "verdict": "verdict",
            "reason": "reason",
            "olap": "solape",
            "har": "HAR",
            "wall_s": "wall_s",
        }
        for c in cols:
            self.tree.heading(c, text=headings.get(c, c))
            self.tree.column(c, width=widths.get(c, 72), stretch=c == "reason")
        tree_scroll = ttk.Scrollbar(tree_wrap, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=tree_scroll.set)
        self.tree.pack(side=tk.LEFT, fill=tk.X, expand=True)
        tree_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        summary_hdr = ttk.Frame(left)
        summary_hdr.pack(fill=tk.X, anchor="w")
        ttk.Label(summary_hdr, text="Resumen HAR + manos").pack(side=tk.LEFT)
        ttk.Button(
            summary_hdr,
            text="Copiar todo al portapapeles",
            command=self._copy_summary_to_clipboard,
        ).pack(side=tk.RIGHT, padx=(8, 0))
        self.summary_txt = tk.Text(
            left,
            height=6,
            wrap=tk.WORD,
            bg="#12141a",
            fg="#e8eaed",
            font=("DejaVu Sans", 10),
        )
        self.summary_txt.pack(fill=tk.X, pady=(2, 6))

        ttk.Label(left, text="Solape (meta local)").pack(anchor="w")
        self.overlap_txt = tk.Text(
            left,
            height=4,
            wrap=tk.WORD,
            bg="#101218",
            fg="#c5d4e8",
            font=("DejaVu Sans", 9),
        )
        self.overlap_txt.pack(fill=tk.X, pady=(2, 6))

        ttk.Label(left, text="JSON filtro (resumen)").pack(anchor="w")
        json_wrap = ttk.Frame(left)
        json_wrap.pack(fill=tk.BOTH, expand=True)
        self.json_txt = tk.Text(
            json_wrap,
            wrap=tk.NONE,
            bg="#0e1014",
            fg="#9cdcfe",
            font=("DejaVu Sans Mono", 8),
        )
        json_scroll_y = ttk.Scrollbar(json_wrap, orient=tk.VERTICAL, command=self.json_txt.yview)
        json_scroll_x = ttk.Scrollbar(json_wrap, orient=tk.HORIZONTAL, command=self.json_txt.xview)
        self.json_txt.configure(yscrollcommand=json_scroll_y.set, xscrollcommand=json_scroll_x.set)
        self.json_txt.grid(row=0, column=0, sticky="nsew")
        json_scroll_y.grid(row=0, column=1, sticky="ns")
        json_scroll_x.grid(row=1, column=0, sticky="ew")
        json_wrap.rowconfigure(0, weight=1)
        json_wrap.columnconfigure(0, weight=1)

        right = ttk.LabelFrame(split, text="Visualización (pose · HOI-DETR · HAR v3)", padding=6)
        split.add(right, weight=3)
        right.rowconfigure(1, weight=1)
        right.columnconfigure(0, weight=1)

        vid_tool = ttk.Frame(right)
        vid_tool.grid(row=0, column=0, sticky="ew", pady=(0, 6))
        ttk.Button(vid_tool, text="◀", width=3, command=lambda: self._video_step(-1)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(vid_tool, text="▶ Play", command=self._toggle_video_play).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(vid_tool, text="▶", width=3, command=lambda: self._video_step(1)).pack(
            side=tk.LEFT, padx=2
        )
        ttk.Button(vid_tool, text="Cargar vídeo (MinIO)", command=self._load_video_selection).pack(
            side=tk.LEFT, padx=6
        )
        self.video_slider = ttk.Scale(
            vid_tool,
            from_=0,
            to=0,
            orient=tk.HORIZONTAL,
            command=self._on_video_slider,
        )
        self.video_slider.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=8)
        self.video_pos_var = tk.StringVar(value="① listar → ② filtro → clic en chunk")
        ttk.Label(vid_tool, textvariable=self.video_pos_var).pack(side=tk.LEFT, padx=4)
        for label, var in (
            ("Pose", self.var_show_pose),
            ("HOI", self.var_show_hoi),
            ("HAR", self.var_show_har),
        ):
            ttk.Checkbutton(
                vid_tool,
                text=label,
                variable=var,
                command=self._draw_video_frame,
            ).pack(side=tk.RIGHT, padx=2)

        self.video_label = tk.Label(right, bg="#0a0a0c", fg="#666", text="(vídeo)")
        self.video_label.grid(row=1, column=0, sticky="nsew")

        foot = ttk.Frame(self.master, padding=(8, 4))
        foot.pack(fill=tk.X)
        ttk.Label(foot, textvariable=self.status_var, wraplength=1200).pack(
            fill=tk.X, anchor="w"
        )
        ttk.Label(
            foot,
            text=(
                "Filtro: el contenedor baja el chunk, usa poses_full.npy + HAR v3 + HOI-DETR (GPU). "
                "Vídeo: baja JPEGs al visor solo si pulsas «Cargar vídeo». Overlays = último filtro."
            ),
            foreground="#666",
            wraplength=1200,
        ).pack(fill=tk.X, anchor="w")

    def _set_status(self, msg: str) -> None:
        self.status_var.set(msg)

    def _copy_summary_to_clipboard(self) -> None:
        """Resumen HAR, manos, traza por frame y notas del panel superior."""
        text = self.summary_txt.get("1.0", tk.END).strip()
        if not text:
            messagebox.showinfo(
                "Copiar resumen",
                "No hay texto. Selecciona un chunk y ejecuta el filtro (o abre un solape).",
            )
            return
        try:
            self.master.clipboard_clear()
            self.master.clipboard_append(text)
            self.master.update_idletasks()
        except tk.TclError as exc:
            messagebox.showerror("Copiar resumen", f"No se pudo copiar:\n{exc}")
            return
        self._set_status(
            f"Resumen copiado al portapapeles ({len(text)} caracteres)."
        )

    def _ui(self, fn):
        self.master.after(0, fn)

    def _source_short(self, chunk_id: str) -> str:
        storage = self._chunk_minio_source.get(chunk_id, "")
        if storage.endswith("_fixed"):
            return "fixed"
        if storage and storage == chunk_id:
            return "orig"
        return "—"

    def _chunk_tree_tags(self, chunk_id: str) -> tuple[str, ...]:
        res = self._results.get(chunk_id)
        if res and str(res.verdict or "") == "tentative_theft":
            return ("tentative_theft",)
        if self._source_short(chunk_id) == "fixed":
            return ("chunk_fixed",)
        return ()

    def _overlap_row_tags(self, pair: OverlapPair) -> tuple[str, ...]:
        cols = overlap_tree_columns(pair, self._results)
        if cols[1] and "robo" in str(cols[1]):
            return ("overlap_theft",)
        return ("overlap",)

    def _update_pose_source_banner(self) -> None:
        if not self._chunks:
            self.var_pose_src.set("Poses MinIO: (sin chunks)")
            return
        fixed_ids = [
            c for c in self._chunks if self._source_short(c) == "fixed"
        ]
        n = len(fixed_ids)
        if n == 0:
            self.var_pose_src.set(
                "Poses MinIO: export original (no hay chunk_*_fixed)"
            )
        elif n == len(self._chunks):
            self.var_pose_src.set(
                f"Poses MinIO: los {n} chunks usan *_fixed (pose_frame_link_v1)"
            )
        else:
            sample = ", ".join(fixed_ids[:4])
            if len(fixed_ids) > 4:
                sample += ", …"
            self.var_pose_src.set(
                f"Poses MinIO: {n}/{len(self._chunks)} con *_fixed ({sample}); "
                "resto → original"
            )

    def _fetch_minio_sources_bg(self, bucket: str, prefix: str, chunks: list[str]) -> None:
        try:
            store = store_from_env()
            for cid in chunks:
                self._chunk_minio_source[cid] = minio_storage_chunk_prefix(
                    prefix, cid, store=store, bucket=bucket
                )
            self._ui(self._apply_minio_source_ui)
        except Exception as exc:
            self._ui(lambda: self.var_pose_src.set(f"Poses MinIO: error al leer bucket ({exc})"))

    def _apply_minio_source_ui(self) -> None:
        self._update_pose_source_banner()
        self._rebuild_verdict_tree()

    def _pose_source_summary_line(self, chunk_id: str) -> str:
        storage = self._chunk_minio_source.get(chunk_id, "")
        if storage.endswith("_fixed"):
            return (
                f"Datos pose: MinIO/{storage} (pose_frame_link_v1; mismos JPEG y .npy)\n\n"
            )
        if storage == chunk_id:
            return f"Datos pose: MinIO/{chunk_id} (export original, no hay *_fixed)\n\n"
        return ""

    def load_session(self) -> None:
        try:
            store = store_from_env()
            bucket = self.var_bucket.get().strip()
            ref = rpc_session_ref(self.var_session.get())
            prefix = resolve_session_prefix(store, bucket, ref)
            chunks = _list_chunk_ids(store, bucket, prefix)
        except Exception as exc:
            messagebox.showerror("MinIO", str(exc))
            return
        self._session_prefix = prefix
        self._chunks = chunks
        self._results.clear()
        self._clip_frames.clear()
        self._chunk_minio_source.clear()
        self._mat_root = None
        self._video_chunk = ""
        self._video_index = 0
        for item in self.tree.get_children():
            self.tree.delete(item)
        self._overlap_by_chunk.clear()
        self._overlap_pairs.clear()
        self._overlap_dedupe_lines.clear()
        self._rebuild_verdict_tree()
        self.overlap_txt.delete("1.0", tk.END)
        self._set_status(
            f"{len(chunks)} chunks bajo {prefix}. "
            "② filtro (lookahead solape en servidor) · ③ solo meta solape."
        )
        self.json_txt.delete("1.0", tk.END)
        self.summary_txt.delete("1.0", tk.END)
        threading.Thread(
            target=self._fetch_overlap_meta_bg,
            args=(bucket, prefix, sequence_chunk_ids(chunks)),
            daemon=True,
        ).start()
        threading.Thread(
            target=self._fetch_minio_sources_bg,
            args=(bucket, prefix, chunks),
            daemon=True,
        ).start()
        if chunks:
            self.tree.selection_set(chunks[0])
            self._on_select()

    def _stub(self) -> pb_grpc.HandInferenceStub:
        target = _grpc_target(self.var_grpc_host.get(), int(self.var_grpc_port.get()))
        ch = grpc.insecure_channel(target)
        grpc.channel_ready_future(ch).result(timeout=15)
        return pb_grpc.HandInferenceStub(ch)

    def stop_run(self) -> None:
        self._stop.set()
        self._set_status("Deteniendo tras el chunk actual…")

    def run_all(self) -> None:
        if not self._chunks:
            messagebox.showwarning("Sesión", "Primero lista los chunks.")
            return
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("En curso", "Ya hay un proceso en ejecución.")
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_chunks, args=(list(self._chunks),), daemon=True)
        self._worker.start()

    def run_selected(self) -> None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showwarning("Selección", "Elige un chunk o solape en la tabla.")
            return
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("En curso", "Ya hay un proceso en ejecución.")
            return
        iid = sel[0]
        parsed = parse_overlap_row_id(iid)
        if parsed:
            chunk_ids = list(parsed)
        elif iid in self._chunks:
            chunk_ids = [iid]
        else:
            messagebox.showwarning("Selección", "Fila no reconocida.")
            return
        self._stop.clear()
        self._worker = threading.Thread(
            target=self._run_chunks, args=(chunk_ids,), daemon=True
        )
        self._worker.start()

    def _sequence_ids(self) -> list[str]:
        return sequence_chunk_ids(self._chunks)

    def _next_status(self, chunk_id: str) -> str:
        if is_span_chunk_id(chunk_id):
            return "session_ended"
        seq = self._sequence_ids()
        if chunk_id not in seq:
            return "session_ended"
        idx = seq.index(chunk_id)
        if idx >= len(seq) - 1:
            return "session_ended"
        return "ready"

    def _next_chunk_id(self, chunk_id: str) -> str:
        if is_span_chunk_id(chunk_id):
            return ""
        seq = self._sequence_ids()
        if chunk_id not in seq:
            return ""
        idx = seq.index(chunk_id)
        if idx >= len(seq) - 1:
            return ""
        return seq[idx + 1]

    def _fetch_overlap_meta_bg(self, bucket: str, prefix: str, chunks: list[str]) -> None:
        try:
            store = store_from_env()
            pairs = session_overlap_pairs(
                store, bucket=bucket, session_prefix=prefix, chunk_ids=chunks
            )
            by_chunk = {p.chunk_id: p for p in pairs}
            lines = [format_overlap_pair(p) for p in pairs]
            self._ui(lambda: self._apply_overlap_meta(by_chunk, pairs, lines))
        except Exception as exc:
            self._ui(lambda: self._set_status(f"Solape meta: {exc}"))

    def _apply_overlap_meta(
        self,
        by_chunk: dict[str, OverlapPair],
        pairs: list[OverlapPair],
        lines: list[str],
    ) -> None:
        self._overlap_by_chunk = by_chunk
        self._overlap_pairs = pairs
        self.overlap_txt.delete("1.0", tk.END)
        if not lines:
            self.overlap_txt.insert(tk.END, "(sin frames_meta.json o un solo chunk)")
        else:
            self.overlap_txt.insert(tk.END, "\n".join(lines))
        self._rebuild_verdict_tree()
        self._refresh_overlap_dedupe_text()

    def _chunk_tree_values(self, cid: str) -> tuple[str, ...]:
        res = self._results.get(cid)
        olap = "carpeta" if is_span_chunk_id(cid) else ""
        p = self._overlap_by_chunk.get(cid)
        if p is not None:
            olap = f"{p.overlap_s}s"
        src = self._source_short(cid)
        if res is None:
            return (cid, src, "", "", olap, "", "")
        reason = (res.reason or res.error or "—")[:42]
        return (
            cid,
            src,
            res.verdict or "—",
            reason,
            olap,
            _har_tree_cell(res),
            res.wall_s if res.wall_s is not None else "",
        )

    def _rebuild_verdict_tree(self) -> None:
        sel = self.tree.selection()
        sel_keep = sel[0] if sel else ""
        for item in self.tree.get_children():
            self.tree.delete(item)
        for cid in self._chunks:
            self.tree.insert(
                "",
                tk.END,
                iid=cid,
                values=self._chunk_tree_values(cid),
                tags=self._chunk_tree_tags(cid),
            )
            pair = self._overlap_by_chunk.get(cid)
            if pair is None:
                continue
            physical = span_chunk_id(pair.chunk_id, pair.next_chunk_id)
            if physical and physical in self._chunks:
                continue
            oid = overlap_row_id(pair)
            cols = overlap_tree_columns(pair, self._results)
            padded = (cols[0], "—") + cols[1:]
            self.tree.insert(
                "",
                tk.END,
                iid=oid,
                values=padded,
                tags=self._overlap_row_tags(pair),
            )
        if sel_keep and self.tree.exists(sel_keep):
            self.tree.selection_set(sel_keep)
        elif self._chunks:
            self.tree.selection_set(self._chunks[0])

    def _refresh_overlap_tree_rows(self) -> None:
        for pair in self._overlap_pairs:
            oid = overlap_row_id(pair)
            if not self.tree.exists(oid):
                continue
            cols = overlap_tree_columns(pair, self._results)
            padded = (cols[0], "—") + cols[1:]
            self.tree.item(
                oid,
                values=padded,
                tags=self._overlap_row_tags(pair),
            )
        for cid in self._chunks:
            if self.tree.exists(cid):
                self.tree.item(
                    cid,
                    values=self._chunk_tree_values(cid),
                    tags=self._chunk_tree_tags(cid),
                )

    def refresh_overlap_meta(self) -> None:
        if not self._chunks or not self._session_prefix:
            messagebox.showwarning("Solape", "Primero lista los chunks (①).")
            return
        self._set_status("Descargando frames_meta para solapes…")
        threading.Thread(
            target=self._fetch_overlap_meta_bg,
            args=(self.var_bucket.get().strip(), self._session_prefix, self._sequence_ids()),
            daemon=True,
        ).start()

    def _refresh_overlap_dedupe_text(self) -> None:
        if not self._overlap_by_chunk or not self._results:
            return
        pairs = [self._overlap_by_chunk[c] for c in self._chunks if c in self._overlap_by_chunk]
        notes = dedupe_adjacent_thefts(self._results, pairs)
        self._overlap_dedupe_lines = [format_dedupe_note(n) for n in notes]
        block = "\n".join(self._overlap_dedupe_lines)
        self.overlap_txt.delete("1.0", tk.END)
        meta_lines = [format_overlap_pair(p) for p in pairs]
        self.overlap_txt.insert(tk.END, "\n".join(meta_lines))
        if block:
            self.overlap_txt.insert(tk.END, "\n\n--- Dedup C3 (pares) ---\n" + block)
        self._refresh_overlap_tree_rows()

    def _run_chunks(self, chunk_ids: list[str]) -> None:
        try:
            stub = self._stub()
        except Exception as exc:
            self._ui(lambda: messagebox.showerror("gRPC", str(exc)))
            self._ui(lambda: self._set_status(f"Error gRPC: {exc}"))
            return
        bucket = self.var_bucket.get().strip()
        prefix = self._session_prefix
        if not prefix:
            self._ui(lambda: messagebox.showwarning("Sesión", "Prefijo vacío; lista de nuevo."))
            return
        try:
            store = store_from_env()
            pairs = session_overlap_pairs(
                store, bucket=bucket, session_prefix=prefix, chunk_ids=self._sequence_ids()
            )
            self._overlap_by_chunk = {p.chunk_id: p for p in pairs}
            self._overlap_pairs = pairs
            self._ui(lambda: self._rebuild_verdict_tree())
            for cid in self._chunks:
                self._chunk_minio_source[cid] = minio_storage_chunk_prefix(
                    prefix, cid, store=store, bucket=bucket
                )
            self._ui(self._apply_minio_source_ui)
        except Exception:
            pass
        for cid in chunk_ids:
            if self._stop.is_set():
                break
            self._ui(
                lambda c=cid: self._set_status(
                    f"Filtro gRPC {c}: servidor descarga chunk + HAR v3 + HOI-DETR (GPU)…"
                )
            )
            nxt = self._next_chunk_id(cid)
            res = _run_har_filter(
                stub,
                bucket=bucket,
                session_prefix=prefix,
                chunk_id=cid,
                next_chunk_status=self._next_status(cid),
                next_chunk_id=nxt,
            )
            res.overlap_next = self._overlap_by_chunk.get(cid)
            self._results[cid] = res
            self._ui(lambda r=res: self._update_row(r))
        self._ui(lambda: self._refresh_overlap_dedupe_text())
        self._ui(
            lambda: self._set_status(
                "Listo." if not self._stop.is_set() else "Detenido."
            )
        )

    def _update_row(self, res: ChunkResult) -> None:
        body_src = (res.filter_body or {}).get("chunk_pose_source")
        if body_src:
            self._chunk_minio_source[res.chunk_id] = str(body_src)
            self._update_pose_source_banner()
        if self.tree.exists(res.chunk_id):
            self.tree.item(
                res.chunk_id,
                values=self._chunk_tree_values(res.chunk_id),
                tags=self._chunk_tree_tags(res.chunk_id),
            )
        self._refresh_overlap_tree_rows()
        self.tree.selection_set(res.chunk_id)
        self._show_result(res)
        self._request_video_load(res.chunk_id, auto_show=True)

    def _pair_for_iid(self, iid: str) -> OverlapPair | None:
        parsed = parse_overlap_row_id(iid)
        if not parsed:
            return None
        a, b = parsed
        for p in self._overlap_pairs:
            if p.chunk_id == a and p.next_chunk_id == b:
                return p
        return self._overlap_by_chunk.get(a)

    def _span_folder_id(self, pair: OverlapPair) -> str | None:
        span = span_chunk_id(pair.chunk_id, pair.next_chunk_id)
        if span and span in self._chunks:
            return span
        return None

    def _arm_chunk_from_start(self, chunk_id: str) -> None:
        """Al cambiar de chunk, el primer JPEG es el frame 0 de esa carpeta."""
        if chunk_id != self._video_chunk:
            self._video_index = 0

    def _on_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        iid = sel[0]
        pair = self._pair_for_iid(iid)
        if pair is not None:
            span = self._span_folder_id(pair)
            if span:
                self._arm_chunk_from_start(span)
                res = self._results.get(span)
                if res:
                    self._show_result(res)
                else:
                    self._show_overlap_result(pair)
                self._request_video_load(span, auto_show=True)
                return
            self._show_overlap_result(pair)
            self._request_overlap_video(pair)
            return
        cid = iid
        self._arm_chunk_from_start(cid)
        res = self._results.get(cid)
        if res:
            self._show_result(res)
        if cid in self._clip_frames:
            self._activate_video_chunk(cid)
        else:
            self._video_chunk = cid
            hint = (
                "Ejecuta el filtro y pulsa «Cargar vídeo»"
                if not self._has_lab_overlay(cid)
                else "Pulsa «Cargar vídeo (MinIO)» para ver frames"
            )
            self.video_pos_var.set(f"{cid} · {hint}")
            self.video_label.configure(image="", text=hint)

    def _show_overlap_result(self, pair: OverlapPair) -> None:
        self.summary_txt.delete("1.0", tk.END)
        self.summary_txt.tag_configure("har_yes", foreground="#7cfc7c")
        self.summary_txt.tag_configure("har_unk", foreground="#6eb5ff")
        cols = overlap_tree_columns(pair, self._results)
        verdict_tag = "har_yes" if "robo" in cols[1] else "har_unk"
        self.summary_txt.insert(
            tk.END,
            f"Resultado del solape: {cols[1]}\n{cols[2]}\n\n",
            verdict_tag,
        )
        self.summary_txt.insert(tk.END, "Solape entre chunks\n", "har_unk")
        self.summary_txt.insert(tk.END, format_overlap_pair(pair) + "\n\n")
        notes = dedupe_adjacent_thefts(self._results, [pair])
        if notes:
            self.summary_txt.insert(tk.END, format_dedupe_note(notes[0]) + "\n\n")
        for label, cid in (("Chunk A", pair.chunk_id), ("Chunk B", pair.next_chunk_id)):
            res = self._results.get(cid)
            if not res:
                self.summary_txt.insert(tk.END, f"{label} ({cid}): sin filtro\n")
                continue
            self.summary_txt.insert(
                tk.END,
                f"{label} ({cid}): {res.verdict or '—'} — {res.reason or ''}\n",
            )
        digest = overlap_summary_json(pair, self._results)
        self.json_txt.delete("1.0", tk.END)
        self.json_txt.insert(
            tk.END,
            json.dumps(digest, ensure_ascii=False, indent=2),
        )

    def _load_video_selection(self) -> None:
        sel = self.tree.selection()
        if not sel:
            messagebox.showwarning("Vídeo", "Selecciona un chunk en la tabla.")
            return
        parsed = parse_overlap_row_id(sel[0])
        if parsed:
            pair = self._pair_for_iid(sel[0])
            if pair is not None:
                span = self._span_folder_id(pair)
                if span:
                    self._arm_chunk_from_start(span)
                    self._request_video_load(span, auto_show=True)
                    return
                self._show_overlap_result(pair)
                self._request_overlap_video(pair)
            return
        if not self._has_lab_overlay(sel[0]):
            messagebox.showinfo(
                "Vídeo",
                "Primero ejecuta el filtro (HAR v3 + HOI) en ese chunk.\n"
                "Los overlays del vídeo salen del mismo run (lab_overlay).",
            )
            return
        self._request_video_load(sel[0], auto_show=True)

    def _show_result(self, res: ChunkResult) -> None:
        self.summary_txt.delete("1.0", tk.END)
        self.summary_txt.tag_configure("fixed_ok", foreground="#7cfc7c")
        self.summary_txt.tag_configure("har_yes", foreground="#7cfc7c")
        self.summary_txt.tag_configure("har_unk", foreground="#6eb5ff")
        if is_span_chunk_id(res.chunk_id):
            self.summary_txt.insert(
                tk.END,
                f"Solape en carpeta {res.chunk_id}\n\n",
                "har_unk",
            )
        pose_line = self._pose_source_summary_line(res.chunk_id)
        if pose_line:
            tag = "fixed_ok" if "corregido" in pose_line else ""
            self.summary_txt.insert(tk.END, pose_line, tag if tag else ())
        body_src = (res.filter_body or {}).get("chunk_pose_source")
        if body_src:
            self.summary_txt.insert(
                tk.END,
                f"Filtro gRPC confirmó: chunk_pose_source={body_src}\n\n",
                "fixed_ok" if str(body_src).endswith("_fixed") else "",
            )
        self.summary_txt.tag_configure("har_no", foreground="#b0b0b0")
        self.summary_txt.tag_configure("har_unk", foreground="#6eb5ff")
        har_block = _har_v3_summary(res.filter_body, res.har_body)
        har_tag = "har_yes" if res.har_approach else ("har_no" if res.har_approach is False else "har_unk")
        self.summary_txt.insert(tk.END, har_block + "\n\n", har_tag)
        self.summary_txt.insert(tk.END, _hands_summary(res.filter_body))
        ft = (res.filter_body or {}).get("frame_trace") or {}
        trace_lines = ft.get("lines") if isinstance(ft, dict) else None
        log_path = (res.filter_body or {}).get("frame_trace_log")
        if log_path:
            self.summary_txt.insert(
                tk.END,
                f"\n\nLog frame-a-frame (servidor): {log_path}\n",
            )
        if isinstance(trace_lines, list) and trace_lines:
            self.summary_txt.insert(tk.END, "\n--- Traza por frame (filtro) ---\n")
            for line in trace_lines:
                self.summary_txt.insert(tk.END, f"{line}\n")
        if res.overlap_next is not None:
            self.summary_txt.insert(
                tk.END,
                "\n\nSolape→siguiente: " + format_overlap_pair(res.overlap_next),
            )
        nc = (res.filter_body or {}).get("next_chunk") or {}
        if isinstance(nc, dict) and nc.get("status"):
            self.summary_txt.insert(
                tk.END,
                f"\nFiltro lookahead: next_chunk.status={nc.get('status')!s}",
            )
        digest = viewer_json_digest(res.filter_body)
        self.json_txt.delete("1.0", tk.END)
        if digest:
            self.json_txt.insert(
                tk.END,
                json.dumps(digest, ensure_ascii=False, indent=2),
            )
        elif res.har_body:
            self.json_txt.insert(
                tk.END,
                json.dumps(
                    {
                        "har_only": viewer_json_digest({"har_v3": res.har_body}),
                        "error": res.error,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
            )

    def _stop_video_play(self) -> None:
        self._video_playing = False
        if self._video_after is not None:
            self.master.after_cancel(self._video_after)
            self._video_after = None

    def _request_video_load(self, chunk_id: str, *, auto_show: bool = False) -> None:
        if chunk_id in self._clip_frames:
            if auto_show:
                self._activate_video_chunk(chunk_id)
            return
        if self._mat_worker and self._mat_worker.is_alive():
            return

        def _work() -> None:
            self._ui(
                lambda: self._set_status(
                    f"Vídeo: bajando JPEGs + poses de {chunk_id} desde MinIO "
                    "(solo para pantalla; el filtro ya usó los esqueletos en el servidor)…"
                )
            )
            ok = self._ensure_chunk_on_disk(chunk_id, ui_errors=False)
            if ok and auto_show:
                self._ui(lambda: self._activate_video_chunk(chunk_id))
                self._ui(lambda: self._set_status(f"Vídeo listo: {chunk_id}"))
            elif not ok:
                self._ui(
                    lambda: self._set_status(f"Fallo al bajar vídeo de {chunk_id}")
                )

        self._mat_worker = threading.Thread(target=_work, daemon=True)
        self._mat_worker.start()

    def _request_overlap_video(self, pair: OverlapPair) -> None:
        span = self._span_folder_id(pair)
        if span:
            self._arm_chunk_from_start(span)
            self._request_video_load(span, auto_show=True)
            return
        a, b = pair.chunk_id, pair.next_chunk_id
        if a in self._clip_frames and b in self._clip_frames:
            self._activate_overlap_video(pair)
            return
        if self._mat_worker and self._mat_worker.is_alive():
            self._set_status(
                "Espera a que termine la descarga en curso y vuelve a pulsar el solape."
            )
            return

        def _work() -> None:
            self._ui(lambda: self._set_status(f"Vídeo solape: bajando {a} y {b}…"))
            ok_a = self._ensure_chunk_on_disk(a, ui_errors=False)
            ok_b = self._ensure_chunk_on_disk(b, ui_errors=False)
            if ok_a and ok_b:
                self._ui(lambda: self._activate_overlap_video(pair))
                self._ui(lambda: self._set_status(f"Solape listo: {a}↔{b}"))
            else:
                missing = a if not ok_a else b
                self._ui(lambda: self._set_status(f"Fallo al bajar {missing} para el solape"))

        self._mat_worker = threading.Thread(target=_work, daemon=True)
        self._mat_worker.start()

    def _activate_overlap_video(self, pair: OverlapPair) -> None:
        self._stop_video_play()
        a, b = pair.chunk_id, pair.next_chunk_id
        fa = self._clip_frames.get(a) or []
        fb = self._clip_frames.get(b) or []
        if not fa or not fb:
            self.video_label.configure(
                image="",
                text="No hay frames de los dos chunks del solape.",
            )
            return
        fps = float(
            self._clip_export_fps.get(a) or self._clip_export_fps.get(b) or 6.0
        )
        picks = select_overlap_playback(
            [fr.ts_ms / 1000.0 for fr in fa],
            [fr.ts_ms / 1000.0 for fr in fb],
            t_start=pair.overlap_t_start,
            t_end=pair.overlap_t_end,
            tail_count=max(int(pair.tail_frames_in_next), 1),
            export_fps=fps,
        )
        rows_a = self._overlay_rows(a)
        rows_b = self._overlay_rows(b)
        frames: list = []
        rows: list = []
        srcs: list[str] = []
        for side, idx in picks:
            if side == 0 and idx < len(fa):
                frames.append(fa[idx])
                rows.append(rows_a[idx] if idx < len(rows_a) else {})
                srcs.append(a)
            elif side == 1 and idx < len(fb):
                frames.append(fb[idx])
                rows.append(rows_b[idx] if idx < len(rows_b) else {})
                srcs.append(b)
        oid = overlap_row_id(pair)
        if not frames:
            self.video_label.configure(
                image="",
                text="El solape no tiene frames reproducibles.",
            )
            return
        self._clip_frames[oid] = frames
        self._overlap_rows[oid] = rows
        self._overlap_src[oid] = srcs
        self._clip_export_fps[oid] = fps
        self._video_index = 0
        self._activate_video_chunk(oid)

    def _minio_chunk_storage_name(self, chunk_id: str) -> str:
        store = store_from_env()
        bucket = self.var_bucket.get().strip()
        storage = minio_storage_chunk_prefix(
            self._session_prefix,
            chunk_id,
            store=store,
            bucket=bucket,
        )
        self._chunk_minio_source[chunk_id] = storage
        return storage

    def _ensure_chunk_on_disk(self, chunk_id: str, *, ui_errors: bool = True) -> bool:
        if not self._session_prefix:
            return False
        try:
            import shutil

            store = store_from_env()
            bucket = self.var_bucket.get().strip()
            if self._mat_root is None:
                self._mat_root = Path(tempfile.mkdtemp(prefix="kanvis_lab_mat_"))
            dest = self._mat_root
            chunk_local = dest / chunk_id
            expected_storage = self._minio_chunk_storage_name(chunk_id)
            cached = read_materialized_source_marker(chunk_local)
            poses = chunk_local / "poses_full.npy"
            need_dl = not poses.is_file() or cached != expected_storage
            if need_dl:
                self._clip_frames.pop(chunk_id, None)
                if chunk_local.is_dir():
                    shutil.rmtree(chunk_local)
                materialize_chunks(
                    store,
                    bucket=bucket,
                    session_prefix=self._session_prefix,
                    chunk_ids=[chunk_id],
                    dest=dest,
                )
            if chunk_id in self._clip_frames:
                return True
            clip = load_session(
                dest,
                only_chunk=chunk_id,
                video_sample_fps=None,
                pose_order_fallback_if_si_empty=False,
            )
            self._clip_frames[chunk_id] = list(clip.frames)
            self._clip_export_fps[chunk_id] = float(clip.export_fps or 6.0)
            return bool(self._clip_frames[chunk_id])
        except Exception as exc:
            if ui_errors:
                messagebox.showwarning(
                    "MinIO", f"No se pudo cargar vídeo de {chunk_id}:\n{exc}"
                )
            return False

    def _has_lab_overlay(self, chunk_id: str) -> bool:
        res = self._results.get(chunk_id)
        return bool(res and (res.filter_body or {}).get("lab_overlay"))

    def _activate_video_chunk(self, chunk_id: str, *, preview_only: bool = False) -> None:
        frames = self._clip_frames.get(chunk_id)
        if not frames:
            self._video_chunk = chunk_id
            self.video_label.configure(
                image="",
                text="Pulsa «Cargar vídeo (MinIO)» tras ejecutar el filtro.",
            )
            return
        if chunk_id != self._video_chunk:
            self._video_index = 0
        self._video_chunk = chunk_id
        n = len(frames)
        self.video_slider.configure(to=max(0, n - 1))
        if self._video_index >= n or self._video_index < 0:
            self._video_index = 0
        self.video_slider.set(self._video_index)
        if chunk_id.startswith("olap:"):
            srcs = self._overlap_src.get(chunk_id, [])
            if any(self._has_lab_overlay(s) for s in srcs):
                mode = "solape · pose + HOI + resultado"
            else:
                mode = "solape · solo pose (ejecuta el filtro para el resultado)"
            pair = self._pair_for_iid(chunk_id)
            verdict = overlap_tree_columns(pair, self._results)[1] if pair else ""
            extra = f" · {verdict}" if verdict and verdict != "—" else ""
            self.video_pos_var.set(f"{chunk_id} · {n} frames · {mode}{extra}")
            self._draw_video_frame()
            return
        if self._has_lab_overlay(chunk_id):
            mode = "pose + HOI-DETR + HAR v3"
        elif preview_only or not self._results.get(chunk_id):
            mode = "solo pose (usa botón 2 para filtro y overlays)"
        else:
            mode = "sin lab_overlay — rebuild contenedor / git pull"
        src = self._chunk_minio_source.get(chunk_id, "")
        src_tag = f" · MinIO:{src}" if src else ""
        self.video_pos_var.set(f"{chunk_id} · {n} frames · {mode}{src_tag}")
        self._draw_video_frame()

    def _prepare_video_playback(self) -> bool:
        cid = self._video_chunk
        sel = self.tree.selection()
        if sel and parse_overlap_row_id(sel[0]):
            cid = sel[0]
        elif not cid and sel:
            cid = sel[0]
        if not cid:
            messagebox.showinfo(
                "Vídeo",
                "Primero lista la sesión (botón 1) y selecciona un chunk en la tabla.",
            )
            return False
        if cid not in self._clip_frames:
            if parse_overlap_row_id(cid):
                pair = self._pair_for_iid(cid)
                if pair is not None:
                    self._request_overlap_video(pair)
                    messagebox.showinfo(
                        "Vídeo",
                        f"Bajando el solape {pair.chunk_id}↔{pair.next_chunk_id}… "
                        "Vuelve a dar Play en unos segundos.",
                    )
                return False
            if self._has_lab_overlay(cid):
                self._request_video_load(cid, auto_show=True)
                messagebox.showinfo(
                    "Vídeo",
                    f"Bajando {cid} de MinIO en segundo plano… "
                    "Vuelve a dar Play en unos segundos.",
                )
            else:
                messagebox.showinfo(
                    "Vídeo",
                    "Ejecuta primero el filtro en ese chunk, luego «Cargar vídeo».",
                )
            return False
        if not self._clip_frames[cid]:
            messagebox.showwarning(
                "Vídeo",
                f"No hay frames en {cid}. Comprueba MinIO (JPEG + poses).",
            )
            return False
        self._video_chunk = cid
        n = len(self._clip_frames[cid])
        self.video_slider.configure(to=max(0, n - 1))
        return True

    def _overlay_rows(self, chunk_id: str) -> list[dict]:
        res = self._results.get(chunk_id)
        if not res or not res.filter_body:
            return []
        lab = res.filter_body.get("lab_overlay") or {}
        rows = lab.get("frames") or []
        return rows if isinstance(rows, list) else []

    def _har_events(self, chunk_id: str) -> list:
        res = self._results.get(chunk_id)
        if not res or not res.filter_body:
            return []
        body = res.filter_body
        lab = body.get("lab_overlay") or {}
        ev = lab.get("har_v3_events")
        if isinstance(ev, list) and ev:
            return ev
        har = body.get("har_v3") or {}
        approx = har.get("approach_events") or []
        out = []
        for e in approx:
            if isinstance(e, dict):
                out.append(
                    {
                        "hand": e.get("hand"),
                        "from_s": e.get("start_s", e.get("from_s")),
                        "to_s": e.get("end_s", e.get("to_s")),
                        "where": e.get("where", "body"),
                    }
                )
        return out

    def _overlay_draw_options(self) -> OverlayDrawOptions:
        show_hoi = self.var_show_hoi.get()
        show_har = self.var_show_har.get()
        return OverlayDrawOptions(
            skeleton=self.var_show_pose.get(),
            person_bbox=self.var_show_pose.get(),
            hand_roi=show_hoi,
            obj_bbox=show_hoi,
            # Panel superior siempre (manos + contacto geom.); toggles solo ROI/skeleton.
            on_video_text=True,
        )

    def _draw_video_frame(self) -> None:
        cid = self._video_chunk
        frames = self._clip_frames.get(cid, [])
        if not cid or not frames:
            return
        overlap = cid.startswith("olap:")
        if overlap:
            rows = self._overlap_rows.get(cid, [])
        else:
            rows = self._overlay_rows(cid)
        i = int(np.clip(self._video_index, 0, len(frames) - 1))
        fr = frames[i]
        bgr = self._frame_reader.read(fr.image_path, fr.pose_index)
        if bgr is None:
            self.video_label.configure(
                image="",
                text=f"No se lee la imagen:\n{fr.image_path}",
            )
            self._photo = None
            return
        row = rows[i] if i < len(rows) else {}
        src_cid = cid
        if overlap:
            srcs = self._overlap_src.get(cid, [])
            if i < len(srcs):
                src_cid = srcs[i]
        har_ev = self._har_events(src_cid)
        out = draw_lab_replay_frame(
            bgr,
            fr,
            row,
            har_events=har_ev,
            opts=self._overlay_draw_options(),
            show_har=self.var_show_har.get(),
            show_zones=self.var_show_har.get(),
        )
        if os.environ.get("KANVIS_POSE_DEBUG", "").strip() in ("1", "true", "yes"):
            line = (getattr(fr, "pose_debug", None) or "").strip()
            if line:
                cv2.putText(
                    out,
                    line[:120],
                    (8, out.shape[0] - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (0, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
        rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        max_w = 1120
        max_h = 720
        scale = min(1.0, max_w / pil.width, max_h / pil.height)
        if scale < 1.0:
            pil = pil.resize(
                (int(pil.width * scale), int(pil.height * scale)),
                Image.Resampling.BILINEAR,
            )
        self._photo = ImageTk.PhotoImage(pil)
        self.video_label.configure(image=self._photo, text="")
        fps = self._clip_export_fps.get(cid, 6.0)
        t_chunk, t_sess, dur_chunk = _chunk_playback_times(fr, frames, export_fps=fps)
        # HOI overlay / HAR events usan el mismo eje que el filtro (sesión).
        ts_har = float(row.get("ts_s", t_sess))
        if overlap:
            pair = self._pair_for_iid(cid)
            v = overlap_tree_columns(pair, self._results)[1] if pair else "—"
            res = self._results.get(src_cid)
            src_tag = f" · frame de {src_cid}"
            mode = "solape HOI+HAR" if self._has_lab_overlay(src_cid) else "solape pose"
        else:
            res = self._results.get(cid)
            v = (res.verdict if res else None) or "—"
            src = self._chunk_minio_source.get(cid, "")
            src_tag = f" MinIO:{src}" if src else ""
            mode = "HOI+HAR" if self._has_lab_overlay(cid) else "solo pose"
        jpg_name = Path(fr.image_path).name
        src_tag = f"{src_tag} · {jpg_name}"
        har_bit = ""
        if res and res.har_approach is True:
            har_bit = " · HAR body"
        elif res and res.har_approach is False:
            har_bit = " · sin HAR body"
        active_har = _har_active(ts_har, har_ev) if har_ev else []
        if active_har:
            parts = [f"{e.get('hand', '?')}→{e.get('where', 'body')}" for e in active_har]
            har_bit += f" · {' '.join(parts)}"
        sync_dbg = (
            f" · sync poses_full[{fr.pose_index}] "
            f"clip_f{fr.video_frame_index} ord{fr.order_in_chunk}"
        )
        pose_dbg = ""
        if os.environ.get("KANVIS_POSE_DEBUG", "").strip() in ("1", "true", "yes"):
            pd = (getattr(fr, "pose_debug", None) or "").strip()
            if pd:
                pose_dbg = f" · {pd}"
        nj = 0
        if fr.kpts is not None:
            nj = sum(
                1
                for j in range(min(8, fr.kpts.shape[0]))
                if np.isfinite(fr.kpts[j, :2]).all()
            )
        pose_nj = f" · pose_kp={nj}/8" if nj < 8 else ""
        clock = "solape" if overlap else "chunk"
        folder = ""
        if not overlap:
            folder = self._chunk_minio_source.get(cid, "")
            if folder:
                folder = f" · {folder}"
        self.video_pos_var.set(
            f"{cid} f{i + 1}/{len(frames)} {jpg_name}{folder} · "
            f"t={t_chunk:.2f}s/{dur_chunk:.1f}s {clock} · sesión {t_sess:.2f}s · "
            f"{v}{har_bit} · {mode}{src_tag}{sync_dbg}{pose_nj}{pose_dbg}"
        )

    def _on_video_slider(self, value: str) -> None:
        try:
            self._video_index = int(float(value))
        except ValueError:
            return
        self._draw_video_frame()

    def _video_step(self, delta: int) -> None:
        if not self._prepare_video_playback():
            return
        frames = self._clip_frames.get(self._video_chunk, [])
        if not frames:
            return
        self._stop_video_play()
        self._video_index = int(np.clip(self._video_index + delta, 0, len(frames) - 1))
        self.video_slider.set(self._video_index)
        self._draw_video_frame()

    def _toggle_video_play(self) -> None:
        if not self._prepare_video_playback():
            return
        frames = self._clip_frames.get(self._video_chunk, [])
        if not frames:
            return
        play_cid = self._video_chunk
        has_overlay = self._has_lab_overlay(play_cid)
        if play_cid.startswith("olap:"):
            has_overlay = any(
                self._has_lab_overlay(s) for s in self._overlap_src.get(play_cid, [])
            )
        if not has_overlay and not self._overlay_hint_shown:
            self._overlay_hint_shown = True
            messagebox.showinfo(
                "Vídeo",
                "Reproduciendo solo la pose (JPEG + keypoints).\n\n"
                "Para ver HOI-DETR y HAR v3 como en el filtro, pulsa:\n"
                "«2. Ejecutar TODOS los chunks» o «Ejecutar chunk seleccionado».",
            )
        if self._video_playing:
            self._stop_video_play()
            return
        self._video_playing = True

        def _tick() -> None:
            if not self._video_playing:
                return
            if self._video_index >= len(frames) - 1:
                self._stop_video_play()
                return
            self._video_index += 1
            self.video_slider.set(self._video_index)
            self._draw_video_frame()
            fps = float(self._clip_export_fps.get(self._video_chunk) or 0.0)
            if fps <= 0:
                res = self._results.get(self._video_chunk)
                fps = 3.0
                if res and res.filter_body:
                    lab = res.filter_body.get("lab_overlay") or {}
                    fps = float(lab.get("export_fps") or 3.0)
            delay = max(80, int(1000.0 / max(fps, 1.0)))
            self._video_after = self.master.after(delay, _tick)

        _tick()


def main() -> int:
    _load_service_env()
    root = tk.Tk()
    TheftFilterMinioViewer(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())