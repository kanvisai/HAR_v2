#!/usr/bin/env python3
"""
Replayer / lab: sesión en MinIO → HAR v3 + filtro HOI-DETR por chunk (vía gRPC kanvis-harhoi).

  cd object_detection
  # MinIO (listar chunks) + mismo .env que service, o export MINIO_* / KANVIS_*
  pip install grpcio minio   # si no están
  python3 theft_filter_minio_viewer_tk.py

Túnel desde portátil: ssh -L 55551:127.0.0.1:55551 angel@wudalkot -p 65322
"""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import tkinter as tk
from dataclasses import dataclass, field
from pathlib import Path
from tkinter import messagebox, ttk

import grpc

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from service import kanvis_hand_pb2 as pb  # noqa: E402
from service import kanvis_hand_pb2_grpc as pb_grpc  # noqa: E402
from service.materialize import rpc_session_ref  # noqa: E402
from service.server import store_from_env  # noqa: E402
from service.session_resolve import resolve_session_prefix  # noqa: E402

_CHUNK_DIR = re.compile(r"^chunk_\d+$")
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
    base = session_prefix.strip("/") + "/"
    found: set[str] = set()
    for key in keys:
        if not key.startswith(base):
            continue
        first = key[len(base) :].split("/", 1)[0]
        if _CHUNK_DIR.match(first):
            found.add(first)
    return sorted(found)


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


def _grpc_target(host: str, port: int) -> str:
    return f"{host.strip()}:{int(port)}"


def _run_har_filter(
    stub: pb_grpc.HandInferenceStub,
    *,
    bucket: str,
    session_prefix: str,
    chunk_id: str,
    next_chunk_status: str,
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
        flt = stub.RunTheftFilter(
            pb.TheftFilterRequest(
                bucket=bucket,
                session_prefix=session_prefix,
                chunk_id=chunk_id,
                har_json=har.json,
                next_chunk_status=next_chunk_status,
            ),
            timeout=600,
        )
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


class TheftFilterMinioViewer:
    def __init__(self, master: tk.Tk) -> None:
        self.master = master
        master.title("Kanvis — HAR v3 + filtro HOI (MinIO → gRPC)")
        master.geometry("1180x720")
        self._stop = threading.Event()
        self._worker: threading.Thread | None = None
        self._session_prefix = ""
        self._chunks: list[str] = []
        self._results: dict[str, ChunkResult] = {}

        self.var_session = tk.StringVar(
            value=os.environ.get(
                "KANVIS_VIEWER_SESSION",
                "sessions/cliente-demo/.../f816bee88ac84ca5ac44701a280c43a2",
            )
        )
        self.var_bucket = tk.StringVar(
            value=os.environ.get("KANVIS_MINIO_BUCKET", "kanvis-chunks")
        )
        in_docker = Path("/.dockerenv").is_file()
        default_port = (
            "50051"
            if in_docker
            else os.environ.get(
                "KANVIS_HARHOI_PORT",
                os.environ.get("KANVIS_HAND_PORT", "55551"),
            )
        )
        self.var_grpc_host = tk.StringVar(
            value=os.environ.get("KANVIS_HAND_HOST", "127.0.0.1")
        )
        self.var_grpc_port = tk.StringVar(value=str(default_port))
        self.status_var = tk.StringVar(value="Listo. Carga sesión en MinIO.")

        self._build_ui()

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

        btn_row = ttk.Frame(self.master, padding=(8, 0))
        btn_row.pack(fill=tk.X)
        ttk.Button(btn_row, text="1. Resolver + listar chunks", command=self.load_session).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(btn_row, text="2. Ejecutar TODOS los chunks", command=self.run_all).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(btn_row, text="Ejecutar chunk seleccionado", command=self.run_selected).pack(
            side=tk.LEFT, padx=4
        )
        ttk.Button(btn_row, text="Detener", command=self.stop_run).pack(side=tk.LEFT, padx=4)
        ttk.Label(btn_row, textvariable=self.status_var, wraplength=520).pack(
            side=tk.LEFT, padx=12
        )

        body = ttk.Frame(self.master, padding=8)
        body.pack(fill=tk.BOTH, expand=True)
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=1)

        cols = (
            "chunk",
            "verdict",
            "reason",
            "final",
            "wall_s",
            "hoi_s",
            "approach",
            "exit",
        )
        tree_frame = ttk.Frame(body)
        self.tree = ttk.Treeview(tree_frame, columns=cols, show="headings", height=16)
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=90 if c != "reason" else 140)
        tree_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        tree_frame.rowconfigure(0, weight=1)
        tree_frame.columnconfigure(0, weight=1)
        scroll = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        self.tree.bind("<<TreeviewSelect>>", self._on_select)

        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky="nsew")
        right.rowconfigure(1, weight=1)
        ttk.Label(right, text="Resumen manos:").grid(row=0, column=0, sticky="w")
        self.summary_txt = tk.Text(
            right, height=8, wrap=tk.WORD, bg="#12141a", fg="#e8eaed", font=("DejaVu Sans", 11)
        )
        self.summary_txt.grid(row=1, column=0, sticky="nsew", pady=4)
        ttk.Label(right, text="JSON filtro:").grid(row=2, column=0, sticky="w")
        self.json_txt = tk.Text(
            right,
            height=18,
            wrap=tk.WORD,
            bg="#0e1014",
            fg="#9cdcfe",
            font=("DejaVu Sans Mono", 9),
        )
        self.json_txt.grid(row=3, column=0, sticky="nsew")
        right.rowconfigure(3, weight=1)

        note = ttk.Label(
            self.master,
            padding=6,
            text=(
                "Modo laboratorio: ejecuta el filtro en cada chunk (no solo alarma). "
                "Requiere kanvis-harhoi en marcha y MinIO con MINIO_* en entorno o service/.env."
            ),
            wraplength=1100,
            foreground="#666",
        )
        note.pack(fill=tk.X)

    def _set_status(self, msg: str) -> None:
        self.status_var.set(msg)

    def _ui(self, fn):
        self.master.after(0, fn)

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
        for item in self.tree.get_children():
            self.tree.delete(item)
        for cid in chunks:
            self.tree.insert("", tk.END, iid=cid, values=(cid, "", "", "", "", "", "", ""))
        self._set_status(f"{len(chunks)} chunks bajo {prefix}")
        self.json_txt.delete("1.0", tk.END)
        self.summary_txt.delete("1.0", tk.END)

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
            messagebox.showwarning("Selección", "Elige un chunk en la tabla.")
            return
        if self._worker and self._worker.is_alive():
            messagebox.showinfo("En curso", "Ya hay un proceso en ejecución.")
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run_chunks, args=([sel[0]],), daemon=True)
        self._worker.start()

    def _next_status(self, chunk_id: str) -> str:
        if chunk_id not in self._chunks:
            return "session_ended"
        idx = self._chunks.index(chunk_id)
        if idx >= len(self._chunks) - 1:
            return "session_ended"
        return "auto"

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
        for cid in chunk_ids:
            if self._stop.is_set():
                break
            self._ui(lambda c=cid: self._set_status(f"Procesando {c}…"))
            res = _run_har_filter(
                stub,
                bucket=bucket,
                session_prefix=prefix,
                chunk_id=cid,
                next_chunk_status=self._next_status(cid),
            )
            self._results[cid] = res
            self._ui(lambda r=res: self._update_row(r))
        self._ui(
            lambda: self._set_status(
                "Listo." if not self._stop.is_set() else "Detenido."
            )
        )

    def _update_row(self, res: ChunkResult) -> None:
        exit_s = res.filter_exit if res.filter_exit >= 0 else res.har_exit
        self.tree.item(
            res.chunk_id,
            values=(
                res.chunk_id,
                res.verdict or "—",
                res.reason or res.error or "—",
                str(res.final) if res.final is not None else "",
                res.wall_s if res.wall_s is not None else "",
                res.hoi_infer_s if res.hoi_infer_s is not None else "",
                res.har_approach if res.har_approach is not None else "",
                exit_s,
            ),
        )
        self.tree.selection_set(res.chunk_id)
        self._show_result(res)

    def _on_select(self, _event=None) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        res = self._results.get(sel[0])
        if res:
            self._show_result(res)

    def _show_result(self, res: ChunkResult) -> None:
        self.summary_txt.delete("1.0", tk.END)
        self.summary_txt.insert(tk.END, _hands_summary(res.filter_body))
        self.json_txt.delete("1.0", tk.END)
        if res.filter_body:
            self.json_txt.insert(
                tk.END,
                json.dumps(res.filter_body, ensure_ascii=False, indent=2),
            )
        elif res.har_body:
            self.json_txt.insert(
                tk.END,
                json.dumps({"har_only": res.har_body, "error": res.error}, indent=2),
            )


def main() -> int:
    _load_service_env()
    root = tk.Tk()
    TheftFilterMinioViewer(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())