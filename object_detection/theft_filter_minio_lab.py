"""MinIO sesión + gRPC HAR/filtro (sin Tk). Usado por viewer Tk y CLI."""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

import grpc

from service import kanvis_hand_pb2 as pb
from service import kanvis_hand_pb2_grpc as pb_grpc
from service.materialize import rpc_session_ref
from service.store_from_env import store_from_env
from service.session_resolve import resolve_session_prefix

_CHUNK_DIR = re.compile(r"^chunk_\d+$")
_CHUNK_FIXED = re.compile(r"^chunk_(\d+)_fixed$")
_ENV_FILE = Path(__file__).resolve().parent / "service" / ".env"


def load_service_env() -> None:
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


def grpc_stub(host: str, port: int) -> pb_grpc.HandInferenceStub:
    target = f"{host.strip()}:{int(port)}"
    ch = grpc.insecure_channel(target)
    grpc.channel_ready_future(ch).result(timeout=15)
    return pb_grpc.HandInferenceStub(ch)


def default_grpc_port() -> int:
    if Path("/.dockerenv").is_file():
        return 50051
    raw = os.environ.get(
        "KANVIS_HARHOI_PORT",
        os.environ.get("KANVIS_HAND_PORT", "55551"),
    )
    return int(raw)


def resolve_session(bucket: str, session_ref: str) -> tuple[str, list[str]]:
    store = store_from_env()
    ref = rpc_session_ref(session_ref)
    prefix = resolve_session_prefix(store, bucket, ref)
    chunks = list_chunk_ids(store, bucket, prefix)
    return prefix, chunks


def list_chunk_ids(store, bucket: str, session_prefix: str) -> list[str]:
    keys = store.list_prefix(bucket, session_prefix)
    base = session_prefix.strip("/") + "/"
    found: set[str] = set()
    for key in keys:
        if not key.startswith(base):
            continue
        first = key[len(base) :].split("/", 1)[0]
        if _CHUNK_DIR.match(first):
            found.add(first)
        m = _CHUNK_FIXED.match(first)
        if m:
            found.add(f"chunk_{m.group(1)}")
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


def next_chunk_status(chunk_id: str, all_chunks: list[str]) -> str:
    if chunk_id not in all_chunks:
        return "session_ended"
    idx = all_chunks.index(chunk_id)
    if idx >= len(all_chunks) - 1:
        return "session_ended"
    return "auto"


def run_har_filter(
    stub: pb_grpc.HandInferenceStub,
    *,
    bucket: str,
    session_prefix: str,
    chunk_id: str,
    next_status: str,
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
                next_chunk_status=next_status,
                lab_overlay=True,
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


def hands_summary(body: dict | None) -> str:
    if not body:
        return ""
    lines = []
    for side in ("left", "right"):
        h = (body.get("hands") or {}).get(side) or {}
        lines.append(f"{side}: {h.get('outcome', '—')} ({h.get('reason', '')})")
    return " | ".join(lines)