#!/usr/bin/env python3
"""Recorre una sesión MinIO chunk a chunk (HAR + filtro) por gRPC. Sin GUI (SSH/VNC)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from theft_filter_minio_lab import (  # noqa: E402
    ChunkResult,
    default_grpc_port,
    grpc_stub,
    load_service_env,
    next_chunk_status,
    resolve_session,
    run_har_filter,
    hands_summary,
)


def _print_row(res: ChunkResult) -> None:
    exit_s = res.filter_exit if res.filter_exit >= 0 else res.har_exit
    print(
        f"{res.chunk_id:12}  exit={exit_s}  "
        f"verdict={res.verdict or '—':18}  reason={res.reason or res.error or '—':22}  "
        f"wall={res.wall_s}s  hoi={res.hoi_infer_s}s  approach={res.har_approach}  "
        f"{hands_summary(res.filter_body)}",
        flush=True,
    )


def main(argv: list[str] | None = None) -> int:
    load_service_env()
    parser = argparse.ArgumentParser(description="HAR v3 + filtro HOI por chunk (MinIO → gRPC)")
    parser.add_argument("session", help="session id o prefijo MinIO completo")
    parser.add_argument("--bucket", default=os.environ.get("KANVIS_MINIO_BUCKET", "kanvis-chunks"))
    parser.add_argument("--host", default=os.environ.get("KANVIS_HAND_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=default_grpc_port())
    parser.add_argument("--chunk", default="", help="solo un chunk (ej. chunk_001)")
    parser.add_argument("--json-out", type=Path, default=None, help="guardar todos los JSON")
    args = parser.parse_args(argv)

    prefix, chunks = resolve_session(args.bucket, args.session)
    if not chunks:
        print(f"sin chunks bajo {prefix}", file=sys.stderr)
        return 1
    if args.chunk:
        cid = args.chunk.strip()
        if cid not in chunks:
            print(f"{cid} no está en {chunks}", file=sys.stderr)
            return 1
        chunks = [cid]

    print(f"session_prefix={prefix}  chunks={len(chunks)}  gRPC={args.host}:{args.port}", flush=True)
    stub = grpc_stub(args.host, args.port)
    all_out: dict[str, dict] = {}
    for cid in chunks:
        print(f"  → {cid} …", flush=True)
        res = run_har_filter(
            stub,
            bucket=args.bucket,
            session_prefix=prefix,
            chunk_id=cid,
            next_status=next_chunk_status(cid, chunks),
        )
        _print_row(res)
        all_out[cid] = {
            "har": res.har_body,
            "filter": res.filter_body,
            "error": res.error,
        }
    if args.json_out:
        args.json_out.write_text(
            json.dumps(all_out, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"guardado {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())