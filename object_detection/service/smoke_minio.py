#!/usr/bin/env python3
"""Prueba gRPC contra kanvis-harhoi en marcha, con datos reales en MinIO."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import grpc

OD = Path(__file__).resolve().parents[1]
if str(OD) not in sys.path:
    sys.path.insert(0, str(OD))

from service import kanvis_hand_pb2 as pb  # noqa: E402
from service import kanvis_hand_pb2_grpc as pb_grpc  # noqa: E402


def session_prefix_from_id(session_id: str, template: str) -> str:
    session_id = session_id.strip().strip("/")
    if "/" in session_id:
        return session_id
    return template.replace("{id}", session_id)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke HAR v3 + theft filter via gRPC + MinIO")
    parser.add_argument(
        "session",
        help="Id de sesión (ej. 6f0c2a) o prefijo completo (ej. sessions/6f0c2a)",
    )
    parser.add_argument("chunk", help="chunk_003")
    parser.add_argument("--bucket", default=os.environ.get("KANVIS_MINIO_BUCKET", "pilot"))
    parser.add_argument("--host", default=os.environ.get("KANVIS_HAND_HOST", "127.0.0.1"))
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("KANVIS_HARHOI_PORT", os.environ.get("KANVIS_HAND_PORT", "55551"))),
    )
    parser.add_argument(
        "--session-prefix-template",
        default=os.environ.get("KANVIS_SESSION_PREFIX_TEMPLATE", "sessions/{id}"),
    )
    parser.add_argument(
        "--next-chunk-status",
        default="auto",
        choices=("auto", "ready", "not_ready", "session_ended", "missing_on_disk", "invalid"),
    )
    parser.add_argument("--har-only", action="store_true", help="Solo RunHarV3")
    parser.add_argument("--out", type=Path, default=None, help="Escribir JSONs a este fichero")
    args = parser.parse_args(argv)

    prefix = session_prefix_from_id(args.session, args.session_prefix_template)
    chunk = args.chunk.strip()
    if not chunk.startswith("chunk_"):
        print("error: chunk debe ser chunk_NNN", file=sys.stderr)
        return 2

    target = f"{args.host}:{args.port}"
    print(f"gRPC {target}  bucket={args.bucket}  prefix={prefix}  chunk={chunk}")

    channel = grpc.insecure_channel(target)
    stub = pb_grpc.HandInferenceStub(channel)
    out: dict = {}

    try:
        grpc.channel_ready_future(channel).result(timeout=10)
    except grpc.FutureTimeoutError:
        print(f"error: no hay servicio en {target} (¿./deploy.sh up?)", file=sys.stderr)
        return 2

    har = stub.RunHarV3(
        pb.ChunkRequest(bucket=args.bucket, session_prefix=prefix, chunk_id=chunk)
    )
    har_body = json.loads(har.json)
    out["har_v3"] = {"exit_code": har.exit_code, "body": har_body}
    print("\n=== RunHarV3 ===")
    print(f"exit_code={har.exit_code}")
    print(json.dumps(har_body, ensure_ascii=False, indent=2))

    if har.exit_code != 0:
        if args.out:
            args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 1

    if args.har_only:
        if args.out:
            args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return 0

    flt = stub.RunTheftFilter(
        pb.TheftFilterRequest(
            bucket=args.bucket,
            session_prefix=prefix,
            chunk_id=chunk,
            har_json=har.json,
            next_chunk_status=args.next_chunk_status,
        )
    )
    flt_body = json.loads(flt.json)
    out["theft_filter"] = {"exit_code": flt.exit_code, "body": flt_body}
    print("\n=== RunTheftFilter ===")
    print(f"exit_code={flt.exit_code}")
    print(json.dumps(flt_body, ensure_ascii=False, indent=2))

    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if flt.exit_code == 0:
        print(
            f"\nOK  verdict={flt_body.get('verdict')}  "
            f"reason={flt_body.get('reason')}  "
            f"confidence={flt_body.get('confidence', '—')}"
        )
        return 0
    print(f"\nFAIL  exit_code={flt.exit_code}  reason={flt_body.get('reason')}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())