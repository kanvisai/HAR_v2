#!/usr/bin/env python3
"""Lista chunks bajo un prefijo de sesión (misma conexión MinIO que el servicio gRPC)."""
from __future__ import annotations

import argparse
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

OD = Path(__file__).resolve().parents[1]
if str(OD) not in sys.path:
    sys.path.insert(0, str(OD))

from service.materialize import rpc_session_ref
from service.store_from_env import store_from_env
from service.session_resolve import resolve_session_prefix, search_root

_CHUNK_DIR = re.compile(r"^chunk_\d+$")


def _chunk_dirs(keys: list[str], session_prefix: str) -> list[str]:
    base = session_prefix.strip("/") + "/"
    found: set[str] = set()
    for key in keys:
        if not key.startswith(base):
            continue
        first = key[len(base) :].split("/", 1)[0]
        if _CHUNK_DIR.match(first):
            found.add(first)
    return sorted(found)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List Kanvis session objects in MinIO")
    parser.add_argument("session", help="session id o prefijo completo (sessions/...)")
    parser.add_argument(
        "--bucket",
        default=os.environ.get("KANVIS_MINIO_BUCKET", "kanvis-chunks"),
    )
    parser.add_argument("--chunk", default="", help="comprobar una clave concreta chunk_NNN")
    parser.add_argument("--max-keys", type=int, default=40, help="máx. claves a mostrar")
    args = parser.parse_args(argv)

    store = store_from_env()
    endpoint = os.environ.get("MINIO_ENDPOINT", "?")
    ref = rpc_session_ref(args.session)
    try:
        prefix = resolve_session_prefix(store, args.bucket, ref)
    except Exception as exc:
        print(f"MINIO_ENDPOINT={endpoint}")
        print(f"bucket={args.bucket}")
        print(f"session_ref={ref}")
        print(f"search_root={search_root()}")
        print(f"resolve_error={exc}")
        return 1

    print(f"MINIO_ENDPOINT={endpoint}")
    print(f"bucket={args.bucket}")
    print(f"session_ref={ref}")
    print(f"session_prefix={prefix}")

    keys = store.list_prefix(args.bucket, prefix)
    print(f"object_count_under_prefix={len(keys)}")

    chunks = _chunk_dirs(keys, prefix)
    if chunks:
        print(f"chunk_dirs ({len(chunks)}): " + ", ".join(chunks))
    else:
        print("chunk_dirs: (ninguno con patrón chunk_<dígitos>/)")

    if args.chunk:
        probe = f"{prefix}/{args.chunk.strip('/')}"
        probe_keys = store.list_prefix(args.bucket, probe)
        print(f"\nprobe prefix={probe}/  object_count={len(probe_keys)}")
        for key in probe_keys[:15]:
            print(f"  {key}")
        poses = f"{probe}/poses_full.npy"
        frames_guess = any("/frames/" in k for k in probe_keys)
        print(f"  poses_full.npy exists={store.exists(args.bucket, poses)}  has_frames={frames_guess}")

    if not keys:
        # ayuda: ¿hay algo un nivel arriba o con otro prefijo?
        parent = prefix.rsplit("/", 1)[0]
        if parent and parent != prefix:
            parent_keys = store.list_prefix(args.bucket, parent)
            by_child: dict[str, int] = defaultdict(int)
            root = parent.strip("/") + "/"
            for key in parent_keys:
                if not key.startswith(root):
                    continue
                child = key[len(root) :].split("/", 1)[0]
                by_child[child] += 1
            if by_child:
                print(f"\nHermanos bajo {parent}/ (conteo de objetos):")
                for name, count in sorted(by_child.items(), key=lambda x: (-x[1], x[0]))[:20]:
                    print(f"  {name}/  ({count} objects)")

    print("\nPrimeras claves bajo el prefijo:")
    for key in keys[: args.max_keys]:
        print(f"  {key}")
    if len(keys) > args.max_keys:
        print(f"  ... ({len(keys) - args.max_keys} más)")

    return 0 if keys else 1


if __name__ == "__main__":
    raise SystemExit(main())