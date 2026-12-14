"""Build ObjectStore from env (MinIO or dir). No gRPC/protobuf imports."""
from __future__ import annotations

import os
from pathlib import Path

from service.store import ObjectStore


def store_from_env() -> ObjectStore:
    kind = os.environ.get("KANVIS_STORE", "minio").strip().lower()
    if kind == "dir":
        from service.store import DirStore

        root = os.environ.get("KANVIS_DIR_ROOT", "").strip()
        if not root:
            raise RuntimeError("KANVIS_STORE=dir requires KANVIS_DIR_ROOT")
        return DirStore(Path(root))
    from minio import Minio

    from service.store import MinioStore

    endpoint = os.environ.get("MINIO_ENDPOINT", "").strip()
    endpoint = endpoint.removeprefix("https://").removeprefix("http://").strip("/")
    access = os.environ.get("MINIO_ACCESS_KEY", "")
    secret = os.environ.get("MINIO_SECRET_KEY", "")
    if not endpoint or not access or not secret:
        raise RuntimeError(
            "MINIO_ENDPOINT, MINIO_ACCESS_KEY and MINIO_SECRET_KEY are required"
        )
    secure = os.environ.get("MINIO_SECURE", "1").strip().lower() in {"1", "true", "yes"}
    return MinioStore(
        Minio(endpoint, access_key=access, secret_key=secret, secure=secure)
    )