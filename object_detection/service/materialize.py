"""Download one Kanvis chunk (and the session sidecars) into the on-disk layout the pipelines expect."""
from __future__ import annotations

import re
from pathlib import Path

from service.store import ObjectStore

_CHUNK_RE = re.compile(r"^chunk_\d{1,6}(?:_\d{1,6})?$")
_SINGLE_CHUNK_RE = re.compile(r"^chunk_(\d{1,6})$")
_PREFIX_RE = re.compile(r"^[A-Za-z0-9_./-]{1,512}$")
_BUCKET_RE = re.compile(r"^[a-z0-9][a-z0-9.-]{1,61}[a-z0-9]$")

SESSION_SIDECARS = ("playback_poses.json", "merged.npy")
MAX_BYTES = 2 * 1024 * 1024 * 1024


class RequestError(ValueError):
    """Malformed RPC fields. The server maps this to INVALID_ARGUMENT."""


class ChunkNotFound(FileNotFoundError):
    def __init__(self, chunk_id: str, *, bucket: str = "", session_prefix: str = "") -> None:
        self.chunk_id = chunk_id
        self.bucket = bucket
        self.session_prefix = session_prefix
        where = f"s3://{bucket}/{session_prefix}/{chunk_id}/" if bucket and session_prefix else chunk_id
        super().__init__(
            f"chunk {chunk_id} not found in the session prefix "
            f"(expected objects under {where} with poses_full.npy and frames/)"
        )


def validate_bucket(bucket: str) -> str:
    bucket = bucket.strip()
    if not _BUCKET_RE.match(bucket):
        raise RequestError("bucket is not a valid MinIO bucket name")
    return bucket


def rpc_session_ref(session_id_or_prefix: str) -> str:
    """Value sent as ``session_prefix`` in gRPC (bare id or full MinIO prefix)."""
    return session_id_or_prefix.strip().strip("/")


def validate_prefix(prefix: str) -> str:
    prefix = prefix.strip().strip("/")
    if not prefix or ".." in prefix.split("/"):
        raise RequestError("session_prefix is empty or contains '..'")
    if not _PREFIX_RE.match(prefix):
        raise RequestError(
            "session_prefix has invalid characters (only A-Za-z0-9_./-); "
            "check session_prefix after resolve (KANVIS_SESSION_SEARCH_ROOT)"
        )
    return prefix


def validate_chunk_id(chunk_id: str) -> str:
    chunk_id = chunk_id.strip()
    if not _CHUNK_RE.fullmatch(chunk_id):
        raise RequestError("chunk_id must look like chunk_003 or chunk_001_002")
    return chunk_id


def next_chunk_name(chunk_id: str) -> str:
    match = _SINGLE_CHUNK_RE.fullmatch(chunk_id)
    if match is None:
        raise RequestError("next chunk only applies to chunk_NNN")
    nxt = int(match.group(1)) + 1
    width = len(match.group(1))
    return chunk_id[: match.start(1)] + f"{nxt:0{width}d}"


def chunk_poses_key(session_prefix: str, chunk_id: str) -> str:
    return f"{session_prefix}/{chunk_id}/poses_full.npy"


def materialize_chunks(
    store: ObjectStore,
    *,
    bucket: str,
    session_prefix: str,
    chunk_ids: list[str],
    dest: Path,
) -> Path:
    """Write ``dest/chunk_XXX/...`` plus optional session sidecars. Returns ``dest``."""
    dest.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    from handobj.io.chunk_resolve import minio_storage_chunk_prefix

    sp = session_prefix.strip("/")
    for chunk_id in chunk_ids:
        storage_name = minio_storage_chunk_prefix(
            sp, chunk_id, store=store, bucket=bucket
        )
        prefix = f"{sp}/{storage_name}"
        keys = store.list_prefix(bucket, prefix)
        if not keys:
            raise ChunkNotFound(chunk_id, bucket=bucket, session_prefix=session_prefix)
        for key in keys:
            rel = key[len(sp) :].lstrip("/")
            if not rel.startswith(storage_name + "/"):
                continue
            tail = rel[len(storage_name) + 1 :]
            target = dest / chunk_id / tail
            target.parent.mkdir(parents=True, exist_ok=True)
            payload = store.get(bucket, key)
            downloaded += len(payload)
            if downloaded > MAX_BYTES:
                raise RequestError("session download exceeds 2 GiB")
            target.write_bytes(payload)
        poses = dest / chunk_id / "poses_full.npy"
        frames = dest / chunk_id / "frames"
        if not poses.is_file() or not frames.is_dir():
            raise ChunkNotFound(chunk_id, bucket=bucket, session_prefix=session_prefix)
        from handobj.io.chunk_resolve import write_materialized_source_marker

        write_materialized_source_marker(dest / chunk_id, storage_name)
    for name in SESSION_SIDECARS:
        key = f"{session_prefix}/{name}"
        if not store.exists(bucket, key):
            continue
        payload = store.get(bucket, key)
        downloaded += len(payload)
        if downloaded > MAX_BYTES:
            raise RequestError("session download exceeds 2 GiB")
        (dest / name).write_bytes(payload)
    return dest
