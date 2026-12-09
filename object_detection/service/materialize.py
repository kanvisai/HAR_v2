"""Download one Kanvis chunk (and the session sidecars) into the on-disk layout the pipelines expect."""
from __future__ import annotations

import re
from pathlib import Path

from service.store import ObjectStore

_CHUNK_RE = re.compile(r"^chunk_\d{1,6}$")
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


def build_session_prefix(session_id: str, template: str) -> str:
    """Expand ``sessions/foo/{id}``; tolerate a stray ``}`` after ``{id}`` in .env."""
    session_id = session_id.strip().strip("/")
    if "/" in session_id:
        return session_id
    tpl = template.strip()
    tpl = tpl.replace("{id}}", "{id}")
    prefix = tpl.replace("{id}", session_id)
    if prefix.endswith("}") and "{" not in prefix:
        prefix = prefix[:-1]
    return prefix


def validate_prefix(prefix: str) -> str:
    prefix = prefix.strip().strip("/")
    if not prefix or ".." in prefix.split("/"):
        raise RequestError("session_prefix is empty or contains '..'")
    if not _PREFIX_RE.match(prefix):
        raise RequestError(
            "session_prefix has invalid characters (only A-Za-z0-9_./-); "
            "check KANVIS_SESSION_PREFIX_TEMPLATE in .env (use sessions/cliente-demo/{id})"
        )
    return prefix


def validate_chunk_id(chunk_id: str) -> str:
    chunk_id = chunk_id.strip()
    if not _CHUNK_RE.match(chunk_id):
        raise RequestError("chunk_id must look like chunk_003")
    return chunk_id


def next_chunk_name(chunk_id: str) -> str:
    match = re.search(r"(\d+)$", chunk_id)
    if match is None:
        raise RequestError("chunk_id must look like chunk_003")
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
    for chunk_id in chunk_ids:
        prefix = f"{session_prefix}/{chunk_id}"
        keys = store.list_prefix(bucket, prefix)
        if not keys:
            raise ChunkNotFound(chunk_id, bucket=bucket, session_prefix=session_prefix)
        for key in keys:
            rel = key[len(session_prefix) :].lstrip("/")
            if not rel.startswith(chunk_id + "/"):
                continue
            target = dest / rel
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
