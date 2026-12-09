"""Resolve a bare Kanvis session id to the full MinIO prefix (tenant/store/camera/session)."""
from __future__ import annotations

import os
from typing import TYPE_CHECKING

from service.materialize import RequestError

if TYPE_CHECKING:
    from service.store import ObjectStore

_CACHE: dict[tuple[str, str, str], str] = {}


class SessionNotFound(RequestError):
    pass


def normalize_session_id(session_id: str) -> str:
    return session_id.strip().lower().replace("-", "")


def search_root() -> str:
    return os.environ.get("KANVIS_SESSION_SEARCH_ROOT", "sessions/cliente-demo").strip().strip("/")


def _list_child_names(store: ObjectStore, bucket: str, prefix: str) -> list[str]:
    prefix = prefix.strip("/")
    pfx = f"{prefix}/" if prefix else ""
    children: set[str] = set()
    for key in store.list_prefix(bucket, prefix):
        if not key.startswith(pfx):
            continue
        rest = key[len(pfx) :]
        if not rest:
            continue
        children.add(rest.split("/")[0])
    return sorted(children)


def _find_under(store: ObjectStore, bucket: str, session_norm: str, root: str) -> str | None:
    for store_id in _list_child_names(store, bucket, root):
        store_path = f"{root}/{store_id}"
        for camera_id in _list_child_names(store, bucket, store_path):
            camera_path = f"{store_path}/{camera_id}"
            for session_id in _list_child_names(store, bucket, camera_path):
                if normalize_session_id(session_id) == session_norm:
                    return f"{camera_path}/{session_id}"
    return None


def resolve_session_prefix(store: ObjectStore, bucket: str, session_prefix_or_id: str) -> str:
    """Return a full session prefix, resolving a bare session id when needed."""
    raw = session_prefix_or_id.strip().strip("/")
    if not raw:
        raise RequestError("session_prefix is empty")

    parts = raw.split("/")
    if len(parts) > 1:
        keys = store.list_prefix(bucket, raw)
        if keys:
            return raw
        raw = parts[-1]

    norm = normalize_session_id(raw)
    root = search_root()
    cache_key = (bucket, root, norm)
    if cache_key in _CACHE:
        return _CACHE[cache_key]

    found = _find_under(store, bucket, norm, root)
    if not found:
        raise SessionNotFound(
            f"session {raw!r} not found under {root}/ "
            "(layout: sessions/<tenant>/<supermarket>/<camera>/<session_id>/chunk_…/)"
        )
    _CACHE[cache_key] = found
    return found