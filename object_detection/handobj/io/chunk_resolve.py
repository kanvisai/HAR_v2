"""Elige la carpeta de pose de un chunk.

Por defecto se usa ``chunk_NNN`` (export original). ``chunk_NNN_fixed`` solo
si no hay original, o si ``KANVIS_PREFER_FIXED=1``. El remapeo de ``_fixed``
en el piloto dejó el esqueleto fuera del cuerpo.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

_LOGICAL = re.compile(r"^chunk_\d+$")
_FIXED = re.compile(r"^chunk_(\d+)_fixed$")
MINIO_SOURCE_MARKER = ".kanvis_minio_chunk_source"


def _chunk_sort(name: str) -> int:
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else 0


def chunk_dir_usable(path: Path) -> bool:
    return (
        path.is_dir()
        and (path / "poses_full.npy").is_file()
        and (path / "frames").is_dir()
    )


def logical_chunk_id_from_dirname(dirname: str) -> str | None:
    if _LOGICAL.match(dirname):
        return dirname
    m = _FIXED.match(dirname)
    if m:
        return f"chunk_{m.group(1)}"
    return None


def list_logical_chunk_ids(session_dir: Path) -> list[str]:
    session_dir = session_dir.expanduser().resolve()
    if not session_dir.is_dir():
        return []
    found: set[str] = set()
    for p in session_dir.iterdir():
        if not p.is_dir():
            continue
        lid = logical_chunk_id_from_dirname(p.name)
        if lid:
            found.add(lid)
    return sorted(found, key=_chunk_sort)


def prefer_fixed_chunk() -> bool:
    return os.environ.get("KANVIS_PREFER_FIXED", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def resolve_chunk_dir(session_dir: Path, chunk_id: str) -> Path:
    """
    Ruta al material del chunk (lógico ``chunk_001``).

    Original primero. ``_fixed`` si no hay original, o con ``KANVIS_PREFER_FIXED=1``.
    """
    session_dir = session_dir.expanduser().resolve()
    chunk_id = chunk_id.strip()
    if not _LOGICAL.match(chunk_id):
        raise ValueError(f"chunk_id inválido: {chunk_id!r}")
    fixed = session_dir / f"{chunk_id}_fixed"
    base = session_dir / chunk_id
    order = (fixed, base) if prefer_fixed_chunk() else (base, fixed)
    for candidate in order:
        if chunk_dir_usable(candidate):
            return candidate
    raise FileNotFoundError(
        f"no chunk usable for {chunk_id} under {session_dir} "
        f"(expected {chunk_id} or {chunk_id}_fixed with poses_full.npy + frames/)"
    )


def discover_chunk_paths(session_dir: Path) -> list[Path]:
    """Un path por chunk lógico, ya resuelto (_fixed si toca)."""
    return [resolve_chunk_dir(session_dir, cid) for cid in list_logical_chunk_ids(session_dir)]


def minio_storage_chunk_prefix(
    session_prefix: str,
    chunk_id: str,
    *,
    store,
    bucket: str,
) -> str:
    """Nombre de carpeta en MinIO. Original salvo ``KANVIS_PREFER_FIXED=1``."""
    sp = session_prefix.strip("/")
    fixed_name = f"{chunk_id}_fixed"
    original_poses = f"{sp}/{chunk_id}/poses_full.npy"
    fixed_poses = f"{sp}/{fixed_name}/poses_full.npy"

    def _has_fixed() -> bool:
        if store.exists(bucket, fixed_poses):
            return True
        listed = store.list_prefix(bucket, f"{sp}/{fixed_name}")
        return any(
            f"/{fixed_name}/" in k or k.startswith(fixed_name + "/") for k in listed
        )

    if prefer_fixed_chunk() and _has_fixed():
        return fixed_name
    if store.exists(bucket, original_poses):
        return chunk_id
    listed_orig = store.list_prefix(bucket, f"{sp}/{chunk_id}/")
    if listed_orig:
        return chunk_id
    if _has_fixed():
        return fixed_name
    return chunk_id


def read_materialized_source_marker(chunk_dir: Path) -> str | None:
    p = chunk_dir / MINIO_SOURCE_MARKER
    if not p.is_file():
        return None
    return p.read_text(encoding="utf-8").strip() or None


def write_materialized_source_marker(chunk_dir: Path, storage_name: str) -> None:
    chunk_dir.mkdir(parents=True, exist_ok=True)
    (chunk_dir / MINIO_SOURCE_MARKER).write_text(storage_name.strip() + "\n", encoding="utf-8")