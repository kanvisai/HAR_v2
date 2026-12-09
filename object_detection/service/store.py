"""Object storage used to fetch a Kanvis session. MinIO in production, a directory in tests."""
from __future__ import annotations

from pathlib import Path
from typing import Protocol


class ObjectStore(Protocol):
    def get(self, bucket: str, key: str) -> bytes: ...

    def exists(self, bucket: str, key: str) -> bool: ...

    def list_prefix(self, bucket: str, prefix: str) -> list[str]: ...


class DirStore:
    """Bucket layout on disk: ``root/bucket/key``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, bucket: str, key: str) -> Path:
        return self.root / bucket / key

    def get(self, bucket: str, key: str) -> bytes:
        path = self._path(bucket, key)
        if not path.is_file():
            raise FileNotFoundError(key)
        return path.read_bytes()

    def exists(self, bucket: str, key: str) -> bool:
        return self._path(bucket, key).is_file()

    def list_prefix(self, bucket: str, prefix: str) -> list[str]:
        prefix = prefix.strip("/")
        base = self.root / bucket
        if prefix:
            base = base / prefix
        if not base.is_dir():
            return []
        keys: list[str] = []
        for path in base.rglob("*"):
            if path.is_file():
                rel = path.relative_to(self.root / bucket).as_posix()
                keys.append(rel)
        return sorted(keys)


class MinioStore:
    def __init__(self, client) -> None:
        self.client = client

    def get(self, bucket: str, key: str) -> bytes:
        response = self.client.get_object(bucket, key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def exists(self, bucket: str, key: str) -> bool:
        from minio.error import S3Error

        try:
            self.client.stat_object(bucket, key)
            return True
        except S3Error as exc:
            if exc.code in {"NoSuchKey", "NoSuchObject", "NoSuchBucket"}:
                return False
            raise

    def list_prefix(self, bucket: str, prefix: str) -> list[str]:
        prefix = prefix.strip("/")
        if prefix:
            prefix = prefix + "/"
        return [
            obj.object_name
            for obj in self.client.list_objects(bucket, prefix=prefix, recursive=True)
            if not obj.object_name.endswith("/")
        ]
