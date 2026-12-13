"""gRPC server: C3 asks for HAR v3 or the theft filter; this process reads MinIO and returns JSON."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

_OD = Path(__file__).resolve().parents[1]
_REPO = _OD.parent
for _p in (_OD, _REPO / "har", _REPO / "har_frames"):
    _s = str(_p)
    if _s not in sys.path:
        sys.path.insert(0, _s)

import grpc

from service import kanvis_hand_pb2 as pb
from service import kanvis_hand_pb2_grpc as pb_grpc
from service.materialize import (
    ChunkNotFound,
    RequestError,
    chunk_poses_key,
    materialize_chunks,
    next_chunk_name,
    validate_bucket,
    validate_chunk_id,
    validate_prefix,
)
from service.session_resolve import resolve_session_prefix
from service.store import ObjectStore

_GPU_LOCK = threading.Lock()
_VALID_NEXT = {
    "auto",
    "ready",
    "not_ready",
    "session_ended",
    "missing_on_disk",
    "invalid",
}


def _json_reply(code: int, body: dict) -> pb.JsonReply:
    return pb.JsonReply(exit_code=code, json=json.dumps(body, ensure_ascii=False))


def _input_invalid(chunk_id: str, message: str, *, kind: str) -> pb.JsonReply:
    if kind == "har":
        body = {
            "chunk_id": chunk_id,
            "har_v3": "none",
            "error": {"code": "input_invalid", "message": message, "retryable": False},
        }
    else:
        body = {
            "schema_version": "1.0",
            "filter": "theft_candidate_hoi_har_v3",
            "chunk_id": chunk_id,
            "verdict": "indeterminate",
            "final": True,
            "reason": "input_invalid",
            "needs_next_chunk": False,
            "limitations": [
                "hoi_does_not_track_object_identity",
                "confidence_not_calibrated",
            ],
            "error": {"code": "input_invalid", "message": message, "retryable": False},
        }
    return _json_reply(10, body)


def _runtime_failure(chunk_id: str, message: str, *, kind: str) -> pb.JsonReply:
    if kind == "har":
        body = {
            "chunk_id": chunk_id,
            "har_v3": "none",
            "error": {"code": "har_v3_failed", "message": message, "retryable": True},
        }
        return _json_reply(20, body)
    body = {
        "schema_version": "1.0",
        "filter": "theft_candidate_hoi_har_v3",
        "chunk_id": chunk_id,
        "verdict": "indeterminate",
        "final": True,
        "reason": "hoi_failed",
        "needs_next_chunk": False,
        "limitations": [
            "hoi_does_not_track_object_identity",
            "confidence_not_calibrated",
        ],
        "error": {"code": "hoi_failed", "message": message, "retryable": True},
    }
    return _json_reply(20, body)


class HandInferenceServicer(pb_grpc.HandInferenceServicer):
    def __init__(self, store: ObjectStore, *, work_root: Path | None = None) -> None:
        self.store = store
        self.work_root = work_root

    def RunHarV3(self, request, context):
        started = time.perf_counter()
        try:
            bucket = validate_bucket(request.bucket)
            prefix = validate_prefix(
                resolve_session_prefix(self.store, bucket, request.session_prefix)
            )
            chunk_id = validate_chunk_id(request.chunk_id)
        except RequestError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        try:
            reply = self._run_har(bucket, prefix, chunk_id)
        except Exception as exc:
            reply = _failure_from_exception(exc, request.chunk_id, kind="har", context=context)
        _log("RunHarV3", request.chunk_id, reply.exit_code, started)
        return reply

    def RunTheftFilter(self, request, context):
        started = time.perf_counter()
        try:
            bucket = validate_bucket(request.bucket)
            prefix = validate_prefix(
                resolve_session_prefix(self.store, bucket, request.session_prefix)
            )
            chunk_id = validate_chunk_id(request.chunk_id)
            status = (request.next_chunk_status or "auto").strip()
            if status not in _VALID_NEXT:
                raise RequestError(
                    "next_chunk_status must be auto, ready, not_ready, "
                    "session_ended, missing_on_disk or invalid"
                )
            next_id = request.next_chunk_id.strip()
            if next_id:
                next_id = validate_chunk_id(next_id)
        except RequestError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))
        try:
            from theft_filter.json_output import JsonDetail, normalize_json_detail

            jd_raw = (request.json_detail or "").strip()
            json_detail: JsonDetail = normalize_json_detail(
                jd_raw if jd_raw else None,
                default=normalize_json_detail(
                    os.environ.get("THEFT_FILTER_JSON_DETAIL"),
                    default="minimal",
                ),
            )
            reply = self._run_filter(
                bucket,
                prefix,
                chunk_id,
                next_id=next_id,
                status=status,
                har_json=request.har_json,
                label_only=bool(request.label_only),
                lab_overlay=bool(request.lab_overlay),
                json_detail=json_detail,
            )
        except Exception as exc:
            reply = _failure_from_exception(exc, request.chunk_id, kind="filter", context=context)
        _log("RunTheftFilter", request.chunk_id, reply.exit_code, started)
        return reply

    def _run_har(self, bucket: str, prefix: str, chunk_id: str) -> pb.JsonReply:
        try:
            with self._workspace() as raw_dir:
                session_dir = Path(raw_dir)
                materialize_chunks(
                    self.store,
                    bucket=bucket,
                    session_prefix=prefix,
                    chunk_ids=[chunk_id],
                    dest=session_dir,
                )
                from har_v3_export import har_v3_chunk_report

                sink = io.StringIO()
                sys.stderr.write(f"RunHarV3 start chunk={chunk_id}\n")
                sys.stderr.flush()
                t_har = time.perf_counter()
                with contextlib.redirect_stdout(sink):
                    report = har_v3_chunk_report(session_dir / chunk_id)
                if isinstance(report, dict):
                    report = {
                        **report,
                        "timing": {"wall_s": round(time.perf_counter() - t_har, 3)},
                    }
                if sink.getvalue():
                    sys.stderr.write(sink.getvalue())
                    if not sink.getvalue().endswith("\n"):
                        sys.stderr.write("\n")
        except ChunkNotFound as exc:
            return _input_invalid(chunk_id, str(exc), kind="har")
        except RequestError as exc:
            return _input_invalid(chunk_id, str(exc), kind="har")
        return _json_reply(0, report)

    def _run_filter(
        self,
        bucket: str,
        prefix: str,
        chunk_id: str,
        *,
        next_id: str,
        status: str,
        har_json: str,
        label_only: bool,
        lab_overlay: bool = False,
        json_detail: str = "minimal",
    ) -> pb.JsonReply:
        download = [chunk_id]
        next_status = status
        include_next = False
        if status in {"auto", "ready"}:
            if not next_id:
                next_id = next_chunk_name(chunk_id)
            if self.store.exists(bucket, chunk_poses_key(prefix, next_id)):
                download.append(next_id)
                include_next = True
                if status == "auto":
                    next_status = "ready"
            elif status == "ready":
                next_status = "missing_on_disk"
                next_id = ""
            else:
                next_status = "not_ready"
                next_id = ""
        else:
            next_id = ""

        sys.stderr.write(
            f"RunTheftFilter start chunk={chunk_id} download={download} "
            f"next_id={next_id!r} next_status={next_status!r}\n"
        )
        sys.stderr.flush()

        try:
            with self._workspace() as raw_dir:
                session_dir = Path(raw_dir)
                materialize_chunks(
                    self.store,
                    bucket=bucket,
                    session_prefix=prefix,
                    chunk_ids=download,
                    dest=session_dir,
                )
                har_path = None
                if har_json.strip():
                    har_path = session_dir / "har_v3.json"
                    json.loads(har_json)
                    har_path.write_text(har_json, encoding="utf-8")
                from theft_filter.run import run_chunk

                next_dir = (session_dir / next_id) if include_next and next_id else None
                sys.stderr.write(f"RunTheftFilter HOI start chunk={chunk_id}\n")
                sys.stderr.flush()
                with _GPU_LOCK:
                    result = run_chunk(
                        session_dir / chunk_id,
                        next_chunk_dir=next_dir,
                        next_status=next_status,
                        har_json=har_path,
                        label_only=label_only,
                        lab_overlay=lab_overlay,
                        json_detail=json_detail,  # type: ignore[arg-type]
                    )
        except ChunkNotFound as exc:
            return _input_invalid(chunk_id, str(exc), kind="filter")
        except RequestError as exc:
            return _input_invalid(chunk_id, str(exc), kind="filter")
        except json.JSONDecodeError as exc:
            return _input_invalid(chunk_id, f"har_json is not JSON: {exc}", kind="filter")
        code = int(result.pop("exit_code", 0))
        timing = result.get("timing")
        if isinstance(timing, dict):
            hoi = timing.get("hoi") if isinstance(timing.get("hoi"), dict) else {}
            sys.stderr.write(
                f"RunTheftFilter timing wall={timing.get('wall_s')}s "
                f"wall_no_worker_load={timing.get('wall_s_excluding_hoi_worker_load')}s "
                f"har_v3_s={timing.get('har_v3_s')}s "
                f"hoi_infer_s={timing.get('hoi_infer_s')}s "
                f"hoi_device={hoi.get('device')} "
                f"hoi_reused={hoi.get('worker_reused')} "
                f"hoi_calls={timing.get('hoi_infer_calls')} "
                f"hoi_ipc_batches={hoi.get('infer_ipc_batches')} "
                f"batch_size={hoi.get('batch_size')} "
                f"ms_per_infer_gpu={hoi.get('ms_per_infer_gpu')} "
                f"worker_load_this_request={hoi.get('worker_ready_s_this_request')}s "
                f"worker_start_error={hoi.get('worker_start_error')}\n"
            )
            sys.stderr.flush()
        return _json_reply(code, result)

    def _workspace(self):
        return tempfile.TemporaryDirectory(prefix="kanvis-harhoi-", dir=self.work_root)


def _failure_from_exception(exc: BaseException, chunk_id: str, *, kind: str, context) -> pb.JsonReply:
    code = getattr(exc, "code", None)
    if code in {"NoSuchKey", "NoSuchObject"}:
        return _input_invalid(chunk_id, str(exc), kind=kind)
    if _is_storage_down(exc):
        context.abort(grpc.StatusCode.UNAVAILABLE, str(exc))
    return _runtime_failure(chunk_id, str(exc), kind=kind)


def _is_storage_down(exc: BaseException) -> bool:
    code = getattr(exc, "code", None)
    if code in {"NoSuchKey", "NoSuchObject"}:
        return False
    name = type(exc).__name__
    module = type(exc).__module__
    if name in {"S3Error", "ServerError", "ConnectionError", "MaxRetryError", "Timeout"}:
        return True
    return module.startswith("minio") or module.startswith("urllib3")


def _log(method: str, chunk_id: str, code: int, started: float) -> None:
    elapsed = (time.perf_counter() - started) * 1000.0
    sys.stderr.write(f"{method} chunk={chunk_id} exit={code} {elapsed:.0f}ms\n")


def serve(store: ObjectStore, *, host: str = "0.0.0.0", port: int = 50051) -> None:
    server = grpc.server(futures_threadpool(4))
    pb_grpc.add_HandInferenceServicer_to_server(HandInferenceServicer(store), server)
    bound = server.add_insecure_port(f"{host}:{port}")
    if bound == 0:
        raise RuntimeError(f"could not bind {host}:{port}")
    server.start()
    sys.stderr.write(f"kanvis-harhoi listening on {host}:{bound}\n")
    server.wait_for_termination()


def futures_threadpool(workers: int):
    from concurrent import futures

    return futures.ThreadPoolExecutor(max_workers=workers)


def store_from_env():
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
        raise RuntimeError("MINIO_ENDPOINT, MINIO_ACCESS_KEY and MINIO_SECRET_KEY are required")
    secure = os.environ.get("MINIO_SECURE", "1").strip().lower() in {"1", "true", "yes"}
    return MinioStore(Minio(endpoint, access_key=access, secret_key=secret, secure=secure))
