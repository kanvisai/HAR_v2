"""HOI-DETR (Hands23 successor) via an isolated worker process."""
from __future__ import annotations

import json
import os
import select
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from handobj.geometry.wrist_crop import WristCrop, map_box_from_square
from handobj.judges.base import JudgeResult

ROOT = Path(__file__).resolve().parents[2]
WORKER_SCRIPT = ROOT / "tools" / "hoi_detr_worker.py"
_DEFAULT_CONFIG = (
    "projects/configs/co_dino_vit/"
    "co_dino_5scale_vit_large_coco_with_relation_only_all_losses_custom.py"
)

_lock = threading.Lock()
_client: "_WorkerClient | None" = None
_client_key: tuple | None = None


@dataclass
class _InferStats:
    device: str = ""
    worker_ready_s: float = 0.0
    infer_calls: int = 0
    infer_wall_s: float = 0.0
    infer_gpu_ms: float = 0.0
    infer_max_wall_s: float = 0.0


_infer_stats = _InferStats()
_infer_stats_lock = threading.Lock()
_startup_error: str | None = None
_startup_key: tuple | None = None
_worker_start_attempts = 0


def reset_infer_stats() -> None:
    global _startup_error, _startup_key, _worker_start_attempts
    with _infer_stats_lock:
        _infer_stats.device = ""
        _infer_stats.worker_ready_s = 0.0
        _infer_stats.infer_calls = 0
        _infer_stats.infer_wall_s = 0.0
        _infer_stats.infer_gpu_ms = 0.0
        _infer_stats.infer_max_wall_s = 0.0
    with _lock:
        _startup_error = None
        _startup_key = None
        _worker_start_attempts = 0


def infer_stats_snapshot() -> dict[str, Any]:
    with _infer_stats_lock:
        st = _infer_stats
        calls = st.infer_calls
        frames_denom = max(1, calls)
        return {
            "device": st.device or None,
            "worker_ready_s": round(st.worker_ready_s, 3),
            "worker_start_attempts": _worker_start_attempts,
            "worker_start_error": _startup_error,
            "infer_calls": calls,
            "infer_wall_s": round(st.infer_wall_s, 3),
            "infer_gpu_ms_total": round(st.infer_gpu_ms, 1),
            "ms_per_infer_wall": round(1000.0 * st.infer_wall_s / frames_denom, 1) if calls else 0.0,
            "ms_per_infer_gpu": round(st.infer_gpu_ms / frames_denom, 1) if st.infer_gpu_ms else None,
            "infer_max_wall_s": round(st.infer_max_wall_s, 3),
        }


def resolve_paths(cfg: dict | None = None) -> dict[str, Path | str]:
    cfg = cfg or {}
    repo = (
        str(cfg.get("repo_root") or "").strip()
        or os.environ.get("HOI_DETR_ROOT", "").strip()
        or str(ROOT / "third_party" / "HOI-DETR")
    )
    python_bin = (
        str(cfg.get("python_bin") or "").strip()
        or os.environ.get("HOI_DETR_PYTHON", "").strip()
    )
    ckpt = (
        str(cfg.get("checkpoint") or "").strip()
        or os.environ.get("HOI_DETR_CHECKPOINT", "").strip()
    )
    repo_p = Path(repo).expanduser()
    if not ckpt:
        ckpt = str(repo_p / "checkpoints" / "epoch_5.pth")
    ckpt_p = Path(ckpt).expanduser()
    if not ckpt_p.is_file() and not ckpt_p.is_absolute():
        alt = repo_p / ckpt
        if alt.is_file():
            ckpt_p = alt
    config = str(cfg.get("model_config") or _DEFAULT_CONFIG)
    device = str(cfg.get("device") or os.environ.get("HOI_DETR_DEVICE", "")).strip()
    if not python_bin:
        python_bin = _guess_python()
    return {
        "repo": repo_p,
        "python_bin": python_bin,
        "checkpoint": ckpt_p,
        "model_config": config,
        "device": device,
        "worker": WORKER_SCRIPT,
    }


def _guess_python() -> str:
    home = Path.home()
    for candidate in (
        home / "miniforge3/envs/codetr/bin/python",
        home / "miniconda3/envs/codetr/bin/python",
        home / "mambaforge/envs/codetr/bin/python",
        home / "miniforge3/envs/hoi_detr/bin/python",
        home / "miniconda3/envs/hoi_detr/bin/python",
        home / "kanvis/piloto_v1/HOI-DETR/.venv/bin/python",
    ):
        if candidate.is_file():
            return str(candidate)
    return ""


def available(cfg: dict | None = None) -> bool:
    paths = resolve_paths(cfg)
    repo = paths["repo"]
    ckpt = paths["checkpoint"]
    py = paths["python_bin"]
    worker = paths["worker"]
    if not isinstance(repo, Path) or not (repo / "mmdet").is_dir():
        return False
    if not isinstance(ckpt, Path) or not ckpt.is_file():
        return False
    if not isinstance(worker, Path) or not worker.is_file():
        return False
    if py:
        return Path(str(py)).is_file() or shutil.which(str(py)) is not None
    return False


def _box_sides(box) -> tuple[float, float]:
    return float(box[2] - box[0]), float(box[3] - box[1])


def _associate_hand(
    detections: list[dict],
    wrist_xy: tuple[float, float],
    side_px: int,
    radius_frac: float,
    *,
    max_hand_side_px: float,
) -> dict | None:
    hands = [d for d in detections if int(d.get("class_id", -1)) == 0]
    if not hands:
        return None
    wx, wy = wrist_xy
    radius = float(radius_frac) * float(side_px)
    best = None
    best_d = 1e18
    for hand in hands:
        box = hand["box"]
        bw, bh = _box_sides(box)
        if max(bw, bh) > float(max_hand_side_px):
            continue
        cx = 0.5 * (box[0] + box[2])
        cy = 0.5 * (box[1] + box[3])
        dist = float(np.hypot(cx - wx, cy - wy))
        if dist < best_d:
            best_d = dist
            best = hand
    if best is None or best_d > radius:
        return None
    best = dict(best)
    best["assoc_dist"] = best_d
    return best


class _WorkerClient:
    def __init__(self, paths: dict[str, Path | str], load_timeout: float) -> None:
        py = str(paths["python_bin"])
        cmd = [
            py,
            str(paths["worker"]),
            "--repo",
            str(paths["repo"]),
            "--config",
            str(paths["model_config"]),
            "--checkpoint",
            str(paths["checkpoint"]),
        ]
        device = str(paths.get("device") or "")
        if device:
            cmd.extend(["--device", device])
        env = os.environ.copy()
        repo_s = str(paths["repo"])
        demo_s = f"{repo_s}/demo"
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{repo_s}{os.pathsep}{demo_s}{(os.pathsep + cur_pp) if cur_pp else ''}"
        t0 = time.perf_counter()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self._readline(timeout=load_timeout)
        self.ready_elapsed_s = time.perf_counter() - t0
        self.device = str((ready or {}).get("device") or paths.get("device") or "")
        if not ready or not ready.get("ok") or not ready.get("ready"):
            err = ready.get("error") if isinstance(ready, dict) else "worker_not_ready"
            tb = str((ready or {}).get("traceback") or "") if isinstance(ready, dict) else ""
            self.close()
            detail = str(err)
            if tb:
                detail += f"\n--- traceback ---\n{tb}"
            raise RuntimeError(detail)

    def _readline(self, timeout: float) -> dict:
        assert self.proc.stdout is not None
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout)
        if not ready:
            return {"ok": False, "error": f"timeout_{timeout}s"}
        line = self.proc.stdout.readline()
        if not line:
            return {"ok": False, "error": "worker_eof"}
        try:
            return json.loads(line)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"bad_worker_json: {exc}: {line[:200]}"}

    def infer(
        self,
        image_bgr: np.ndarray,
        *,
        score_thr: float,
        nms_iou: float,
        timeout: float,
    ) -> dict[str, Any]:
        if self.proc.poll() is not None:
            return {"ok": False, "error": f"worker_exited_{self.proc.returncode}"}
        fd, path = tempfile.mkstemp(suffix=".png")
        os.close(fd)
        try:
            if not cv2.imwrite(path, image_bgr):
                return {"ok": False, "error": "crop_write_failed"}
            assert self.proc.stdin is not None
            self.proc.stdin.write(
                json.dumps(
                    {
                        "cmd": "infer",
                        "image_path": path,
                        "score_thr": score_thr,
                        "nms_iou": nms_iou,
                    }
                )
                + "\n"
            )
            self.proc.stdin.flush()
            return self._readline(timeout=timeout)
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass

    def close(self) -> None:
        if self.proc.poll() is not None:
            return
        try:
            if self.proc.stdin:
                self.proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=8)
        except Exception:
            self.proc.kill()


def _get_client(cfg: dict) -> _WorkerClient:
    global _client, _client_key, _startup_error, _startup_key, _worker_start_attempts
    paths = resolve_paths(cfg)
    key = (
        str(paths["python_bin"]),
        str(paths["repo"]),
        str(paths["checkpoint"]),
        str(paths["device"]),
    )
    load_timeout = float(cfg.get("load_timeout_s", 180))
    with _lock:
        if _client is not None and _client_key == key:
            return _client
        if _startup_error is not None and _startup_key == key:
            raise RuntimeError(_startup_error)
        if _client is not None:
            _client.close()
            _client = None
        _worker_start_attempts += 1
        try:
            client = _WorkerClient(paths, load_timeout)
        except Exception as exc:
            _startup_error = str(exc)
            _startup_key = key
            raise
        with _infer_stats_lock:
            _infer_stats.device = client.device
            _infer_stats.worker_ready_s = client.ready_elapsed_s
        _startup_error = None
        _startup_key = None
        _client = client
        _client_key = key
        return _client


def shutdown() -> None:
    global _client, _client_key
    with _lock:
        if _client is not None:
            _client.close()
            _client = None
            _client_key = None


def warmup_worker(cfg: dict | None = None) -> dict[str, Any]:
    """Load the persistent HOI worker once (CUDA). Safe to call at process startup."""
    hoi_cfg = dict(cfg or {})
    if not hoi_cfg.get("enabled", True):
        return {"warmed": False, "reason": "disabled"}
    if not available(hoi_cfg):
        return {"warmed": False, "reason": "not_installed", "paths": _path_status(hoi_cfg)}
    reset_infer_stats()
    _get_client(hoi_cfg)
    snap = infer_stats_snapshot()
    return {"warmed": True, **snap}


def run_hoi_detr(
    bgr: np.ndarray,
    crop: WristCrop | None,
    *,
    cfg: dict,
) -> JudgeResult:
    if not cfg.get("enabled", True):
        return JudgeResult("hoi_detr", "unknown", 0.0, extra={"disabled": True})
    if crop is None:
        return JudgeResult("hoi_detr", "unknown", 0.0, extra={"reason": "hand_not_visible"})
    if not available(cfg):
        return JudgeResult(
            "hoi_detr",
            "unknown",
            0.0,
            extra={"reason": "hoi_detr_not_installed", "paths": _path_status(cfg)},
        )
    try:
        client = _get_client(cfg)
        t0 = time.perf_counter()
        resp = client.infer(
            crop.image,
            score_thr=float(cfg.get("score_thr", 0.3)),
            nms_iou=float(cfg.get("nms_iou", 0.5)),
            timeout=float(cfg.get("infer_timeout_s", 60)),
        )
        wall = time.perf_counter() - t0
        gpu_ms = float(resp.get("infer_ms") or 0.0) if isinstance(resp, dict) else 0.0
        with _infer_stats_lock:
            _infer_stats.infer_calls += 1
            _infer_stats.infer_wall_s += wall
            _infer_stats.infer_gpu_ms += gpu_ms
            if wall > _infer_stats.infer_max_wall_s:
                _infer_stats.infer_max_wall_s = wall
    except Exception as exc:
        return JudgeResult(
            "hoi_detr",
            "unknown",
            0.0,
            extra={"reason": "hoi_detr_worker_error", "error": str(exc)[:300]},
        )
    if not resp.get("ok"):
        return JudgeResult(
            "hoi_detr",
            "unknown",
            0.0,
            extra={
                "reason": "hoi_detr_worker_error",
                "error": str(resp.get("error", "infer_failed"))[:300],
            },
        )
    h_img, w_img = bgr.shape[:2]
    mapped: list[dict] = []
    for det in resp.get("detections") or []:
        box = map_box_from_square(
            det["box"],
            canvas_px=crop.canvas_px,
            origin_x=crop.origin_xy[0],
            origin_y=crop.origin_xy[1],
            side_px=crop.side_px,
            img_w=w_img,
            img_h=h_img,
        )
        item = dict(det)
        item["box"] = box
        mapped.append(item)
    max_hand = float(cfg.get("max_hand_box_px", 110))
    max_hand = min(max_hand, 0.32 * float(crop.side_px))
    hand = _associate_hand(
        mapped,
        crop.wrist_xy,
        crop.side_px,
        float(cfg.get("associate_radius_frac", 0.375)),
        max_hand_side_px=max_hand,
    )
    extra: dict[str, Any] = {
        "mode": "crop",
        "carried_wrist": crop.carried,
        "n_detections": len(mapped),
        "grasp": None,
        "contact_state": "none",
        "class_names": ["hand", "firstobject", "secondobject"],
    }
    if hand is None:
        extra["reason"] = "hand_not_associated"
        return JudgeResult("hoi_detr", "unknown", 0.0, extra=extra)

    extra["hand_box"] = list(hand["box"])
    extra["hand_score"] = float(hand["score"])
    extra["assoc_dist"] = float(hand.get("assoc_dist") or 0.0)
    hand_idx = int(hand.get("index", -1))
    best_obj = None
    best_prob = -1.0
    for link in resp.get("hf") or []:
        if int(link.get("a", -1)) != hand_idx:
            continue
        b_idx = int(link.get("b", -1))
        if b_idx < 0 or b_idx >= len(mapped):
            continue
        prob = float(link.get("prob", 0.0))
        if prob > best_prob:
            best_prob = prob
            best_obj = mapped[b_idx]
            extra["hf_prob"] = prob
    if best_obj is None:
        extra["contact_state"] = "none"
        return JudgeResult(
            "hoi_detr",
            "empty",
            float(hand["score"]),
            extra=extra,
        )

    extra["contact_state"] = "firstobject"
    extra["first_obj_score"] = float(best_obj.get("score", 0.0))
    ow, oh = _box_sides(best_obj["box"])
    max_obj = min(float(cfg.get("max_obj_box_px", 220)), 0.55 * float(crop.side_px))
    if max(ow, oh) > max_obj:
        extra["reason"] = "object_box_too_large"
        extra["contact_state"] = "none"
        return JudgeResult("hoi_detr", "unknown", float(hand["score"]), extra=extra)
    second = _second_for_first(mapped, resp.get("fs") or [], int(best_obj.get("index", -1)))
    if second is not None:
        extra["second_obj_box"] = list(second["box"])
        extra["second_obj_score"] = float(second.get("score", 0.0))
    score = float(min(hand["score"], best_obj.get("score", 1.0), best_prob if best_prob > 0 else 1.0))
    return JudgeResult(
        "hoi_detr",
        "holding",
        score,
        tuple(int(v) for v in best_obj["box"]),
        extra=extra,
    )


def _second_for_first(mapped: list[dict], fs: list[dict], first_idx: int) -> dict | None:
    best = None
    best_p = -1.0
    for link in fs:
        if int(link.get("a", -1)) != first_idx:
            continue
        b_idx = int(link.get("b", -1))
        if b_idx < 0 or b_idx >= len(mapped):
            continue
        prob = float(link.get("prob", 0.0))
        if prob > best_p:
            best_p = prob
            best = mapped[b_idx]
    return best


def _path_status(cfg: dict) -> dict:
    paths = resolve_paths(cfg)
    return {
        "repo": str(paths["repo"]),
        "repo_ok": (paths["repo"] / "mmdet").is_dir() if isinstance(paths["repo"], Path) else False,
        "checkpoint": str(paths["checkpoint"]),
        "checkpoint_ok": paths["checkpoint"].is_file() if isinstance(paths["checkpoint"], Path) else False,
        "python_bin": str(paths["python_bin"]),
    }
