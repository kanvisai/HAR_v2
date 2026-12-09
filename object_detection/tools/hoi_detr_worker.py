#!/usr/bin/env python3
"""
Persistent HOI-DETR inference worker (JSON lines on stdin/stdout).

Must run inside the isolated HOI-DETR environment (mmdet + mmcv), NOT the
HAR/object_detection venv. Logs go to stderr; stdout is JSON only.

  python hoi_detr_worker.py --repo /path/HOI-DETR --checkpoint checkpoints/epoch_5.pth
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path

_JSON_OUT = sys.stdout
sys.stdout = sys.stderr
_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))


def _emit(payload: dict) -> None:
    _JSON_OUT.write(json.dumps(payload, ensure_ascii=False) + "\n")
    _JSON_OUT.flush()


def _prepare_paths(repo: Path) -> None:
    repo = repo.resolve()
    demo = repo / "demo"
    for p in (repo, demo):
        s = str(p)
        if s not in sys.path:
            sys.path.insert(0, s)
    os.chdir(repo)


def _patch_mmcv_nms_fp32() -> None:
    """soft_nms in mmcv fails on float16 boxes/scores under HOI_DETR_FP16 autocast."""
    import importlib

    import mmcv.ops as mmcv_ops
    import torch

    if getattr(mmcv_ops, "_kanvis_fp32_batched_nms", False):
        return
    if not callable(getattr(mmcv_ops, "batched_nms", None)):
        return

    _orig = mmcv_ops.batched_nms

    def batched_nms(boxes, scores, idxs, nms_cfg, class_agnostic=False):
        if torch.is_tensor(boxes) and boxes.dtype == torch.float16:
            boxes = boxes.float()
        if torch.is_tensor(scores) and scores.dtype == torch.float16:
            scores = scores.float()
        return _orig(boxes, scores, idxs, nms_cfg, class_agnostic=class_agnostic)

    mmcv_ops.batched_nms = batched_nms
    mmcv_ops._kanvis_fp32_batched_nms = True
    try:
        nms_py = importlib.import_module("mmcv.ops.nms")
        if hasattr(nms_py, "batched_nms"):
            nms_py.batched_nms = batched_nms  # type: ignore[attr-defined]
    except ImportError:
        pass


def _box_list(box) -> list[float]:
    arr = box.tolist() if hasattr(box, "tolist") else list(box)
    return [float(x) for x in arr]


def build_model(repo: Path, config: str, checkpoint: str, device: str):
    _prepare_paths(repo)
    import importlib

    _patch_mmcv_nms_fp32()
    from mmdet.apis import init_detector
    from mmdet.datasets.pipelines import Compose

    importlib.import_module("projects")
    from helpers import find_interaction_branch

    cfg_path = Path(config)
    if not cfg_path.is_file():
        cfg_path = repo / config
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_file():
        ckpt_path = repo / checkpoint
    if not cfg_path.is_file():
        raise FileNotFoundError(f"config not found: {config} (repo={repo})")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"checkpoint not found: {checkpoint}")

    model = init_detector(str(cfg_path), str(ckpt_path), device=device)
    model.eval()
    pipeline = Compose(model.cfg.data.test.pipeline)
    branch = find_interaction_branch(model.query_head, verbose=True)
    return model, pipeline, branch


def _use_fp16(device: str) -> bool:
    if not str(device).startswith("cuda"):
        return False
    return os.environ.get("HOI_DETR_FP16", "0").strip().lower() in {"1", "true", "yes"}


def _gpu_batch_enabled() -> bool:
    return os.environ.get("HOI_DETR_GPU_BATCH", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _gpu_forward_batch_max() -> int:
    """Max images per CUDA forward (ViT-L 768² ~4 on 32GB; IPC batch can be larger)."""
    raw = os.environ.get("HOI_DETR_GPU_BATCH_MAX", "4").strip()
    try:
        return max(1, int(raw))
    except ValueError:
        return 4


def _package_detection_payload(branch, dets, embeds) -> dict:
    from helpers import call_interaction

    detections = []
    for i, d in enumerate(dets):
        detections.append(
            {
                "index": i,
                "box": _box_list(d["box"]),
                "score": float(d["score"]),
                "class_id": int(d["class_id"]),
                "class_name": str(d["class_name"]),
                "query_idx": int(d["query_idx"]),
            }
        )
    hands = [d for d in dets if int(d["class_id"]) == 0]
    firsts = [d for d in dets if int(d["class_id"]) == 1]
    seconds = [d for d in dets if int(d["class_id"]) == 2]
    index_of = {id(d): i for i, d in enumerate(dets)}
    hf = []
    fs = []
    for h in hands:
        for f in firsts:
            interacts, prob = call_interaction(
                branch, embeds[h["query_idx"]], embeds[f["query_idx"]]
            )
            if interacts:
                hf.append(
                    {
                        "a": int(index_of[id(h)]),
                        "b": int(index_of[id(f)]),
                        "prob": float(prob),
                    }
                )
    for f in firsts:
        for so in seconds:
            interacts, prob = call_interaction(
                branch, embeds[f["query_idx"]], embeds[so["query_idx"]]
            )
            if interacts:
                fs.append(
                    {
                        "a": int(index_of[id(f)]),
                        "b": int(index_of[id(so)]),
                        "prob": float(prob),
                    }
                )
    return {"detections": detections, "hf": hf, "fs": fs}


def infer_image(model, pipeline, branch, image_path: str, device: str, score_thr: float, nms_iou: float):
    import time

    import torch
    from configs import CLASS_NAMES
    from helpers import run_inference

    t0 = time.perf_counter()
    with torch.cuda.amp.autocast(enabled=_use_fp16(device)):
        dets, embeds = run_inference(
            model,
            pipeline,
            image_path,
            device=device,
            class_names=CLASS_NAMES,
            score_thr=score_thr,
            nms_iou=nms_iou,
        )
    payload = _package_detection_payload(branch, dets, embeds)
    infer_ms = (time.perf_counter() - t0) * 1000.0
    return {**payload, "infer_ms": round(infer_ms, 2), "gpu_batch": False}


def infer_images_batched(
    model,
    pipeline,
    branch,
    image_paths: list[str],
    device: str,
    score_thr: float,
    nms_iou: float,
) -> tuple[list[dict], float, bool]:
    import time

    import torch
    from configs import CLASS_NAMES

    existing: list[str] = []
    missing_idx: dict[int, dict] = {}
    for i, raw in enumerate(image_paths):
        p = str(raw)
        if Path(p).is_file():
            existing.append(p)
        else:
            missing_idx[i] = {"ok": False, "error": f"missing_file: {p}"}

    if not existing:
        return (
            [missing_idx[i] for i in sorted(missing_idx)],
            0.0,
            False,
            None,
        )

    t0 = time.perf_counter()
    used_gpu_batch = False
    pairs = None
    gpu_batch_error: str | None = None
    if _gpu_batch_enabled() and len(existing) > 1:
        try:
            from hoi_detr_inference_batch import run_inference_batch_split

            max_gpu = _gpu_forward_batch_max()
            pair_chunks: list = []
            with torch.cuda.amp.autocast(enabled=_use_fp16(device)):
                for start in range(0, len(existing), max_gpu):
                    sub = existing[start : start + max_gpu]
                    pair_chunks.extend(
                        run_inference_batch_split(
                            model,
                            pipeline,
                            sub,
                            device,
                            CLASS_NAMES,
                            score_thr=score_thr,
                            nms_iou=nms_iou,
                        )
                    )
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
            pairs = pair_chunks
            used_gpu_batch = True
        except Exception as exc:
            gpu_batch_error = f"{type(exc).__name__}: {exc}"[:500]
            traceback.print_exc()
            pairs = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    built: list[dict] = []
    if pairs is not None:
        if len(pairs) != len(existing):
            gpu_batch_error = (
                gpu_batch_error
                or f"batch_count_mismatch got {len(pairs)} want {len(existing)}"
            )
            pairs = None
        else:
            for dets, embeds in pairs:
                built.append(_package_detection_payload(branch, dets, embeds))
    if pairs is None:
        for p in existing:
            built.append(
                infer_image(model, pipeline, branch, p, device, score_thr, nms_iou)
            )
            built[-1].pop("gpu_batch", None)

    wall_ms = (time.perf_counter() - t0) * 1000.0
    per = wall_ms / max(1, len(existing))
    results: list[dict] = []
    bi = 0
    for i in range(len(image_paths)):
        if i in missing_idx:
            results.append(missing_idx[i])
            continue
        item = dict(built[bi])
        item["infer_ms"] = round(per, 2)
        item["gpu_batch"] = used_gpu_batch
        results.append(item)
        bi += 1
    return results, wall_ms, used_gpu_batch, gpu_batch_error


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument(
        "--config",
        default="projects/configs/co_dino_vit/co_dino_5scale_vit_large_coco_with_relation_only_all_losses_custom.py",
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--device", default="")
    args = parser.parse_args()
    repo = Path(args.repo)
    ckpt = Path(args.checkpoint)
    if not ckpt.is_file():
        ckpt = repo / args.checkpoint
    device = args.device
    if not device:
        try:
            import torch

            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    try:
        model, pipeline, branch = build_model(repo, args.config, str(ckpt), device)
    except Exception as exc:
        tb = traceback.format_exc()
        _emit(
            {
                "ok": False,
                "ready": False,
                "error": f"load_failed: {type(exc).__name__}: {exc!r}",
                "traceback": tb[-6000:],
            }
        )
        traceback.print_exc()
        return 1
    _emit({"ok": True, "ready": True, "device": device})
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit({"ok": False, "error": f"bad_json: {exc}"})
            continue
        cmd = str(msg.get("cmd") or "")
        if cmd in ("shutdown", "quit"):
            _emit({"ok": True, "bye": True})
            return 0
        if cmd == "ping":
            _emit({"ok": True, "pong": True})
            continue
        if cmd == "infer_batch":
            paths = msg.get("image_paths") or []
            if not paths:
                _emit({"ok": True, "results": [], "infer_ms": 0.0, "gpu_batch": False})
                continue
            score_thr = float(msg.get("score_thr", 0.3))
            nms_iou = float(msg.get("nms_iou", 0.5))
            try:
                batch_out, total_ms, gpu_batch, gpu_batch_error = infer_images_batched(
                    model,
                    pipeline,
                    branch,
                    [str(p) for p in paths],
                    device,
                    score_thr,
                    nms_iou,
                )
                payload = {
                    "ok": True,
                    "results": batch_out,
                    "infer_ms": round(total_ms, 2),
                    "gpu_batch": gpu_batch,
                }
                if gpu_batch_error:
                    payload["gpu_batch_error"] = gpu_batch_error
                _emit(payload)
            except Exception as exc:
                traceback.print_exc()
                _emit({"ok": False, "error": str(exc)})
            continue
        if cmd != "infer":
            _emit({"ok": False, "error": f"unknown_cmd: {cmd}"})
            continue
        image_path = msg.get("image_path")
        if not image_path:
            _emit({"ok": False, "error": "missing_image_path"})
            continue
        image_path = str(image_path)
        if not Path(image_path).is_file():
            _emit({"ok": False, "error": f"missing_file: {image_path}"})
            continue
        score_thr = float(msg.get("score_thr", 0.3))
        nms_iou = float(msg.get("nms_iou", 0.5))
        try:
            out = infer_image(
                model, pipeline, branch, image_path, device, score_thr, nms_iou
            )
            _emit({"ok": True, **out})
        except Exception as exc:
            traceback.print_exc()
            _emit({"ok": False, "error": str(exc)})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
