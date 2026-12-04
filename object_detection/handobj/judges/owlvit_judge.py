"""Zero-shot object queries on hand crop: OWLv2 (default) or legacy OWL-ViT."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from handobj.geometry.hand_roi import map_box_to_full
from handobj.judges.base import JudgeResult

# (model_id, model, processor)
_cache: tuple[str, Any, Any] | None = None


def _backend_for(model_id: str, cfg: dict) -> str:
    explicit = str(cfg.get("backend") or "").lower()
    if explicit in ("owlv2", "owlvit", "owl-vit"):
        return "owlv2" if explicit == "owlv2" else "owlvit"
    mid = model_id.lower()
    if "owlv2" in mid or "owl-v2" in mid:
        return "owlv2"
    return "owlvit"


def _lazy_load(model_id: str, backend: str):
    global _cache
    key = f"{backend}:{model_id}"
    if _cache is not None and _cache[0] == key:
        return _cache[1], _cache[2]
    import torch

    if backend == "owlv2":
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        processor = Owlv2Processor.from_pretrained(model_id)
        model = Owlv2ForObjectDetection.from_pretrained(model_id)
    else:
        from transformers import OwlViTForObjectDetection, OwlViTProcessor

        processor = OwlViTProcessor.from_pretrained(model_id)
        model = OwlViTForObjectDetection.from_pretrained(model_id)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev).eval()
    _cache = (key, model, processor)
    return model, processor


def available() -> bool:
    try:
        import torch  # noqa: F401
        from transformers import Owlv2ForObjectDetection, OwlViTForObjectDetection  # noqa: F401

        return True
    except ImportError:
        return False


def run_owlvit(
    bgr: np.ndarray,
    hand_roi: tuple[int, int, int, int],
    *,
    cfg: dict,
) -> JudgeResult:
    if not cfg.get("enabled", True):
        return JudgeResult("owlvit", "unknown", 0.0, extra={"disabled": True})
    if not available():
        return JudgeResult("owlvit", "unknown", 0.0, extra={"reason": "no_torch_transformers"})
    try:
        import torch
        from PIL import Image

        model_id = str(
            cfg.get("model_id", "google/owlv2-base-patch16-ensemble")
        )
        backend = _backend_for(model_id, cfg)
        model, processor = _lazy_load(model_id, backend)
        queries = list(
            cfg.get("queries")
            or ["a product in hand", "a bottle or package held in hand", "an empty hand"]
        )
        thresh = float(cfg.get("score_thresh", 0.12))
        x0, y0, x1, y1 = hand_roi
        scale = int(cfg.get("upscale", 3))
        crop = bgr[y0:y1, x0:x1]
        if crop.size == 0:
            return JudgeResult("owlvit", "unknown", 0.0)
        if scale > 1:
            crop = cv2.resize(
                crop,
                (max(32, crop.shape[1] * scale), max(32, crop.shape[0] * scale)),
                interpolation=cv2.INTER_CUBIC,
            )
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb)
        texts = [queries]
        inputs = processor(text=texts, images=pil, return_tensors="pt")
        dev = next(model.parameters()).device
        inputs = {k: v.to(dev) for k, v in inputs.items()}
        with torch.no_grad():
            out = model(**inputs)
        target_sizes = torch.tensor([[pil.height, pil.width]], device=dev)
        results = processor.post_process_object_detection(
            outputs=out, target_sizes=target_sizes, threshold=thresh
        )[0]
        boxes = results["boxes"].cpu().numpy()
        scores = results["scores"].cpu().numpy()
        labels = results["labels"].cpu().numpy()
        holding_idx: list[int] = []
        empty_idx: list[int] = []
        for i, lab in enumerate(labels):
            q = queries[int(lab)] if int(lab) < len(queries) else ""
            ql = q.lower()
            if "empty" in ql:
                empty_idx.append(i)
            else:
                holding_idx.append(i)
        best_hold = -1.0
        best_box = None
        for i in holding_idx:
            if scores[i] > best_hold:
                best_hold = float(scores[i])
                bx = (boxes[i] / max(scale, 1)).tolist()
                best_box = map_box_to_full(tuple(bx), hand_roi)
        best_empty = max([float(scores[i]) for i in empty_idx], default=0.0)
        extra = {
            "queries": queries,
            "model_id": model_id,
            "backend": backend,
        }
        if best_hold >= thresh and best_hold > best_empty and best_box is not None:
            return JudgeResult(
                "owlvit",
                "holding",
                best_hold,
                best_box,
                extra={**extra, "empty_score": best_empty},
            )
        if best_empty >= thresh and best_empty > best_hold:
            return JudgeResult(
                "owlvit",
                "empty",
                best_empty,
                extra={**extra, "holding_score": best_hold},
            )
        return JudgeResult(
            "owlvit",
            "unknown",
            max(best_hold, best_empty),
            extra=extra,
        )
    except Exception as exc:  # pragma: no cover
        return JudgeResult("owlvit", "unknown", 0.0, extra={"error": str(exc)[:200]})