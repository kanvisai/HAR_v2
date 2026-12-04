"""Local VLM judge (Qwen2-VL family) — JSON holding / empty / unknown."""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np

from handobj.geometry.hand_roi import context_crop, map_box_to_full
from handobj.judges.base import JudgeResult

_CACHE: tuple[str, object, object] | None = None

_DEFAULT_PROMPT = """You analyze a supermarket ceiling camera. Image 1: {side} hand crop.
Image 2: person context; red box = same hand. Is the hand holding an object?
Reply ONLY JSON: {{"label":"holding"|"empty"|"unknown","confidence":0-1,"object_bbox":[x1,y1,x2,y2]|null}}"""


def _prompt_text(cfg: dict, side: str) -> str:
    rel = cfg.get("prompt_path")
    root = Path(__file__).resolve().parents[2]
    if rel:
        p = Path(rel)
        if not p.is_file():
            p = root / rel
        if p.is_file():
            return p.read_text(encoding="utf-8").format(side=side)
    return _DEFAULT_PROMPT.format(side=side)


def available() -> bool:
    try:
        import torch  # noqa: F401
        from transformers import AutoProcessor  # noqa: F401

        return True
    except ImportError:
        return False


def _dual_prompt_text(cfg: dict) -> str:
    rel = cfg.get("dual_prompt_path") or cfg.get("prompt_path")
    root = Path(__file__).resolve().parents[2]
    if rel:
        p = Path(rel)
        if not p.is_file():
            p = root / rel
        if p.is_file() and "dual" in p.name:
            return p.read_text(encoding="utf-8")
        if p.is_file() and cfg.get("dual_hands"):
            dual_p = root / "configs/prompts/vlm_dual_hand_v1.txt"
            if dual_p.is_file():
                return dual_p.read_text(encoding="utf-8")
    dual_p = root / "configs/prompts/vlm_dual_hand_v1.txt"
    if dual_p.is_file():
        return dual_p.read_text(encoding="utf-8")
    return (
        'Reply JSON only: {"left_hand":bool,"right_hand":bool,"object":null,'
        '"confidence_left":0-1,"confidence_right":0-1}'
    )


def _vlm_generate(model, processor, images: list, prompt: str, cfg: dict) -> str:
    import torch

    messages = [
        {
            "role": "user",
            "content": [{"type": "image", "image": im} for im in images]
            + [{"type": "text", "text": prompt}],
        }
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text],
        images=images,
        padding=True,
        return_tensors="pt",
    )
    dev = next(model.parameters()).device
    inputs = inputs.to(dev)
    max_new = int(cfg.get("max_new_tokens", 180))
    with torch.no_grad():
        out_ids = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
    trimmed = [out_ids[len(inp) :] for inp, out_ids in zip(inputs.input_ids, out_ids)]
    return processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]


def _as_bool(val) -> bool | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "yes", "1"):
        return True
    if s in ("false", "no", "0"):
        return False
    return None


def _hand_from_dual(
    holding: bool | None,
    conf: float,
    *,
    side: str,
    visible: bool,
    cfg: dict,
    extra: dict,
) -> JudgeResult:
    if not visible:
        return JudgeResult(
            "vlm",
            "unknown",
            0.0,
            extra={**extra, "reason": "hand_not_visible", "side": side},
        )
    if holding is None:
        return JudgeResult("vlm", "unknown", conf, extra={**extra, "side": side})
    min_conf = float(cfg.get("min_confidence", 0.55))
    conf = float(np.clip(conf, 0.0, 1.0))
    if holding:
        if conf < min_conf:
            return JudgeResult(
                "vlm",
                "unknown",
                conf,
                extra={**extra, "reason": "low_conf", "side": side},
            )
        return JudgeResult(
            "vlm",
            "holding",
            conf,
            None,
            extra={**extra, "side": side, "dual_hands": True},
        )
    if conf >= min_conf * 0.75:
        return JudgeResult(
            "vlm",
            "empty",
            conf,
            extra={**extra, "side": side, "dual_hands": True},
        )
    return JudgeResult("vlm", "unknown", conf, extra={**extra, "side": side})


def run_vlm_dual_hands(
    strips_bgr: list[np.ndarray],
    *,
    left_visible: bool,
    right_visible: bool,
    cfg: dict,
) -> tuple[JudgeResult | None, JudgeResult | None]:
    """One VLM call for 320×160 strip(s), optional temporal sequence."""
    if not cfg.get("enabled", True):
        u = JudgeResult("vlm", "unknown", 0.0, extra={"disabled": True})
        return u, u
    if not available():
        u = JudgeResult("vlm", "unknown", 0.0, extra={"reason": "no_torch_transformers"})
        return u, u
    if not left_visible and not right_visible:
        return None, None
    try:
        from PIL import Image

        model_id = str(cfg.get("model_id", "Qwen/Qwen2.5-VL-7B-Instruct"))
        model, processor = _load_model(model_id)
        images = [
            Image.fromarray(cv2.cvtColor(s, cv2.COLOR_BGR2RGB)) for s in strips_bgr
        ]
        prompt = _dual_prompt_text(cfg)
        if len(images) > 1:
            prompt = (
                f"You receive {len(images)} dual-hand strips (oldest to newest).\n\n"
                + prompt
            )
        reply = _vlm_generate(model, processor, images, prompt, cfg)
        data = _parse_json_blob(reply)
        extra = {
            "model_id": model_id,
            "raw_reply": reply[:500],
            "object": data.get("object"),
            "dual_hands": True,
            "n_temporal": len(images),
        }
        l_hold = _as_bool(data.get("left_hand"))
        r_hold = _as_bool(data.get("right_hand"))
        l_conf = float(data.get("confidence_left") or data.get("confidence") or 0.7)
        r_conf = float(data.get("confidence_right") or data.get("confidence") or 0.7)
        left = _hand_from_dual(
            l_hold, l_conf, side="left", visible=left_visible, cfg=cfg, extra=extra
        )
        right = _hand_from_dual(
            r_hold, r_conf, side="right", visible=right_visible, cfg=cfg, extra=extra
        )
        return left, right
    except Exception as exc:  # pragma: no cover
        u = JudgeResult("vlm", "unknown", 0.0, extra={"error": str(exc)[:240]})
        return u, u


def _load_model(model_id: str):
    global _CACHE
    if _CACHE is not None and _CACHE[0] == model_id:
        return _CACHE[1], _CACHE[2]
    import torch

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    model_cls = None
    mid = model_id.lower()
    try:
        if "qwen2.5" in mid or "qwen2_5" in mid:
            from transformers import Qwen2_5_VLForConditionalGeneration as ModelCls
        else:
            from transformers import Qwen2VLForConditionalGeneration as ModelCls
        model_cls = ModelCls
    except ImportError:
        from transformers import AutoModelForVision2Seq as ModelCls

    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    load_kw: dict = {"trust_remote_code": True}
    if torch.cuda.is_available():
        load_kw["torch_dtype"] = dtype
        load_kw["device_map"] = "auto"
    else:
        load_kw["torch_dtype"] = dtype
    model = model_cls.from_pretrained(model_id, **load_kw)
    model.eval()
    _CACHE = (model_id, model, processor)
    return model, processor


def _parse_json_blob(text: str) -> dict:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}", text, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {"label": "unknown", "confidence": 0.0, "object_bbox": None}


def _bbox_in_crop(
    raw,
    crop_w: int,
    crop_h: int,
) -> tuple[float, float, float, float] | None:
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    mx = max(x0, y0, x1, y1)
    if mx <= 1.5:
        return (x0 * crop_w, y0 * crop_h, x1 * crop_w, y1 * crop_h)
    if mx <= 1000.0:
        return (
            x0 / 1000.0 * crop_w,
            y0 / 1000.0 * crop_h,
            x1 / 1000.0 * crop_w,
            y1 / 1000.0 * crop_h,
        )
    return (x0, y0, x1, y1)


def run_vlm(
    bgr: np.ndarray,
    hand_roi: tuple[int, int, int, int],
    *,
    side: str,
    person_bbox: tuple[int, int, int, int] | None,
    cfg: dict,
) -> JudgeResult:
    if not cfg.get("enabled", True):
        return JudgeResult("vlm", "unknown", 0.0, extra={"disabled": True})
    if not available():
        return JudgeResult("vlm", "unknown", 0.0, extra={"reason": "no_torch_transformers"})
    try:
        import torch
        from PIL import Image

        model_id = str(cfg.get("model_id", "Qwen/Qwen2-VL-2B-Instruct"))
        model, processor = _load_model(model_id)
        x0, y0, x1, y1 = hand_roi
        scale = int(cfg.get("upscale", 3))
        hand_crop = bgr[y0:y1, x0:x1]
        if hand_crop.size == 0:
            return JudgeResult("vlm", "unknown", 0.0)
        if scale > 1:
            hand_crop = cv2.resize(
                hand_crop,
                (
                    max(32, hand_crop.shape[1] * scale),
                    max(32, hand_crop.shape[0] * scale),
                ),
                interpolation=cv2.INTER_CUBIC,
            )
        h_img, w_img = bgr.shape[:2]
        cx0, cy0, cx1, cy1 = context_crop(
            person_bbox,
            w_img,
            h_img,
            expand=float(cfg.get("context_expand", 0.20)),
        )
        ctx = bgr[cy0:cy1, cx0:cx1].copy()
        rx0, ry0 = x0 - cx0, y0 - cy0
        rx1, ry1 = x1 - cx0, y1 - cy0
        cv2.rectangle(ctx, (rx0, ry0), (rx1, ry1), (0, 0, 255), 2, cv2.LINE_AA)
        pil_hand = Image.fromarray(cv2.cvtColor(hand_crop, cv2.COLOR_BGR2RGB))
        pil_ctx = Image.fromarray(cv2.cvtColor(ctx, cv2.COLOR_BGR2RGB))
        prompt = _prompt_text(cfg, side)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": pil_hand},
                    {"type": "image", "image": pil_ctx},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = processor(
            text=[text],
            images=[pil_hand, pil_ctx],
            padding=True,
            return_tensors="pt",
        )
        dev = next(model.parameters()).device
        inputs = inputs.to(dev)
        max_new = int(cfg.get("max_new_tokens", 180))
        with torch.no_grad():
            out_ids = model.generate(
                **inputs,
                max_new_tokens=max_new,
                do_sample=False,
            )
        trimmed = [
            out_ids[len(inp) :]
            for inp, out_ids in zip(inputs.input_ids, out_ids)
        ]
        reply = processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        data = _parse_json_blob(reply)
        label = str(data.get("label", "unknown")).lower().strip()
        if label not in ("holding", "empty", "unknown"):
            label = "unknown"
        conf = float(data.get("confidence") or 0.0)
        conf = float(np.clip(conf, 0.0, 1.0))
        cw, ch = pil_hand.size[0], pil_hand.size[1]
        box_crop = _bbox_in_crop(data.get("object_bbox"), cw, ch)
        full_box = None
        if box_crop is not None:
            scaled = tuple(c / max(scale, 1) for c in box_crop)
            full_box = map_box_to_full(scaled, hand_roi)
        min_conf = float(cfg.get("min_confidence", 0.55))
        need_bbox = bool(cfg.get("require_bbox_for_holding", True))
        extra = {
            "model_id": model_id,
            "raw_reply": reply[:400],
            "object_description": data.get("object_description"),
        }
        if label == "holding":
            if conf < min_conf:
                return JudgeResult("vlm", "unknown", conf, extra={**extra, "reason": "low_conf"})
            if need_bbox and full_box is None:
                return JudgeResult("vlm", "unknown", conf, extra={**extra, "reason": "no_bbox"})
            return JudgeResult("vlm", "holding", conf, full_box, extra=extra)
        if label == "empty" and conf >= min_conf * 0.85:
            return JudgeResult("vlm", "empty", conf, extra=extra)
        return JudgeResult("vlm", "unknown", conf, extra=extra)
    except Exception as exc:  # pragma: no cover
        return JudgeResult("vlm", "unknown", 0.0, extra={"error": str(exc)[:240]})