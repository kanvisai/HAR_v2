"""
True GPU-batched HOI-DETR forward (same logic as HOI-DETR demo/helpers.py run_inference).

Collate/scatter follows mmdet.apis.inference_detector batch unwrap order.
"""
from __future__ import annotations


def _decode_queries(
    cls_logits,
    dec_boxes,
    embeddings,
    img_meta: dict,
    model,
    class_names,
    *,
    score_thr: float,
    nms_iou: float,
):
    import numpy as np
    import torch
    from mmcv.ops import batched_nms
    from mmdet.core import bbox_cxcywh_to_xyxy

    max_per_img = model.query_head.test_cfg.get("max_per_img", 300)
    scores_all = cls_logits.sigmoid()
    flat_scores, flat_idx = scores_all.view(-1).topk(max_per_img)
    flat_labels = flat_idx % model.query_head.num_classes
    flat_qidx = flat_idx // model.query_head.num_classes

    img_shape = img_meta["img_shape"]
    h_img, w_img = img_shape[:2]
    factor = dec_boxes.new_tensor([w_img, h_img, w_img, h_img])
    topk_boxes = bbox_cxcywh_to_xyxy(dec_boxes[flat_qidx]) * factor

    nms_cfg = dict(type="soft_nms", iou_threshold=nms_iou, min_score=score_thr)
    _, keep = batched_nms(topk_boxes, flat_scores, flat_labels, nms_cfg)

    sf = np.array(img_meta.get("scale_factor", 1.0), dtype=np.float32).ravel()
    if sf.size == 1:
        sf = np.tile(sf, 4)
    elif sf.size == 2:
        sf = np.array([sf[0], sf[1], sf[0], sf[1]])

    detections = []
    for k in keep.tolist():
        det_score = flat_scores[k].item()
        if det_score < score_thr:
            continue
        cls_id = int(flat_labels[k].item())
        query_idx = int(flat_qidx[k].item())
        box_px = topk_boxes[k].cpu().numpy()
        box_orig = box_px / sf
        cx = int((box_orig[0] + box_orig[2]) / 2)
        cy = int((box_orig[1] + box_orig[3]) / 2)
        detections.append(
            dict(
                box=box_orig,
                score=det_score,
                class_id=cls_id,
                class_name=class_names[cls_id],
                query_idx=query_idx,
                center=(cx, cy),
            )
        )
    return detections, embeddings


def _collate_paths(test_pipeline, img_paths: list[str], device):
    """MMDet-style batch collate → unwrap DataContainers → scatter."""
    from mmcv.parallel import collate, scatter

    datas = [
        test_pipeline(dict(img_info=dict(filename=p), img_prefix=""))
        for p in img_paths
    ]
    data = collate(datas, samples_per_gpu=len(datas))
    # Same unwrap as mmdet/apis/inference.py (batch path)
    data["img_metas"] = [m.data[0] for m in data["img_metas"]]
    data["img"] = [im.data[0] for im in data["img"]]
    data = scatter(data, [device])[0]
    img_tensor = data["img"][0]
    meta_list = data["img_metas"][0]
    if not isinstance(meta_list, list):
        meta_list = [meta_list]
    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    return img_tensor, meta_list


def _forward_query_head(model, img_tensor, meta_list):
    batch_input_shape = tuple(int(x) for x in img_tensor.shape[-2:])
    for meta in meta_list:
        meta["batch_input_shape"] = batch_input_shape
    try:
        feats = model.extract_feat(img_tensor, meta_list)
    except TypeError:
        feats = model.extract_feat(img_tensor)
    return model.query_head(feats, meta_list, return_hs=True)


def run_inference_batch(
    model,
    test_pipeline,
    img_paths: list[str],
    device,
    class_names,
    *,
    score_thr: float = 0.3,
    nms_iou: float = 0.5,
):
    """Batched forward; returns list of (detections, embeddings) per image."""
    paths = [str(p) for p in img_paths]
    if not paths:
        return []

    if len(paths) == 1:
        from helpers import run_inference

        return [
            run_inference(
                model,
                test_pipeline,
                paths[0],
                device=device,
                class_names=class_names,
                score_thr=score_thr,
                nms_iou=nms_iou,
            )
        ]

    img_tensor, meta_list = _collate_paths(test_pipeline, paths, device)
    if img_tensor.shape[0] != len(meta_list):
        raise RuntimeError(
            f"batch meta mismatch: {len(meta_list)} metas vs {img_tensor.shape[0]} images"
        )

    outs, hs = _forward_query_head(model, img_tensor, meta_list)
    outputs_classes, outputs_coords = outs[0], outs[1]

    pairs = []
    b = int(img_tensor.shape[0])
    for i in range(b):
        pairs.append(
            _decode_queries(
                outputs_classes[-1][i],
                outputs_coords[-1][i],
                hs[-1][i],
                meta_list[i],
                model,
                class_names,
                score_thr=score_thr,
                nms_iou=nms_iou,
            )
        )
    return pairs


def run_inference_batch_split(
    model,
    test_pipeline,
    img_paths: list[str],
    device,
    class_names,
    *,
    score_thr: float = 0.3,
    nms_iou: float = 0.5,
):
    """Run batch forward; on CUDA OOM split batch in half and retry."""
    import torch

    paths = [str(p) for p in img_paths]
    if len(paths) <= 1:
        return run_inference_batch(
            model,
            test_pipeline,
            paths,
            device,
            class_names,
            score_thr=score_thr,
            nms_iou=nms_iou,
        )
    try:
        return run_inference_batch(
            model,
            test_pipeline,
            paths,
            device,
            class_names,
            score_thr=score_thr,
            nms_iou=nms_iou,
        )
    except RuntimeError as exc:
        msg = str(exc).lower()
        if "out of memory" not in msg or len(paths) < 2:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = len(paths) // 2
        left = run_inference_batch_split(
            model,
            test_pipeline,
            paths[:mid],
            device,
            class_names,
            score_thr=score_thr,
            nms_iou=nms_iou,
        )
        right = run_inference_batch_split(
            model,
            test_pipeline,
            paths[mid:],
            device,
            class_names,
            score_thr=score_thr,
            nms_iou=nms_iou,
        )
        return left + right