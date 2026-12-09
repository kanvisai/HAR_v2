"""
True GPU-batched HOI-DETR forward (same logic as HOI-DETR demo/helpers.py run_inference).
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
    # mmcv soft_nms CUDA op requires float32; autocast leaves half tensors here.
    _, keep = batched_nms(
        topk_boxes.float(),
        flat_scores.float(),
        flat_labels,
        nms_cfg,
    )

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
        box_px = topk_boxes[k].detach().cpu().numpy()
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


def _tensor_from_dc(item):
    import torch
    from mmcv.parallel import DataContainer

    if isinstance(item, DataContainer):
        item = item.data
    if torch.is_tensor(item):
        return item
    if isinstance(item, list) and item:
        if torch.is_tensor(item[0]):
            if len(item) == 1 and item[0].dim() == 4:
                return item[0]
            if item[0].dim() == 3:
                return torch.stack(item, dim=0)
            return item[0]
    raise TypeError(f"cannot unpack image batch from {type(item)!r}")


def _flatten_img_metas(meta_field, n: int) -> list:
    """Return list of n meta dicts from mmcv collate output."""
    from mmcv.parallel import DataContainer

    cur = meta_field
    if isinstance(cur, DataContainer):
        cur = cur.data

    if isinstance(cur, list) and len(cur) == 1 and isinstance(cur[0], DataContainer):
        packed = cur[0].data
        if isinstance(packed, list) and packed:
            if isinstance(packed[0], dict):
                cur = packed
            elif isinstance(packed[0], list) and packed[0] and isinstance(packed[0][0], dict):
                cur = packed[0]

    # mmdet.apis.inference_detector batch path (one DC per GPU)
    if isinstance(cur, list) and cur and isinstance(cur[0], DataContainer):
        if len(cur) == 1:
            packed = cur[0].data
            if isinstance(packed, list) and packed and isinstance(packed[0], dict):
                cur = packed
            else:
                cur = [cur[0].data[0]]
        else:
            cur = [m.data[0] for m in cur]

    if isinstance(cur, list) and len(cur) == 1:
        inner = cur[0]
        if isinstance(inner, DataContainer):
            inner = inner.data
        if isinstance(inner, list) and inner and isinstance(inner[0], dict):
            cur = inner
        elif isinstance(inner, list) and len(inner) == 1 and isinstance(inner[0], list):
            cur = inner[0]

    if isinstance(cur, list) and cur and isinstance(cur[0], dict):
        return cur

    if isinstance(cur, list) and len(cur) == n:
        out: list = []
        for m in cur:
            if isinstance(m, DataContainer):
                m = m.data
            if isinstance(m, list):
                out.extend(m)
            elif isinstance(m, dict):
                out.append(m)
        if len(out) == n:
            return out

    raise TypeError(
        f"cannot unpack img_metas (n={n}, "
        f"shape={type(meta_field)!r} len={len(meta_field) if isinstance(meta_field, list) else '—'})"
    )


def _prepare_collated_batch(data: dict, n: int) -> None:
    """Rewrite data['img'] / data['img_metas'] to one GPU batch before scatter."""
    import torch
    from mmcv.parallel import DataContainer

    metas = _flatten_img_metas(data["img_metas"], n)
    imgs = data["img"]

    # mmdet unwrap images (one DataContainer per GPU)
    if isinstance(imgs, list) and imgs and isinstance(imgs[0], DataContainer):
        if len(imgs) == 1:
            imgs = [imgs[0].data[0]]
        elif len(imgs) == n:
            imgs = [torch.stack([dc.data[0] for dc in data["img"]], dim=0)]
    elif isinstance(imgs, DataContainer):
        imgs = [_tensor_from_dc(imgs)]

    if isinstance(imgs, list) and len(imgs) == 1:
        img_tensor = imgs[0]
        if not torch.is_tensor(img_tensor):
            img_tensor = _tensor_from_dc(img_tensor)
    elif isinstance(imgs, list) and len(imgs) == n:
        tensors = [_tensor_from_dc(x) for x in imgs]
        img_tensor = torch.stack(tensors, dim=0)
    else:
        raise TypeError(
            f"unexpected img batch layout len="
            f"{len(imgs) if isinstance(imgs, list) else type(imgs)!r}"
        )

    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    if int(img_tensor.shape[0]) != n:
        raise RuntimeError(
            f"batch meta mismatch: {len(metas)} metas vs {int(img_tensor.shape[0])} images"
        )

    data["img"] = [img_tensor]
    data["img_metas"] = [metas]


def _collate_paths(test_pipeline, img_paths: list[str], device):
    from mmcv.parallel import collate, scatter

    paths = [str(p) for p in img_paths]
    n = len(paths)
    datas = [
        test_pipeline(dict(img_info=dict(filename=p), img_prefix=""))
        for p in paths
    ]
    data = collate(datas, samples_per_gpu=n)
    _prepare_collated_batch(data, n)
    data = scatter(data, [device])[0]
    img_tensor = data["img"][0]
    meta_list = data["img_metas"][0]
    return img_tensor, meta_list


def _forward_query_head(model, img_tensor, meta_list):
    import torch

    batch_input_shape = tuple(int(x) for x in img_tensor.shape[-2:])
    for meta in meta_list:
        meta["batch_input_shape"] = batch_input_shape
    with torch.no_grad():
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
    except (RuntimeError, torch.cuda.OutOfMemoryError) as exc:
        msg = str(exc).lower()
        if "out of memory" not in msg or len(paths) < 2:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        mid = max(1, len(paths) // 2)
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