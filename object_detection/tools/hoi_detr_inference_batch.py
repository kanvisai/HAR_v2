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


def _meta_list_from_collate(meta_field, n: int) -> list:
    from mmcv.parallel import DataContainer

    if isinstance(meta_field, DataContainer):
        meta_field = meta_field.data
    if isinstance(meta_field, list) and meta_field and isinstance(meta_field[0], dict):
        return meta_field
    if isinstance(meta_field, list) and len(meta_field) == 1 and isinstance(meta_field[0], list):
        return meta_field[0]
    if isinstance(meta_field, list) and len(meta_field) == n:
        out = []
        for m in meta_field:
            if isinstance(m, DataContainer):
                m = m.data
            if isinstance(m, list):
                out.extend(m)
            else:
                out.append(m)
        return out
    if isinstance(meta_field, list) and meta_field:
        first = meta_field[0]
        if isinstance(first, DataContainer):
            first = first.data
        if isinstance(first, list) and first and isinstance(first[0], dict):
            return first
    raise TypeError(f"cannot unpack img_metas (n={n}, type={type(meta_field)!r})")


def _prepare_collated_batch(data: dict, n: int) -> None:
    """Rewrite data['img'] / data['img_metas'] to one GPU batch before scatter."""
    import torch
    from mmcv.parallel import DataContainer

    imgs = data["img"]
    metas = _meta_list_from_collate(data["img_metas"], n)

    if isinstance(imgs, DataContainer):
        img_tensor = _tensor_from_dc(imgs)
    elif isinstance(imgs, list):
        if len(imgs) == 1:
            img_tensor = _tensor_from_dc(imgs[0])
        elif len(imgs) == n:
            tensors = [_tensor_from_dc(x) for x in imgs]
            for t in tensors:
                if t.dim() != 3:
                    raise RuntimeError(f"per-image tensor rank {t.dim()} expected 3")
            img_tensor = torch.stack(tensors, dim=0)
        else:
            # mmdet: one DataContainer per GPU — .data[0] is the full [N,C,H,W] tensor
            img_tensor = _tensor_from_dc(imgs[0])
    else:
        raise TypeError(type(imgs))

    if img_tensor.dim() == 3:
        img_tensor = img_tensor.unsqueeze(0)
    if int(img_tensor.shape[0]) != n:
        raise RuntimeError(
            f"batch meta mismatch: {len(metas)} metas vs {int(img_tensor.shape[0])} images "
            f"(collate img list len={len(imgs) if isinstance(imgs, list) else 'dc'})"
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