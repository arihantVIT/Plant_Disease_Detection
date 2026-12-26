"""
utils/metrics.py — Evaluation metrics for NLB Detection.

Implements:
1. VOC 2007 mAP@0.5 (11-point interpolation) — Primary metric matching paper (SPEC.md §5.1)
2. COCO mAP@[0.5:0.95] (All-point precision curve integral across IoU 0.50..0.95) — Secondary metric
"""

import numpy as np
import torch
from utils.box_ops import box_iou


def voc_ap(rec, prec, use_07_metric=True):
    """
    Compute VOC AP given recall and precision vectors.

    Args:
        rec: 1D array of recall values (sorted by score descending)
        prec: 1D array of precision values (matching rec)
        use_07_metric: If True, use VOC 2007 11-point interpolation.
                       Else, use post-2007 continuous area integration.
    Returns:
        ap: Average Precision float value
    """
    if len(rec) == 0 or len(prec) == 0:
        return 0.0

    if use_07_metric:
        # 11-point interpolation for VOC 2007
        ap = 0.0
        for t in np.arange(0.0, 1.1, 0.1):
            mask = rec >= t
            if np.any(mask):
                p = np.max(prec[mask])
            else:
                p = 0.0
            ap += p / 11.0
        return float(ap)
    else:
        # Continuous area under PR curve (VOC 2012 / COCO style)
        # Append sentinel values at start and end
        mrec = np.concatenate(([0.0], rec, [1.0]))
        mpre = np.concatenate(([0.0], prec, [0.0]))

        # Compute precision envelope (monotonically decreasing)
        for i in range(len(mpre) - 2, -1, -1):
            mpre[i] = np.maximum(mpre[i], mpre[i + 1])

        # Integrate area under curve
        i = np.where(mrec[1:] != mrec[:-1])[0]
        ap = np.sum((mrec[i + 1] - mrec[i]) * mpre[i + 1])
        return float(ap)


def eval_ap_voc07(all_pred_boxes, all_pred_scores, all_gt_boxes, iou_thresh=0.5):
    """
    Evaluate VOC 2007 mAP@0.5 for a set of predictions and ground truths across images.

    Args:
        all_pred_boxes: List of N elements. Each element is Tensor/ndarray (K_i, 4) in [x1, y1, x2, y2].
        all_pred_scores: List of N elements. Each element is Tensor/ndarray (K_i,) confidence scores.
        all_gt_boxes: List of N elements. Each element is Tensor/ndarray (G_i, 4) in [x1, y1, x2, y2].
        iou_thresh: IoU threshold for matching prediction to GT (default 0.5).

    Returns:
        ap: Float mAP@0.5 value (11-point interpolated)
        rec: 1D array of recall values
        prec: 1D array of precision values
    """
    assert len(all_pred_boxes) == len(all_gt_boxes) == len(all_pred_scores), (
        f"Length mismatch: pred_boxes={len(all_pred_boxes)}, pred_scores={len(all_pred_scores)}, gt_boxes={len(all_gt_boxes)}"
    )

    num_images = len(all_gt_boxes)

    # Convert GT boxes to numpy and count total GT boxes
    n_gt = 0
    gt_boxes_np = []
    for g in all_gt_boxes:
        if torch.is_tensor(g):
            g = g.detach().cpu().numpy()
        g = np.asarray(g, dtype=np.float32)
        if g.ndim == 1 and g.size == 4:
            g = g.reshape(1, 4)
        elif g.size == 0:
            g = np.zeros((0, 4), dtype=np.float32)
        # Exclude invalid/degenerate GT boxes if any
        valid = (g[:, 2] > g[:, 0]) & (g[:, 3] > g[:, 1])
        g = g[valid]
        gt_boxes_np.append(g)
        n_gt += len(g)

    # Flatten predictions across all images
    pred_records = []
    for img_idx in range(num_images):
        p_boxes = all_pred_boxes[img_idx]
        p_scores = all_pred_scores[img_idx]

        if torch.is_tensor(p_boxes):
            p_boxes = p_boxes.detach().cpu().numpy()
        if torch.is_tensor(p_scores):
            p_scores = p_scores.detach().cpu().numpy()

        p_boxes = np.asarray(p_boxes, dtype=np.float32)
        p_scores = np.asarray(p_scores, dtype=np.float32)

        if p_boxes.ndim == 1 and p_boxes.size == 4:
            p_boxes = p_boxes.reshape(1, 4)
            p_scores = p_scores.reshape(1)

        if p_boxes.size == 0 or len(p_scores) == 0:
            continue

        for b, s in zip(p_boxes, p_scores):
            pred_records.append((img_idx, float(s), b))

    if n_gt == 0:
        # No ground truth boxes in entire evaluation set
        return 0.0, np.array([]), np.array([])

    if len(pred_records) == 0:
        # No predictions produced
        return 0.0, np.array([0.0]), np.array([0.0])

    # Sort predictions by score descending
    pred_records.sort(key=lambda x: x[1], reverse=True)

    # Track GT box detection status
    detected_gt = [np.zeros(len(g), dtype=bool) for g in gt_boxes_np]

    tp = np.zeros(len(pred_records), dtype=np.float32)
    fp = np.zeros(len(pred_records), dtype=np.float32)

    for i, (img_idx, score, pred_box) in enumerate(pred_records):
        gts = gt_boxes_np[img_idx]
        if len(gts) == 0:
            fp[i] = 1.0
            continue

        # Compute IoU between pred_box and gts for this image
        # Using numpy or torch for IoU
        pred_box_t = torch.from_numpy(pred_box).reshape(1, 4)
        gts_t = torch.from_numpy(gts)
        ious = box_iou(pred_box_t, gts_t).numpy().reshape(-1)

        max_idx = np.argmax(ious)
        max_iou = ious[max_idx]

        if max_iou >= iou_thresh:
            if not detected_gt[img_idx][max_idx]:
                tp[i] = 1.0
                detected_gt[img_idx][max_idx] = True
            else:
                fp[i] = 1.0  # Duplicate detection
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)

    rec = cum_tp / float(n_gt)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1e-6)

    ap = voc_ap(rec, prec, use_07_metric=True)
    return ap, rec, prec


def eval_coco_map(all_pred_boxes, all_pred_scores, all_gt_boxes, iou_thresholds=None):
    """
    Evaluate COCO mAP@[0.5:0.95] across IoU thresholds 0.50..0.95 (step 0.05).

    Args:
        all_pred_boxes: List of N elements (pred box arrays/tensors).
        all_pred_scores: List of N elements (pred score arrays/tensors).
        all_gt_boxes: List of N elements (gt box arrays/tensors).
        iou_thresholds: List/array of IoU thresholds (default 0.50..0.95 step 0.05).

    Returns:
        coco_map: Mean AP across all IoU thresholds.
        ap_dict: Dict mapping float threshold to AP.
    """
    if iou_thresholds is None:
        iou_thresholds = np.linspace(0.50, 0.95, 10)

    ap_dict = {}
    for thresh in iou_thresholds:
        thresh = round(float(thresh), 2)
        ap, rec, prec = eval_ap_voc07(
            all_pred_boxes, all_pred_scores, all_gt_boxes, iou_thresh=thresh
        )
        # Use continuous area metric for COCO style evaluation
        if len(rec) > 0 and len(prec) > 0:
            ap_cont = voc_ap(rec, prec, use_07_metric=False)
        else:
            ap_cont = 0.0
        ap_dict[thresh] = ap_cont

    coco_map = float(np.mean(list(ap_dict.values())))
    return coco_map, ap_dict


def evaluate_predictions(all_pred_boxes, all_pred_scores, all_gt_boxes):
    """
    Comprehensive evaluation function returning primary (VOC mAP@0.5) and secondary (COCO mAP@[0.5:0.95]) metrics.

    Args:
        all_pred_boxes: List of N per-image predicted bboxes.
        all_pred_scores: List of N per-image predicted confidence scores.
        all_gt_boxes: List of N per-image ground truth bboxes.

    Returns:
        dict containing:
            'mAP@0.5': VOC 2007 11-point mAP at IoU=0.50
            'mAP@[0.5:0.95]': COCO mAP averaged across IoU 0.50..0.95
            'ap_per_iou': Dict of AP values per IoU threshold
    """
    map_50, rec_50, prec_50 = eval_ap_voc07(
        all_pred_boxes, all_pred_scores, all_gt_boxes, iou_thresh=0.5
    )
    coco_map, ap_dict = eval_coco_map(
        all_pred_boxes, all_pred_scores, all_gt_boxes
    )

    return {
        "mAP@0.5": map_50,
        "mAP@[0.5:0.95]": coco_map,
        "ap_per_iou": ap_dict,
        "recall@0.5": float(rec_50[-1]) if len(rec_50) > 0 else 0.0,
        "precision@0.5": float(prec_50[-1]) if len(prec_50) > 0 else 0.0,
    }


if __name__ == "__main__":
    # Self-test unit test for metrics.py
    print("Running self-test for utils/metrics.py...")

    # Case 1: Perfect match
    gt1 = [np.array([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=np.float32)]
    pred1_b = [np.array([[10, 10, 50, 50], [60, 60, 100, 100]], dtype=np.float32)]
    pred1_s = [np.array([0.95, 0.90], dtype=np.float32)]

    res1 = evaluate_predictions(pred1_b, pred1_s, gt1)
    print(f"Case 1 (Perfect match): mAP@0.5 = {res1['mAP@0.5']:.4f}, mAP@[0.5:0.95] = {res1['mAP@[0.5:0.95]']:.4f}")
    assert abs(res1["mAP@0.5"] - 1.0) < 1e-4, f"Expected 1.0, got {res1['mAP@0.5']}"

    # Case 2: Zero predictions
    gt2 = [np.array([[10, 10, 50, 50]], dtype=np.float32)]
    pred2_b = [np.zeros((0, 4), dtype=np.float32)]
    pred2_s = [np.zeros((0,), dtype=np.float32)]

    res2 = evaluate_predictions(pred2_b, pred2_s, gt2)
    print(f"Case 2 (No predictions): mAP@0.5 = {res2['mAP@0.5']:.4f}")
    assert res2["mAP@0.5"] == 0.0

    # Case 3: Completely wrong predictions
    gt3 = [np.array([[10, 10, 50, 50]], dtype=np.float32)]
    pred3_b = [np.array([[200, 200, 300, 300]], dtype=np.float32)]
    pred3_s = [np.array([0.99], dtype=np.float32)]

    res3 = evaluate_predictions(pred3_b, pred3_s, gt3)
    print(f"Case 3 (Wrong predictions): mAP@0.5 = {res3['mAP@0.5']:.4f}")
    assert res3["mAP@0.5"] == 0.0

    print("utils/metrics.py self-test PASSED!")
