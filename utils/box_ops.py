import torch
import torchvision
import numpy as np

def box_area(boxes):
    """
    Computes box areas.
    boxes: tensor of shape (N, 4) in [x1, y1, x2, y2] format.
    """
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

def box_iou(boxes1, boxes2):
    """
    Compute intersection-over-union (IoU) of two sets of boxes.
    boxes1: (N, 4) [x1, y1, x2, y2]
    boxes2: (M, 4) [x1, y1, x2, y2]
    Returns: IoU matrix of shape (N, M)
    """
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)

    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N, M, 2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N, M, 2]

    wh = (rb - lt).clamp(min=0)  # [N, M, 2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N, M]

    union = area1[:, None] + area2 - inter
    eps = 1e-6
    iou = inter / (union + eps)
    return iou

def generalized_box_iou(boxes1, boxes2):
    """
    Compute Generalized IoU (GIoU) between two sets of boxes.
    boxes1: (N, 4) [x1, y1, x2, y2]
    boxes2: (M, 4) [x1, y1, x2, y2]
    Returns: GIoU matrix of shape (N, M)
    """
    # Use torchvision's optimized GIoU if available, or compute manually
    # torchvision box_iou / generalized_box_iou expects tensors
    return torchvision.ops.generalized_box_iou(boxes1, boxes2)

def encode_boxes(ex_boxes, gt_boxes):
    """
    Encode target boxes (gt_boxes) relative to reference boxes (ex_boxes).
    Used for RPN / detection regression targets (SSD/Faster-RCNN style).
    ex_boxes, gt_boxes: (N, 4) [x1, y1, x2, y2]
    """
    ex_widths = ex_boxes[:, 2] - ex_boxes[:, 0]
    ex_heights = ex_boxes[:, 3] - ex_boxes[:, 1]
    ex_ctr_x = ex_boxes[:, 0] + 0.5 * ex_widths
    ex_ctr_y = ex_boxes[:, 1] + 0.5 * ex_heights

    gt_widths = gt_boxes[:, 2] - gt_boxes[:, 0]
    gt_heights = gt_boxes[:, 3] - gt_boxes[:, 1]
    gt_ctr_x = gt_boxes[:, 0] + 0.5 * gt_widths
    gt_ctr_y = gt_boxes[:, 1] + 0.5 * gt_heights

    eps = 1e-6
    ex_widths = ex_widths.clamp(min=eps)
    ex_heights = ex_heights.clamp(min=eps)

    targets_dx = (gt_ctr_x - ex_ctr_x) / ex_widths
    targets_dy = (gt_ctr_y - ex_ctr_y) / ex_heights
    targets_dw = torch.log(gt_widths.clamp(min=eps) / ex_widths)
    targets_dh = torch.log(gt_heights.clamp(min=eps) / ex_heights)

    targets = torch.stack((targets_dx, targets_dy, targets_dw, targets_dh), dim=1)
    return targets

def decode_boxes(box_deltas, ex_boxes):
    """
    Decode predicted box deltas relative to reference boxes (ex_boxes).
    box_deltas: (N, 4) [dx, dy, dw, dh]
    ex_boxes: (N, 4) [x1, y1, x2, y2]
    """
    if ex_boxes.numel() == 0:
        return torch.zeros_like(box_deltas)

    ex_widths = ex_boxes[:, 2] - ex_boxes[:, 0]
    ex_heights = ex_boxes[:, 3] - ex_boxes[:, 1]
    ex_ctr_x = ex_boxes[:, 0] + 0.5 * ex_widths
    ex_ctr_y = ex_boxes[:, 1] + 0.5 * ex_heights

    dx = box_deltas[:, 0]
    dy = box_deltas[:, 1]
    dw = box_deltas[:, 2]
    dh = box_deltas[:, 3]

    # Prevent overflow
    dw = torch.clamp(dw, min=-default_max_log(), max=default_max_log())
    dh = torch.clamp(dh, min=-default_max_log(), max=default_max_log())

    ctr_x = dx * ex_widths + ex_ctr_x
    ctr_y = dy * ex_heights + ex_ctr_y
    w = torch.exp(dw) * ex_widths
    h = torch.exp(dh) * ex_heights

    pred_boxes = torch.zeros_like(box_deltas)
    pred_boxes[:, 0] = ctr_x - 0.5 * w
    pred_boxes[:, 1] = ctr_y - 0.5 * h
    pred_boxes[:, 2] = ctr_x + 0.5 * w
    pred_boxes[:, 3] = ctr_y + 0.5 * h

    return pred_boxes

def default_max_log():
    return float(np.log(1000.0 / 16.0))

def nms(boxes, scores, iou_threshold=0.45):
    """
    Non-Maximum Suppression.
    boxes: (N, 4) [x1, y1, x2, y2]
    scores: (N,)
    """
    keep = torchvision.ops.nms(boxes, scores, iou_threshold)
    return keep
