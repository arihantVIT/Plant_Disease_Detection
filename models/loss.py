"""
Loss functions for NLB detection (SPEC.md §3).

- SoftmaxOHEMLoss: 2-class softmax cross-entropy with Online Hard Example
  Mining (SPEC.md §3.1)
- GIoULoss: Generalized-IoU regression loss on positive anchors (§3.2)
- NLBLoss: total loss  L = L_cls + lambda * L_reg  with lambda = 1.0 (§3.3)

Conventions
-----------
* Detection-head channel layout is ANCHOR-MAJOR (see detection_head.py):
    cls channel c -> anchor c // 2, class c % 2   (0 = background, 1 = NLB)
    reg channel c -> anchor c // 4, delta c % 4   (dx, dy, dw, dh)
* Anchor ordering follows utils.anchors.AnchorGenerator: for a level of
  size (H, W) the flat anchor index is (y * W + x) * 12 + a, i.e.
  location-major, anchor-minor. Flattening the head outputs as
  (B, H, W, 12, k) therefore lines up 1:1 with the generated anchors.
* Ground-truth boxes are PER-IMAGE (a list of B tensors of shape (G_i, 4)
  in [x1, y1, x2, y2]), NOT per level. Matching is done per image against
  every level's anchors.
"""

import os
import sys

# Make "utils.*" importable whether this file is imported as models.loss
# (repo root on path) or as a plain sibling module from inside models/.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import generalized_box_iou_loss

from utils.box_ops import box_iou, decode_boxes

NUM_ANCHORS = 12
CLASSES_PER_ANCHOR = 2   # 0 = background, 1 = NLB
DELTAS_PER_ANCHOR = 4    # dx, dy, dw, dh


# ---------------------------------------------------------------------------
# Flattening helpers (channel layout -> anchor-major rows)
# ---------------------------------------------------------------------------

def _flatten_cls(cls_logits):
    """
    (B, 24, H, W) -> (B, H*W*12, 2).

    Channel c holds anchor c//2, class c%2, so view as (B, 12, 2, H, W),
    permute to (B, H, W, 12, 2) and flatten. The (y, x) row-major flatten
    matches AnchorGenerator's location-major anchor ordering.
    """
    B, C, H, W = cls_logits.shape
    assert C == NUM_ANCHORS * CLASSES_PER_ANCHOR, (
        f"Expected C={NUM_ANCHORS * CLASSES_PER_ANCHOR} cls channels, got C={C}")
    out = cls_logits.view(B, NUM_ANCHORS, CLASSES_PER_ANCHOR, H, W)
    return out.permute(0, 3, 4, 1, 2).reshape(
        B, H * W * NUM_ANCHORS, CLASSES_PER_ANCHOR)


def _flatten_reg(bbox_deltas):
    """
    (B, 48, H, W) -> (B, H*W*12, 4).

    Channel c holds anchor c//4, delta c%4, so view as (B, 12, 4, H, W),
    permute to (B, H, W, 12, 4) and flatten.
    """
    B, C, H, W = bbox_deltas.shape
    assert C == NUM_ANCHORS * DELTAS_PER_ANCHOR, (
        f"Expected C={NUM_ANCHORS * DELTAS_PER_ANCHOR} reg channels, got C={C}")
    out = bbox_deltas.view(B, NUM_ANCHORS, DELTAS_PER_ANCHOR, H, W)
    return out.permute(0, 3, 4, 1, 2).reshape(
        B, H * W * NUM_ANCHORS, DELTAS_PER_ANCHOR)


# ---------------------------------------------------------------------------
# Anchor / GT matching (SPEC.md §3.1 sampling rules)
# ---------------------------------------------------------------------------

def match_anchors_to_gt(anchors, gt_boxes, pos_iou_thr=0.5, neg_iou_thr=0.3):
    """
    Assign anchors of one level to ground-truth boxes of one image.

    anchors:  (A, 4) [x1, y1, x2, y2]
    gt_boxes: (G, 4) [x1, y1, x2, y2]

    Rules (SPEC.md §3.1):
      positive: max IoU > pos_iou_thr, OR the max-IoU anchor for each GT
      negative: max IoU < neg_iou_thr (and not positive)
      ignored : everything in between

    Returns:
      pos_mask       (A,) bool
      neg_mask       (A,) bool
      matched_gt_idx (A,) int64, index of the max-IoU GT for each anchor
                     (only meaningful for positives)
    """
    A = anchors.shape[0]
    device = anchors.device
    matched_gt_idx = torch.zeros(A, dtype=torch.long, device=device)

    if gt_boxes.shape[0] == 0:
        # No GT for this image: every anchor is background.
        neg_mask = torch.ones(A, dtype=torch.bool, device=device)
        pos_mask = torch.zeros(A, dtype=torch.bool, device=device)
        return pos_mask, neg_mask, matched_gt_idx

    iou = box_iou(anchors, gt_boxes)              # (A, G)
    max_iou, argmax_gt = iou.max(dim=1)           # (A,)

    pos_mask = max_iou > pos_iou_thr
    # Force the single best anchor for every GT to be positive, even when
    # its IoU is below the threshold (standard trick so no GT goes unsupervised).
    best_anchor_per_gt = iou.argmax(dim=0)        # (G,)
    pos_mask[best_anchor_per_gt] = True

    neg_mask = (max_iou < neg_iou_thr) & ~pos_mask
    matched_gt_idx = argmax_gt
    return pos_mask, neg_mask, matched_gt_idx


def _normalize_gt_list(gt_boxes, batch_size, device):
    """
    Accept either a list of B per-image tensors (G_i, 4) or one padded
    tensor (B, G_max, 4); return a list of B (G_i, 4) tensors on `device`.
    Padded rows with non-positive width/height are dropped.
    """
    if torch.is_tensor(gt_boxes):
        assert gt_boxes.dim() == 3, (
            "Padded gt_boxes must have shape (B, G_max, 4)")
        out = []
        for b in range(batch_size):
            g = gt_boxes[b].to(device)
            valid = (g[:, 2] > g[:, 0]) & (g[:, 3] > g[:, 1])
            out.append(g[valid])
        return out
    out = []
    for g in gt_boxes:
        g = torch.as_tensor(g, dtype=torch.float32, device=device)
        if g.dim() == 1:
            g = g.view(-1, 4)
        out.append(g)
    return out


# ---------------------------------------------------------------------------
# Classification loss core (Softmax + OHEM)
# ---------------------------------------------------------------------------

def _softmax_ohem_loss(cls_logits, anchors, gt_boxes,
                       neg_pos_ratio=3, neg_conf_threshold=0.99,
                       pos_iou_thr=0.5, neg_iou_thr=0.3):
    """
    Core Softmax + OHEM classification loss.

    cls_logits: list of L tensors (B, 24, H_l, W_l)
    anchors:    list of L tensors (A_l, 4) matching each level
    gt_boxes:   list of B per-image tensors (G_b, 4)

    OHEM per image (across all levels of that image):
      - keep ALL positive anchors
      - discard easy negatives (softmax background prob > neg_conf_threshold)
      - keep the top neg_pos_ratio * num_positives hardest negatives,
        ranked by their cross-entropy loss. For a negative anchor the CE
        loss equals -log(p_background), so ranking by loss descending is
        exactly ranking by background confidence ascending (hardest first).
      - an image with no positives contributes no negatives (3:1 of 0 is 0)

    Returns: scalar loss = mean CE over all kept anchors of the batch.
    """
    B = cls_logits[0].shape[0]
    L = len(cls_logits)
    device = cls_logits[0].device

    assert len(anchors) == L, "anchors must have one entry per level"

    cls_flat = [_flatten_cls(c) for c in cls_logits]   # each (B, A_l, 2)

    kept_losses = []          # 1-D tensors of per-anchor CE for kept anchors
    total_kept = 0

    for b in range(B):
        gt = gt_boxes[b]

        pos_parts, neg_parts, ce_parts, bg_parts = [], [], [], []
        num_pos_img = 0

        for l in range(L):
            A = anchors[l].shape[0]
            anc = anchors[l].to(device)
            assert A == cls_flat[l].shape[1], (
                f"Level {l}: {A} anchors but {cls_flat[l].shape[1]} anchor "
                "rows in cls_logits - anchors do not match feature size")

            pos_mask, neg_mask, _ = match_anchors_to_gt(
                anc, gt, pos_iou_thr, neg_iou_thr)

            logits_l = cls_flat[l][b]                     # (A, 2)
            labels_l = pos_mask.long()                    # 1 = NLB, 0 = bg
            ce_l = F.cross_entropy(logits_l, labels_l, reduction="none")

            # Ignored anchors (0.3 <= IoU <= 0.5) must not contribute.
            valid_l = pos_mask | neg_mask
            ce_l = ce_l * valid_l

            bg_conf_l = F.softmax(logits_l, dim=-1)[:, 0]

            pos_parts.append(pos_mask)
            neg_parts.append(neg_mask)
            ce_parts.append(ce_l)
            bg_parts.append(bg_conf_l)
            num_pos_img += int(pos_mask.sum().item())

        pos_mask_cat = torch.cat(pos_parts)
        neg_mask_cat = torch.cat(neg_parts)
        ce_cat = torch.cat(ce_parts)
        bg_cat = torch.cat(bg_parts)

        # All positives are always kept.
        pos_losses = ce_cat[pos_mask_cat]
        kept_losses.append(pos_losses)
        total_kept += pos_losses.numel()

        # OHEM over negatives of this image.
        neg_idx = torch.where(neg_mask_cat)[0]
        if neg_idx.numel() > 0 and num_pos_img > 0:
            neg_ce = ce_cat[neg_idx]
            neg_bg = bg_cat[neg_idx]
            hard = neg_bg <= neg_conf_threshold          # drop easy negatives
            neg_ce = neg_ce[hard]
            k = min(neg_pos_ratio * num_pos_img, neg_ce.numel())
            if k > 0:
                topk_ce, _ = torch.topk(neg_ce, k)       # hardest = largest CE
                kept_losses.append(topk_ce)
                total_kept += k

    if total_kept == 0:
        # Degenerate batch (no GT anywhere): zero loss, still connected
        # to the graph so backward() does not fail.
        return cls_logits[0].sum() * 0.0

    return torch.cat(kept_losses).mean()


class SoftmaxOHEMLoss(nn.Module):
    """
    Softmax + Hard Negative Mining (OHEM) classification loss (SPEC.md §3.1).

    Per-anchor 2-class softmax cross-entropy (background vs NLB).
    Positives: IoU > 0.5 with any GT, or max-IoU anchor per GT.
    Negatives: IoU < 0.3. Ignored: 0.3 <= IoU <= 0.5.
    OHEM: keep all positives + top 3x num_positives hardest negatives
    (easy negatives with background confidence > 0.99 are discarded first).
    """

    def __init__(self, neg_pos_ratio=3, neg_conf_threshold=0.99,
                 pos_iou_thr=0.5, neg_iou_thr=0.3):
        super().__init__()
        self.neg_pos_ratio = neg_pos_ratio
        self.neg_conf_threshold = neg_conf_threshold
        self.pos_iou_thr = pos_iou_thr
        self.neg_iou_thr = neg_iou_thr

    def forward(self, cls_logits, anchors, gt_boxes):
        """
        cls_logits: list of L tensors (B, 24, H_l, W_l)
        anchors:    list of L tensors (A_l, 4), one per level
        gt_boxes:   list of B per-image tensors (G_b, 4), xyxy

        Returns: scalar loss tensor
        """
        return _softmax_ohem_loss(
            cls_logits, anchors, gt_boxes,
            neg_pos_ratio=self.neg_pos_ratio,
            neg_conf_threshold=self.neg_conf_threshold,
            pos_iou_thr=self.pos_iou_thr,
            neg_iou_thr=self.neg_iou_thr)


# ---------------------------------------------------------------------------
# Regression loss core (GIoU)
# ---------------------------------------------------------------------------

def _giou_loss_from_positives(bbox_deltas_pos, anchors_pos, gt_pos):
    """
    GIoU loss for already-selected positive anchors.

    bbox_deltas_pos: (P, 4) predicted deltas for positive anchors
    anchors_pos:     (P, 4) reference anchors
    gt_pos:          (P, 4) matched GT boxes

    Returns: scalar loss = mean(1 - GIoU(decoded_pred, gt))
    """
    if bbox_deltas_pos.numel() == 0:
        return None
    pred_boxes = decode_boxes(bbox_deltas_pos, anchors_pos)
    loss = generalized_box_iou_loss(pred_boxes, gt_pos, reduction="none")
    return loss.mean()


def _giou_regression_loss(bbox_deltas, anchors, gt_boxes,
                          pos_masks=None, pos_iou_thr=0.5, neg_iou_thr=0.3):
    """
    Core GIoU regression loss (SPEC.md §3.2).

    bbox_deltas: list of L tensors (B, 48, H_l, W_l)
    anchors:     list of L tensors (A_l, 4)
    gt_boxes:    list of B per-image tensors (G_b, 4)
    pos_masks:   optional list of L entries; each entry is either None
                 (match internally for that level) or a bool tensor (A_l,)

    Positive anchors only: each positive anchor is regressed towards its
    max-IoU GT box; loss = mean(1 - GIoU) over all positives of the batch.
    Returns (loss, num_positives); loss is None when there are no positives.
    """
    B = bbox_deltas[0].shape[0]
    L = len(bbox_deltas)
    device = bbox_deltas[0].device

    assert len(anchors) == L, "anchors must have one entry per level"

    reg_flat = [_flatten_reg(r) for r in bbox_deltas]  # each (B, A_l, 4)

    per_anchor_losses = []
    num_pos = 0

    for b in range(B):
        gt = gt_boxes[b]
        deltas_parts, anchors_parts, gt_parts = [], [], []

        for l in range(L):
            A = anchors[l].shape[0]
            anc = anchors[l].to(device)
            assert A == reg_flat[l].shape[1], (
                f"Level {l}: {A} anchors but {reg_flat[l].shape[1]} anchor "
                "rows in bbox_deltas - anchors do not match feature size")

            if pos_masks is not None and pos_masks[l] is not None:
                if B != 1:
                    raise ValueError(
                        "External pos_masks are only supported for B == 1 "
                        "(a per-level mask cannot distinguish images)")
                pos_mask = pos_masks[l].to(device)
                # Assign each supplied positive to its max-IoU GT.
                if gt.shape[0] > 0:
                    matched = box_iou(anc, gt).argmax(dim=1)
                else:
                    matched = torch.zeros(A, dtype=torch.long, device=device)
            else:
                pos_mask, _, matched = match_anchors_to_gt(
                    anc, gt, pos_iou_thr, neg_iou_thr)

            if not pos_mask.any():
                continue

            deltas_parts.append(reg_flat[l][b][pos_mask])
            anchors_parts.append(anc[pos_mask])
            gt_parts.append(gt[matched[pos_mask]])
            num_pos += int(pos_mask.sum().item())

        if not deltas_parts:
            continue

        deltas_pos = torch.cat(deltas_parts)
        anchors_pos = torch.cat(anchors_parts)
        gt_pos = torch.cat(gt_parts)

        loss = _giou_loss_from_positives(deltas_pos, anchors_pos, gt_pos)
        if loss is not None:
            per_anchor_losses.append(loss)

    if num_pos == 0 or not per_anchor_losses:
        return None, 0
    # Mean of per-(image, level) means; every positive group weighs equally.
    return torch.stack(per_anchor_losses).mean(), num_pos


class GIoULoss(nn.Module):
    """
    GIoU (Generalized IoU) regression loss (SPEC.md §3.2).

    For positive anchors only. Predicted boxes are decoded from the
    SSD-style deltas relative to their anchors; each positive anchor is
    assigned its max-IoU GT box. Loss = mean(1 - GIoU(pred_box, gt_box)),
    where GIoU = IoU - (area(enclosing) - area(union)) / area(enclosing).
    """

    def __init__(self, pos_iou_thr=0.5, neg_iou_thr=0.3):
        super().__init__()
        self.pos_iou_thr = pos_iou_thr
        self.neg_iou_thr = neg_iou_thr

    def forward(self, bbox_deltas, anchors, gt_boxes, pos_masks=None):
        """
        bbox_deltas: list of L tensors (B, 48, H_l, W_l)
        anchors:     list of L tensors (A_l, 4)
        gt_boxes:    list of B per-image tensors (G_b, 4), xyxy
        pos_masks:   optional list of L entries (None or bool (A_l,))

        Returns: scalar loss tensor (0.0-connected if no positives)
        """
        loss, _ = _giou_regression_loss(
            bbox_deltas, anchors, gt_boxes,
            pos_masks=pos_masks,
            pos_iou_thr=self.pos_iou_thr,
            neg_iou_thr=self.neg_iou_thr)
        if loss is None:
            return bbox_deltas[0].sum() * 0.0
        return loss


# ---------------------------------------------------------------------------
# Total loss (SPEC.md §3.3)
# ---------------------------------------------------------------------------

class NLBLoss(nn.Module):
    """
    Combined NLB detection loss:  L = L_cls + lambda * L_reg  (SPEC.md §3.3).

    Runs anchor-GT matching once per (image, level) and feeds the same
    matches to both the OHEM classification loss and the GIoU regression
    loss, so the two heads are always consistent with each other.
    """

    def __init__(self, neg_pos_ratio=3, neg_conf_threshold=0.99,
                 giou_weight=1.0, pos_iou_thr=0.5, neg_iou_thr=0.3):
        super().__init__()
        self.neg_pos_ratio = neg_pos_ratio
        self.neg_conf_threshold = neg_conf_threshold
        self.giou_weight = giou_weight
        self.pos_iou_thr = pos_iou_thr
        self.neg_iou_thr = neg_iou_thr

    def forward(self, cls_logits, bbox_deltas, anchors, gt_boxes,
                return_stats=False):
        """
        cls_logits:  list of L tensors (B, 24, H_l, W_l)  from DetectionHead
        bbox_deltas: list of L tensors (B, 48, H_l, W_l)  from DetectionHead
        anchors:     list of L tensors (A_l, 4) from AnchorGenerator
        gt_boxes:    list of B per-image tensors (G_b, 4), xyxy
                     (a padded (B, G_max, 4) tensor also works)

        Returns:
            (total_loss, cls_loss, reg_loss) scalars, or with a fourth
            stats dict when return_stats=True.
        """
        B = cls_logits[0].shape[0]
        L = len(cls_logits)
        device = cls_logits[0].device

        assert len(bbox_deltas) == L and len(anchors) == L, (
            "cls_logits, bbox_deltas and anchors must all have one entry "
            "per feature level")

        gt_list = _normalize_gt_list(gt_boxes, B, device)

        # ---- shared anchor matching (per image, per level) ----
        match_pos = []       # per level: (A_l,) bool
        match_neg = []
        match_gt = []        # per level: (A_l,) int64
        img_pos_count = []   # per image: num positives

        cls_flat = [_flatten_cls(c) for c in cls_logits]

        for l in range(L):
            A = anchors[l].shape[0]
            anc = anchors[l].to(device)
            assert A == cls_flat[l].shape[1], (
                f"Level {l}: {A} anchors but {cls_flat[l].shape[1]} anchor "
                "rows in cls_logits - anchors do not match feature size")
            pos_all, neg_all, gt_all = [], [], []
            for b in range(B):
                pos_mask, neg_mask, matched = match_anchors_to_gt(
                    anc, gt_list[b], self.pos_iou_thr, self.neg_iou_thr)
                pos_all.append(pos_mask)
                neg_all.append(neg_mask)
                gt_all.append(matched)
            match_pos.append(pos_all)
            match_neg.append(neg_all)
            match_gt.append(gt_all)

        for b in range(B):
            img_pos_count.append(sum(
                int(match_pos[l][b].sum().item()) for l in range(L)))

        # ---- classification loss with OHEM (using the shared matches) ----
        kept_losses = []
        total_kept = 0

        for b in range(B):
            ce_parts, bg_parts, pos_parts, neg_parts = [], [], [], []
            for l in range(L):
                logits_l = cls_flat[l][b]
                labels_l = match_pos[l][b].long()
                ce_l = F.cross_entropy(logits_l, labels_l, reduction="none")
                valid_l = match_pos[l][b] | match_neg[l][b]
                ce_parts.append(ce_l * valid_l)
                bg_parts.append(F.softmax(logits_l, dim=-1)[:, 0])
                pos_parts.append(match_pos[l][b])
                neg_parts.append(match_neg[l][b])

            ce_cat = torch.cat(ce_parts)
            bg_cat = torch.cat(bg_parts)
            pos_cat = torch.cat(pos_parts)
            neg_cat = torch.cat(neg_parts)

            pos_losses = ce_cat[pos_cat]
            kept_losses.append(pos_losses)
            total_kept += pos_losses.numel()

            neg_idx = torch.where(neg_cat)[0]
            num_pos_img = img_pos_count[b]
            if neg_idx.numel() > 0 and num_pos_img > 0:
                neg_ce = ce_cat[neg_idx]
                neg_bg = bg_cat[neg_idx]
                hard = neg_bg <= self.neg_conf_threshold
                neg_ce = neg_ce[hard]
                k = min(self.neg_pos_ratio * num_pos_img, neg_ce.numel())
                if k > 0:
                    topk_ce, _ = torch.topk(neg_ce, k)
                    kept_losses.append(topk_ce)
                    total_kept += k

        if total_kept > 0:
            cls_loss = torch.cat(kept_losses).mean()
        else:
            cls_loss = cls_logits[0].sum() * 0.0

        # ---- regression loss (GIoU) using the same matches ----
        reg_flat = [_flatten_reg(r) for r in bbox_deltas]
        reg_group_losses = []
        total_pos = 0

        for b in range(B):
            gt = gt_list[b]
            deltas_parts, anchors_parts, gt_parts = [], [], []
            for l in range(L):
                pos_mask = match_pos[l][b]
                if not pos_mask.any():
                    continue
                anc = anchors[l].to(device)
                deltas_parts.append(reg_flat[l][b][pos_mask])
                anchors_parts.append(anc[pos_mask])
                gt_parts.append(gt[match_gt[l][b][pos_mask]])
                total_pos += int(pos_mask.sum().item())

            if not deltas_parts:
                continue
            pred = decode_boxes(torch.cat(deltas_parts),
                                torch.cat(anchors_parts))
            loss = generalized_box_iou_loss(
                pred, torch.cat(gt_parts), reduction="none").mean()
            reg_group_losses.append(loss)

        if reg_group_losses:
            reg_loss = torch.stack(reg_group_losses).mean()
        else:
            reg_loss = cls_logits[0].sum() * 0.0

        total_loss = cls_loss + self.giou_weight * reg_loss

        if return_stats:
            stats = {
                "num_positives": total_pos,
                "num_kept_cls": total_kept,
                "img_pos_counts": img_pos_count,
            }
            return total_loss, cls_loss, reg_loss, stats
        return total_loss, cls_loss, reg_loss
