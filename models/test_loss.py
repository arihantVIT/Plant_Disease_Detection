"""
Test script for models/loss.py (SoftmaxOHEMLoss, GIoULoss, NLBLoss).
Verifies correct loss computation, backward pass (gradients), shape handling,
and zero-GT degenerate cases.
"""

import sys
import os

# Ensure models/ is on path
_MODELS_DIR = os.path.dirname(os.path.abspath(__file__))
if _MODELS_DIR not in sys.path:
    sys.path.insert(0, _MODELS_DIR)

import torch
from loss import SoftmaxOHEMLoss, GIoULoss, NLBLoss
from backbone import ResNetFPNBackbone
from rpn_head import RPNHead
from transmission_module import TransmissionModule
from detection_head import DetectionHead
from utils.anchors import AnchorGenerator


def test_loss_functions():
    print("Running test_loss_functions...")

    # 1. Initialize components and generate realistic feature outputs
    backbone = ResNetFPNBackbone(pretrained=False)
    rpn = RPNHead(in_channels=256)
    tm = TransmissionModule(in_channels=512, out_channels=256)
    det_head = DetectionHead(in_channels=256)
    anchor_gen = AnchorGenerator()

    backbone.eval()
    rpn.eval()
    tm.eval()
    det_head.eval()

    # Batch of size 2, 320x320 images
    img = torch.randn(2, 3, 320, 320, requires_grad=True)
    p_feats = backbone(img)
    rpn_feats = [rpn(f) for f in p_feats]

    fused_feats = []
    for i in range(len(rpn_feats) - 1):
        fused_feats.append(tm(rpn_feats[i], rpn_feats[i + 1]))
    fused_feats.append(tm(rpn_feats[-1], None))

    outputs = [det_head(f) for f in fused_feats]
    cls_logits_list, bbox_deltas_list = list(zip(*outputs))

    # Generate anchors for the feature map shapes
    fm_list = [f for f in fused_feats]
    anchors_list = anchor_gen.forward(fm_list)

    # Create dummy GT boxes for batch size 2 [x1, y1, x2, y2] in image coords
    # Image size 320x320
    gt_boxes_batch = [
        torch.tensor([[20.0, 30.0, 100.0, 120.0],
                      [150.0, 160.0, 220.0, 240.0]], dtype=torch.float32),
        torch.tensor([[50.0, 50.0, 150.0, 150.0]], dtype=torch.float32)
    ]

    # 2. Test individual losses
    cls_loss_fn = SoftmaxOHEMLoss()
    giou_loss_fn = GIoULoss()
    nlb_loss_fn = NLBLoss(giou_weight=1.0)

    # Test SoftmaxOHEMLoss
    cls_loss = cls_loss_fn(cls_logits_list, anchors_list, gt_boxes_batch)
    print(f"SoftmaxOHEMLoss: {cls_loss.item():.4f}")
    assert cls_loss.dim() == 0, "Classification loss must be scalar"
    assert not torch.isnan(cls_loss), "Classification loss is NaN"

    # Test GIoULoss
    giou_loss = giou_loss_fn(bbox_deltas_list, anchors_list, gt_boxes_batch)
    print(f"GIoULoss: {giou_loss.item():.4f}")
    assert giou_loss.dim() == 0, "GIoU loss must be scalar"
    assert not torch.isnan(giou_loss), "GIoU loss is NaN"

    # Test combined NLBLoss with stats
    total_loss, c_loss, r_loss, stats = nlb_loss_fn(
        cls_logits_list, bbox_deltas_list, anchors_list, gt_boxes_batch,
        return_stats=True
    )
    print(f"NLBLoss total: {total_loss.item():.4f} "
          f"(cls: {c_loss.item():.4f}, reg: {r_loss.item():.4f})")
    print(f"  Stats: {stats}")

    assert total_loss.dim() == 0, "Total loss must be scalar"
    assert not torch.isnan(total_loss), "Total loss is NaN"
    assert stats["num_positives"] > 0, "Expected positive anchors in test"

    # 3. Test backward pass (gradients flow to model parameters)
    total_loss.backward()
    has_grad = any(p.grad is not None for p in det_head.parameters())
    assert has_grad, "Expected gradients on detection head parameters"
    print("Backward pass test passed (gradients verified on DetectionHead).")

    # 4. Test degenerate case: zero GT boxes in batch
    zero_gt_batch = [
        torch.zeros(0, 4, dtype=torch.float32),
        torch.zeros(0, 4, dtype=torch.float32)
    ]
    zero_total, zero_cls, zero_reg = nlb_loss_fn(
        cls_logits_list, bbox_deltas_list, anchors_list, zero_gt_batch
    )
    print(f"Zero-GT loss: {zero_total.item():.4f} "
          f"(cls: {zero_cls.item():.4f}, reg: {zero_reg.item():.4f})")
    assert not torch.isnan(zero_total), "Zero-GT loss is NaN"

    print("All loss tests passed successfully!")


if __name__ == "__main__":
    test_loss_functions()
