#!/usr/bin/env python3
"""
Test the full workflow: Dataset -> Model -> Loss -> Backward.
"""

import os
import sys
import torch
from torch.utils.data import DataLoader

# Add root to path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from dataset import NLBDataset
from models.nlb_detector import NLBDetector
from models.loss import NLBLoss
from utils.anchors import AnchorGenerator

def test_workflow():
    print("Starting full workflow test...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1. Dataset & DataLoader
    # Use small batch size for testing
    dataset = NLBDataset(split="train", resize_size=320, augment=True)

    def collate_fn(batch):
        images, targets, names = zip(*batch)
        images = torch.stack(images, dim=0)
        return images, targets, names

    dataloader = DataLoader(dataset, batch_size=2, shuffle=True, collate_fn=collate_fn)

    # 2. Model
    model = NLBDetector().to(device)
    model.train()

    # 3. Loss
    criterion = NLBLoss().to(device)

    # 4. Anchor Generator (to provide anchors for loss)
    anchor_generator = AnchorGenerator()

    # Get one batch
    images, targets, names = next(iter(dataloader))
    images = images.to(device)

    # Extract GT boxes for loss
    # NLBLoss expects a list of (G_i, 4) tensors
    gt_boxes = [t["gt_boxes"].to(device) for t in targets]

    print(f"Batch loaded: images={images.shape}, num_gt={[len(gt) for gt in gt_boxes]}")

    # 5. Forward Pass
    outputs = model(images)
    # outputs is list of (cls_logits, bbox_deltas) per level
    cls_logits = [o[0] for o in outputs]
    bbox_deltas = [o[1] for o in outputs]

    # Generate anchors for all pyramid levels
    # Pyramid shapes: 40x40, 20x20, 10x10, 5x5
    # We can get these from the shapes of cls_logits
    dummy_fmaps = [torch.zeros(1, 256, c.shape[2], c.shape[3], device=device) for c in cls_logits]
    anchors = anchor_generator.forward(dummy_fmaps)

    print(f"Model forward pass OK. Num levels: {len(cls_logits)}")
    for i, anc in enumerate(anchors):
        print(f"  Level {i} anchors: {anc.shape}")

    # 6. Loss Calculation
    total_loss, cls_loss, reg_loss, stats = criterion(
        cls_logits, bbox_deltas, anchors, gt_boxes, return_stats=True
    )

    print(f"Loss calculation OK:")
    print(f"  Total Loss: {total_loss.item():.4f}")
    print(f"  Cls Loss:   {cls_loss.item():.4f}")
    print(f"  Reg Loss:   {reg_loss.item():.4f}")
    print(f"  Stats:      {stats}")

    # 7. Backward Pass
    total_loss.backward()
    print("Backward pass OK.")

    # 8. Check gradients
    has_grad = any(p.grad is not None for p in model.parameters())
    print(f"Gradients present: {has_grad}")

    if has_grad:
        print("Full workflow test PASSED!")
    else:
        print("Full workflow test FAILED (no gradients)!")

if __name__ == "__main__":
    test_workflow()