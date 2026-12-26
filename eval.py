#!/usr/bin/env python3
"""
eval.py — Evaluation script for NLB detection.

Features:
- VOC mAP@0.5 (11-point interpolation)
- COCO mAP@[0.5:0.95]
- FPS Benchmarking
- Support for 320x320 and 512x512 resolutions
"""

import os
import time
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm

from dataset import NLBDataset
from models.nlb_detector import NLBDetector
from utils.anchors import AnchorGenerator
from utils.box_ops import decode_boxes, nms
from utils.metrics import evaluate_predictions
from models.loss import _flatten_cls, _flatten_reg

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def postprocess(outputs, anchors, conf_thresh=0.01, nms_thresh=0.45, top_k=200):
    """
    Postprocess model outputs: flattening, decoding, and NMS.
    """
    all_scores = []
    all_boxes = []

    for (cls_logits, bbox_deltas), level_anchors in zip(outputs, anchors):
        # Flatten: (B, 24, H, W) -> (B, A, 2)
        cls_flat = _flatten_cls(cls_logits)
        # Flatten: (B, 48, H, W) -> (B, A, 4)
        reg_flat = _flatten_reg(bbox_deltas)

        # Softmax for scores (background, NLB)
        scores = torch.softmax(cls_flat, dim=-1)[:, :, 1]  # Class 1 is NLB

        # Decode boxes
        # level_anchors is (A, 4), reg_flat is (B, A, 4)
        B, A, _ = reg_flat.shape
        level_anchors_batched = level_anchors.unsqueeze(0).expand(B, A, 4).to(reg_flat.device)
        boxes = decode_boxes(reg_flat.reshape(-1, 4), level_anchors_batched.reshape(-1, 4))
        boxes = boxes.reshape(B, A, 4)

        all_scores.append(scores)
        all_boxes.append(boxes)

    # Concatenate across levels
    all_scores = torch.cat(all_scores, dim=1)  # (B, total_A)
    all_boxes = torch.cat(all_boxes, dim=1)    # (B, total_A, 4)

    batch_results = []
    for b in range(all_scores.shape[0]):
        s = all_scores[b]
        b_boxes = all_boxes[b]

        # Filter by confidence
        keep = s > conf_thresh
        s = s[keep]
        b_boxes = b_boxes[keep]

        if len(s) == 0:
            batch_results.append((torch.zeros(0, 4), torch.zeros(0)))
            continue

        # Apply NMS
        keep_idx = nms(b_boxes, s, nms_thresh)
        s = s[keep_idx]
        b_boxes = b_boxes[keep_idx]

        # Keep top K
        if len(s) > top_k:
            s = s[:top_k]
            b_boxes = b_boxes[:top_k]

        batch_results.append((b_boxes, s))

    return batch_results

def run_evaluation(config_path, checkpoint_path, split="val", resolution=None, fps_only=False):
    cfg = load_config(config_path)
    device = torch.device(cfg.get("device", "cuda") if torch.cuda.is_available() else "cpu")

    if resolution is None:
        resolution = cfg["train"]["primary_resolution"]

    print(f"[Eval] Resolution: {resolution}x{resolution}, Split: {split}, Device: {device}")

    # 1. Dataset
    dataset = NLBDataset(
        split=split,
        resize_size=resolution,
        dataroot=".",
        retinex_dir=cfg["data"]["retinex_dir"],
        splits_dir=cfg["data"]["splits_dir"],
        csv_annotations=cfg["data"]["annotations_csv"],
        augment=False
    )
    dataloader = DataLoader(
        dataset,
        batch_size=1 if fps_only else cfg["eval"]["batch_size"],
        shuffle=False,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=lambda x: zip(*x)
    )

    # 2. Model
    model = NLBDetector(num_anchors=cfg["model"]["rpn_head"]["num_anchors_per_level"])
    model.to(device)

    if checkpoint_path and os.path.exists(checkpoint_path):
        print(f"[Eval] Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
        else:
            model.load_state_dict(checkpoint)
    else:
        print("[Eval] WARNING: No checkpoint loaded, evaluating random model.")

    model.eval()

    # 3. Anchor Generator
    anchor_gen = AnchorGenerator(
        scales=tuple(cfg["model"]["anchors"]["base_scales"]),
        ratios=tuple(cfg["model"]["anchors"]["ratios"]),
        strides=tuple(cfg["model"]["anchors"]["feature_strides"])
    )

    if fps_only:
        run_fps_benchmark(model, anchor_gen, device, resolution, cfg)
        return

    # 4. Inference Loop
    all_pred_boxes = []
    all_pred_scores = []
    all_gt_boxes = []

    conf_thresh = cfg["eval"]["conf_thresh"]
    nms_thresh = cfg["eval"]["nms_iou_thresh"]
    top_k = cfg["eval"]["top_k"]

    with torch.no_grad():
        for images, targets, names in tqdm(dataloader, desc=f"Evaluating {split}"):
            images = torch.stack(images).to(device)
            outputs = model(images)

            # Generate anchors for this resolution
            dummy_fmaps = [torch.zeros(1, 256, o[0].shape[2], o[0].shape[3], device=device) for o in outputs]
            anchors = anchor_gen.forward(dummy_fmaps)

            # Postprocess
            results = postprocess(outputs, anchors, conf_thresh, nms_thresh, top_k)

            for (boxes, scores), target in zip(results, targets):
                all_pred_boxes.append(boxes.cpu().numpy())
                all_pred_scores.append(scores.cpu().numpy())
                all_gt_boxes.append(target["gt_boxes"].cpu().numpy())

    # 5. Calculate Metrics
    print("[Eval] Calculating metrics...")
    metrics = evaluate_predictions(all_pred_boxes, all_pred_scores, all_gt_boxes)

    print("-" * 30)
    print(f"Results for {split} split ({resolution}x{resolution}):")
    print(f"  mAP@0.5:         {metrics['mAP@0.5']:.4f}")
    print(f"  mAP@[0.5:0.95]:  {metrics['mAP@[0.5:0.95]']:.4f}")
    print(f"  Recall@0.5:      {metrics['recall@0.5']:.4f}")
    print(f"  Precision@0.5:   {metrics['precision@0.5']:.4f}")
    print("-" * 30)

    return metrics

def run_fps_benchmark(model, anchor_gen, device, resolution, cfg):
    warmup_iters = cfg["eval"]["warmup_iters"]
    timed_iters = cfg["eval"]["timed_iters"]

    print(f"[FPS] Starting benchmark: {warmup_iters} warmup, {timed_iters} timed iterations...")

    x = torch.randn(1, 3, resolution, resolution).to(device)

    # Warmup
    with torch.no_grad():
        for _ in range(warmup_iters):
            _ = model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()

    # Timed loop
    start_time = time.time()
    with torch.no_grad():
        for _ in range(timed_iters):
            outputs = model(x)
            # We also include anchor generation and post-processing for realistic FPS
            dummy_fmaps = [torch.zeros(1, 256, o[0].shape[2], o[0].shape[3], device=device) for o in outputs]
            anchors = anchor_gen.forward(dummy_fmaps)
            _ = postprocess(outputs, anchors, cfg["eval"]["conf_thresh"], cfg["eval"]["nms_iou_thresh"], cfg["eval"]["top_k"])

            if device.type == "cuda":
                torch.cuda.synchronize()

    total_time = time.time() - start_time
    fps = timed_iters / total_time

    print("-" * 30)
    print(f"FPS Benchmark ({resolution}x{resolution}):")
    print(f"  Total time: {total_time:.2f}s for {timed_iters} iters")
    print(f"  Average FPS: {fps:.2f}")
    print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate NLB Detector")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--checkpoint", default=None, help="Path to checkpoint .pth")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"], help="Dataset split")
    parser.add_argument("--resolution", type=int, help="Override resolution (320 or 512)")
    parser.add_argument("--fps-only", action="store_true", help="Only run FPS benchmark")
    args = parser.parse_args()

    run_evaluation(
        config_path=args.config,
        checkpoint_path=args.checkpoint,
        split=args.split,
        resolution=args.resolution,
        fps_only=args.fps_only
    )
