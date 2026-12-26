#!/usr/bin/env python3
"""
train.py — Training pipeline for NLB detection reproducing Sun et al. (IEEE Access 2020).

Features:
- Config driven (config.yaml)
- Iteration-based training (default 60k iterations)
- Mixed precision training (AMP) support
- Gradient accumulation for effective batch size
- MultiStepLR scheduler (milestones at 20k, 40k)
- Gradient clipping
- Checkpointing (best mAP and periodic iter_*.pth)
- TensorBoard logging
"""

import os
import sys
import argparse
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from dataset import NLBDataset
from models.nlb_detector import NLBDetector
from models.loss import NLBLoss
from utils.anchors import AnchorGenerator

def load_config(config_path="config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def collate_fn(batch):
    images, targets, names = zip(*batch)
    images = torch.stack(images, dim=0)
    return images, targets, names

def train(config_path="config.yaml", resume_checkpoint=None):
    cfg = load_config(config_path)

    # 1. Device and Hardware Setup
    if cfg.get("deterministic", False):
        torch.manual_seed(cfg.get("seed", 42))
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device_name = cfg.get("device", "cuda")
    device = torch.device(device_name if torch.cuda.is_available() and device_name == "cuda" else "cpu")
    print(f"[Train] Using device: {device}")

    # Resolution & Batching parameters
    resolution = cfg["train"]["primary_resolution"]
    if resolution == 320:
        batch_size = cfg["train"]["batch_size_320"]
        grad_accum_steps = 1
        use_amp = cfg["train"]["amp"]["enabled_320"]
    else:
        batch_size = cfg["train"]["batch_size_512"]
        grad_accum_steps = cfg["train"]["grad_accum_steps_512"]
        use_amp = cfg["train"]["amp"]["enabled_512"]

    print(f"[Train] Resolution: {resolution}x{resolution}, Batch size per step: {batch_size}, "
          f"Accumulation steps: {grad_accum_steps} (Effective batch: {batch_size * grad_accum_steps}), AMP: {use_amp}")

    # 2. DataLoaders
    train_dataset = NLBDataset(
        split="train",
        resize_size=resolution,
        dataroot=".",
        retinex_dir=cfg["data"]["retinex_dir"],
        splits_dir=cfg["data"]["splits_dir"],
        csv_annotations=cfg["data"]["annotations_csv"],
        augment=True
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=cfg.get("num_workers", 4),
        collate_fn=collate_fn,
        pin_memory=(device.type == "cuda")
    )

    # 3. Model Architecture
    model = NLBDetector(num_anchors=cfg["model"]["rpn_head"]["num_anchors_per_level"])
    model.to(device)

    # 4. Loss Function
    criterion = NLBLoss(
        neg_pos_ratio=cfg["loss"]["cls"]["ohem_neg_pos_ratio"],
        neg_conf_threshold=cfg["loss"]["cls"]["ohem_conf_thresh"],
        giou_weight=cfg["loss"]["reg"]["weight"],
        pos_iou_thr=cfg["loss"]["cls"]["pos_iou_thresh"],
        neg_iou_thr=cfg["loss"]["cls"]["neg_iou_thresh"]
    ).to(device)

    # 5. Anchor Generator
    anchor_gen = AnchorGenerator(
        scales=tuple(cfg["model"]["anchors"]["base_scales"]),
        ratios=tuple(cfg["model"]["anchors"]["ratios"]),
        strides=tuple(cfg["model"]["anchors"]["feature_strides"])
    )

    # 6. Optimizer & Scheduler
    optimizer = optim.SGD(
        model.parameters(),
        lr=cfg["train"]["optimizer"]["lr"],
        momentum=cfg["train"]["optimizer"]["momentum"],
        weight_decay=cfg["train"]["optimizer"]["weight_decay"],
        nesterov=cfg["train"]["optimizer"].get("nesterov", True)
    )

    scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer,
        milestones=cfg["train"]["lr_scheduler"]["milestones"],
        gamma=cfg["train"]["lr_scheduler"]["gamma"]
    )

    scaler = torch.cuda.amp.GradScaler(enabled=(use_amp and device.type == "cuda"))

    # Resume from checkpoint if provided
    start_iter = 0
    if resume_checkpoint and os.path.exists(resume_checkpoint):
        print(f"[Train] Resuming from checkpoint: {resume_checkpoint}")
        checkpoint = torch.load(resume_checkpoint, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            start_iter = checkpoint.get("iteration", 0)
        else:
            model.load_state_dict(checkpoint)

    # 7. Logging & Checkpoints setup
    checkpoints_dir = cfg["paths"]["checkpoints_dir"]
    os.makedirs(checkpoints_dir, exist_ok=True)
    tb_dir = cfg["paths"]["tensorboard_dir"]
    os.makedirs(tb_dir, exist_ok=True)
    writer = SummaryWriter(tb_dir)

    max_iters = cfg["train"]["max_iterations"]
    log_interval = cfg["train"]["log_interval"]
    checkpoint_interval = cfg["train"]["checkpoint_interval"]
    grad_clip_enabled = cfg["train"]["grad_clip"]["enabled"]
    grad_clip_norm = cfg["train"]["grad_clip"]["max_norm"]

    model.train()
    iteration = start_iter
    running_loss = 0.0
    running_cls = 0.0
    running_reg = 0.0

    print(f"[Train] Starting from iteration {start_iter} to {max_iters}...")
    pbar = tqdm(total=max_iters, initial=start_iter)

    while iteration < max_iters:
        for images, targets, _ in train_loader:
            if iteration >= max_iters:
                break

            images = images.to(device)
            gt_boxes = [t["gt_boxes"].to(device) for t in targets]

            with torch.cuda.amp.autocast(enabled=(use_amp and device.type == "cuda")):
                outputs = model(images)
                cls_logits = [o[0] for o in outputs]
                bbox_deltas = [o[1] for o in outputs]

                # Generate anchors corresponding to pyramid level spatial dimensions
                dummy_fmaps = [
                    torch.zeros(1, 256, c.shape[2], c.shape[3], device=device)
                    for c in cls_logits
                ]
                anchors = anchor_gen.forward(dummy_fmaps)

                total_loss, cls_loss, reg_loss = criterion(
                    cls_logits, bbox_deltas, anchors, gt_boxes
                )
                loss_to_scale = total_loss / grad_accum_steps

            scaler.scale(loss_to_scale).backward()

            if (iteration + 1) % grad_accum_steps == 0 or (iteration + 1) == max_iters:
                if grad_clip_enabled:
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            running_loss += total_loss.item()
            running_cls += cls_loss.item()
            running_reg += reg_loss.item()

            iteration += 1
            pbar.update(1)

            # Logging
            if iteration % log_interval == 0:
                avg_loss = running_loss / log_interval
                avg_cls = running_cls / log_interval
                avg_reg = running_reg / log_interval
                lr = scheduler.get_last_lr()[0]

                writer.add_scalar("Loss/total", avg_loss, iteration)
                writer.add_scalar("Loss/cls", avg_cls, iteration)
                writer.add_scalar("Loss/reg", avg_reg, iteration)
                writer.add_scalar("LR", lr, iteration)

                pbar.set_postfix({"Loss": f"{avg_loss:.4f}", "LR": f"{lr:.6f}"})

                running_loss = 0.0
                running_cls = 0.0
                running_reg = 0.0

            # Save periodic checkpoint
            if iteration % checkpoint_interval == 0 or iteration == max_iters:
                ckpt_path = os.path.join(checkpoints_dir, f"iter_{iteration}.pth")
                state = {
                    "iteration": iteration,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "config": cfg,
                }
                torch.save(state, ckpt_path)
                print(f"\n[Train] Saved checkpoint to {ckpt_path}")

    pbar.close()
    writer.close()
    print("[Train] Training completed successfully!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NLB Detector")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--resume", default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    train(config_path=args.config, resume_checkpoint=args.resume)
