#!/usr/bin/env python3
"""
Verification script: tests the end-to-end workflow by running a small training step
using train.py's logic and testing imports/components from Phase 2.
"""

import sys
import os
import yaml
import tempfile
import torch

def verify():
    print("=== Starting End-to-End Verification with train.py ===")

    # 1. Load config and override iterations and batch size for a quick verification run
    with open("config.yaml", "r") as f:
        cfg = yaml.safe_load(f)

    cfg["train"]["max_iterations"] = 3
    cfg["train"]["log_interval"] = 1
    cfg["train"]["checkpoint_interval"] = 3
    cfg["train"]["batch_size_320"] = 2
    cfg["num_workers"] = 0  # avoid multiprocessing overhead in quick test

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tmp:
        yaml.dump(cfg, tmp)
        temp_config_path = tmp.name

    try:
        from train import train
        print("\n[Verification] Running train.py for 3 iterations...")
        train(config_path=temp_config_path)
        print("\n[Verification] Completed training run!")

        # Check if checkpoint iter_3.pth was created
        ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "iter_3.pth")
        assert os.path.exists(ckpt_path), f"Checkpoint {ckpt_path} was not created!"
        print(f"[Verification] Checkpoint successfully saved at {ckpt_path}")

        # Clean up test checkpoint
        os.remove(ckpt_path)
        print("[Verification] Cleaned up temporary checkpoint.")

    finally:
        if os.path.exists(temp_config_path):
            os.remove(temp_config_path)

    print("\n=== Verification Finished Successfully! ===")

if __name__ == "__main__":
    verify()
