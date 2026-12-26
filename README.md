# Northern Maize Leaf Blight Detection — Paper Reproduction

[![Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/arihantVIT/Plant_Disease_Detection/blob/master/colab.ipynb)

**Paper:** *Northern Maize Leaf Blight Detection Under Complex Field Environment Based on Deep Learning* (Sun et al., IEEE Access 2020)

**Goal:** Reproduce the three core contributions:
1. **Improved Retinex** preprocessing (low-pass output via high-pass filter M = δ - Gaussian(σ))
2. **Multi-input RPN** with 7 conv layers and specific anchor scheme
3. **Transmission Module** for multi-scale feature fusion + GIoU loss

**Target Metrics (from paper Table 1/2):**
- mAP ≥ 88.79% at 320×320
- mAP ≥ 91.83% at 512×512

---

## Repository Structure

```
paper_repro/
├── config.yaml                 # All hyperparameters, paths, settings
├── requirements.txt            # Dependencies
├── SPEC.md                     # Complete technical specification
├── IMPLEMENTATION_PLAN.md      # Step-by-step implementation guide
├── README.md                   # This file
├── data/
│   ├── splits/                 # train.csv, val.csv, test.csv (generated)
│   └── retinex/                # Retinex-processed images (generated)
├── models/
│   ├── __init__.py
│   ├── backbone.py             # ResNet-101 feature extractor
│   ├── rpn_head.py             # 7-layer RPN head (exact paper)
│   ├── transmission_module.py  # Custom TransmissionModule (exact paper)
│   ├── detection_head.py       # 4-layer detection head + cls/reg
│   ├── loss.py                 # Softmax+OHEM cls loss + GIoU reg loss
│   └── nlb_detector.py         # Full model: backbone → RPN → TM → DetHead
├── dataset.py                  # PyTorch Dataset + augmentation pipeline
├── retinex.py                  # Offline Retinex preprocessing script
├── train.py                    # Training loop, logging, checkpointing
├── eval.py                     # mAP@0.5, mAP@[0.5:0.95], FPS measurement
├── inference.py                # Single-image inference CLI
├── scripts/
│   ├── clean_annotations.py    # Data cleaning
│   └── split_dataset.py        # Train/val/test split
└── utils/
    ├── anchors.py              # Anchor generation (paper's scheme)
    ├── box_ops.py              # IoU, GIoU, encode/decode, NMS
    └── metrics.py              # VOC mAP, COCO mAP
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Prepare Data
```bash
# Clean annotations (keep healthy images as negatives)
python scripts/clean_annotations.py --input annotations_handheld.csv --output data/annotations_cleaned.csv

# Split dataset (5:4:1 stratified)
python scripts/split_dataset.py --input data/annotations_cleaned.csv --output data/splits/

# Apply Retinex preprocessing (offline, once)
python retinex.py --input images_handheld --output data/retinex --sigma 30 --per-channel
```

### 3. Train (320×320)
```bash
python train.py --config config.yaml
```
- Batch size: 16
- 60k iterations
- TensorBoard: `tensorboard --logdir logs/tensorboard`

### 4. Evaluate
```bash
python eval.py --config config.yaml --checkpoint checkpoints/best_map.pth --output-dir eval_results
```

### 5. Inference
```bash
# Single image
python inference.py --config config.yaml --checkpoint checkpoints/best_map.pth --input test_image.jpg --output results/

# Directory
python inference.py --config config.yaml --checkpoint checkpoints/best_map.pth --input test_images/ --output results/
```

---

## Key Configuration (config.yaml)

| Parameter | Value |
|-----------|-------|
| Backbone | ResNet-101 (ImageNet pretrained) |
| FPN Levels | P3-P6 (strides 8, 16, 32, 64) |
| RPN | 7 conv layers, 12 anchors/location |
| Transmission Module | 2×3×3 conv + 4×4 deconv stride 2 + sum + 3×3 conv |
| Detection Head | 4 shared conv + 1×1 cls/reg heads |
| Classification Loss | Softmax + OHEM (3:1 neg:pos, drop bg_conf>0.99) |
| Regression Loss | GIoU |
| Optimizer | SGD, lr=0.001, momentum=0.9, wd=5e-4 |
| LR Schedule | MultiStep: [20000, 40000], gamma=0.2 |
| Max Iterations | 60,000 |
| Input Resolution | 320×320 (primary), 512×512 (stretch) |
| Batch Size | 16 (320), 4×4 grad_accum (512) |

---

## Augmentation Pipeline (Exact Paper)

**Photometric (each 50% independent):**
- Brightness: factor ∈ [0.5, 1.5]
- Contrast: factor ∈ [0.5, 1.5]
- Hue: shift ∈ [-18°, 18°]
- Saturation: factor ∈ [0.5, 1.5]
- Lighting noise: PCA jitter (α ~ N(0, 0.1))

**Geometric (each 50% independent):**
- Random crop: min IoU ∈ {0.1, 0.3, 0.5, 0.7, 0.9}
- Random expand: ratio ∈ [1, 4]
- Random mirror: horizontal flip p=0.5

---

## Evaluation Metrics

| Metric | Description | Target |
|--------|-------------|--------|
| VOC mAP@0.5 | 11-point interpolation (primary) | ≥ 88.79% (320), ≥ 90% (512) |
| COCO mAP@[0.5:0.95] | All-point, averaged over IoU thresholds | Report |
| FPS | Batch=1, 10 warmup + 100 timed iters on RTX 3050 6GB | Report |

---

## Google Colab

A Colab notebook is available for easy experimentation with GPU support:

1. **Open in Colab:** Click the "Open in Colab" badge at the top of this README
2. **Mount Google Drive** (optional): Upload your `images_handheld/` dataset to Google Drive
3. **Install dependencies:**
   ```python
   !pip install -r requirements.txt
   ```
4. **Download paper:** The PDF is included in the repository
5. **Run the notebook cells** to train, evaluate, or run inference

### Colab Considerations

- **Dataset:** The full `images_handheld/` dataset (~9.6GB) is too large for Colab. You'll need to:
  - Upload a subset for testing
  - Mount Google Drive with your data
  - Use the Kaggle or similar dataset source
- **GPU:** The notebook automatically uses GPU (Tesla T4 or similar) when available
- **Runtime:** Training 60k iterations at 320×320 takes ~24-48 hours on Colab GPU

---

## Known Deviations from Paper

1. **Backbone feature levels:** Paper uses custom strides 5/10/20/40; we use standard ResNet-FPN P3-P6 (strides 8/16/32/64)
2. **Anchor scales:** Paper uses absolute {20,40,80,160}; we use FPN-relative {32,64,128,256} × ratios
3. **Retinex σ:** Paper doesn't specify; we use σ=30 (scaled for 6000×4000 input)
4. **Hardware:** Paper uses 2×GTX 1080 Ti (22GB); we use 1×RTX 3050 (6GB) with batch/grad_accum adjustments
5. **Healthy images:** We retain 768 zero-annotation images as negative samples (paper unclear)

---

## Hardware Requirements

- **GPU:** RTX 3050 6GB (or better)
- **RAM:** 16GB+ system RAM
- **Storage:** ~10GB for images + checkpoints
- **Training time:** ~24-48 hours for 60k iterations at 320×320

---

## License

For research/reproduction purposes only. Original paper: Sun et al., IEEE Access 2020.