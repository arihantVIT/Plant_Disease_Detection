# Implementation Plan: Northern Maize Leaf Blight Detection Reproduction

## Project Overview
Reproduce Sun et al. (IEEE Access 2020) NLB detection paper with three core contributions:
1. **Improved Retinex** preprocessing (low-pass output via high-pass filter M = δ - Gaussian(σ))
2. **Multi-input RPN** with 7 conv layers and specific anchor scheme
3. **Transmission Module** for multi-scale feature fusion + GIoU loss

**Target:** mAP ≥ 88.79% (320×320), ≥ 91.83% (512×512)  
**Hardware:** RTX 3050 6GB (adapted from paper's 2×GTX 1080 Ti)

---

## Phase 1: Environment & Data Preparation (Days 1-2)

### 1.1 Setup Environment
- [ ] Create `requirements.txt` with all dependencies
- [ ] Install dependencies: `pip install -r requirements.txt`
- [ ] Verify CUDA/PyTorch: `torch.cuda.is_available()`, GPU memory check

### 1.2 Data Cleaning & Splitting
- [ ] Write `scripts/clean_annotations.py`:
  - Load `annotations_handheld.csv` (7,699 rows)
  - Keep zero-coordinate rows (768 healthy images) as negative samples
  - Fix corner order: swap where x1>x2 or y1>y2 (5,029 rows)
  - Drop 37 degenerate zero-area boxes after swap
  - Output cleaned CSV with columns: `image,x1,y1,x2,y2`
- [ ] Write `scripts/split_dataset.py`:
  - Stratify by boxes-per-image (5:4:1 split)
  - Fixed seed 42 for reproducibility
  - Output: `data/splits/{train,val,test}.csv`
  - Expected: 1,019 NLB + 768 healthy = 1,787 total images

### 1.3 Retinex Preprocessing (Offline)
- [ ] Create `retinex.py` with Improved Retinex implementation
- [ ] Run `python retinex.py --input images_handheld --output data/retinex --sigma 30 --per-channel`
- [ ] Verify output: 1,787 processed images in `data/retinex/`
- [ ] Visual spot-check: compare original vs Retinex for quality

---

## Phase 2: Model Implementation (Days 3-7)

### 2.1 Backbone (ResNet-101 FPN) - **TODO**
- File: `models/backbone.py`
- Extracts P3-P6 (strides 8,16,32,64, 256ch each)

### 2.2 RPN Head (Exact Paper: 7 conv layers) - **TODO**
- File: `models/rpn_head.py`
- Channels: [1024, 1024, 256, 512, 512, 512, 512]
- Kernels: [3, 1, 1, 1, 1, 1, 1]

### 2.3 Transmission Module - **TODO**
- File: `models/transmission_module.py`
- Lower: 2×3×3 conv → Higher: 4×4 deconv stride 2 → Sum → 3×3 conv

### 2.4 Detection Head - **TODO**
- File: `models/detection_head.py`
- 4 shared conv + cls/reg 1×1 heads

### 2.5 Loss Functions - **TODO**
- File: `models/loss.py`
- SoftmaxOHEMLoss (pos IoU>0.5, neg IoU<0.3, 3:1 ratio, drop bg_conf>0.99)
- GIoULoss for regression

### 2.6 Full Detector - **TODO**
- File: `models/nlb_detector.py`
- Integrates backbone → RPN → TM → Detection Head
- AnchorGenerator with paper's anchor scheme

### 2.7 Remaining Utils - **TODO**
- `utils/anchors.py` - Anchor generation (paper + standard)
- `utils/box_ops.py` - IoU, GIoU, encode/decode, NMS
- `utils/metrics.py` - VOC mAP (11-point), COCO mAP
- `dataset.py` - NLBDataset with exact paper augmentation
- `retinex.py` - Offline preprocessing script

---

## Phase 3: Training Pipeline (Days 8-10)

### 3.1 Training Script (`train.py`) - **TODO**
- Iteration-based training (60k iterations)
- Mixed precision (AMP) for 512×512
- Gradient accumulation for effective batch 16
- MultiStepLR: milestones [20000, 40000], gamma=0.2
- TensorBoard logging
- Checkpointing (best mAP + every 5k iters)

### 3.2 Evaluation Script (`eval.py`) - **TODO**
```python
# Required functionality:
- Load model checkpoint
- Run on val/test set
- Compute VOC mAP@0.5 (11-point) - PRIMARY
- Compute COCO mAP@[0.5:0.95] - SECONDARY
- Output per-class AP + mAP
- Save results JSON
```

### 3.3 Inference Script (`inference.py`) - **TODO**
```python
# Required functionality:
- Single image or directory input
- Apply Retinex → resize → model → NMS
- Output: annotated image + JSON with boxes/scores
- CLI: python inference.py --input img.jpg --checkpoint best_map.pth --output results/
```

---

## Phase 4: Training Execution (Days 11-20)

### 4.1 320×320 Training (Primary)
```bash
python train.py --config config.yaml
```
- Batch size: 16
- 60k iterations ≈ ~375 epochs on 509 train images
- Expected time: ~24-48 hours on RTX 3050
- Monitor: loss curves, val mAP every 5k iters

### 4.2 512×512 Training (Stretch)
```bash
# Modify config: primary_resolution=512, batch_size_512=4, grad_accum=4
python train.py --config config_512.yaml
```
- Effective batch 16 via grad accumulation
- AMP enabled
- Longer per-iteration time

### 4.3 Checkpoints to Monitor
| Iteration | Expected mAP@0.5 (320) | Notes |
|-----------|------------------------|-------|
| 10,000    | ~60-70%                | Early convergence |
| 20,000    | ~75-80%                | First LR drop |
| 40,000    | ~83-86%                | Second LR drop |
| 60,000    | ≥ 88.79%               | Target |

---

## Phase 5: Evaluation & Verification (Days 21-22)

### 5.1 Final Evaluation
```bash
python eval.py --checkpoint checkpoints/best_map.pth --config config.yaml
```
- Report VOC mAP@0.5 (primary, matches paper)
- Report COCO mAP@[0.5:0.95] (secondary)
- Per-class AP (background, NLB)

### 5.2 FPS Measurement
```bash
python eval.py --fps-only --checkpoint checkpoints/best_map.pth
```
- 10 warmup + 100 timed iters
- Batch=1
- Resolutions: 320×320 and 512×512
- Report with hardware disclaimer

### 5.3 Qualitative Inspection
- Run `inference.py` on test set
- Visualize predictions vs GT
- Check: false positives on healthy leaves, missed small lesions

---

## Phase 6: Documentation & Deliverables (Day 23)

### 6.1 README.md ✅ **DONE**
- Paper reference & reproduction goals
- Hardware & software specs
- Results table: Paper vs Reproduction
- Known deviations (Section 8 of SPEC.md)
- How to run: train/eval/inference

### 6.2 Requirements.txt - **TODO**
- torch, torchvision, opencv-python, numpy, albumentations, tensorboard, pandas, pyyaml, pillow, tqdm

### 6.3 Results Summary
| Metric | Paper (512) | Repro (320) | Repro (512) | Status |
|--------|-------------|-------------|-------------|--------|
| mAP@0.5 | 91.83% | ≥88.79% | ≥90.0% | TBD |
| FPS | 28.4 (2×1080Ti) | TBD | TBD | TBD |

### 6.4 Repository Structure Verification
```
paper_repro/
├── config.yaml
├── requirements.txt
├── README.md
├── IMPLEMENTATION_PLAN.md
├── SPEC.md
├── data/
│   ├── splits/{train,val,test}.csv
│   └── retinex/ (1,787 images)
├── models/
│   ├── backbone.py
│   ├── rpn_head.py
│   ├── transmission_module.py
│   ├── detection_head.py
│   ├── loss.py
│   └── nlb_detector.py
├── dataset.py
├── retinex.py
├── train.py
├── eval.py
├── inference.py
├── utils/
│   ├── anchors.py
│   ├── box_ops.py
│   └── metrics.py
└── checkpoints/
    ├── best_map.pth
    └── iter_*.pth
```

---

## Risk Mitigation

| Risk | Mitigation |
|------|------------|
| OOM on RTX 3050 6GB | 320: batch 16 no AMP; 512: batch 4 + AMP + grad_accum=4 |
| mAP gap vs paper | Document deviations (backbone levels, anchor scales, σ=30); try paper's exact anchors |
| Slow training | Mixed precision, gradient accumulation, num_workers=4 |
| Data leakage | Fixed seed, image-level split, no test images in train |

---

## Next Actions (Priority Order)
1. **Create `requirements.txt`** - List all dependencies
2. **Create model implementation files** (Phase 2):
   - `models/backbone.py`, `models/rpn_head.py`, `models/transmission_module.py`
   - `models/detection_head.py`, `models/loss.py`, `models/nlb_detector.py`
   - `utils/anchors.py`, `utils/box_ops.py`, `utils/metrics.py`
3. **Create data pipeline files**:
   - `dataset.py` (NLBDataset with paper augmentation)
   - `retinex.py` (offline preprocessing)
   - `scripts/clean_annotations.py`, `scripts/split_dataset.py`
4. **Create training/eval/inference scripts** (Phase 3):
   - `train.py`, `eval.py`, `inference.py`
5. **Run data cleaning & splitting** - Generate `data/splits/*.csv`
6. **Run Retinex preprocessing** - Generate `data/retinex/`
7. **Start 320×320 training** - Monitor TensorBoard
8. **Evaluate & iterate** - Adjust if mAP not converging