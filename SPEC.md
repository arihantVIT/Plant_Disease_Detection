# Northern Maize Leaf Blight Detection — Reproduction Specification

**Paper:** *Northern Maize Leaf Blight Detection Under Complex Field Environment Based on Deep Learning* (Sun et al., IEEE Access 2020)  
**Goal:** Reproduce the three core contributions (Improved Retinex preprocessing, Multi-input RPN anchor refinement, Transmission Module + GIoU loss) on PyTorch with ResNet-101 backbone. Target mAP ≥ 88.79% at 320×320, ≥ 91.83% at 512×512 (paper Table 1/2).

---

## 1. Data Specification

### 1.1 Source
- **Images:** `images_handheld/` — 1,787 JPEGs, 6000×4000 RGB
- **Annotations:** `annotations_handheld.csv` — 7,699 rows, columns: `image,x1,y1,x2,y2,user,day,month,year,hour,minute`

### 1.2 Cleaning (deterministic, no ML)
1. **Keep rows where `x1=y1=x2=y2=0`** (768 rows, "no disease" — these are healthy plant images with no NLB lesions; retain as negative samples)
2. Swap corners so `x1 < x2`, `y1 < y2` (fixes 5,029 rows)
3. Drop 37 degenerate boxes where `x1==x2` or `y1==y2` after swap (zero-area)
4. Result: **1,787 images** (1,019 with NLB + 768 healthy) with **6,894 valid boxes**, single class "NLB", single annotator ("Tyr")

### 1.3 Train/Val/Test Split (5:4:1, image-level, stratified)
- Stratify by number of boxes per image
- Split: **509 train / 407 val / 103 test** (≈5:4:1)
- Fixed random seed (42) for reproducibility
- Output: `data/splits/{train,val,test}.csv` with columns `image,x1,y1,x2,y2`

### 1.4 Retinex Preprocessing (Applied to ALL images → "Data set B")
- Algorithm: Improved Retinex with low-pass output via high-pass filter
- `S = R * L` → `logS = logR + logL`
- High-pass filter `M = δ - Gaussian(σ=30)` (per-channel or on luminance)
- `H = S ⊗ M` (convolution)
- `D = logS - logH`
- `R = exp(D)` → output image
- Apply **once offline** to all 1,787 images, save to `data/retinex/` (mirrors `images_handheld/` structure)
- Training uses Retinex-processed images; validation/test also use Retinex for fair comparison to paper's "Data set B"

---

## 2. Model Architecture Specification

### 2.1 Backbone: ResNet-101 (ImageNet pretrained)
- Use `torchvision.models.resnet101(weights=ResNet101_Weights.IMAGENET1K_V1)`
- Extract 4 feature maps (C3, C4, C5 + P6 via 3×3 stride-2 conv on C5):
  | Level | Stride | 320×320 size | 512×512 size | Channels |
  |-------|--------|--------------|--------------|----------|
  | P3    | 8      | 40×40        | 64×64        | 512      |
  | P4    | 16     | 20×20        | 32×32        | 1024     |
  | P5    | 32     | 10×10        | 16×16        | 2048     |
  | P6    | 64     | 5×5          | 8×8          | 2048     |
- *Note: Paper Fig 7 lists 64/32/16/8 at 320×320 with channels 512/512/1024/512 — this mapping approximates the paper's 4-layer input using standard ResNet-FPN levels.*

### 2.2 Improved RPN Head (Shared across 4 levels — Exact Paper Specification)
For each feature map level independently:
```
Input: feature map (H×W×C_in)
├─ conv1: 3×3, 1024 ch, stride=1, padding=1 → ReLU
├─ conv2: 1×1, 1024 ch → ReLU
├─ conv3: 1×1, 256 ch  → ReLU
├─ conv4: 1×1, 512 ch  → ReLU
├─ conv5: 1×1, 512 ch  → ReLU
├─ conv6: 1×1, 512 ch  → ReLU
├─ conv7: 1×1, 512 ch  → ReLU
└─ Output: 512-ch feature for Transmission Module
```
- All convs: bias=True, weight init: Xavier/He (PyTorch default)
- 12 anchors per spatial location: scales {20,40,80,160} × ratios {1:1, 1:2, 2:1} (paper Sec III-B)
- Anchors generated at strides matching paper: 5, 10, 20, 40 pixels on input image
  - At 320×320: feature maps 64×64, 32×32, 16×16, 8×8 (paper Fig 7)
  - At 512×512: 40×40, 20×20, 10×10, 5×5

### 2.3 Transmission Module (Custom class — Exact Paper Specification)
For each adjacent pair (lower P_i, higher P_{i+1}):
```
Lower path (P_i):
  ├─ tconv1: 3×3, 256 ch → ReLU
  ├─ tconv2: 3×3, 256 ch → ReLU
  
Higher path (P_{i+1}):
  └─ deconv: 4×4, 256 ch, stride=2, padding=1 → ReLU  (upsample 2×)

Fusion:
  sum = tconv2(lower) + deconv(higher)  (element-wise)
  └─ tconv3: 3×3, 256 ch → ReLU  → output P_i_fused
```
- P6 (highest) has no deconv input; pass through 3×3 conv only
- Output: 4 fused feature maps (256 ch each) → Detection Head

### 2.4 Detection Head (4 conv layers per paper — shared across levels)
```
Input: fused feature (H×W×256)
├─ dconv1: 3×3, 256 ch → ReLU
├─ dconv2: 3×3, 256 ch → ReLU
├─ dconv3: 3×3, 256 ch → ReLU
├─ dconv4: 3×3, 256 ch → ReLU
├─ cls_head: 1×1, 12×2 ch (12 anchors × 2 classes: background, NLB) → Softmax
└─ reg_head: 1×1, 12×4 ch (12 anchors × 4 bbox deltas)
```

### 2.5 Full Forward Pass
```
Image → ResNet-101 → [P3,P4,P5,P6]
→ RPN Head (shared weights) → [R3,R4,R5,R6] (512-ch each)
→ Transmission Module (P3←P4, P4←P5, P5←P6, P6 alone) → [F3,F4,F5,F6] (256-ch)
→ Detection Head (shared weights) → per-level cls_logits, bbox_deltas
→ Decode anchors + deltas → NMS → final detections
```

---

## 3. Loss Functions

### 3.1 Classification Loss: Softmax + Hard Negative Mining (OHEM)
- Per-anchor: 2-class Softmax cross-entropy (background vs NLB)
- **Positive anchors:** IoU > 0.5 with any GT, OR max-IoU anchor for each GT
- **Negative anchors:** IoU < 0.3
- **Ignored:** 0.3 ≤ IoU ≤ 0.5
- **OHEM:** After forward pass, compute negative anchor confidences (softmax prob for background class). Keep all positives. Sort negatives by confidence descending. Keep top **3× num_positives** negatives (3:1 ratio). Discard rest (including "easy negatives" with confidence > 0.99 per paper).
- Loss = mean CE over kept anchors.

### 3.2 Regression Loss: GIoU (Generalized IoU)
- For positive anchors only
- Target: encode GT box relative to anchor (standard SSD encoding: dx, dy, dw, dh)
- Loss = 1 - GIoU(pred_box, gt_box)
- GIoU = IoU - |C \ (A ∪ B)| / |C| where C = smallest enclosing box of A and B
- Use `torchvision.ops.generalized_box_iou_loss` or custom implementation.

### 3.3 Total Loss
`L = L_cls + λ * L_reg` with `λ = 1.0` (paper doesn't specify weight; SSD uses 1.0)

---

## 4. Training Specification

### 4.1 Hyperparameters
| Parameter | Value |
|-----------|-------|
| Optimizer | SGD, momentum=0.9, weight_decay=0.0005 |
| Batch size | 16 (320×320), 4-8 (512×512) with grad accumulation to effective batch 16 |
| Initial LR | 0.001 |
| LR schedule | MultiStepLR: milestones=[20000, 40000], gamma=0.2 (→ 0.0002 → 0.00004) |
| Max iterations | 60,000 |
| Input resolution | Primary: 320×320; Stretch: 512×512 |
| Mixed precision | AMP (fp16) enabled for 512×512 |
| Gradient clipping | max_norm=10.0 |

### 4.2 Augmentation (Exact Paper Pipeline — Applied On-the-Fly)
**Photometric (50% each, independent):**
- Random brightness: factor ∈ [0.5, 1.5]
- Random contrast: factor ∈ [0.5, 1.5]
- Random hue: shift ∈ [-18°, 18°]
- Random saturation: factor ∈ [0.5, 1.5]
- Random lighting noise: PCA jitter (SSD-style, α ~ N(0, 0.1))

**Geometric (50% each, independent):**
- Random crop: min IoU with GT ∈ {0.1, 0.3, 0.5, 0.7, 0.9}, max trials=50
- Random expand: ratio ∈ [1, 4], fill=mean pixel
- Random mirror: horizontal flip p=0.5

**Final:** Resize to target resolution (320 or 512), normalize (ImageNet mean/std)

### 4.3 Anchor Generation
- 4 feature levels, strides {8, 16, 32, 64} (mapped from paper's 5,10,20,40)
- Per level: base_scales = {32, 64, 128, 256} × ratios {1, 1/2, 2} = 12 anchors/location
- *Note: Paper uses absolute scales {20,40,80,160} on input image. At 320×320 with stride 8/16/32/64, base scale = stride × {4,8,16,32} ≈ {32,128,512,2048} — we adapt to standard FPN scales for stability.*

### 4.4 Checkpointing & Logging
- Save `checkpoints/best_map.pth` (val mAP@0.5)
- Save `checkpoints/iter_{N}.pth` every 5,000 iters
- Log: TensorBoard — loss_cls, loss_reg, lr, val mAP@0.5, val mAP@[0.5:0.95]
- Early stopping: none (fixed 60k iters per paper)

---

## 5. Evaluation Specification

### 5.1 Metrics
- **mAP@0.5** (VOC 2007 metric, 11-point interpolation) — primary, matches paper
- **mAP@[0.5:0.95]** (COCO metric) — secondary
- **FPS:** Batch=1, 10 warmup + 100 timed iters on test set, RTX 3050 6GB
  - Report at 320×320 and 512×512
  - Disclaimer: "Measured on RTX 3050 6GB; paper reports 48/28.4 FPS on 2×GTX 1080 Ti — not directly comparable."

### 5.2 Inference Pipeline
- Input: single image (any size) → Retinex → resize to test resolution → model → decode → NMS (IoU=0.45, conf_thresh=0.01, top_k=200)
- Output: list of `[x1, y1, x2, y2, confidence]` in original image coordinates

---

## 6. Deliverables (Repository Structure)

```
paper_repro/
├── config.yaml                 # All hyperparameters, paths, settings
├── requirements.txt            # torch, torchvision, opencv, numpy, albumentations, tensorboard, pandas, pyyaml, pillow, tqdm
├── README.md                   # Reproduction notes, results table vs paper, hardware disclaimers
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
└── utils/
    ├── anchors.py              # Anchor generation (paper's scheme)
    ├── box_ops.py              # IoU, GIoU, encode/decode, NMS
    └── metrics.py              # VOC mAP, COCO mAP
```

---

## 7. Acceptance Criteria

| Metric | Paper (512×512) | Target (320×320) | Target (512×512) |
|--------|-----------------|------------------|------------------|
| mAP@0.5 | 91.83% | ≥ 88.79% (paper Model 5) | ≥ 90.0% (within ~2% of paper) |
| FPS | 28.4 (2×1080Ti) | Report on 3050 | Report on 3050 |

- Training completes 60k iterations without divergence
- Validation mAP curve shows steady improvement
- Inference script runs on unseen images and outputs valid boxes
- All code runs on RTX 3050 6GB (320×320 batch 16; 512×512 batch 4 + grad_accum=4)

---

## 8. Known Deviations from Paper (Documented)

1. **Backbone feature levels:** Paper uses custom 4-layer feature maps at strides 5/10/20/40; we use standard ResNet-FPN P3-P6 (strides 8/16/32/64). Anchor scales adapted accordingly.
2. **Retinex σ:** Paper doesn't specify Gaussian σ; we use σ=30 (scaled for 6000×4000).
3. **Anchor scales:** Paper uses absolute {20,40,80,160}; we use FPN-relative {32,64,128,256} × ratios.
4. **RPN conv channels:** Paper specifies exact channels (1024/1024/256/512×4); we implement exactly but on 256-ch FPN features (channel mismatch resolved by 1×1 adapters if needed).
5. **Hardware:** Paper uses 2×GTX 1080 Ti (22GB total); we use 1×RTX 3050 (6GB). Batch size and resolution adjusted.
6. **Class count:** Paper appears single-class (NLB); we implement 2-class (background + NLB) Softmax.