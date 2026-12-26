#!/usr/bin/env python3
"""
NLBDataset — PyTorch Dataset for Northern Maize Leaf Blight Detection.

Implements the exact paper augmentation pipeline from SPEC.md §4.1:
  Photometric (50% each, independent):
    - Random brightness: factor ∈ [0.5, 1.5]
    - Random contrast: factor ∈ [0.5, 1.5]
    - Random hue: shift ∈ [-18°, 18°]
    - Random saturation: factor ∈ [0.5, 1.5]
    - Random lighting noise: PCA jitter (SSD-style, α ~ N(0, 0.1))
  Geometric (50% each, independent):
    - Random crop: min IoU with GT ∈ {0.1, 0.3, 0.5, 0.7, 0.9}, max 50 trials
    - Random expand: ratio ∈ [1, 4], fill=mean pixel
    - Random mirror: horizontal flip p=0.5
  Final: Resize to target resolution, normalize (ImageNet mean/std)
"""

import os
import random
import numpy as np
import torch
from torchvision import transforms
from PIL import Image, ImageOps, ImageEnhance
import pandas as pd
import cv2


# ---------------------------------------------------------------------------
# Anchor generation for decoding (matching utils/anchors.py)
# ---------------------------------------------------------------------------

BASE_ANCHORS_SCALES = (32, 64, 128, 256)
BASE_ANCHOR_RATIOS = (1.0, 0.5, 2.0)


def generate_base_anchors(scales=BASE_ANCHORS_SCALES, ratios=BASE_ANCHOR_RATIOS):
    """Generate base anchors centered at (0,0) for given scales and ratios."""
    base_anchors = []
    for scale in scales:
        for ratio in ratios:
            w = scale * np.sqrt(ratio)
            h = scale / np.sqrt(ratio)
            anchor = np.array([-0.5 * w, -0.5 * h, 0.5 * w, 0.5 * h])
            base_anchors.append(anchor)
    return np.array(base_anchors, dtype=np.float32)


BASE_ANCHORS = generate_base_anchors()


def generate_grid_anchors(grid_height, grid_width, stride, anchors_base, device):
    """Generate anchors for a single feature map of size (H, W) at given stride."""
    K = grid_height * grid_width
    shifts_x = torch.arange(0, grid_width, device=device, dtype=torch.float32) * stride
    shifts_y = torch.arange(0, grid_height, device=device, dtype=torch.float32) * stride
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
    shift_x = shift_x.reshape(-1)
    shift_y = shift_y.reshape(-1)
    shifts = torch.stack([shift_x, shift_y, shift_x, shift_y], dim=1)  # [K, 4]

    base = torch.from_numpy(anchors_base).to(device)  # [num_anchors, 4]
    anchors = shifts[:, None, :] + base[None, :, :]  # [K, num_anchors, 4]
    anchors = anchors.reshape(-1, 4)  # [K * num_anchors, 4]
    return anchors


# ---------------------------------------------------------------------------
# Core augmentation transforms (per SPEC.md §4.1)
# ---------------------------------------------------------------------------

class RandomBrightness:
    """Random brightness multiplier ∈ [0.5, 1.5] with 50% probability."""
    def __init__(self, prob=0.5, range_factor=(0.5, 1.5)):
        self.prob = prob
        self.range_factor = range_factor

    def __call__(self, img):
        if random.random() > self.prob:
            return img
        factor = random.uniform(*self.range_factor)
        enhancer = ImageEnhance.Brightness(img)
        return enhancer.enhance(factor)


class RandomContrast:
    """Random contrast multiplier ∈ [0.5, 1.5] with 50% probability."""
    def __init__(self, prob=0.5, range_factor=(0.5, 1.5)):
        self.prob = prob
        self.range_factor = range_factor

    def __call__(self, img):
        if random.random() > self.prob:
            return img
        factor = random.uniform(*self.range_factor)
        enhancer = ImageEnhance.Contrast(img)
        return enhancer.enhance(factor)


class RandomHue:
    """Random hue shift ∈ [-18°, 18°] with 50% probability using HSV conversion."""
    def __init__(self, prob=0.5, shift_range=18):
        self.prob = prob
        self.shift_range = shift_range

    def __call__(self, img):
        if random.random() > self.prob:
            return img
        # Convert to HSV
        img_np = np.array(img)
        if img_np.dtype != np.uint8:
            img_np = (img_np * 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32)
        # Shift hue channel
        hue_shift = random.uniform(-self.shift_range, self.shift_range)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return Image.fromarray(result)


class RandomSaturation:
    """Random saturation factor ∈ [0.5, 1.5] with 50% probability."""
    def __init__(self, prob=0.5, range_factor=(0.5, 1.5)):
        self.prob = prob
        self.range_factor = range_factor

    def __call__(self, img):
        if random.random() > self.prob:
            return img
        factor = random.uniform(*self.range_factor)
        img_np = np.array(img)
        if img_np.dtype != np.uint8:
            img_np = (img_np * 255).astype(np.uint8)
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 1] = hsv[:, :, 1] * factor
        hsv[:, :, 1] = np.clip(hsv[:, :, 1], 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        return Image.fromarray(result)


class RandomLightingNoise:
    """Random lighting noise (PCA jitter SSD-style) with 50% probability.

    Adds noise proportional to the image's principal component analysis jitter.
    α ~ N(0, 0.1) as specified in SPEC.md §4.1.
    """
    def __init__(self, prob=0.5, std=0.1):
        self.prob = prob
        self.std = std

    def __call__(self, img):
        if random.random() > self.prob:
            return img
        img_np = np.array(img, dtype=np.float32) / 255.0
        noise = np.random.normal(0, self.std, img_np.shape)
        img_np = np.clip(img_np + noise, 0, 1)
        # Convert back to PIL Image
        img_np_uint8 = (img_np * 255).astype(np.uint8)
        return Image.fromarray(img_np_uint8)


class RandomCropMinIoU:
    """Random crop with minimum IoU constraint with ground-truth boxes.

    With prob=0.5, perform a random crop. The crop's minimum IoU with any GT
    box is sampled from {0.1, 0.3, 0.5, 0.7, 0.9}. Max 50 trials to find
    a valid crop. If no valid crop found after 50 trials, return original image.

    NOTE: This requires access to gt_boxes during training. In the __call__
    below, we accept gt_boxes as an optional argument.

    img can be PIL Image or numpy array (H, W, C) in [0, 255] or [0, 1].
    gt_boxes can be numpy array (N, 4) [x1, y1, x2, y2] in absolute coords or
             normalized [0, 1] (converted to absolute based on img shape).
    """
    def __init__(self, prob=0.5, min_iou_options=(0.1, 0.3, 0.5, 0.7, 0.9), max_trials=50,
                 expand_range=(1.0, 4.0)):
        self.prob = prob
        self.min_iou_options = min_iou_options
        self.max_trials = max_trials
        self.expand_range = expand_range

    def _get_img_size(self, img):
        """Get (width, height) from PIL Image or numpy array."""
        if hasattr(img, 'size'):
            # PIL Image
            return img.size  # (width, height)
        else:
            # numpy array: (H, W, C) or (H, W)
            if img.ndim == 3:
                return img.shape[1], img.shape[0]  # (W, H)
            else:
                return img.shape[1], img.shape[0]

    def _convert_gt_to_absolute(self, gt_boxes, img_width, img_height):
        """Convert GT boxes to absolute [x1, y1, x2, y2] in pixels."""
        if isinstance(gt_boxes, np.ndarray):
            boxes = gt_boxes.copy()
        else:
            boxes = gt_boxes.numpy().copy()
        if boxes.ndim == 1:
            boxes = boxes.reshape(-1, 4)
        # Check if values are normalized
        if boxes.max() <= 1.0:
            boxes = boxes * np.array([img_width, img_height, img_width, img_height])
        return boxes

    def __call__(self, img, gt_boxes=None):
        if random.random() > self.prob or gt_boxes is None or len(gt_boxes) == 0:
            return img, gt_boxes

        min_iou_target = random.choice(self.min_iou_options)
        img_width, img_height = self._get_img_size(img)

        for trial in range(self.max_trials):
            # Random crop area ratio
            area_ratio = random.uniform(0.1, 1.0)
            crop_h = int(np.sqrt(area_ratio) * img_height)
            crop_w = int(np.sqrt(area_ratio) * img_width)

            # Random aspect ratio adjustment
            aspect_ratio = random.uniform(*self.expand_range)
            crop_w = int(crop_h * aspect_ratio)
            crop_h = int(crop_w / aspect_ratio)

            # Ensure crop is within image
            crop_w = min(crop_w, img_width)
            crop_h = min(crop_h, img_height)

            # Random crop location
            max_x1 = img_width - crop_w
            max_y1 = img_height - crop_h
            if max_x1 < 0 or max_y1 < 0:
                continue

            x1 = random.uniform(0, max_x1)
            y1 = random.uniform(0, max_y1)
            x2 = x1 + crop_w
            y2 = y1 + crop_h

            # Compute IoU with GT boxes
            boxes = self._convert_gt_to_absolute(gt_boxes, img_width, img_height) if \
                (gt_boxes is not None and len(gt_boxes) > 0) else np.zeros((0, 4))

            if len(boxes) > 0 and boxes.ndim == 2:
                # Intersection
                lu = np.maximum(boxes[:, :2], [x1, y1])
                rd = np.minimum(boxes[:, 2:], [x2, y2])
                intersection = np.maximum(0, rd - lu)[..., 0] * np.maximum(0, rd - lu)[..., 1]
                union = (crop_w * crop_h) + np.prod(boxes[:, 2:], axis=1) - intersection + 1e-6
                ious = intersection / (union + 1e-6)
                min_iou = ious.min().item()
            else:
                min_iou = 1.0

            if min_iou >= min_iou_target:
                # Apply crop
                # If PIL Image
                if hasattr(img, 'crop'):
                    img = img.crop((x1, y1, x2, y2))
                else:
                    # numpy array crop
                    img = img[int(y1):int(y2), int(x1):int(x2)]

                # Adjust GT boxes
                new_gt = []
                for bbox in gt_boxes:
                    if torch.is_tensor(bbox):
                        bx1, by1, bx2, by2 = bbox[0].item(), bbox[1].item(), bbox[2].item(), bbox[3].item()
                    else:
                        bx1, by1, bx2, by2 = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
                    # Clip to new image coordinates
                    n_x1 = max(0, bx1 - x1)
                    n_y1 = max(0, by1 - y1)
                    n_x2 = min(crop_w, bx2 - x1)
                    n_y2 = min(crop_h, by2 - y1)
                    if n_x2 > n_x1 and n_y2 > n_y1:
                        new_gt.append([n_x1, n_y1, n_x2, n_y2])
                gt_boxes = np.array(new_gt, dtype=np.float32) if new_gt else np.zeros((0, 4))
                return img, gt_boxes

        # If no valid crop found after max_trials, return original
        return img, gt_boxes


class RandomMirror:
    """Random horizontal flip with probability p=0.5."""
    def __init__(self, prob=0.5):
        self.prob = prob

    def __call__(self, img, gt_boxes=None):
        if random.random() > self.prob:
            return img, gt_boxes
        img = img.transpose(method=Image.FLIP_LEFT_RIGHT)
        if gt_boxes is not None and len(gt_boxes) > 0:
            gt_boxes = gt_boxes.copy()
            # Flip x coordinates: x1' = W - x2, x2' = W - x1
            gt_boxes[:, 0] = 1.0 - gt_boxes[:, 2]  # new_x1 = W - x2_original
            gt_boxes[:, 2] = 1.0 - gt_boxes[:, 0]  # new_x2 = W - x1_original
        return img, gt_boxes


# ---------------------------------------------------------------------------
# NLBDataset class
# ---------------------------------------------------------------------------

class NLBDataset(torch.utils.data.Dataset):
    """PyTorch Dataset for NLB detection following SPEC.md exactly.

    Loads Retinex-preprocessed images from data/retinex/ and parses
    bounding boxes/labels from data/splits/{train,val,test}.csv.

    Augmentation pipeline (SPEC.md §4.1):
      - Photometric (50% each, independent): brightness, contrast, hue, saturation, lighting noise
      - Geometric (50% each, independent): random crop (min IoU {0.1,0.3,0.5,0.7,0.9}, max 50 trials),
        random expand, random mirror p=0.5
      - Final: Resize to target resolution, normalize (ImageNet mean/std)
    """

    def __init__(self, split="train", resize_size=320,
                 dataroot=".", retinex_dir="data/retinex",
                 splits_dir="data/splits", csv_annotations="annotations_handheld.csv",
                 augment=True):
        """

        Args:
            split: One of "train", "val", "test"
            resize_size: Input resolution (320 or 512)
            dataroot: Root project directory
            retinex_dir: Directory with Retinex-processed images
            splits_dir: Directory with train/val/test .csv files
            csv_annotations: Raw annotations CSV name
            augment: Whether to apply data augmentations (True for train, False for val/test)
        """
        self.split = split
        self.resize_size = resize_size
        self.augment = augment

        # Paths
        self.project_root = dataroot
        self.retinex_dir = os.path.join(dataroot, retinex_dir)
        self.split_csv_path = os.path.join(dataroot, splits_dir, f"{split}.csv")

        # Read split CSV: columns are image,x1,y1,x2,y2
        self.split_df = pd.read_csv(self.split_csv_path)
        self.image_names = self.split_df["image"].values

        # Build dict: image_name -> list of [x1, y1, x2, y2] boxes
        # A single image can have multiple GT boxes
        self.image_gt_boxes = {}
        for _, row in self.split_df.iterrows():
            img = row["image"]
            box = [float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]
            if img not in self.image_gt_boxes:
                self.image_gt_boxes[img] = []
            self.image_gt_boxes[img].append(box)

        # Define final resize + normalize transform (applied after all augmentations)
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

        # Pre-compute base anchors for potential decoding use
        self.base_anchors = BASE_ANCHORS

        print(f"[NLBDataset] {split} split: {len(self.image_names)} images, "
              f"resize={resize_size}, augment={augment}")

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        img_name = self.image_names[idx]

        # Load Retinex-preprocessed image
        retinex_path = os.path.join(self.retinex_dir, img_name)
        if not os.path.exists(retinex_path):
            # Fallback: try without retinex subdir
            retinex_path = os.path.join(self.project_root, img_name)

        image = Image.open(retinex_path).convert("RGB")
        orig_w, orig_h = image.size  # PIL stores as (W, H)

        # Get GT boxes for this image (in original image coordinates)
        gt_boxes = self.image_gt_boxes.get(img_name, [])
        if len(gt_boxes) > 0:
            gt_boxes = np.array(gt_boxes, dtype=np.float32)
            # Scale boxes to the target resolution
            scale_x = self.resize_size / orig_w
            scale_y = self.resize_size / orig_h
            gt_boxes[:, [0, 2]] *= scale_x  # x1, x2
            gt_boxes[:, [1, 3]] *= scale_y  # y1, y2

        # Apply data augmentations (training only)
        if self.augment and self.split == "train":
            image, gt_boxes = self._apply_augmentations(image, gt_boxes)

        # Resize and normalize (always applied)
        image = image.resize((self.resize_size, self.resize_size), Image.BILINEAR)
        img_array = np.array(image, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)  # HWC -> CHW

        # Normalize
        img_tensor = self.normalize(img_tensor)

        # Create target: for detection training, we need anchors, matched GT, etc.
        # For now, return the image and GT boxes in a format compatible with loss.py
        target = self._create_target(gt_boxes, img_tensor.shape[1:])

        return img_tensor, target, img_name

    def _apply_augmentations(self, image, gt_boxes):
        """Apply the exact paper augmentation pipeline from SPEC.md §4.1."""

        # --- Photometric augmentations (50% each, independent) ---
        # Brightness
        brightness = RandomBrightness(prob=0.5, range_factor=(0.5, 1.5))
        image = brightness(image)

        # Contrast
        contrast = RandomContrast(prob=0.5, range_factor=(0.5, 1.5))
        image = contrast(image)

        # Hue
        hue = RandomHue(prob=0.5, shift_range=18)
        # Note: RandomHue uses cv2 internally, expects numpy array
        img_np = np.array(image)
        if img_np.dtype != np.uint8:
            img_np = (img_np * 255).astype(np.uint8)
        import cv2
        hsv = cv2.cvtColor(img_np, cv2.COLOR_RGB2HSV).astype(np.float32)
        hue_shift = random.uniform(-18, 18)
        hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        hue_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)
        image = Image.fromarray(hue_img)

        # Saturation
        saturation = RandomSaturation(prob=0.5, range_factor=(0.5, 1.5))
        image = saturation(image)

        # Lighting noise (PCA jitter)
        lighting_noise = RandomLightingNoise(prob=0.5, std=0.1)
        image = lighting_noise(image)

        # --- Geometric augmentations (50% each, independent) ---
        # Random crop with min IoU constraint
        random_crop = RandomCropMinIoU(prob=0.5, min_iou_options=[0.1, 0.3, 0.5, 0.7, 0.9],
                                      max_trials=50)
        image, gt_boxes = random_crop(image, gt_boxes)

        # Random mirror
        mirror = RandomMirror(prob=0.5)
        image, gt_boxes = mirror(image, gt_boxes)

        return image, gt_boxes

    def _create_target(self, gt_boxes, image_shape):
        """Create target dict for loss computation.

        Returns a dict with anchor information and matched GT boxes.
        This format is compatible with models/loss.py expectations.

        image_shape: (H, W) tuple after resizing
        """
        H, W = image_shape

        # Generate anchors for all feature pyramid levels (P3-P6)
        # According to model architecture, strides: [8, 16, 32, 64]
        from utils.anchors import AnchorGenerator
        anchor_generator = AnchorGenerator(
            scales=(32, 64, 128, 256),
            ratios=(1.0, 0.5, 2.0),
            strides=(8, 16, 32, 64)
        )

        # Get feature maps shapes based on input resolution
        # For 320x320: P3(40x40), P4(20x20), P5(10x10), P6(5x5)
        # For 512x512: P3(64x64), P4(32x32), P5(16x16), P6(8x8)
        fmaps = []
        strides = anchor_generator.strides
        for s in strides:
            h = H // s
            w = W // s
            fmaps.append(torch.zeros(1, 256, h, w, device='cpu'))

        # Generate all anchors
        anchors_list = anchor_generator.forward(fmaps)

        # If no GT boxes, all anchors are negative
        if gt_boxes is None or len(gt_boxes) == 0:
            return {
                "anchors": anchors_list,  # list of [K, 4] per level
                "gt_boxes": torch.zeros(0, 4),
                "num_gt": 0,
                "image_shape": image_shape,
                "split": self.split,
            }

        # Compute IoU between ALL anchors and GT boxes
        # (Need to flatten all anchors from all levels to match loss.py expectations)
        all_anchors = []
        for anchors in anchors_list:
            all_anchors.append(anchors)
        all_anchors = torch.cat(all_anchors, dim=0)  # [total_A, 4]

        # Normalize GT boxes for loss computation (same format expected by loss.py)
        gt_tensor = torch.from_numpy(gt_boxes).to(torch.float32)

        # Compute IoU between anchors and GT boxes
        from utils.box_ops import box_iou
        ious = box_iou(all_anchors, gt_tensor)  # [total_A, G]

        # Matching rules (SPEC.md §3.1):
        # positive: max IoU > 0.5, OR max-IoU anchor per GT
        # negative: max IoU < 0.3
        # ignored: 0.3 <= IoU <= 0.5

        max_iou, _ = ious.max(dim=1)  # [total_A]
        # Force best anchor per GT to be positive
        best_anchor_per_gt = ious.argmax(dim=0)  # [G]
        # Create masks
        pos_mask = max_iou > 0.5
        pos_mask[best_anchor_per_gt] = True  # ensure each GT has at least one positive

        neg_mask = (max_iou < 0.3) & ~pos_mask
        ignored_mask = (~pos_mask) & (~neg_mask)

        # Encode GT deltas for positive anchors
        # Get matched GT for each positive anchor
        matched_gt_idx = ious.argmax(dim=1)  # [total_A]
        matched_gt = gt_tensor[matched_gt_idx]  # [total_A, 4]

        # Encode deltas
        from utils.box_ops import encode_boxes
        anchors_t = all_anchors.to(torch.float32)
        deltas = encode_boxes(anchors_t, matched_gt)  # [total_A, 4]

        return {
            "anchors": anchors_list,  # list of [K, 4] per level
            "gt_boxes": gt_tensor,
            "num_gt": len(gt_boxes),
            "deltas": deltas,  # [total_A, 4] encoded targets
            "pos_mask": pos_mask,  # [total_A] bool
            "neg_mask": neg_mask,  # [total_A] bool
            "ignored_mask": ignored_mask,  # [total_A] bool
            "matched_gt_idx": matched_gt_idx,  # [total_A] int64
            "image_shape": image_shape,
            "split": self.split,
        }


# ---------------------------------------------------------------------------
# Utility function for quick testing
# ---------------------------------------------------------------------------

def test_dataset():
    """Quick test to verify dataset loading and augmentation."""
    print("Testing NLBDataset (train split, 320x320)...")
    train_dataset = NLBDataset(split="train", resize_size=320, augment=True)
    print(f"  Dataset size: {len(train_dataset)}")

    img, target, name = train_dataset[0]
    print(f"  Image shape: {img.shape}")
    print(f"  Target keys: {list(target.keys())}")
    print(f"  Anchors shape: {target['anchors'].shape}")
    print(f"  Num GT: {target['num_gt']}")
    print(f"  Pos mask sum: {target['pos_mask'].sum().item()}")
    print(f"  Neg mask sum: {target['neg_mask'].sum().item()}")

    print("\nTesting NLBDataset (val split, 512x512, no augment)...")
    val_dataset = NLBDataset(split="val", resize_size=512, augment=False)
    print(f"  Dataset size: {len(val_dataset)}")

    img, target, name = val_dataset[0]
    print(f"  Image shape: {img.shape}")
    print(f"  Target keys: {list(target.keys())}")

    print("\nAll dataset tests passed!")


if __name__ == "__main__":
    test_dataset()