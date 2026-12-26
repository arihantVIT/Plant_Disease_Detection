#!/usr/bin/env python3
"""Image-level stratified train/val/test split for the NLB dataset.

Implements SPEC.md section 1.3: a 5:4:1 image-level split (no image appears
in more than one split), stratified by the number of lesions (boxes) per
image, with a fixed random seed for reproducibility.

Strata design
-------------
- Healthy images (all-zero rows, 0 boxes) form their own stratum so the
  healthy/NLB class ratio is preserved across splits.
- NLB images are binned into quartiles of boxes-per-image (1-2, 3-5, 6-9,
  10+ for this dataset) instead of one stratum per exact count: the count
  distribution has a long tail (max 53 boxes), and per-count strata would
  systematically push rare high-count images into train.

Allocation
----------
- Global targets: largest-remainder rounding of N x ratios (5:4:1 of 1,787
  images -> 893/715/179).
- Within each stratum: seeded shuffle, then largest-remainder allocation of
  the stratum's images to the three splits.
- Any per-stratum rounding drift vs the global targets is corrected by
  moving whole images (all their rows) from the most over-target split to
  the most under-target split, always taken from the largest stratum present
  (minimal ratio distortion). Every move is logged.

Note: SPEC section 1.3's "509 train / 407 val / 103 test" counts NLB images
only (they sum to 1,019). This script applies 5:4:1 to ALL 1,787 images
(1,019 NLB + 768 healthy), giving ~894/715/179 with both classes
proportionally present in every split.

Defaults mirror config.yaml (split_seed: 42, split_ratios: [0.5, 0.4, 0.1]).

Usage:
    python scripts/split_dataset.py \
        --input data/annotations_cleaned.csv \
        --output data/splits/ \
        [--images-dir images_handheld]
"""

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED_COLS = ["image", "x1", "y1", "x2", "y2"]
SPLIT_NAMES = ("train", "val", "test")
HEALTHY_STRATUM = "healthy (0 boxes)"
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def parse_args():
    p = argparse.ArgumentParser(
        description="Stratified image-level train/val/test split (SPEC 1.3)."
    )
    p.add_argument(
        "--input", required=True,
        help="Cleaned annotations CSV (from scripts/clean_annotations.py)",
    )
    p.add_argument(
        "--output", required=True,
        help="Directory for train.csv / val.csv / test.csv",
    )
    p.add_argument(
        "--seed", type=int, default=42,
        help="Random seed (default: 42, matches config.yaml split_seed)",
    )
    p.add_argument(
        "--ratios", type=float, nargs=3, default=[0.5, 0.4, 0.1],
        metavar=("TRAIN", "VAL", "TEST"),
        help="Split ratios (default: 0.5 0.4 0.1)",
    )
    p.add_argument(
        "--images-dir", default=None,
        help="Optional image folder to cross-check against the CSV "
             "(warns about images missing from either side)",
    )
    return p.parse_args()


def largest_remainder(total, ratios):
    """Integer allocation of `total` units across SPLIT_NAMES proportional to
    `ratios` (Hamilton / largest-remainder method; ties broken train > val >
    test so results are deterministic)."""
    quotas = {name: total * r for name, r in zip(SPLIT_NAMES, ratios)}
    alloc = {name: int(math.floor(q)) for name, q in quotas.items()}
    leftover = total - sum(alloc.values())
    order = sorted(
        SPLIT_NAMES,
        key=lambda n: (-(quotas[n] - alloc[n]), SPLIT_NAMES.index(n)),
    )
    for name in order[:leftover]:
        alloc[name] += 1
    return alloc


def assign_strata(df):
    """Map each image to a stratum label.

    Healthy images (every row all-zero) -> HEALTHY_STRATUM. NLB images ->
    quartile bins of their positive-box count.

    Returns (stratum_of_image: dict, stratum_bounds: dict for labels).
    """
    is_zero = (df["x1"] == 0) & (df["y1"] == 0) & (df["x2"] == 0) & (df["y2"] == 0)
    box_counts = df[~is_zero].groupby("image").size()

    stratum_of = {img: HEALTHY_STRATUM for img in df["image"].unique()}

    both = set(df.loc[is_zero, "image"]) & set(box_counts.index)
    if both:
        print(f"WARNING: {len(both)} images have both zero-rows and positive "
              f"boxes; treated as NLB (all rows kept): {sorted(both)[:5]}...")

    counts = box_counts.to_numpy()
    edges = np.percentile(counts, [25, 50, 75])
    bin_idx = np.digitize(counts, edges, right=True)

    bounds = {}
    for b in range(4):
        lo = int(counts.min()) if b == 0 else int(edges[b - 1]) + 1
        hi = int(edges[b]) if b < 3 else int(counts.max())
        bounds[b] = (lo, hi)
    labels = {b: f"q{b + 1} ({lo}-{hi} boxes)" for b, (lo, hi) in bounds.items()}

    for img, b in zip(box_counts.index, bin_idx):
        stratum_of[img] = labels[int(b)]

    return stratum_of


def stratified_split(image_strata, ratios, seed):
    """Shuffle images within each stratum (seeded) and allocate them to splits
    via largest-remainder rounding.

    Returns (buckets, strata_names) where
    buckets[stratum][split] -> ordered list of images.
    """
    rng = np.random.default_rng(seed)
    strata = {}
    for img, s in image_strata.items():
        strata.setdefault(s, []).append(img)
    strata_names = sorted(strata)

    buckets = {}
    for s in strata_names:
        imgs = sorted(strata[s])
        rng.shuffle(imgs)
        alloc = largest_remainder(len(imgs), ratios)
        start = 0
        per_split = {}
        for name in SPLIT_NAMES:
            per_split[name] = imgs[start:start + alloc[name]]
            start += alloc[name]
        buckets[s] = per_split
    return buckets, strata_names


def reconcile(buckets, strata_names, ratios):
    """Fix per-stratum rounding drift so global split counts match the global
    largest-remainder targets exactly, moving as few images as possible.

    Each move transfers one whole image from the most over-target split to
    the most under-target split, taken from the largest stratum present in
    the source split (minimal distortion of stratum ratios). Returns
    (counts, targets, moves).
    """
    total = sum(len(buckets[s][n]) for s in strata_names for n in SPLIT_NAMES)
    targets = largest_remainder(total, ratios)
    counts = {
        n: sum(len(buckets[s][n]) for s in strata_names) for n in SPLIT_NAMES
    }

    moves = []
    while True:
        diffs = {n: counts[n] - targets[n] for n in SPLIT_NAMES}
        src = max(SPLIT_NAMES, key=lambda n: diffs[n])
        dst = min(SPLIT_NAMES, key=lambda n: diffs[n])
        if diffs[src] <= 0 or diffs[dst] >= 0:
            break
        candidates = [s for s in strata_names if buckets[s][src]]
        s = max(candidates, key=lambda s: (sum(len(v) for v in buckets[s].values()), s))
        img = buckets[s][src].pop()
        buckets[s][dst].append(img)
        counts[src] -= 1
        counts[dst] += 1
        moves.append((img, s, src, dst))
    return counts, targets, moves


def cross_check_images_dir(df, images_dir):
    d = Path(images_dir)
    if not d.is_dir():
        print(f"NOTE: --images-dir '{d}' does not exist; skipping cross-check.")
        return
    on_disk = {p.name for p in d.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    in_csv = set(df["image"])
    missing_in_csv = sorted(on_disk - in_csv)
    missing_on_disk = sorted(in_csv - on_disk)
    if missing_in_csv:
        print(f"WARNING: {len(missing_in_csv)} image(s) on disk have no "
              f"annotation row and will NOT appear in any split, e.g. "
              f"{missing_in_csv[:5]}")
    if missing_on_disk:
        print(f"WARNING: {len(missing_on_disk)} annotated image(s) not found "
              f"on disk, e.g. {missing_on_disk[:5]}")


def main():
    args = parse_args()
    if abs(sum(args.ratios) - 1.0) > 1e-6:
        sys.exit(f"ERROR: ratios must sum to 1.0 (got {args.ratios}, "
                 f"sum={sum(args.ratios):.6f})")

    in_path = Path(args.input)
    if not in_path.is_file():
        sys.exit(f"ERROR: input CSV not found: {in_path}\n"
                 f"Run scripts/clean_annotations.py first.")

    df = pd.read_csv(in_path)
    if df["image"].isna().any():
        sys.exit("ERROR: input CSV has rows with missing image names.")

    extra = [c for c in df.columns if c not in REQUIRED_COLS]
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        sys.exit(f"ERROR: input CSV missing required columns: {missing}")
    if extra:
        print(f"NOTE: ignoring extra columns: {extra}")
    df = df[REQUIRED_COLS].copy()
    for c in REQUIRED_COLS[1:]:
        vals = pd.to_numeric(df[c], errors="coerce")
        if vals.isna().any():
            bad = df.loc[vals.isna(), "image"].unique()[:5].tolist()
            sys.exit(f"ERROR: column '{c}' has missing/non-numeric values "
                     f"in {int(vals.isna().sum())} row(s), e.g. images "
                     f"{bad}. Re-run scripts/clean_annotations.py.")
        df[c] = vals.astype("int64")

    # Per-image facts
    is_zero = (df["x1"] == 0) & (df["y1"] == 0) & (df["x2"] == 0) & (df["y2"] == 0)
    box_counts = df[~is_zero].groupby("image").size().to_dict()
    healthy = {img for img in df["image"].unique() if img not in box_counts}

    if args.images_dir:
        cross_check_images_dir(df, args.images_dir)

    # Stratify, split, reconcile
    stratum_of = assign_strata(df)
    buckets, strata_names = stratified_split(stratum_of, args.ratios, args.seed)
    counts, targets, moves = reconcile(buckets, strata_names, args.ratios)

    split_images = {
        name: {img for s in strata_names for img in buckets[s][name]}
        for name in SPLIT_NAMES
    }

    # Write split CSVs (all rows of an image go to its split, order preserved)
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in SPLIT_NAMES:
        part = (
            df[df["image"].isin(split_images[name])]
            .sort_values(["image", "x1", "y1", "x2", "y2"])
        )
        part.to_csv(out_dir / f"{name}.csv", index=False)

    # ---------------- Report ----------------
    r = {n: args.ratios[i] for i, n in enumerate(SPLIT_NAMES)}
    print()
    print("=" * 66)
    print(f" Stratified split  |  seed={args.seed}  |  "
          f"ratios {r['train']:.2f}/{r['val']:.2f}/{r['test']:.2f}")
    print("=" * 66)
    print(f"Input : {in_path}  ({len(df)} rows, {df['image'].nunique()} images)")
    print(f"Output: {out_dir}/{{{','.join(SPLIT_NAMES)}}}.csv")
    print()
    print(f"{'split':<7}{'images':>7}{'NLB':>7}{'healthy':>9}"
          f"{'boxes':>8}{'share':>9}")
    for name in SPLIT_NAMES:
        nlb = len(split_images[name] - healthy)
        hlt = len(split_images[name] & healthy)
        boxes = int(sum(box_counts.get(img, 0) for img in split_images[name]))
        print(f"{name:<7}{len(split_images[name]):>7}{nlb:>7}{hlt:>9}"
              f"{boxes:>8}{100 * counts[name] / sum(counts.values()):>8.2f}%")
    print()
    print("Per-stratum allocation")
    print(f"{'stratum':<22}{'total':>6}{'train':>7}{'val':>6}{'test':>6}")
    for s in strata_names:
        sizes = [len(buckets[s][n]) for n in SPLIT_NAMES]
        print(f"{s:<22}{sum(sizes):>6}{sizes[0]:>7}{sizes[1]:>6}{sizes[2]:>6}")
    if moves:
        print()
        print(f"Reconciliation moves ({len(moves)}):")
        for img, s, src, dst in moves:
            print(f"  {img}  [{s}]  {src} -> {dst}")
    print()
    print("Verification")
    all_assigned = [img for name in SPLIT_NAMES for img in split_images[name]]
    n_imgs = df["image"].nunique()
    ok_disjoint = len(all_assigned) == len(set(all_assigned))
    ok_complete = len(set(all_assigned)) == n_imgs
    ok_targets = counts == targets
    print(f"  [{'ok' if ok_disjoint else 'FAIL'}] splits are disjoint "
          f"(no image in two splits)")
    print(f"  [{'ok' if ok_complete else 'FAIL'}] all {n_imgs} images assigned "
          f"({len(all_assigned)} allocated)")
    print(f"  [{'ok' if ok_targets else 'FAIL'}] global counts match "
          f"largest-remainder targets "
          f"({targets['train']}/{targets['val']}/{targets['test']})")
    if not (ok_disjoint and ok_complete and ok_targets):
        sys.exit("ERROR: split verification failed.")


if __name__ == "__main__":
    main()
