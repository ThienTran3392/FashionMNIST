# Section 1: Data and Preprocessing — Phạm Quốc Bảo (`038206013299` · 100%)

## 1.1 Data Source

FashionMNIST contains 70,000 grayscale 28×28-pixel images split into 60,000 training images and 10,000 test images.
Each image belongs to 1 of 10 clothing/accessory categories.

## 1.2 Transform

Uses `transforms.ToTensor()` to convert PIL images into `float32` tensors `[1, 28, 28]` with pixel values in `[0, 1]`.
No data augmentation or mean/std normalization is applied to keep runs simple and comparable.

## 1.3 Data Splitting

- Train: 54,000 samples (90% of the 60,000 original training set)
- Validation: 6,000 samples (10% of the 60,000 original training set)
- Test: 10,000 samples (kept unchanged)

Split via random permutation with `seed=42`, persisting indices in `outputs/split_indices.json` so all runs share the exact same split.

## 1.4 Verification Checks

- Batch shape: `[64, 1, 28, 28]` for images, `[64]` for labels
- Pixel values: `float32`, `min=0.0`, `max=1.0`
- Labels: `int64`, values `0–9`
- Train and validation index sets are strictly disjoint
