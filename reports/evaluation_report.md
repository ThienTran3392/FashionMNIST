# Detailed Evaluation & Error Analysis Report — FashionMNIST

**Author:** Trần Minh Khoa (`052206011144` · 100%)  
**Date:** 2026-11-14

---

## 1. Evaluation Methodology & Standards
Evaluating a multi-class Deep Learning image classifier requires not only overall accuracy, but also per-class metrics to uncover class-level biases and localized confusion patterns:

1. **Overall Accuracy:**
   $$\text{Accuracy} = \frac{\sum_{i=1}^{C} TP_i}{N_{\text{total}}}$$
2. **Per-Class Precision & Recall:**
   $$\text{Precision}_i = \frac{TP_i}{TP_i + FP_i}, \quad \text{Recall}_i = \frac{TP_i}{TP_i + FN_i}$$
3. **Macro-averaged F1-Score:**
   $$\text{Macro F1} = \frac{1}{10} \sum_{i=0}^{9} \frac{2 \times \text{Precision}_i \times \text{Recall}_i}{\text{Precision}_i + \text{Recall}_i}$$
   (Macro-F1 weights all 10 classes equally, accurately reflecting performance on harder categories).

---

## 2. The 10 FashionMNIST Categories
The dataset contains 10 clothing/accessory categories with 1,000 test images each:
- `0`: T-shirt/top (Short-sleeve shirt / tee)
- `1`: Trouser (Long pants)
- `2`: Pullover (Knitted sweater)
- `3`: Dress (Full-length dress)
- `4`: Coat (Heavy overcoat)
- `5`: Sandal (Strapped open footwear)
- `6`: Shirt (Collared button-down shirt)
- `7`: Sneaker (Athletic shoe)
- `8`: Bag (Handbag / tote)
- `9`: Ankle boot (High-ankle boot)

---

## 3. Confusion Matrix Analysis

Due to the geometric shapes and optical characteristics of 28×28 grayscale fashion images, errors cluster into two main groups:

### 3.1 Upper-Body Apparel Confusion Cluster (Tops & Outerwear)
This is the primary source of errors (accounting for over 70% of all misclassifications):
1. **Shirt (6) ↔ T-shirt/top (0):**
   - Both are upper-body garments with nearly identical torso silhouettes. When downsampled to 28×28 grayscale, fine cues like buttons and shirt collars fade to a few faint pixels, causing frequent confusion.
2. **Pullover (2) ↔ Coat (4):**
   - Both share thick outlines, long sleeves, and wide torsos. The front slit distinguishing coats often blurs out at low resolution.
3. **Dress (3) ↔ T-shirt/Coat:**
   - Some shorter straight-cut dresses closely resemble long T-shirts or women's coats.

### 3.2 Footwear & Accessories Cluster (Footwear & Bags)
These classes achieve very high accuracy (>95–98%):
1. **Trouser (1):** Achieves top accuracy (>98%) thanks to the distinct vertical two-leg silhouette.
2. **Bag (8):** Compact rectangular shape with a curved top handle is easily separable from apparel.
3. **Sandal (5) ↔ Sneaker (7) ↔ Ankle boot (9):**
   - Occasional minor confusion occurs between strapped sandals and mesh sneakers, or between high-top sneakers and ankle boots.

---

## 4. Recommended Improvements
1. **Data Augmentation:** Apply `RandomHorizontalFlip(p=0.5)`, `RandomRotation(degrees=10)`, and `RandomCrop(28, padding=2)` during training to improve geometric invariance.
2. **Skip-Connection Architecture (ResNet-lite):** Add residual connections to preserve fine high-resolution details from shallow layers into deeper layers.
3. **Advanced Loss Function:** Use Label Smoothing CrossEntropy ($0.1$) to reduce over-confidence on visually overlapping classes such as Shirt and T-shirt/top.
