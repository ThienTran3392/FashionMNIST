# Comprehensive Evaluation & Error Analysis

**Owner:** Trần Minh Khoa (`052206011144` · 100% — Evaluation & Visualization)

## 1. Overall Test Set Evaluation Results (10,000 Samples)

After finalizing the optimal model (**Run A**) on the Validation set, it was evaluated once on all 10,000 independent Test samples (`outputs/reports/evaluation_report.json`):

| Evaluation Metric | Baseline MLP | FashionCNN (Run A) | Improvement |
|---|---:|---:|---:|
| **Test Accuracy** | 86.87% | **92.60%** | **+5.73%** |
| **Macro F1-Score** | 86.94% | **92.49%** | **+5.55%** |
| **Macro Precision** | 87.09% | **92.56%** | **+5.47%** |
| **Macro Recall** | 86.87% | **92.60%** | **+5.73%** |
| **Weighted F1** | 86.94% | **92.49%** | **+5.55%** |
| **Test Cross-Entropy Loss** | — | **0.2101** | Strong convergence |

## 2. Statistical Significance Testing (McNemar's Test)

To verify whether the accuracy improvement of `FashionCNN` over `BaselineMLP` is statistically significant, we conducted a continuity-corrected McNemar's test across all 10,000 samples:
- **Both correct ($a$):** 8,492 samples
- **CNN only correct, Baseline wrong ($b$):** 768 samples
- **Baseline only correct, CNN wrong ($c$):** 195 samples
- **Both wrong ($d$):** 545 samples
- **Test Statistic:**
  $$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} = \frac{(|768 - 195| - 1)^2}{768 + 195} = \frac{572^2}{963} \approx 339.75$$
- **P-value:** $p \approx 7.23 \times 10^{-76} \ll 0.05$.
- **Interpretation:** The accuracy gap between `FashionCNN` and `BaselineMLP` on the Test set is statistically significant.

## 3. Confusion Matrix & Per-Class Breakdown

| Class | Name | Precision | Recall | F1-Score | Support |
|---|---|---:|---:|---:|---:|
| `0` | T-shirt/top | 85.13% | 91.00% | 87.97% | 1,000 |
| `1` | Trouser | **99.39%** | 98.30% | **98.84%** | 1,000 |
| `2` | Pullover | 86.95% | 90.60% | 88.74% | 1,000 |
| `3` | Dress | 91.38% | 94.30% | 92.81% | 1,000 |
| `4` | Coat | 87.08% | 91.00% | 89.00% | 1,000 |
| `5` | Sandal | 98.50% | 98.30% | 98.40% | 1,000 |
| `6` | Shirt | 84.29% | 69.20% | 76.00% | 1,000 |
| `7` | Sneaker | 96.81% | 97.00% | 96.90% | 1,000 |
| `8` | Bag | **99.00%** | **98.80%** | **98.90%** | 1,000 |
| `9` | Ankle boot | 97.11% | 97.50% | 97.31% | 1,000 |

### Top 4 Misclassification Patterns (Observed Errors):
1. **Shirt (6) misclassified as T-shirt/top (0) – 129 samples (12.9%):**
   - Both are upper-body tops. At 28×28 grayscale resolution, fine details such as buttons and shirt collars fade, making shirts visually similar to T-shirts.
2. **Shirt (6) misclassified as Pullover (2) – 74 samples (7.4%)** and **Shirt (6) misclassified as Coat (4) – 65 samples (6.5%):**
   - Long-sleeved shirts with straight silhouettes are frequently confused with pullovers or coats.
3. **T-shirt/top (0) misclassified as Shirt (6) – 55 samples (5.5%):**
   - Symmetric two-way confusion within the upper-body apparel cluster.
4. **Pullover (2) misclassified as Coat (4) – 44 samples (4.4%):**
   - Long-sleeved sweaters and coats share similar outer contours on grayscale backgrounds.

*Key Takeaway:* The model achieves near-perfect separation on classes with distinct geometric silhouettes (`Bag` F1=98.90%, `Trouser` F1=98.84%, `Sandal` F1=98.40%, `Ankle boot` F1=97.31%, `Sneaker` F1=96.90%) with virtually zero cross-confusion between Footwear/Bags/Trousers and Tops.
