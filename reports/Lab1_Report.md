# Lab 1 Report — FashionMNIST Classification with CNN

## 1. Objective & Team (Group 10)

**GitHub Repository:** [https://github.com/ThienTran3392/FashionMNIST.git](https://github.com/ThienTran3392/FashionMNIST.git)

Build a PyTorch pipeline to classify fashion images into 10 categories using `FashionCNN`: leak-free data preparation, baseline comparison, validation-based model selection, single-pass test evaluation, and checkpoint save–reload verification.

| No. | Full Name | Student ID | Contribution | Responsibilities & Dependencies |
| :---: | :--- | :--- | :---: | :--- |
| 1 | **Trần Ngọc Thiện** *(Leader)* | `072206002792` | **100%** | Contracts, `main.py`, Notebook, Slide, Summary Report *(co-completed inference/tests with #2, #4 for #6)* |
| 2 | **Phạm Quốc Bảo** | `038206013299` | **100%** | Data loading, disjoint split `54k/6k/10k` (`seed=42`) delivered to #3, #4, #5 |
| 3 | **Trần Minh Khoa** | `052206011144` | **100%** | 10k Test evaluation (`92.60%`), McNemar ($\chi^2 = 339.75$), plots & error analysis |
| 4 | **Nguyễn Đức Bình** | `035206000039` | **100%** | `FashionCNN` architecture & `fit()` training loop producing checkpoints for #5 and #3 |
| 5 | **Lê Tuấn Hưng** | `049206005277` | **100%** | `BaselineMLP` (5 ep) & 4 runs A/B/C/D (10 ep), selected Run A for #3 |
| 6 | **Phạm Quốc Việt** | `086206001452` | **0%** | *(Original assignment)* Inference & Tests — **Did not participate (`0%`)**, completed by #1, #2, #4 |

## 2. Data

FashionMNIST consists of 60,000 original training images and 10,000 test images. The original training set is split into 54,000 train and 6,000 validation (`seed=42`), saved at `outputs/split_indices.json`. Images `[1, 28, 28]` are scaled to `[0, 1]` via `ToTensor`. Details: [Data — Bảo](sections/01_data.md).

## 3. Model and Training

Architecture: `FashionCNN` — 3 convolutional blocks (`Conv2d → BatchNorm → ReLU → MaxPool`) + `Flatten → Dropout(0.5) → FC(256) → ReLU → Dropout(0.5) → FC(10)`, outputting `[B, 10]` logits. Every run uses Adam, batch size 64, 10 epochs. Details: [Model — Bình](sections/02_model.md) and [Training — Bình](sections/03_training.md).

## 4. Model Comparison and Selection (10 Epochs)

| Run | Channels | Learning rate | Best epoch | Val accuracy (%) | Val loss | Notes |
|---|---|---:|---:|---:|---:|---|
| **A ★** | `[32,64,128]` | `0.001` | **8** | **93.10%** | **0.1931** | Selected: tied within 0.10% Val tolerance with D, fewer parameters (1.70M) |
| **B** | `[32,64,128]` | `0.0001` | 10 | 92.37% | 0.2072 | Slow early convergence |
| **C** | `[32,64,128]` | `0.01` | 10 | 89.73% | 0.2805 | LR too high; val_acc oscillates heavily |
| **D** | `[64,128,256]` | `0.001` | 7 | 93.17% | 0.1921 | +0.07% over A (~4/6,000 val images), 2.11× parameters (3,584,650) |

Details: [Experiments — Lê Tuấn Hưng (#5)](sections/05_experiments.md).

## 5. Test Set Evaluation (10,000 Samples)

- **FashionCNN (Run A):** Test Accuracy = **`92.60%`**, Macro-F1 = **`92.49%`**, Test Loss = **`0.2101`**.
- **BaselineMLP (5 epochs, 101,770 parameters):** Test Accuracy = `86.87%`, Macro-F1 = `86.94%`.
- **McNemar's Test:** $\chi^2 = 339.75$, $p \approx 7.23 \times 10^{-76} < 0.05$ (statistically significant difference).

Details: [Evaluation — Khoa](sections/04_evaluation.md).

## 6. Integration, Inference & Testing

Smoke test, `check_reload()` matching logits within `rtol=1e-5, atol=1e-6`, Demo CLI achieving **10/10 correct (100%)**, and **31/31 Pytest tests PASS**. *(Originally assigned to Việt #6 - 0%; completed by #1 Trần Ngọc Thiện with #2 and #4)*. Details: [Integration — Thiện (covering Việt 0%)](sections/06_integration.md).

## 7. Conclusion

`FashionCNN` (Run A) achieves **92.60%** Test accuracy with **1,701,578** parameters, providing an optimal trade-off between generalization performance and computational cost.
