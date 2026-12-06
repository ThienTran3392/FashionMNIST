# Problem Description and Project Design – Lab 1: FashionMNIST CNN

## 1. Assignment Requirements

- **Dataset:** FashionMNIST (Zalando Research) containing 70,000 grayscale 28×28-pixel images across 10 fashion categories.
- **Core Objectives:**
  1. Build a standard PyTorch data loading and preprocessing pipeline with leak-free train/val/test splitting.
  2. Design a Deep Neural Network model for 10-class image classification.
  3. Implement a standard training loop: track per-epoch loss/accuracy and save the best checkpoint by validation accuracy.
  4. Conduct controlled hyperparameter experiments comparing at least 3 configurations (learning rate, channel width/depth, regularization, etc.).
  5. Perform comprehensive Test evaluation: report Accuracy, Macro-F1, Confusion Matrix, and misclassification analysis.
  6. Build an inference tool for new images and an automated unit test suite.

## 2. Group 10 Design Decisions

1. **Architecture Choice: CNN over Plain MLP**
   - FashionMNIST has far higher complexity in textures, silhouettes, and edges than handwritten MNIST digits. A plain MLP flattens images and discards 2D spatial correlation, plateauing at ~86.87% Test accuracy and struggling on similar tops (`Shirt`, `T-shirt/top`, `Pullover`, `Coat`).
   - Group 10 designed **FashionCNN** with 3 hierarchical convolutional blocks, Batch Normalization, and Dropout ($p=0.5$), raising Test accuracy to **92.60%**.
2. **Benchmarking Standard:**
   - Implemented `BaselineMLP` (86.87% Test Acc) as a reference baseline to directly measure the gain from convolutional layers under identical data splits.
   - Conducted continuity-corrected McNemar's test ($\chi^2 = 339.75, p < 10^{-50}$) to establish statistical significance.
3. **Strict Data Splitting:**
   - The 60,000 original training images are split into 54,000 train (gradient updates) and 6,000 validation (per-epoch checkpoint selection).
   - The 10,000 original test images remain completely isolated and are evaluated exactly once after finalizing the model.
4. **Team Work Breakdown (6 Members):**
   - **#1 Trần Ngọc Thiện (`072206002792` — 100%, Leader):** Interface contracts (`TEAM_CONTRACT.md`), `main.py` CLI, Notebook, `REPORT.md`, `presentation.html` (with #2, #4 covering inference/tests for #6).
   - **#2 Phạm Quốc Bảo (`038206013299` — 100%):** Data loading, transforms, disjoint `54k/6k` split, class statistics (`data.py`, `01_prepare_data.py`).
   - **#3 Trần Minh Khoa (`052206011144` — 100%):** Independent Test evaluation, Macro-F1, `confusion_matrices.png`, `training_curves.png`, McNemar test & error analysis.
   - **#4 Nguyễn Đức Bình (`035206000039` — 100%):** `FashionCNN` architecture, `train_one_epoch` / `fit` training loop, and checkpoint saving.
   - **#5 Lê Tuấn Hưng (`049206005277` — 100%):** `BaselineMLP`, 4-config sweep A/B/C/D, and Validation tie-break selection of Run A.
   - **#6 Phạm Quốc Việt (`086206001452` — 0%):** Assigned inference module `predict.py` and automated tests `tests/`; did not participate (`0%`), so #1, #2, and #4 completed his deliverables.
