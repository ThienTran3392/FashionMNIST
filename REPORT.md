# Lab 1 Technical Report – FashionMNIST Clothing Classification with Convolutional Neural Networks (CNN)

**Team:** Group 10 (6 members · Team Leader: **Trần Ngọc Thiện** – Student ID: `072206002792`) · Course: Deep Learning  
**GitHub Repository:** [https://github.com/ThienTran3392/FashionMNIST.git](https://github.com/ThienTran3392/FashionMNIST.git)

---

## Experimental Results Summary

| Metric / Criterion | Baseline Model (`BaselineMLP`) | Proposed Model (`FashionCNN` – Run A) | Improvement / Assessment |
|---|---|---|---|
| **Network Architecture** | Flatten $\to$ Linear(128) $\to$ Linear(10) | 3 Conv2d-BN-ReLU-MaxPool Blocks + Classifier | Preserves 2D spatial structure |
| **Parameter Count** | 101,770 parameters | 1,701,578 parameters | Higher feature representation capacity |
| **Test Accuracy** | 86.87% | 92.60% | +5.73% |
| **Macro F1-Score** | 86.94% | 92.49% | +5.55% |
| **Macro Precision** | 87.09% | 92.56% | +5.47% |
| **Macro Recall** | 86.87% | 92.60% | +5.73% |
| **Test Cross-Entropy Loss** | — | 0.2101 | Evaluated across all 10,000 test images |
| **Statistical Test (McNemar)** | Reference | $\chi^2 = 339.75, p \approx 7.23 \times 10^{-76}$ | Statistically significant ($p < 0.05$) |
| **Overfitting Behavior** | — | Epoch 8: Train 93.05% / Val 93.10% (Ep 10: 93.65% / 92.87%) | Near-zero gap at selected checkpoint (-0.05%) |
| **Primary Limitation** | Heavy confusion across upper-body tops | Hardest class: Shirt F1 = 76.00% | 28×28 grayscale blurs collar and button details |

---

## 1. Problem Statement and Team Approach

### 1.1 Assignment Requirements
Lab 1 requires building a complete end-to-end Deep Learning system on the **FashionMNIST** dataset (70,000 grayscale 28×28 images across 10 clothing categories):
1. Download, preprocess, and split data scientifically (zero data leakage).
2. Implement a classification model and standard PyTorch training loop.
3. Conduct controlled experiments across 4 hyperparameter configurations (Learning Rate, channel capacity, etc.).
4. Perform comprehensive evaluation on the Test set using classification metrics, a confusion matrix, and McNemar's statistical test.
5. Build an inference demo tool and automated test suite (Unit & Contract tests).

### 1.2 Group Design Decisions
- **Choosing CNN over MLP:** Unlike handwritten digits (MNIST), FashionMNIST exhibits high geometric similarity among upper-body garments. A standard MLP flattens images into 784-D vectors, destroying 2D spatial relationships. Therefore, the team designed **FashionCNN** with 3 hierarchical convolutional blocks combined with **Batch Normalization** and **Dropout (0.5)**.
- **Codebase Organization:** The root CLI (`main.py`, `src/*.py`, `configs/`, `reports/sections/`) provides structural validation and independent execution modes, while `src/lab1/` and `src/01..03*.py` power the 3-stage pipeline and the `pytest` suite.
- **Academic Integrity ([RULES.md](RULES.md)):** Split before preprocessing; never use the Test set for hyperparameter selection; fix `seed = 42`; validate with 31 automated tests (`pytest`).
- **Baseline Comparison Note:** `BaselineMLP` was trained for 5 epochs (`101,770` parameters) as a lightweight reference point, whereas `FashionCNN` was trained for 10 epochs (`1,701,578` parameters).

---

## 2. Data and Preprocessing

Technical details: [docs/data.md](docs/data.md). Execution script: `python src/01_prepare_data.py`.

- **Dataset:** FashionMNIST (Zalando Research, 2017) with 60,000 original training images and 10,000 test images.
- **Disjoint Split (No Data Leakage):**
  - **Train Set (54,000 samples – 77.1%):** Used for training and gradient updates.
  - **Validation Set (6,000 samples – 8.6%):** Used for per-epoch loss/accuracy evaluation and best checkpoint selection.
  - **Test Set (10,000 samples – 14.3%):** Held strictly independent until the final model is locked, evaluated exactly once.
  - Disjointness guarantee: `set(train_indices).isdisjoint(val_indices) == True`, saved in `outputs/split_indices.json`.
- **Pixel Normalization:** Mapped from integer `[0, 255]` to float32 tensor `[0.0, 1.0]` via `transforms.ToTensor()`.

---

## 3. FashionCNN Architecture

Technical details: [docs/model.md](docs/model.md).

```text
Input [B, 1, 28, 28]
  │
  ├── Block 1: Conv2d(1, 32, k=3, p=1) ──> BatchNorm2d(32) ──> ReLU ──> MaxPool2d(2, 2)  [B, 32, 14, 14]
  ├── Block 2: Conv2d(32, 64, k=3, p=1) ──> BatchNorm2d(64) ──> ReLU ──> MaxPool2d(2, 2)  [B, 64, 7, 7]
  ├── Block 3: Conv2d(64, 128, k=3, p=1) ──> BatchNorm2d(128) ──> ReLU                     [B, 128, 7, 7]
  │
  └── Classifier: Flatten() [B, 6272] -> Dropout(0.5) -> Linear(6272, 256) -> ReLU -> Dropout(0.5) -> Linear(256, 10)
```

---

## 4. Controlled Hyperparameter Experiments (Runs A, B, C, D)

Technical details: [docs/training.md](docs/training.md). Execution script: `python src/02_train_experiments.py --stage train`.

The team designed 4 controlled configurations (fixing `seed=42`, `epochs=10`, `batch_size=64`, `optimizer=Adam`):

| Config | Hidden Channels | Learning Rate | Parameters | Best Epoch | Val Loss | Val Accuracy | Training Observations |
|---|---|---:|---:|---:|---:|---:|---|
| **Run A ★** | `[32, 64, 128]` | `0.001` | 1,701,578 | 8 | 0.1931 | 93.10% | Selected: tied within 0.10% Val tolerance with D, much smaller |
| **Run B** | `[32, 64, 128]` | `0.0001` | 1,701,578 | 10 | 0.2072 | 92.37% | Slow early convergence (Ep1: 88.52%), catches up later |
| **Run C** | `[32, 64, 128]` | `0.01` | 1,701,578 | 10 | 0.2805 | 89.73% | Step size too large; validation accuracy oscillates heavily |
| **Run D** | `[64, 128, 256]` | `0.001` | 3,584,650 | 7 | 0.1921 | 93.17% | +0.07% over A (~4/6,000 val images), 2.11× parameters |

### Model Selection Criterion
Run A (`93.10%`) and Run D (`93.17%`) differ by only `0.07%` on the 6,000-image validation set (~4 images), well within the tie threshold (`<= 0.10%`). Following `summarize_and_select()`, the team selected the smaller **Run A** (`1,701,578` vs `3,584,650` parameters, 2.11× fewer), saved at `outputs/final_model/best_model.pth` with SHA-256 hash `bd9a9cf...`. The Test set was not used during model selection.

---

## 5. Comprehensive Test Evaluation & Confusion Matrix

Technical details: [docs/evaluation.md](docs/evaluation.md). Data source: `outputs/reports/evaluation_report.json`.

### 5.1 Per-Class Results of FashionCNN (Run A) on 10,000 Test Samples

| Class ID | Class Name | Description | Precision | Recall | F1-Score | Support |
|---|---|---|---:|---:|---:|---:|
| `0` | T-shirt/top | Short-sleeve shirt / T-shirt | 85.13% | 91.00% | 87.97% | 1,000 |
| `1` | Trouser | Long trousers / pants | **99.39%** | 98.30% | **98.84%** | 1,000 |
| `2` | Pullover | Knitted pullover sweater | 86.95% | 90.60% | 88.74% | 1,000 |
| `3` | Dress | Full-length dress | 91.38% | 94.30% | 92.81% | 1,000 |
| `4` | Coat | Heavy overcoat / jacket | 87.08% | 91.00% | 89.00% | 1,000 |
| `5` | Sandal | Open-toe / strapped sandal | 98.50% | 98.30% | 98.40% | 1,000 |
| `6` | Shirt | Buttoned collared shirt | 84.29% | 69.20% | 76.00% | 1,000 |
| `7` | Sneaker | Athletic sneaker | 96.81% | 97.00% | 96.90% | 1,000 |
| `8` | Bag | Handbag / tote bag | **99.00%** | **98.80%** | **98.90%** | 1,000 |
| `9` | Ankle boot | High-ankle boot | 97.11% | 97.50% | 97.31% | 1,000 |
| **Average** | **Macro Average** | | **92.56%** | **92.60%** | **92.49%** | **10,000** |

### 5.2 Top Misclassified Pairs Analysis
1. **Shirt (6) $\to$ T-shirt/top (0) – 129 samples (12.9%):** At 28×28 grayscale resolution, collar and button-placket details blur out, making shirts look similar to T-shirts.
2. **Shirt (6) $\to$ Pullover (2) – 74 samples (7.4%)** and **Shirt (6) $\to$ Coat (4) – 65 samples (6.5%):** Long-sleeved shirts share straight silhouettes with pullovers and coats.
3. **T-shirt/top (0) $\to$ Shirt (6) – 55 samples (5.5%):** Symmetric two-way confusion between tops.
4. **Pullover (2) $\to$ Coat (4) – 44 samples (4.4%):** Both have long sleeves and wide torso outlines.

---

## 6. Statistical Significance Testing (McNemar's Test)

Comparing `FashionCNN` (92.60%) and `BaselineMLP` (86.87%) on the identical 10,000 Test samples:
- Both correct ($a$): **8,492** samples | Both incorrect ($d$): **545** samples
- Only CNN correct, Baseline wrong ($b$): **768** samples | Only Baseline correct, CNN wrong ($c$): **195** samples

$$\chi^2 = \frac{(|b - c| - 1)^2}{b + c} = \frac{(|768 - 195| - 1)^2}{768 + 195} = \frac{572^2}{963} \approx 339.75$$

With $df = 1$, $p \approx 7.23 \times 10^{-76} \ll 0.05$. **Conclusion:** The accuracy difference between `FashionCNN` and `BaselineMLP` on the Test set is statistically significant.

---

## 7. Work Breakdown, Pipeline Dependencies & Member Contributions

| No. | Full Name | Student ID | Contribution | Assigned Scope & Pipeline Dependencies |
| :---: | :--- | :--- | :---: | :--- |
| **1** | **Trần Ngọc Thiện** *(Leader)* | `072206002792` | **100%** | Interface contracts `TEAM_CONTRACT.md`, `config.py`, `utils.py`, `main.py`; Notebook, `presentation.html`, `REPORT.md` *(co-completed inference/tests with #2, #4 for #6)*. |
| **2** | **Phạm Quốc Bảo** | `038206013299` | **100%** | Received config from #1; downloaded & created disjoint FashionMNIST split (`54k/6k/10k`, `seed=42`); delivered `build_dataloaders()` to #4, #5, and #3. |
| **3** | **Trần Minh Khoa** | `052206011144` | **100%** | Received Test loader (#2), selected model (#5/#4) & `baseline_report` (#5); ran single-pass Test eval (`92.60%`), McNemar test ($\chi^2 = 339.75$), plots & error analysis. |
| **4** | **Nguyễn Đức Bình** | `035206000039` | **100%** | Received `DataLoader` (#2) & contracts (#1); built `FashionCNN` (BN + Dropout) & `fit()` loop, delivering training engine & checkpoints to #5 and #3. |
| **5** | **Lê Tuấn Hưng** | `049206005277` | **100%** | Received `DataLoader` (#2) & `FashionCNN`/`fit()` (#4); ran `BaselineMLP` (5 epochs) and 4 runs A/B/C/D (10 epochs), selected Run A (`best_model.pth`, SHA-256) for #3. |
| **6** | **Phạm Quốc Việt** | `086206001452` | **0%** | *(Original assignment)*: Build `predict.py`, `03_predict_demo.py`, `check_reload()` & unit/contract tests (`tests/`). **Did not participate (`0%`); completed by #1, #2, #4.** |

---

## 8. Limitations & Future Directions

- **Limitations:** Native $28 \times 28$ resolution obscures fine collar/button textures (causing `Shirt` vs `T-shirt/top` confusion); Data Augmentation was omitted during training to keep runs A–D simple.
- **Future Work:** Add `RandomHorizontalFlip` + `RandomCrop(28, padding=2)`, explore lightweight Residual Connections (ResNet-lite), and apply Label Smoothing CrossEntropy ($0.1$).
