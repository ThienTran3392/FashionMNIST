# Lab 1 – FashionMNIST Clothing Classification with Convolutional Neural Networks (FashionCNN)

**Course:** Deep Learning · **Practice 1** · **Team:** Group 10 · **Framework:** PyTorch 2.15  
**GitHub Repository:** [https://github.com/ThienTran3392/FashionMNIST.git](https://github.com/ThienTran3392/FashionMNIST.git)  
**Project Structure:** Inherits the root CLI (`main.py`) from the Lab 1 template alongside the modular experiment package in `src/lab1/` (see Section 6.2).

> **Quick Access to Documentation & Reports:**  
> Word Report (EN): [Report_Lab1_FashionMNIST_CNN.docx](Report_Lab1_FashionMNIST_CNN.docx) · Word Report (VN): [BaoCao_Lab1_FashionMNIST_CNN.docx](BaoCao_Lab1_FashionMNIST_CNN.docx) · Slides: `presentation.pptx` · HTML Report: [presentation.html](presentation.html)  
> HTML Notebook: [notebooks/Lab1_FashionMNIST_Final.html](notebooks/Lab1_FashionMNIST_Final.html) · Markdown Report: [REPORT.md](REPORT.md) · 12-Step Progress: [docs/plan-progress-status.html](docs/plan-progress-status.html) · AI Disclosure: [AI_Usage.md](AI_Usage.md)

---

## 1. Overview & Project Specification (10 Standard Criteria)

### 1.1 Problem Overview
This project builds a complete end-to-end Deep Learning pipeline on the **FashionMNIST** dataset containing **70,000 grayscale images of size 28×28 pixels** across **10 fashion categories**:
- **Proposed Model (`FashionCNN`):** A 3-block Convolutional Neural Network (`Conv2d → BatchNorm2d → ReLU → MaxPool2d`) for hierarchical spatial feature extraction, followed by two Dropout ($p=0.5$) layers and two Fully-Connected layers (`1,701,578` parameters).
- **Baseline Model (`BaselineMLP`):** A Multi-Layer Perceptron (`Flatten(784) → Linear(128) → ReLU → Dropout(0.2) → Linear(10)`, `101,770` parameters) used for quantitative benchmarking and McNemar statistical testing.

### 1.2 Project Specification Table (10 Standard Criteria)

| No. | Criterion | Project Details |
| :---: | :--- | :--- |
| **1** | **Project Title** | *Building a `FashionCNN` Deep Learning System for 10-Class Fashion-MNIST Image Classification using PyTorch (Lab 1).* |
| **2** | **Primary Track** | **Predictive AI & Global Optimization:** Learning 2D spatial representations combined with controlled hyperparameter search and Validation-based model selection. |
| **3** | **Target Users & Problem** | **Users:** Computer Vision students/engineers and automated e-commerce product tagging pipelines.<br>**Challenge:** Low-resolution `28×28` grayscale images cause visual overlap across upper-body tops (`Shirt`, `T-shirt/top`, `Pullover`, `Coat`); linear MLPs destroy 2D spatial structure and plateau around ~86.87% accuracy. |
| **4** | **Measurable Goals** | **Deliverables:** `best_model.pth` checkpoint, inference CLI `03_predict_demo.py`, JSON/PNG reports, and technical documentation.<br>**Targets:** `Test Accuracy > 92%`, `Macro-F1 > 0.90`, statistically outperforming `BaselineMLP` ($p < 0.05$). *(Achieved **92.60%** Acc, **0.9249** F1, $p < 10^{-50}$).* |
| **5** | **Dataset** | **Source:** Zalando Research / `torchvision.datasets.FashionMNIST` (MIT License).<br>**Scale & Fields:** `70,000` images (`[1, 28, 28]` float32 `[0,1]`) and `10` integer labels `0–9`.<br>**Offline Fallback:** Reads the 4 raw `.ubyte` binary files directly from `data/FashionMNIST/raw/`. |
| **6** | **Scope** | **Required:** Leak-free data loading/splitting, `FashionCNN` architecture, training loop, $\ge 3$ hyperparameter configurations, Test evaluation + Confusion Matrix, inference demo, and unit tests.<br>**Extended (Completed):** `BaselineMLP` benchmark, per-sample McNemar test, `TEAM_CONTRACT.md` interface contracts, 13 contract tests (`test_tv6.py`), HTML Notebook & `presentation.html`. |
| **7** | **Methodology** | **Baseline:** `BaselineMLP` (5 epochs, Adam `lr=0.001`).<br>**Main Solution:** `FashionCNN` (10 epochs, BatchNorm + Dropout 0.5) across 4 controlled configurations `A, B, C, D` with Validation selection (preferring fewer parameters within a 0.10% tie tolerance). |
| **8** | **Deliverables** | Root CLI (`main.py`), 3 stage runners (`01..03*.py`), `src/lab1/` library, `outputs/final_model/best_model.pth` (with SHA-256), split indices & reports in `outputs/reports/`, `.ipynb/.html` notebooks, 31 automated tests, `REPORT.md`, `presentation.html`. |
| **9** | **Evaluation** | **Metrics:** `Accuracy`, `Macro Precision/Recall/F1`, `Cross-Entropy Loss`, `McNemar χ²`.<br>**Splitting:** Disjoint split `54,000 Train / 6,000 Val / 10,000 Test` (`seed=42`, saved at `outputs/split_indices.json`), keeping Test strictly untouched until final evaluation.<br>**Testing:** 31 Pytest/Unittest cases (normal, boundary, invalid inputs & checkpoint reload). |
| **10** | **Plan & Risk Mitigation** | **Assignment:** 6 members arranged in a 6-stage dependency pipeline tracked at [docs/plan-progress-status.html](docs/plan-progress-status.html).<br>**Staffing Risk Handling:** Member #6 (`Phạm Quốc Việt`) had `0%` participation; his deliverables were fully completed by #1, #2, and #4 so the pipeline runs end-to-end. |

---

## 2. Group 10 Team Assignment, Student IDs & Pipeline Contracts

Each member owns an independent module while **strictly adhering to function interfaces and Checkpoint Schemas** defined in [docs/TEAM_CONTRACT.md](docs/TEAM_CONTRACT.md):

| No. | Full Name | Student ID | Contribution | Assigned Responsibilities & Pipeline Dependencies | Primary Files |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | **Trần Ngọc Thiện** *(Leader)* | `072206002792` | **100%** | **Pipeline Integration, Notebook & Reporting:** Designed repo layout, `TEAM_CONTRACT.md`, `RULES.md`; authored `main.py`, `config.py`, `utils.py`, `Lab1_FashionMNIST_Final.ipynb`, `REPORT.md`, `presentation.html` *(with #2, #4 covering inference/tests for #6)*. | `main.py`, `src/lab1/config.py`, `utils.py`, `presentation.html`, `REPORT.md`, `README.md` |
| **2** | **Phạm Quốc Bảo** | `038206013299` | **100%** | **Data Engineering & Preprocessing:** Receives `config.py` from #1; loads FashionMNIST, creates disjoint `54k/6k/10k` split (`seed=42`), normalizes tensors `[0, 1]`, exposes `build_dataloaders()` & `split_indices.json` for #3, #4, #5. | `src/01_prepare_data.py`, `src/lab1/data.py`, `outputs/split_indices.json`, `tests/test_data.py`, `docs/data.md` |
| **3** | **Trần Minh Khoa** | `052206011144` | **100%** | **Evaluation, Statistical Testing & Visualization:** Receives Test loader (#2), `best_model.pth` (#5/#4) & `baseline_report.json` (#5); runs single-pass Test eval (`92.60%`), McNemar test (`χ²=339.75`), plots `confusion_matrices.png` & `training_curves.png`, error analysis. | `src/lab1/evaluate.py`, `final_evaluation.py`, `plots.py`, `tests/test_evaluate.py`, `test_plots.py`, `docs/evaluation.md` |
| **4** | **Nguyễn Đức Bình** | `035206000039` | **100%** | **Model Architecture & Training Engine:** Receives `DataLoader` (#2) & contracts (#1); implements `FashionCNN` (BatchNorm + Dropout 0.5) & `fit()` checkpointing loop for #5 experiments and #3 evaluation. | `src/lab1/model.py`, `train.py`, `src/02_train_experiments.py`, `tests/test_model.py`, `test_train.py`, `docs/model.md`, `training.md` |
| **5** | **Lê Tuấn Hưng** | `049206005277` | **100%** | **Hyperparameter Experiments, BaselineMLP & Selection:** Receives `DataLoader` (#2) & `FashionCNN`/`fit()` (#4); runs `BaselineMLP` (5 epochs) and 4 configs `A/B/C/D` (10 epochs), selects Run A (tie-breaker on Val) with SHA-256 for #3. | `configs/A..D.json`, `src/lab1/baseline.py`, `experiments.py`, `outputs/experiment_results.csv`, `selection_provenance.json` |
| **6** | **Phạm Quốc Việt** | `086206001452` | **0%** | *(Original assignment)*: Build `predict.py`, `03_predict_demo.py` & `test_tv6.py`. **Did not participate (`0%`); completed by #1, #2, and #4.** | *(#1, #2, #4 completed)*: `src/lab1/predict.py`, `03_predict_demo.py`, `tests/test_predict.py`, `test_tv6.py` |

---

## 3. Dataset & Model Architecture

### 3.1 FashionMNIST Dataset (Zalando Research)
- **Scale:** `60,000` original training images (disjointly split into **54,000 Train** + **6,000 Validation** with `seed = 42`) and **10,000 independent Test images**.
- **Preprocessing (`transforms.ToTensor()`):** Converts `[0, 255]` grayscale images to `float32` tensors of shape `[B, 1, 28, 28]` scaled to `[0.0, 1.0]` (details in [docs/data.md](docs/data.md)).

| Label | Class Name | Description | Test Samples | F1-Score (`FashionCNN`) |
| :---: | :--- | :--- | :---: | :---: |
| `0` | `T-shirt/top` | Short-sleeve shirt / T-shirt | 1,000 | 87.97% |
| `1` | `Trouser` | Long trousers / pants | 1,000 | **98.84%** |
| `2` | `Pullover` | Knitted pullover sweater | 1,000 | 88.74% |
| `3` | `Dress` | Full-length dress | 1,000 | 92.81% |
| `4` | `Coat` | Heavy overcoat / jacket | 1,000 | 89.00% |
| `5` | `Sandal` | Open-toe / strapped sandal | 1,000 | **98.40%** |
| `6` | `Shirt` | Buttoned collared shirt | 1,000 | 76.00% |
| `7` | `Sneaker` | Athletic sneaker | 1,000 | **96.90%** |
| `8` | `Bag` | Handbag / tote bag | 1,000 | **98.90%** |
| `9` | `Ankle boot` | High-ankle boot | 1,000 | **97.31%** |

![Sample images from all 10 FashionMNIST classes](outputs/reports/sample_images.png)

### 3.2 `FashionCNN` Architecture
Layer-by-layer details in [docs/model.md](docs/model.md):
- **Block 1:** `Conv2d(1→32, k=3, p=1)` → `BatchNorm2d(32)` → `ReLU` → `MaxPool2d(2)` $\Rightarrow$ `[B, 32, 14, 14]`
- **Block 2:** `Conv2d(32→64, k=3, p=1)` → `BatchNorm2d(64)` → `ReLU` → `MaxPool2d(2)` $\Rightarrow$ `[B, 64, 7, 7]`
- **Block 3:** `Conv2d(64→128, k=3, p=1)` → `BatchNorm2d(128)` → `ReLU` $\Rightarrow$ `[B, 128, 7, 7]`
- **Classifier:** `Flatten()` (`6272`) → `Dropout(0.5)` → `Linear(6272, 256)` → `ReLU` → `Dropout(0.5)` → `Linear(256, 10)` (raw logits for `CrossEntropyLoss`).

---

## 4. 7-Stage Engineering Workflow (AI-Assisted)

The project follows a closed-loop 7-stage workflow governed by [RULES.md](RULES.md) and [docs/TEAM_CONTRACT.md](docs/TEAM_CONTRACT.md) (see detailed diagrams in [docs/workflow.md](docs/workflow.md) and [docs/MONITORS_DIAGRAM.md](docs/MONITORS_DIAGRAM.md)):

```mermaid
flowchart TD
    A["1. Problem Analysis & Interface Contracts (TEAM_CONTRACT.md)"] --> B["2. Architecture Design: FashionCNN & BaselineMLP"]
    B --> C["3. Disjoint Data Split 54k/6k/10k (01_prepare_data.py)"]
    C --> D["4. Baseline & 4 Controlled Runs A/B/C/D (02_train_experiments.py)"]
    D --> E["5. Single-Pass Test Eval, McNemar Test & Error Analysis"]
    E -->|"Target >92% not met"| B
    E --> F["6. Inference Demo (03_predict_demo.py) & 31 Unit/Contract Tests"]
    F --> G["7. Final Notebook, REPORT.md & presentation.html"]
```

---

## 5. Experimental Results & Statistical Validation

### 5.1 10-Epoch Hyperparameter Search (Runs A, B, C, D)
Fixed settings: `seed=42`, `batch_size=64`, `optimizer=Adam`, `epochs=10`:

| Run | Hidden Channels | Learning Rate | Parameters | Best Epoch | Best Val Acc | Best Val Loss | Observations & Decision |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **A ★** | `[32, 64, 128]` | `0.001` | `1,701,578` | 8 | 93.10% | 0.1931 | **Selected:** Tied within 0.10% Val tolerance with D, with less than half the parameters |
| **B** | `[32, 64, 128]` | `0.0001` | `1,701,578` | 10 | 92.37% | 0.2072 | Slow initial convergence (Ep1: 88.52%) |
| **C** | `[32, 64, 128]` | `0.01` | `1,701,578` | 10 | 89.73% | 0.2805 | LR too high; validation accuracy fluctuates heavily |
| **D** | `[64, 128, 256]` | `0.001` | `3,584,650` | 7 | 93.17% | 0.1921 | +0.07% over A (~4/6,000 val images), 2.11× parameters |

![Training curves for Runs A, B, C, D](outputs/reports/training_curves.png)

### 5.2 Main Test Set Results (10,000 Independent Samples) & McNemar Test
*Benchmarking note:* `BaselineMLP` was trained for 5 epochs (`101,770` parameters) as a lightweight reference baseline to quantify the gain from 2D convolutions; `FashionCNN` (Run A) was trained for 10 epochs (`1,701,578` parameters).

| Model | Test Accuracy | Macro Precision | Macro Recall | Macro F1-Score | Test Loss | Parameters |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FashionCNN` (Proposed – Run A)** | 92.60% | 92.56% | 92.60% | 92.49% | 0.2101 | `1,701,578` |
| `BaselineMLP` (Reference – 5 epochs) | 86.87% | 87.09% | 86.87% | 86.94% | — | `101,770` |
| **Improvement** | +5.73% | +5.47% | +5.73% | +5.55% | — | — |

- **Per-sample McNemar's Test** ([outputs/reports/evaluation_report.json](outputs/reports/evaluation_report.json)):
  - Both correct: `8,492` | CNN only correct: `768` | Baseline only correct: `195` | Both wrong: `545`
  - Test statistic: $\chi^2 = 339.75$, $p \approx 7.23 \times 10^{-76} < 0.05 \implies$ the Test accuracy difference is statistically significant.
- **Key Error Pattern:** Errors concentrate among upper-body tops due to low `28×28` grayscale resolution (`Shirt → T-shirt/top`: 129; `Shirt → Pullover`: 74; `Shirt → Coat`: 65); virtually zero confusion between Footwear/Bags/Trousers and Tops.

![Confusion matrix on Test set](outputs/reports/confusion_matrices.png)

---

## 6. Tech Stack & Repository Structure

### 6.1 Technology Stack (`requirements.txt`)

| Technology | Role in Project |
| :--- | :--- |
| **Python 3.10+ (Verified on 3.13)** | Core programming language |
| **PyTorch 2.15 & torchvision** | `FashionCNN`, `BaselineMLP`, data loading & training loops |
| **NumPy & Pandas** | Tensor/table processing, `history.csv` & `test_predictions.csv` I/O |
| **scikit-learn & SciPy** | Accuracy, Precision/Recall/Macro-F1, Confusion Matrix & McNemar test ($\chi^2$) |
| **Matplotlib & Seaborn** | Sample grids, Loss/Accuracy curves & Confusion Matrix heatmaps |
| **Pytest & Unittest** | Automated testing of 18 core Unit tests + 13 Contract tests |
| **Jupyter Notebook & HTML/CSS/JS** | Interactive experiment walkthrough (`Lab1_FashionMNIST_Final`) & presentation (`presentation.html`) |

### 6.2 Standardized Directory Layout

```text
LAB1_FashionMNIST_Group10/
├── configs/                              # 4 experiment configurations A, B, C, D
│   ├── A.json                            # Run A: LR=0.001, Channels=[32, 64, 128] (SELECTED ★)
│   ├── B.json                            # Run B: LR=0.0001, Channels=[32, 64, 128]
│   ├── C.json                            # Run C: LR=0.01, Channels=[32, 64, 128]
│   └── D.json                            # Run D: LR=0.001, Channels=[64, 128, 256]
├── data/
│   ├── README.md
│   └── FashionMNIST/raw/                 # 4 original ubyte files
├── docs/                                 # Technical docs, progress & architecture diagrams
│   ├── lab1-description.md               # Problem statement, goals & design decisions
│   ├── data.md                           # Dataset, 10-class distribution, disjoint split
│   ├── model.md                          # FashionCNN & BaselineMLP layer specs
│   ├── training.md                       # 10-epoch training loop & Runs A–D
│   ├── evaluation.md                     # Test metrics, confusion matrix & McNemar test
│   ├── demo.md                           # Inference demo user guide
│   ├── workflow.md                       # End-to-end team workflow diagram
│   ├── tests.md                          # Overview of all 31 automated tests
│   ├── TEAM_CONTRACT.md                  # Function interface contracts & checkpoint schema
│   ├── FILE_OWNERS.md                    # File ownership & handoff table
│   ├── LAB1_Phan_cong_nhom_6_thanh_vien.md
│   ├── plan-progress-status.md           # 12-step progress table (Markdown)
│   ├── plan-progress-status.html         # 12-step progress table (HTML)
│   ├── AUDIT_LOG.md                      # 6-stage verification & sign-off log
│   ├── REVIEW_STATUS.md                  # Requirements checklist & review status
│   ├── MONITORS_DIAGRAM.md               # Process monitoring & quality gate diagrams
│   └── presentation.html                 # Docs copy of HTML report
├── notebooks/
│   ├── Lab1_FashionMNIST_Final.ipynb     # Complete A–Z Master Notebook (pre-executed)
│   ├── Lab1_FashionMNIST_Final.html      # Static HTML export of the Master Notebook
│   ├── 01_data_check.ipynb               # Data & split verification (#2)
│   ├── 02_lab_demo.ipynb                 # Quick inference demo notebook
│   └── 03_eda_pca_fashionmnist.ipynb     # Exploratory data analysis & PCA
├── outputs/
│   ├── baseline/                         # baseline_mlp.pth & baseline_test_predictions.json
│   ├── final_model/                      # best_model.pth (Run A) & selection_provenance.json (SHA-256)
│   ├── final/                            # Lab1_DL_Group4 compatible outputs (selection.json, test_metrics.json)
│   ├── runs/{A,B,C,D}/                   # Per-run checkpoints, history.csv, loss_curves.png, metadata.json
│   ├── reports/                          # data_report.json, baseline_report.json, train_report.json,
│   │                                     # evaluation_report.json, demo_predictions.json, test_predictions.csv,
│   │                                     # training_curves.png, confusion_matrices.png, sample_images.png
│   ├── split_indices.json                # Fixed 54,000/6,000 split indices (seed=42)
│   └── experiment_results.csv            # 4-run experiment comparison table
├── reports/                              # Lab1_DL_Group4 standard report tree
│   ├── Lab1_Report.md
│   ├── evaluation_report.md
│   ├── model_comparison.md
│   └── sections/01_data.md .. 06_integration.md
├── src/
│   ├── 01_prepare_data.py                # Stage 1: Download and split dataset
│   ├── 02_train_experiments.py           # Stage 2: Baseline, Train A–D, Select, Evaluate
│   ├── 03_predict_demo.py                # Stage 3: Single/batch inference & interactive mode
│   ├── lab1/                             # Standardized core package (config, utils, data, model,
│   │                                     # baseline, train, evaluate, final_evaluation, predict, experiments, plots)
│   └── {data,model,train,evaluate,visualize,experiments,predict,utils,integration}.py  # main.py CLI adapters
├── tests/                                # 31 automated tests (18 Pytest + 13 TV6 Contract)
├── main.py                               # 8-mode orchestrator CLI (check, doctor, prepare, smoke, train, select, evaluate, plot)
├── REPORT.md                             # Formal scientific report
├── RULES.md                              # Scientific & anti-leakage standards
├── AI_Usage.md                           # AI usage transparency declaration
├── presentation.html                     # HTML presentation report
├── requirements.txt                      # Python dependencies
└── pytest.ini                            # Pytest configuration
```

---

## 7. Setup & Execution Guide

Requires **Python 3.10+** (verified on Python 3.13 and PyTorch 2.15). Run all commands from the project root:

### 7.1 Environment Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

### 7.2 System & Contract Verification
```bash
# Verify all 32 required files, AST function signatures, and configs:
python main.py --mode check

# Check PyTorch environment and hardware (CPU/CUDA):
python main.py --mode doctor

# Run 1-batch smoke test (forward, backward, eval, reload):
python main.py --mode smoke --config configs/A.json --report outputs/smoke_report.json
```

### 7.3 Running the 3-Stage Pipeline
```bash
# 1. Prepare data & disjoint split (54k/6k/10k, seed=42):
python src/01_prepare_data.py

# 2a. Train BaselineMLP reference model (saves baseline_mlp.pth & baseline_report.json):
python src/02_train_experiments.py --stage baseline

# 2b. Train 4 CNN configurations (A, B, C, D - or add --smoke for 1-epoch test):
python src/02_train_experiments.py --stage train --runs A B C D

# 2c. Select best model & evaluate on Test set + McNemar test:
python src/02_train_experiments.py --stage select
python src/02_train_experiments.py --stage evaluate

# 3. Run inference demo on 10 samples (or --interactive to enter index 0..9999):
python src/03_predict_demo.py --num-samples 10
python src/03_predict_demo.py --interactive
```

### 7.4 Running All Automated Tests (31 Tests)
```bash
# Run all 31 tests (18 Pytest unit tests + 13 TV6 contract tests):
python -m pytest -v

# Or run the TV6 contract tests separately via unittest:
python -m unittest tests/test_tv6.py
```

### 7.5 Opening Presentation & Report Views
1. **HTML Report:** Open [presentation.html](presentation.html) in Chrome/Edge.
2. **Master Notebook:** Open [notebooks/Lab1_FashionMNIST_Final.html](notebooks/Lab1_FashionMNIST_Final.html) to inspect all code, outputs, and charts without re-running the kernel.
3. **12-Step Progress Tracker:** Open [docs/plan-progress-status.html](docs/plan-progress-status.html).

---

## 8. Submission Checklist & Packaging

### 8.1 Verification Against 7 Core Requirements
- [x] **Problem & Scope:** Section 1 of `README.md`, `REPORT.md`, and [docs/lab1-description.md](docs/lab1-description.md).
- [x] **Sample Data & Description:** 10-class table, [outputs/reports/sample_images.png](outputs/reports/sample_images.png), and [docs/data.md](docs/data.md).
- [x] **Modular Code & Tests:** `src/lab1/`, `src/01..03*.py`, `main.py`, and 31 tests in `tests/`.
- [x] **Setup & Run Instructions:** Section 7 above & [docs/demo.md](docs/demo.md).
- [x] **Real Inference Demo:** `python src/03_predict_demo.py` (10/10 correct — `100%`) and [outputs/reports/demo_predictions.json](outputs/reports/demo_predictions.json).
- [x] **Baseline Comparison:** `FashionCNN` **92.60%** vs `BaselineMLP` **86.87%** (+5.73%, McNemar $\chi^2 = 339.75, p < 10^{-50}$).
- [x] **Error Analysis & Limitations:** Confusion matrix ([outputs/reports/confusion_matrices.png](outputs/reports/confusion_matrices.png)), `Shirt ↔ T-shirt/top` analysis, and `28×28` resolution discussion in [REPORT.md](REPORT.md) and [docs/evaluation.md](docs/evaluation.md).

### 8.2 Clean Submission Packaging
Before archiving for submission, exclude `.venv/`, `__pycache__/`, `.pytest_cache/`, temporary drafts, and reference `.zip` archives; keep `outputs/final_model/`, `outputs/baseline/`, `outputs/reports/`, `notebooks/`, and `presentation.html` intact so graders can inspect and run immediately:

```powershell
# PowerShell: Create a clean submission ZIP archive
Compress-Archive -Path presentation.html, README.md, REPORT.md, RULES.md, AI_Usage.md, requirements.txt, pytest.ini, main.py, configs, docs, notebooks, outputs, reports, src, tests -DestinationPath ..\LAB1_FashionMNIST_Final_Submission.zip -Force
```
