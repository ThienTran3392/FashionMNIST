# Project Verification and Acceptance Log (Audit Log)

This log records the 5-phase engineering process: **Description → Code Generation (Gen) → Smoke Test → Real Run → Acceptance Check** across all stages of Lab 1.

## Phase 1: Environment & Combined Structure Setup (`#1 Trần Ngọc Thiện - 100%`)
- **Description:** Merged the `Lab1_DL_Group4` layout (`main.py`, `src/*.py`, `configs/`, `reports/sections/`) with `E3_GROUP10_v2` (`src/lab1/`, `src/01..03*.py`, `docs/`, `outputs/reports/`, `RULES.md`, `AI_Usage.md`).
- **Smoke:** `python main.py --mode doctor` → `ready: true`.
- **Check:** `python main.py --mode check` verified all 32 structural files and valid AST function signatures.

## Phase 2: Data Splitting & Overlap Verification (`#2 Phạm Quốc Bảo - 100%`)
- **Description:** Split the 60,000 original training samples into Train (54,000) and Validation (6,000) with `seed=42`, keeping 10,000 Test untouched.
- **Run:** `python src/01_prepare_data.py` generated `split_indices.json`, `data_report.json`, and `sample_images.png`.
- **Check:** `split_is_disjoint = true` (overlap = 0), `tests/test_data.py` passed 3/3.

## Phase 3: `FashionCNN` Architecture & Training Loop (`#4 Nguyễn Đức Bình - 100%`)
- **Description:** Implemented `FashionCNN` (3 blocks of Conv2d + BatchNorm2d + ReLU + MaxPool2d + Classifier with two Dropout 0.5 layers) and the `fit()` training loop.
- **Smoke:** Tensor `[4, 1, 28, 28]` → logits `[4, 10]`; weight updates verified via `tests/test_train.py`.
- **Check:** Run A (`[32,64,128]`) = `1,701,578` params; Run D (`[64,128,256]`) = `3,584,650` params; `tests/test_model.py` passed 4/4.

## Phase 4: Baseline & 4-Config Experiments (`#5 Lê Tuấn Hưng (049206005277)`)
- **Description:** Trained `BaselineMLP` (Test Acc `86.87%`) and completed 10 epochs for all 4 configurations A, B, C, D.
- **Run:** Run A reached Val Acc `93.10%` (Epoch 8), Run B `92.37%` (Epoch 10), Run C `89.73%` (heavy oscillation at LR=0.01), Run D `93.17%` (Epoch 7, 2.11× parameters).
- **Check:** Within the `0.10%` Validation tie tolerance (~4/6,000 images difference), selected the smaller **Run A** and saved `outputs/final_model/best_model.pth` with SHA-256 hash `bd9a9cf...`.

## Phase 5: Test Set Evaluation & Statistical Testing (`#3 Trần Minh Khoa - 100%`)
- **Description:** Evaluated the finalized model once on 10,000 Test images, rendered `confusion_matrices.png` and `training_curves.png`, and ran McNemar's test.
- **Run:** Test Accuracy = `92.60%`, Macro-F1 = `92.49%`, Test Loss = `0.2101`. McNemar's test: $\chi^2 = 339.75$, $p \approx 7.23 \times 10^{-76}$ (CNN right / Baseline wrong = 768; Baseline right / CNN wrong = 195).
- **Check:** `evaluation_report.json`, `test_predictions.csv`, and `confusion_matrices.png` generated completely.

## Phase 6: Inference Demo & Contract Testing (`#6 Phạm Quốc Việt - 0%` → completed by `#1, #2, #4`)
- **Responsibility Note:** Originally assigned to member #6 Phạm Quốc Việt (`086206001452`), who did not participate (`0%`). Team Leader Trần Ngọc Thiện together with #2 Bảo and #4 Bình completed `src/lab1/predict.py`, `src/03_predict_demo.py`, `tests/test_predict.py`, and `tests/test_tv6.py`.
- **Run:** `python src/03_predict_demo.py --num-samples 10` achieved 10/10 correct predictions (100.0%).
- **Check:** `python -m pytest -v` achieved **31/31 PASSED** (including `test_notebook.py`, `test_plots.py`, and `test_tv6.py`).
