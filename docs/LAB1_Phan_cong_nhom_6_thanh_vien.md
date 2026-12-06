# LAB 1 — GROUP 10 WORK BREAKDOWN (6 MEMBERS)

**Topic:** PyTorch FashionMNIST Classification with CNN  
**Project Architecture:** Root CLI (`main.py`, `src/*.py`) combined with modular package (`src/lab1/`) and automated test suite (`tests/`)

## 1. Assignment Table, Student IDs, Contributions & Dependencies

| No. | Full Name | Student ID | Contribution | Role & Assigned Tasks | Input / Output Dependencies (Pipeline Interdependency) | Owned Files / Modules |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- |
| **1** | **Trần Ngọc Thiện** *(Leader)* | `072206002792` | **100%** | **Team Leader · Pipeline Integration, Notebook & Reporting**<br>Defined directory layout, function interfaces & JSON schemas (`TEAM_CONTRACT.md`, `RULES.md`), wrote CLI `main.py`, `config.py`, `utils.py`, `Lab1_FashionMNIST_Final.ipynb`, `REPORT.md`, `presentation.html` *(co-completed inference & tests with #2, #4 for #6)*. | **Init & Integration:** Supplies `config.py` + contracts to #2–#6; orchestrates modules via `main.py` & delivers final reports. | `main.py`, `src/lab1/config.py`, `src/lab1/utils.py`, `notebooks/Lab1_FashionMNIST_Final.ipynb`, `presentation.html`, `REPORT.md`, `README.md` |
| **2** | **Phạm Quốc Bảo** | `038206013299` | **100%** | **Data Engineer & Preprocessing**<br>Loaded & verified raw FashionMNIST binary files; created deterministic disjoint split `seed=42` (`54,000 Train / 6,000 Val / 10,000 Test`), exported `outputs/split_indices.json`; normalized tensors `[0, 1]`; computed class stats; plotted `sample_images.png`; wrote `test_data.py`. | **Clean Data Supplier:** Receives `config.py` (seed, paths) from **#1**; **exposes `build_dataloaders()` & `split_indices.json`** as the sole data source for **#4** (train), **#5** (experiments), and **#3** (test). | `src/01_prepare_data.py`, `src/lab1/data.py`, `src/data.py`, `outputs/split_indices.json`, `docs/data.md`, `tests/test_data.py`, `reports/sections/01_data.md` |
| **3** | **Trần Minh Khoa** | `052206011144` | **100%** | **Evaluation, Statistical Testing & Visualization**<br>Built `evaluate()`, `collect_predictions()`, `run_final_evaluation()` on 10,000 Test samples; computed per-class Accuracy, Precision, Recall, Macro-F1; generated `confusion_matrices.png` & `training_curves.png`; ran **McNemar's Test** against `BaselineMLP` and visual error analysis (`Shirt` vs `T-shirt`). | **Final Output Verification:** Receives Test `DataLoader` from **#2**, Run A checkpoint from **#5/#4**, and `baseline_report.json` from **#5** for **single-pass** Test evaluation; delivers `evaluation_report.json` to **#1** for presentation. | `src/lab1/evaluate.py`, `src/lab1/final_evaluation.py`, `src/lab1/plots.py`, `src/evaluate.py`, `src/visualize.py`, `docs/evaluation.md`, `tests/test_evaluate.py`, `tests/test_plots.py`, `reports/sections/04_evaluation.md` |
| **4** | **Nguyễn Đức Bình** | `035206000039` | **100%** | **Model Architect & Training Loop Engineer**<br>Designed `FashionCNN` (3 blocks `Conv2d → BatchNorm2d → ReLU → MaxPool` + 2 FC layers with `Dropout(0.5)`) outputting logits `[B, 10]`; implemented standard PyTorch `train_one_epoch()` & `fit()`; enforced weight updates and best-val checkpoint saving with schema validation. | **Training Core:** Receives `DataLoader` from **#2** and tensor/checkpoint contracts from **#1**; **provides `FashionCNN` & `fit()`** to **#5** for runs A/B/C/D and exports `best_model.pth` for **#3**. | `src/lab1/model.py`, `src/lab1/train.py`, `src/02_train_experiments.py`, `src/model.py`, `src/train.py`, `docs/model.md`, `docs/training.md`, `tests/test_model.py`, `tests/test_train.py`, `reports/sections/02_model.md`, `03_training.md` |
| **5** | **Lê Tuấn Hưng** | `049206005277` | **100%** | **Hyperparameter Search, Baseline & Model Selection**<br>Built `BaselineMLP` (5 epochs); configured 4 runs `configs/A..D.json` (10 epochs) sweeping Learning Rate (`0.001 / 0.0001 / 0.01`) and Capacity (`[32,64,128] / [64,128,256]`); updated `summarize_and_select()`, selected Run A within Val tie tolerance with SHA-256 hash. | **Train → Eval Bridge:** Receives `DataLoader` (#2) and `FashionCNN`/`fit()` (#4); runs A/B/C/D & BaselineMLP, delivering `outputs/final_model/best_model.pth` (Run A) + `baseline_report.json` to #3. | `configs/A.json..D.json`, `src/lab1/baseline.py`, `src/lab1/experiments.py`, `src/experiments.py`, `outputs/experiment_results.csv`, `outputs/final_model/selection_provenance.json`, `reports/sections/05_experiments.md` |
| **6** | **Phạm Quốc Việt** | `086206001452` | **0%** | *(Original assignment)* **Inference Demo Engine, Reload Check & QA**<br>Build `load_model()`, `predict_batch()`, `predict_single_image()`, CLI `03_predict_demo.py`, `check_reload()`, `tests/test_tv6.py` + `tests/test_predict.py`. **Did not participate (`0%`).** | **Contingency Handling:** #1, #2, and #4 completed these deliverables so the test suite achieves 31/31 PASS. | *(#1, #2, #4 completed)*: `src/lab1/predict.py`, `src/03_predict_demo.py`, `src/predict.py`, `tests/test_predict.py`, `tests/test_tv6.py`, `docs/demo.md`, `reports/sections/06_integration.md` |

---

## 2. Controlled Experiment Configurations

| Run | Hidden channels | Learning rate | Epochs | Best Epoch | Best Val Acc | Best Val Loss | Research Question |
|---|---|---:|---:|---:|---:|---:|---|
| **A ★** | `[32, 64, 128]` | `0.001` | 10 | **8** | **93.10%** | **0.1931** | Standard Adam config; achieves highest Test generalization (**92.60%**) |
| **B** | `[32, 64, 128]` | `0.0001` | 10 | 10 | 92.37% | 0.2072 | 10× smaller LR: slower but steady convergence |
| **C** | `[32, 64, 128]` | `0.01` | 10 | 10 | 89.73% | 0.2805 | 10× larger LR: loss oscillates heavily around minima |
| **D** | `[64, 128, 256]` | `0.001` | 10 | 7 | 93.17% | 0.1921 | +0.07% over A on Val (~4/6,000 images), 2.11× parameters (3,584,650) |

## 3. End-to-End Execution Sequence

1. **M0 (Prepare — Bảo #2):** `python main.py --mode prepare` or `python src/01_prepare_data.py`
2. **M1 (Contract & Smoke — Thiện #1):** `python main.py --mode check` & `python main.py --mode smoke`
3. **M2 (Train — Bình #4 & Hưng #5):** `python main.py --mode train --config configs/A.json` (repeat for B, C, D)
4. **M3 (Select & Baseline — Hưng #5):** `python main.py --mode select` & `python src/02_train_experiments.py --stage baseline`
5. **M4 (Test Eval & McNemar — Khoa #3):** `python src/02_train_experiments.py --stage evaluate`
6. **M5 (Inference & QA — #1, #2, #4 covering Việt #6 [0%]):** `python src/03_predict_demo.py --num-samples 10` & `python -m pytest -v`
7. **M6 (Report & Presentation — Group 10):** Open `presentation.html`, `REPORT.md`, `notebooks/Lab1_FashionMNIST_Final.html`
