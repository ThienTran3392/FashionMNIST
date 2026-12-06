# Double-check & Review Status — FashionMNIST CNN Pipeline

## 1. Review Conclusion & Group 10 Contributions
The group's codebase satisfies all Lab 1 requirements (combining the `main.py` CLI interface with the `src/lab1/` core package and the `tests/` suite):
- **#1 Trần Ngọc Thiện (`072206002792` — 100%, Leader):** Interface contracts, `main.py` CLI, master Notebook, Slide deck & Summary Report *(co-completed tests & inference with #2, #4 for #6)*.
- **#2 Phạm Quốc Bảo (`038206013299` — 100%):** Data loading, preprocessing, disjoint `54k/6k` split, and `test_data.py`.
- **#3 Trần Minh Khoa (`052206011144` — 100%):** Independent Test evaluation (`92.60%`), McNemar Test ($\chi^2 = 339.75$), visualization & error analysis.
- **#4 Nguyễn Đức Bình (`035206000039` — 100%):** `FashionCNN` architecture (BatchNorm + Dropout), `fit()` training loop & checkpoint saving.
- **#5 Lê Tuấn Hưng (`049206005277` — 100%):** `BaselineMLP` benchmark (5 epochs), 4-run hyperparameter sweep A/B/C/D (10 epochs) & Validation tie-break selection of Run A.
- **#6 Phạm Quốc Việt (`086206001452` — 0%):** *(Assigned inference module & automated tests, but did not participate — completed by #1, #2, and #4)*.

## 2. Lab 1 Requirements Verification Matrix

| Assignment Requirement | Responsible Module | Owner | Status | Verification Evidence |
|---|---|---|---|---|
| **Load FashionMNIST & Transforms** | `src/lab1/data.py`, `src/01_prepare_data.py` | #2 Bảo (100%) | Completed | `outputs/split_indices.json`, `data_report.json` |
| **FashionCNN Architecture** | `src/lab1/model.py` | #4 Bình (100%) | Completed | 3 Conv + BN + MaxPool blocks + 2 FC (`1,701,578` params) |
| **Training Loop, Autograd, Adam** | `src/lab1/train.py`, `src/02_train_experiments.py` | #4 Bình (100%) | Completed | 10 epochs/run, saves best checkpoint by `val_acc` |
| **4 Configs Sweep & Baseline** | `configs/*.json`, `baseline.py`, `experiments.py` | #5 Lê Tuấn Hưng (`049206005277`) | Completed | Runs A/B/C/D; Run A achieves Val `93.10%` & Test `92.60%` |
| **Test Metrics, McNemar & Plots** | `final_evaluation.py`, `plots.py` | #3 Khoa (100%) | Completed | `evaluation_report.json`, `confusion_matrices.png` |
| **Inference Demo & Unit Tests** | `predict.py`, `03_predict_demo.py`, `tests/` | #6 Việt (`0%`) → #1, #2, #4 covered | Completed | Demo 10/10 correct; 31/31 pytest PASS; `main.py --mode check` OK |
