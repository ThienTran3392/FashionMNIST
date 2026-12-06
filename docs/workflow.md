# Pipeline Execution Workflow

This document summarizes data flow, training, experimentation, evaluation, and handoffs across all 6 members of Group 10.

## 1. Workflow & Dependency Diagram

```mermaid
flowchart TD
    A["#1 Trần Ngọc Thiện (072206002792 · 100%)\nContracts, Config, main.py"] --> B["#2 Phạm Quốc Bảo (038206013299 · 100%)\nLoad & Disjoint Split FashionMNIST (seed=42)"]
    B -->|"54,000 Train / 6,000 Val"| C["#4 Nguyễn Đức Bình (035206000039 · 100%)\nFashionCNN Architecture & Training Loop fit()"]
    B -->|"10,000 Test (isolated)"| F
    C --> D["#5 Lê Tuấn Hưng (049206005277 · 100%)\nBaselineMLP & 4 Runs A, B, C, D"]
    D -->|"Val Tie (<=0.10%): Select Run A (SHA-256)"| E["outputs/final_model/best_model.pth"]
    E --> F["#3 Trần Minh Khoa (052206011144 · 100%)\nSingle-Pass Test Eval, McNemar & Confusion Matrix"]
    E --> G["#6 Phạm Quốc Việt (086206001452 · 0% - Inactive)\n[Covered by #1, #2, #4] CLI Demo & 31 Tests"]
    F --> H["#1 Trần Ngọc Thiện\nMaster Notebook, REPORT.md & presentation.html"]
    G --> H
```

## 2. Execution Stages

1. **Data Preparation (`01_prepare_data.py` — Bảo #2):** Generates `outputs/split_indices.json`, verifies train/val disjointness, and saves `data_report.json` and `sample_images.png`.
2. **Model & Training Engine (`model.py`, `train.py` — Bình #4):** Implements `FashionCNN` (3 convolutional blocks + BatchNorm + Dropout 0.5) and the `fit()` loop saving best checkpoints by `val_accuracy`.
3. **Controlled Experiments (`configs/A..D.json`, `experiments.py` — Hưng #5):** Trains `BaselineMLP` (5 epochs, 86.87% test) and 4 CNN configurations for 10 epochs. Run A (93.10% val, 1.70M params) and Run D (93.17% val, 3.58M params) differ by only 0.07% (~4/6,000 val images), within the 0.10% tie tolerance, so the more compact Run A is selected.
4. **Single-Pass Final Evaluation (`final_evaluation.py`, `plots.py` — Khoa #3):** Achieves Test Accuracy 92.60%, Macro F1 92.49%, Test Loss 0.2101; McNemar's test yields $\chi^2 = 339.75, p \approx 7.23 \times 10^{-76}$.
5. **Inference & QA (`03_predict_demo.py`, `tests/` — Việt #6 [0%], covered by #1, #2, #4):** Predicts 10/10 demo samples accurately (100%) and passes all 31 unit & contract tests.
