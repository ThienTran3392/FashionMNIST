# Scientific Rules and Academic Standards – Lab 1

All source code, data handling, and experiments in the FashionMNIST project must strictly adhere to the rules below.

## 1. Code Standards

1. **Comprehensive Testing:** Every module must have unit tests (`pytest`) covering normal cases, boundary cases, and invalid inputs (wrong tensor dimensions, negative channels, duplicate labels, `NaN/Inf` values, missing files).
2. **Transparent Exception Handling:** Raise explicit exceptions with clear messages (`ValueError`, `FileNotFoundError`, `KeyError`); never swallow errors silently using an empty `try/except: pass`.
3. **Independent Modularity:** Every function must include a docstring documenting input/output assumptions, with no hidden dependencies on global state.
4. **General Solutions:** Write general-purpose code; never hardcode metrics or add special-case `if` branches for individual test cases.
5. **Pre-Commit Quality Assurance:** Run automated `pytest` suites and integration tests before committing. Fix all root causes before merging.

## 2. ML Pipeline Standards

1. **Split First:** Partition the dataset into Train (54,000) / Validation (6,000) / Test (10,000) upfront before any normalization, statistics computation, or feature extraction.
2. **No Data Leakage:**
   - Use only the Train split for forward passes, loss computation, and gradient updates.
   - Use the Validation split solely to monitor per-epoch learning and select the best checkpoint.
   - **Never use the Test set** to select hyperparameters, tune learning rates, pick epochs, or adjust thresholds. Evaluate on Test exactly once after finalizing the model.
3. **Reproducibility:** Fix the random seed (`seed = 42`) consistently across Python, NumPy, and PyTorch (including CUDA deterministic mode), and store `outputs/split_indices.json` shared across all runs.
4. **Overfitting Monitoring:** Measure and report both Train and Validation scores after every epoch; raise a warning if the Train–Validation gap exceeds safe thresholds.
5. **Standard Regularization:** Apply Batch Normalization after convolutional layers and Dropout ($p=0.5$) in Fully-Connected layers to control overfitting.
6. **Honest Reporting:** Every metric and plot in reports must be extracted directly from actual output artifacts in `outputs/` (`train_report.json`, `evaluation_report.json`, `test_predictions.csv`); never fabricate figures.

## 3. Application to Lab 1 FashionMNIST

| Scientific Rule | Specific Project Implementation |
|---|---|
| **2.1 Split First** | FashionMNIST is split 54k train / 6k val at step 2 in `src/lab1/data.py`, with indices persisted in `split_indices.json`. |
| **2.2 No Data Leakage** | `fit()` accepts only `train_loader` and `val_loader`; `test_loader` is never passed into training. |
| **2.3 Fair Comparison** | Base settings (`seed=42`, 10 epochs, batch size 64, Adam optimizer) are held constant across runs A, B, C, D; only the target variables change. |
| **2.4 No Test-Based Selection** | Model selection in `experiments.py` relies strictly on `val_accuracy` and `val_loss`. |
| **2.5 Multi-Metric Evaluation** | Test evaluation reports Accuracy, Macro-F1, Macro-Precision, Macro-Recall, Confusion Matrix, and McNemar's test against Baseline. |
| **2.6 Provenance Tracking** | The best checkpoint is hashed with SHA-256 and recorded in `selection_provenance.json` to verify authenticity. |
