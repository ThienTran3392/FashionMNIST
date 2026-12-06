# Automated Test Suite Overview

The `tests/` directory validates both unit-level module behavior and cross-member integration contracts. *(Note: Testing was originally assigned to #6 Phạm Quốc Việt - 0%, and was fully completed by #1 Trần Ngọc Thiện, #2 Phạm Quốc Bảo, and #4 Nguyễn Đức Bình — achieving **31/31 PASSED**).*

## Test Files Summary

| File | Tests | Owner (Planned → Actual) | Verification Scope |
|---|---:|---|---|
| [test_data.py](../tests/test_data.py) | 3 | #2 Bảo (100%) | 10 unique class names; valid strictly disjoint train/val splits; DataLoader batch shape `[B, 1, 28, 28]`. |
| [test_model.py](../tests/test_model.py) | 4 | #4 Bình (100%) | Forward pass for `FashionCNN` & `BaselineMLP` outputs `[B, 10]`; rejects invalid input shapes and `hidden_channels`. |
| [test_train.py](../tests/test_train.py) | 1 | #4 Bình (100%) | Confirms `train_one_epoch()` genuinely updates model parameters via backpropagation. |
| [test_evaluate.py](../tests/test_evaluate.py) | 2 | #3 Khoa (100%) | `evaluate()` leaves weights unchanged (no gradient leakage); `collect_predictions()` preserves sample ordering. |
| [test_plots.py](../tests/test_plots.py) | 2 | #3 Khoa (100%) | `plot_history()` and `plot_confusion_matrix()` generate valid PNG images on headless `Agg` backend. |
| [test_predict.py](../tests/test_predict.py) | 3 | #6 Việt (**0%**) → #1 Thiện | `predict_batch()` output types/shapes; top-3 probabilities; logit invariance on checkpoint reload (`check_reload`). |
| [test_notebook.py](../tests/test_notebook.py) | 3 | #1 Thiện (100%) | Valid `nbformat 4` notebook JSON; valid Python syntax in all code cells; zero error tracebacks in saved outputs. |
| [test_tv6.py](../tests/test_tv6.py) | 13 | #6 Việt (**0%**) → #1 Thiện | Integration contracts: path traversal blocking, atomic JSON rejecting NaN, split seed/range checks, checkpoint schema validation, run-overwrite guards. |
| **Total** | **31** | | **100% PASSED** (`python -m pytest -v`) |
