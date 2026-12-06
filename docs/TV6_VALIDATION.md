# TV6 Validation Report — Integration & Contract Verification Log

**Verified By:** Trần Ngọc Thiện (`072206002792` — Leader, covering verification for member #6 Phạm Quốc Việt `086206001452` [0%])  
**Environment:** Python 3.13.17 on Windows 11 (AMD64)  
**Core Package Versions:**
- `torch`: 2.15.0+cpu · `torchvision`: 0.29.2+cpu · `numpy`: 2.5.4 · `matplotlib`: 3.11.2 · `pandas`: 3.1.1 · `seaborn`: 0.13.2 · `scikit-learn`: 1.9.1

---

## 1. Foundation Check Results (`main.py --mode check`)
- **Status:** ✅ **PASS**
- **Verified Items:**
  - All 32 required files present per the `Lab1_DL_Group4` structure.
  - Valid Python syntax verified via AST parser & function signatures matching `TEAM_CONTRACT.md`.
  - Valid experiment configs A, B, C, D holding shared hyperparameters constant (`seed=42`, `batch_size=64`, `epochs=10`, `optimizer=adam`).
  - Jupyter Notebook format valid under `nbformat 4`.

---

## 2. Automated Test Suite Results (`python -m pytest -v`)
- **Status:** ✅ **PASS (31/31 tests in ~13s)**
- **Test Coverage:**
  - **18 Core Unit Tests** (`test_data.py`, `test_model.py`, `test_train.py`, `test_evaluate.py`, `test_predict.py`, `test_plots.py`, `test_notebook.py`).
  - **13 Contract Tests (`test_tv6.py`):** Path traversal protection (`../`), atomic JSON writes rejecting `NaN`, duplicate/wrong-seed split detection, checkpoint schema validation (rejecting 0–100 accuracy scale, non-finite loss, missing preprocessing/duplicate classes), failure state handling, and run-overwrite protection.

---

## 3. Environment Health & Smoke Test (`doctor` & `smoke`)
- **Status:** ✅ **PASS (`ready: true`)**
- Tensor batch `[64, 1, 28, 28]` passes through `FashionCNN` producing shape `[64, 10]`.
- Model weights update during `train_one_epoch()`, stay invariant during `evaluate()`, and `check_reload()` matches logits within `rtol=1e-5, atol=1e-6`.
