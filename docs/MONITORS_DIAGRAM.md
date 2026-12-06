# Pipeline Workflow and Quality Control Gates – Lab 1

This document illustrates the end-to-end FashionMNIST project workflow, overfitting monitoring loop, and Quality Control Gates.

## 1. End-to-End System Workflow

```mermaid
flowchart TD
    A["FashionMNIST Dataset<br/>data/FashionMNIST/raw/<br/>70,000 28x28 grayscale images"] -->|"--stage data<br/>Split BEFORE preprocessing<br/>seed=42"| B["data/splits/<br/>Train: 54,000 · Val: 6,000 · Test: 10,000"]
    B -->|Train + Validation| C["--stage baseline<br/>BaselineMLP (Flatten -> Linear 128 -> Linear 10)<br/>Reference benchmark"]
    B -->|Train + Validation| D["--stage train<br/>FashionCNN (3 Conv Blocks + BN + Dropout)<br/>Run 4 configs A, B, C, D"]
    C --> E["outputs/baseline/baseline_mlp.pth<br/>outputs/reports/baseline_report.json"]
    D --> F["outputs/runs/A, B, C, D<br/>history.csv · best_model.pth · metadata.json"]
    F -->|"--stage select<br/>Compare Val Accuracy"| G["outputs/final_model/best_model.pth<br/>SHA-256 Provenance Checksum"]
    B -->|Test Set (used exactly once)| H["--stage evaluate<br/>Final Evaluation on Test Set"]
    E --> H
    G --> H
    H --> I["outputs/reports/<br/>evaluation_report.json<br/>confusion_matrices.png<br/>test_predictions.csv<br/>McNemar Test (p < 0.001)"]
    G --> J["03_predict_demo.py<br/>New image inference / Interactive CLI"]
```

## 2. Training Monitoring & Overfitting Control

```mermaid
flowchart LR
    Start["Start New Epoch"] --> Train["Train 1 Epoch on 54,000 samples<br/>BatchNorm & Dropout ACTIVE<br/>Adam Optimizer updates weights"]
    Train --> Eval["Evaluate on Validation Set (6,000 samples)<br/>model.eval() · torch.no_grad()<br/>Compute Val Loss & Val Accuracy"]
    Eval --> Log["Append metrics to history.csv"]
    Log --> Check{"Val Accuracy > Best Accuracy?<br/>(Or tied with lower Val Loss)"}
    Check -->|Yes| Save["Save Checkpoint best_model.pth<br/>With metadata, epoch, metrics"]
    Check -->|No| Next["Keep previous best Checkpoint"]
    Save --> Next
    Next --> EpochEnd{"Reached 10 Epochs?"}
    EpochEnd -->|No| Start
    EpochEnd -->|Yes| Gap["Check Overfitting Gap<br/>|Train Acc - Val Acc| < 0.05 -> Healthy<br/>Plot loss_curves.png"]
```

## 3. Quality Control Gates Summary

| Control Gate | Verification Criterion | Responsible Module | Enforcement Mechanism |
|---|---|---|---|
| **No Data Leakage** | Train and validation sets are strictly disjoint; Test set never used for epoch/model selection | `data.py` | `set(train_indices).isdisjoint(val_indices) == True` |
| **Reproducibility** | Identical seed always reproduces identical splits and initial weights | `utils.py` | `seed=42` synced across Python, NumPy, PyTorch, and cuDNN deterministic mode |
| **Tensor Integrity** | Image tensors strictly `[B, 1, 28, 28]`, pixels in `[0.0, 1.0]`, labels `torch.long` | `model.py`, `train.py` | Shape assertions and range validation in unit tests |
| **Gradient Stability** | Guarantee zero `NaN` or `Inf` values during forward/backward passes | `train.py`, `evaluate.py` | `torch.isfinite(loss).all()` |
| **Model Reload Check** | Reloaded `.pth` checkpoint must yield 100% identical logits and labels | `predict.py` | `torch.allclose(logits_before, logits_after, rtol=1e-5)` |
| **McNemar Significance** | CNN improvement over Baseline must be statistically significant | `final_evaluation.py` | 2×2 contingency table analysis, `p_value < 0.05` |
| **Automated Testing** | All source changes must pass the complete test suite | `tests/` | 18 pytest tests + 13 TV6 tests = 31 tests PASS |
