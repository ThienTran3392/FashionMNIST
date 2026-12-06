# Inference Demo & Execution User Guide

This guide explains how to run the pipeline, run inference on new images, and verify test suites.

## 1. System Health Check

Before running any stage, verify the environment:
```bash
python main.py --mode doctor
```
This command checks required libraries (`torch`, `torchvision`, `numpy`, `matplotlib`, `seaborn`, `pytest`), executes a real tensor operation on CPU/CUDA, and outputs a JSON diagnostic report. `"ready": true` indicates the environment is ready.

## 2. Main Execution Commands

The project supports two equivalent interfaces: stage runner scripts `src/0X_...py` (E3_GROUP10 convention) and the unified root CLI `main.py`.

### Option 1: Stage Runner Scripts (Recommended)
```bash
# Stage 1: Prepare dataset and generate split indices
python src/01_prepare_data.py

# Stage 2: Train BaselineMLP reference model
python src/02_train_experiments.py --stage baseline

# Stage 2: Run quick 1-epoch smoke test
python src/02_train_experiments.py --stage train --smoke

# Stage 2: Train all 4 experimental configurations A, B, C, D
python src/02_train_experiments.py --stage train --runs A B C D

# Stage 2: Compare runs and select the best checkpoint
python src/02_train_experiments.py --stage select

# Stage 2: Evaluate finalized model on Test set and generate confusion matrix
python src/02_train_experiments.py --stage evaluate

# Run the entire end-to-end pipeline:
python src/02_train_experiments.py --stage all
```

### Option 2: Unified Root CLI `main.py`
```bash
python main.py --mode check           # Verify 32 required files and AST function signatures
python main.py --mode prepare         # Prepare data and split indices
python main.py --mode smoke           # Run smoke integration test
python main.py --mode train --config configs/A.json   # Train Run A
python main.py --mode select          # Select best run
python main.py --mode evaluate --checkpoint outputs/final/best_model.pth
```

## 3. Inference Demo on New Images

To test model inference on sample fashion images:

### 3.1 Random Batch Prediction
```bash
# Predict 10 test samples (prints detailed results table)
python src/03_predict_demo.py

# Predict 5 samples and save JSON output
python src/03_predict_demo.py --num-samples 5 --output outputs/reports/demo_predictions.json
```

### 3.2 Interactive Mode
```bash
python src/03_predict_demo.py --interactive
```
In interactive mode, you can enter any test image index from `0` to `9999` to display:
- Ground-truth label
- Predicted label and confidence percentage
- Top-3 highest probability classes

## 4. Running the Full Test Suite

```bash
# Run all 31 tests (18 core unit tests + 13 TV6 contract tests)
python -m pytest -v

# Run tests via Python unittest discovery
python -m unittest discover -s tests -v
```

## 5. Opening HTML Presentations & Reports

- **Interactive Report:** Open `presentation.html` (or `docs/presentation.html`) in any modern browser (Chrome, Edge, Firefox).
- **Project Progress:** Open `docs/plan-progress-status.html`.
- **Master Notebook Report:** Open `notebooks/Lab1_FashionMNIST_Final.html`.
