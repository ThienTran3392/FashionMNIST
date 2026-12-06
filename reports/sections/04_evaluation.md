# Section 4: Evaluation — Trần Minh Khoa (`052206011144` · 100%)

## 4.1 `evaluate` Function

- Uses `model.eval()` and `torch.no_grad()` — never updates weights
- Sample-weighted average loss and accuracy in `[0, 1]`
- Verifies finite logits (no NaN/Inf)

## 4.2 Prediction Collection

- `collect_predictions`: iterates an unshuffled loader to preserve dataset ordering
- Returns `true_labels`, `predicted_labels`, and `indices`

## 4.3 Final Test Evaluation

After Lê Tuấn Hưng (#5) selects the best run:
1. Load the best checkpoint via `load_model`
2. Evaluate once on the 10,000 test images
3. Save `test_metrics.json` and `test_predictions.csv`
4. Render `predictions.png` (first 12 images) and `misclassified.png` (first 12 errors)

## 4.4 Plots

- **Loss curves:** train/validation loss by epoch for each run
- **Predictions:** images annotated with true/predicted labels (green=correct, red=wrong)
- **Confusion matrix:** 10×10 confusion matrix heatmap
