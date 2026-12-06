# Section 3: Training — Nguyễn Đức Bình (`035206000039` · 100%)

## 3.1 Training Procedure

Each epoch executes:
1. `model.train()` — activates BatchNorm and Dropout
2. For each mini-batch: `zero_grad → forward → loss → backward → optimizer.step`
3. After each epoch: call `evaluate` on validation set (`eval` mode, `no_grad`)
4. Save checkpoint whenever validation accuracy improves

## 3.2 Loss and Accuracy Computation

- **Loss:** Sum of `batch_loss × batch_size / total_samples` — sample-weighted average, not batch-count average
- **Accuracy:** Total correct predictions / total samples, stored in `[0, 1]` scale

## 3.3 Training Configuration

- **Loss function:** `CrossEntropyLoss` (`reduction='mean'`)
- **Optimizer:** Adam
- **Epochs:** 10
- **Batch size:** 64
- **Seed:** 42 (reset before each run)

## 3.4 Checkpoint Selection Rule

Rule: Highest validation accuracy → tie-break by lowest validation loss → if still tied, keep earlier epoch.

## 3.5 Output Files per Run

- `config.json` — effective run configuration
- `metadata.json` — environment metadata, timing, and status
- `history.csv` — `epoch`, `train_loss`, `train_accuracy`, `val_loss`, `val_accuracy`
- `best_model.pth` — best checkpoint
- `loss_curves.png` — loss and accuracy curves
