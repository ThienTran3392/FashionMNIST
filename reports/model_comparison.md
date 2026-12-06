# Model Comparison Report — Lab 1 FashionMNIST

**Authors:** Lê Tuấn Hưng (`049206005277` · 100%) & Trần Minh Khoa (`052206011144`)  
**Date:** 2026-11-14

---

## 1. Experiment Objective
Investigate the impact of **Learning Rate** and **Network Capacity (channel width)** on training dynamics and classification accuracy of `FashionCNN` on FashionMNIST.

All experiments follow strict controlled-variable design:
- **Fixed:** Seed = 42, Batch size = 64, Optimizer = Adam, Epochs = 10, Fixed split `split_indices.json` (54,000 train / 6,000 validation).
- **Controlled Variables:**
  - Learning rate: $10^{-4}$ (Run B), $10^{-3}$ (Run A - Baseline, Run D), $10^{-2}$ (Run C).
  - Channel architecture: $[32, 64, 128]$ (Runs A, B, C) vs $[64, 128, 256]$ (Run D).

---

## 2. Experimental Configuration Table

| Run ID | Hidden Channels Architecture | Learning Rate | Parameter Count | Research Question |
|:---:|:---:|:---:|:---:|---|
| **A** | `[32, 64, 128]` | `0.001` | 1,701,578 | **Baseline**: Standard configuration commonly paired with Adam |
| **B** | `[32, 64, 128]` | `0.0001` | 1,701,578 | Low LR study: Does it converge more slowly or reduce oscillations? |
| **C** | `[32, 64, 128]` | `0.01` | 1,701,578 | High LR study: Does it diverge or oscillate around local minima? |
| **D** | `[64, 128, 256]` | `0.001` | 3,584,650 | Doubled channels study: Does extra capacity improve representation? |

---

## 3. Theoretical Analysis & Expected Behavior

### 3.1 Effect of Learning Rate (Runs A, B, C)
1. **$LR = 0.0001$ (Run B):**
   - With Adam, $10^{-4}$ is safe and stable, but small weight updates may prevent reaching the optimum within only 10 epochs.
   - Expected: Smooth monotonic loss decay, but final validation accuracy trails Baseline A by ~2–3% (or slightly less if it catches up late).
2. **$LR = 0.001$ (Run A - Baseline):**
   - Standard recommended default for Adam across medium-scale Computer Vision tasks.
   - Expected: Fast convergence, stabilizing around epochs 6–8 with validation accuracy ~91–93%.
3. **$LR = 0.01$ (Run C):**
   - $10^{-2}$ is overly aggressive for a BatchNorm CNN with Adam; large gradient steps can overshoot loss valleys.
   - Expected: Heavy oscillation in loss/accuracy curves, underperforming Run A and Run B.

### 3.2 Effect of Network Capacity (Run A vs Run D)
- **Doubling filter channels from `[32, 64, 128]` to `[64, 128, 256]`:**
  - More convolutional filters allow extracting richer combinations of edges, textures, and fine patterns.
  - Parameter count grows from ~1.7M to ~3.58M.
  - Expected: Run D achieves the highest validation accuracy (~92.5–93.2%) while `Dropout(0.5)` keeps overfitting in check.

---

## 4. Final Model Selection Criteria
Automated selection logic in `src/experiments.py` and `src/lab1/experiments.py`:
1. Find the maximum `best_val_accuracy` (`max_val_acc`) across all runs.
2. Among runs within a `0.10%` tie tolerance (`max_val_acc - best_val_accuracy <= 0.001`, roughly ~6/6,000 validation images), select the model with the fewest parameters (`param_count`).
3. Break further ties by higher `best_val_accuracy`, then lower `best_val_loss`.
4. Copy the winning run's best checkpoint to `outputs/final/best_model.pth` (and `outputs/final_model/best_model.pth`) along with SHA-256 provenance for final Test evaluation.
