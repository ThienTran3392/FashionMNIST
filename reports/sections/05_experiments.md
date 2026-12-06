# Section 5: Experiments — Lê Tuấn Hưng (`049206005277` · 100%)

## 5.1 Experimental Design

Four controlled configurations with fixed `split_indices.json`, `seed=42`, `epochs=10`, `batch_size=64`, `transform=to_tensor`, `model_name=cnn`, `optimizer=adam`.

| Run | Hidden channels | Learning rate | Parameters | Research question |
|---|---|---:|---:|---|
| **A** | `[32, 64, 128]` | `0.001` | 1,701,578 | How does the baseline CNN perform? |
| **B** | `[32, 64, 128]` | `0.0001` | 1,701,578 | What is the effect of a 10× smaller learning rate? |
| **C** | `[32, 64, 128]` | `0.01` | 1,701,578 | What is the effect of a 10× larger learning rate? |
| **D** | `[64, 128, 256]` | `0.001` | 1,701,578 -> 3,584,650 | Does doubling channel width significantly improve accuracy? |

## 5.2 10-Epoch Results (`outputs/experiment_results.csv`)

| Run | Best epoch | Val accuracy (%) | Val loss | Train accuracy (Best Ep) | Assessment |
|---|---:|---:|---:|---:|---|
| **A ★** | **8** | **93.10%** | **0.1931** | **93.05%** | **Selected:** Tied within 0.10% Val tolerance with D, much smaller |
| **B** | 10 | 92.37% | 0.2072 | 93.61% | Slow early convergence |
| **C** | 10 | 89.73% | 0.2805 | 87.16% | LR too high; val_acc oscillates heavily |
| **D** | 7 | 93.17% | 0.1921 | 92.64% | +0.07% over A (~4/6,000 val images), 2.11× parameters (3,584,650) |
