# Training Procedure & Hyperparameter Experiments

**Owners:** Nguyễn Đức Bình (`035206000039` — Model & Training) & Lê Tuấn Hưng (`049206005277` — Hyperparameter Runs A–D)

## 1. Standard Training Loop

Each training epoch follows a strict 6-step procedure:
1. **Training Mode:** Invoke `model.train()` at the start of the epoch to activate `Dropout` and `BatchNorm2d`.
2. **Device Management:** Move both image batches and label tensors to the active target device (`cpu` or `cuda`).
3. **Mini-Batch Weight Update:**
   - `optimizer.zero_grad(set_to_none=True)`: Clear accumulated gradients from the previous step.
   - `logits = model(images)`: Forward pass.
   - `loss = loss_fn(logits, labels)`: Compute Cross-Entropy loss.
   - `loss.backward()`: Backpropagate to compute parameter gradients.
   - `optimizer.step()`: Update weights using the Adam optimizer.
4. **Sample-Weighted Epoch Loss:** Avoid final-batch-size bias:
   $$\text{Epoch Loss} = \frac{\sum (\text{batch\_loss} \times \text{batch\_size})}{\text{total\_samples}}$$
5. **Validation Evaluation:** Switch to `model.eval()`, disable autograd via `torch.no_grad()`, and compute `val_loss` and `val_accuracy`.
6. **Best Checkpoint Saving:**
   - Prioritize the epoch with highest `val_accuracy`.
   - Break ties by lowest `val_loss`.
   - Checkpoint stores `model_state_dict`, model config, preprocessing info, and validation metrics.

## 2. Controlled Experiment Design (Runs A, B, C, D)

To isolate hyperparameter impact, all 4 runs fix `seed=42`, `batch_size=64`, `optimizer=Adam`, `epochs=10`:

| Run ID | Hidden Channels | Learning Rate | Parameters | Experiment Focus |
|---|---|---:|---:|---|
| **Run A** | `[32, 64, 128]` | `0.001` | 1,701,578 | **Standard baseline:** Balanced capacity and learning rate |
| **Run B** | `[32, 64, 128]` | `0.0001` | 1,701,578 | **10× smaller LR:** Tests slower, smoother convergence |
| **Run C** | `[32, 64, 128]` | `0.01` | 1,701,578 | **10× larger LR:** Tests step-size instability around minima |
| **Run D** | `[64, 128, 256]` | `0.001` | 3,584,650 | **Doubled capacity (2.11× params):** Tests wider convolutional layers |

## 3. 10-Epoch Experimental Results & Dynamics

| Run ID | Best Epoch | Train Loss (Best Ep) | Train Acc (Best Ep) | Val Loss | Val Acc | Overall Assessment |
|---|---:|---:|---:|---:|---:|---|
| **Run A ★** | **8** | 0.1894 | 93.05% | 0.1931 | 93.10% | Selected: tied within 0.10% Val tolerance with D, much smaller |
| **Run B** | 10 | 0.1751 | 93.61% | 0.2072 | 92.37% | Slow initial convergence (Ep1: 88.52%), catches up later |
| **Run C** | 10 | 0.3705 | 87.16% | 0.2805 | 89.73% | LR too high; val_acc fluctuates heavily (Ep7: 89.58% → Ep8: 87.92%) |
| **Run D** | 7 | 0.2026 | 92.64% | 0.1921 | 93.17% | +0.07% over Run A on Val (~4/6,000 images), 2.11× params (3.58M) |

### Model Selection Conclusion
Run A (`93.10%`) and Run D (`93.17%`) differ by only `0.07%` on the 6,000-image validation set (~4 images, within the `<= 0.10%` tie threshold), while Run D requires 2.11× as many parameters (`3,584,650` vs `1,701,578`). Following `summarize_and_select()`, **Run A** is selected as the official model without consulting the Test set. The checkpoint is saved to `outputs/final_model/best_model.pth` with SHA-256 hash (`bd9a9cf...`).
