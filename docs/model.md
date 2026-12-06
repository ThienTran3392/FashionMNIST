# Model Architecture – FashionCNN & BaselineMLP

## 1. Detailed `FashionCNN` Architecture

`FashionCNN` consists of 3 hierarchical Convolutional feature-extraction blocks followed by 2 Fully-Connected classification layers:

```text
[Input: 1×28×28]
       │
       ▼
[Block 1] Conv2d(1 -> c1, kernel=3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2, 2)
       │    Output: [B, c1, 14, 14]
       ▼
[Block 2] Conv2d(c1 -> c2, kernel=3, pad=1) + BatchNorm2d + ReLU + MaxPool2d(2, 2)
       │    Output: [B, c2, 7, 7]
       ▼
[Block 3] Conv2d(c2 -> c3, kernel=3, pad=1) + BatchNorm2d + ReLU
       │    Output: [B, c3, 7, 7] (no MaxPool to preserve spatial detail)
       ▼
[Flatten] -> Vector of shape [B, c3 × 49]
       │
       ▼
[Dropout(0.5)]
       │
       ▼
[Linear]  Linear(c3 × 49 -> 256) + ReLU
       │
       ▼
[Dropout(0.5)]
       │
       ▼
[Linear]  Linear(256 -> 10) -> Output Logits: [B, 10]
```

### Detailed Parameter Allocation Table

| Layer | Layer Config | Output Shape | Params (Run A: 32-64-128) | Params (Run D: 64-128-256) |
|---|---|---|---:|---:|
| **Conv1** | Conv2d(1, c1, 3, p=1) | `[B, c1, 28, 28]` | $1 \times 32 \times 9 + 32 = 320$ | $1 \times 64 \times 9 + 64 = 640$ |
| **BN1** | BatchNorm2d(c1) | `[B, c1, 28, 28]` | $2 \times 32 = 64$ | $2 \times 64 = 128$ |
| **Pool1** | MaxPool2d(2, 2) | `[B, c1, 14, 14]` | 0 | 0 |
| **Conv2** | Conv2d(c1, c2, 3, p=1) | `[B, c2, 14, 14]` | $32 \times 64 \times 9 + 64 = 18,496$ | $64 \times 128 \times 9 + 128 = 73,856$ |
| **BN2** | BatchNorm2d(c2) | `[B, c2, 14, 14]` | $2 \times 64 = 128$ | $2 \times 128 = 256$ |
| **Pool2** | MaxPool2d(2, 2) | `[B, c2, 7, 7]` | 0 | 0 |
| **Conv3** | Conv2d(c2, c3, 3, p=1) | `[B, c3, 7, 7]` | $64 \times 128 \times 9 + 128 = 73,856$ | $128 \times 256 \times 9 + 256 = 295,168$ |
| **BN3** | BatchNorm2d(c3) | `[B, c3, 7, 7]` | $2 \times 128 = 256$ | $2 \times 256 = 512$ |
| **FC1** | Linear(c3×49, 256) | `[B, 256]` | $(128 \times 49) \times 256 + 256 = 1,605,888$ | $(256 \times 49) \times 256 + 256 = 3,211,520$ |
| **FC2** | Linear(256, 10) | `[B, 10]` | $256 \times 10 + 10 = 2,570$ | $256 \times 10 + 10 = 2,570$ |
| **TOTAL** | | | **1,701,578 params** | **3,584,650 params** |

## 2. Reference Model: `BaselineMLP`

For controlled benchmarking, the team implemented `BaselineMLP`:
- **Architecture:** Flatten(28×28=784) $\to$ Linear(784, 128) $\to$ ReLU $\to$ Dropout(0.2) $\to$ Linear(128, 10).
- **Parameter Count:** $784 \times 128 + 128 + 128 \times 10 + 10 = 101,770$ parameters.
- **Purpose:** Quantify classification accuracy when 2D spatial structure is discarded.

## 3. Regularization & Optimization Mechanisms

1. **Batch Normalization:** Normalizes feature maps to zero mean and unit variance per channel within each mini-batch, mitigating internal covariate shift, stabilizing gradients, and accelerating convergence.
2. **Dropout ($p=0.5$):** Randomly zeroes 50% of classifier activations during training (`model.train()`), preventing co-adaptation and improving generalization.
3. **CrossEntropyLoss:** Combines `LogSoftmax` and `NLLLoss` (Negative Log-Likelihood Loss) in a single numerically stable formulation over raw unnormalized logits.
