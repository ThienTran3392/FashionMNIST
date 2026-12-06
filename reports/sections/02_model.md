# Section 2: CNN Model — Nguyễn Đức Bình (`035206000039` · 100%) & Trần Ngọc Thiện (`072206002792` · 100%)

## 2.1 FashionCNN Architecture

3-block convolutional network + classifier head:

| Layer | Input Shape | Output Shape | Params |
|---|---|---|---|
| Conv2d(1, 32, 3, pad=1) | [B, 1, 28, 28] | [B, 32, 28, 28] | 320 |
| BatchNorm2d(32) | [B, 32, 28, 28] | [B, 32, 28, 28] | 64 |
| ReLU + MaxPool2d(2) | [B, 32, 28, 28] | [B, 32, 14, 14] | 0 |
| Conv2d(32, 64, 3, pad=1) | [B, 32, 14, 14] | [B, 64, 14, 14] | 18496 |
| BatchNorm2d(64) | [B, 64, 14, 14] | [B, 64, 14, 14] | 128 |
| ReLU + MaxPool2d(2) | [B, 64, 14, 14] | [B, 64, 7, 7] | 0 |
| Conv2d(64, 128, 3, pad=1) | [B, 64, 7, 7] | [B, 128, 7, 7] | 73856 |
| BatchNorm2d(128) | [B, 128, 7, 7] | [B, 128, 7, 7] | 256 |
| ReLU | [B, 128, 7, 7] | [B, 128, 7, 7] | 0 |
| Flatten | [B, 128, 7, 7] | [B, 6272] | 0 |
| Dropout(0.5) | [B, 6272] | [B, 6272] | 0 |
| Linear(6272, 256) | [B, 6272] | [B, 256] | 1605888 |
| ReLU + Dropout(0.5) | [B, 256] | [B, 256] | 0 |
| Linear(256, 10) | [B, 256] | [B, 10] | 2570 |

**Total parameters (baseline [32,64,128]):** 1,701,578

## 2.2 Design Choices

- **Conv2d + BatchNorm + ReLU:** Local feature extraction, activation normalization, and non-linearity
- **MaxPool2d:** Reduces spatial resolution and expands receptive field
- **Dropout(0.5):** Mitigates overfitting
- **Logits [B, 10]:** Raw unnormalized logits (Softmax is fused inside `CrossEntropyLoss`)

## 2.3 Advantage Over MLP

CNNs exploit 2D spatial structure via convolutional kernels, whereas MLPs flatten images into 784-D vectors and lose positional relationships. On FashionMNIST, CNNs typically outperform MLPs by 3–6% in accuracy.
