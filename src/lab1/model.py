"""Kiến trúc mô hình mạng nơ-ron cho FashionMNIST — FashionCNN và BaselineMLP."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class FashionCNN(nn.Module):
    """Mạng CNN 3 block convolution + 2 fully-connected layers.

    Kiến trúc:
        Block 1: Conv2d(1, c1, 3, padding=1) -> BatchNorm -> ReLU -> MaxPool(2)
        Block 2: Conv2d(c1, c2, 3, padding=1) -> BatchNorm -> ReLU -> MaxPool(2)
        Block 3: Conv2d(c2, c3, 3, padding=1) -> BatchNorm -> ReLU
        Classifier: Flatten -> Dropout(0.5) -> Linear(c3*7*7, 256) -> ReLU -> Dropout(0.5) -> Linear(256, 10)
    """

    def __init__(self, hidden_channels=None):
        super().__init__()

        if hidden_channels is None:
            hidden_channels = [32, 64, 128]

        if not isinstance(hidden_channels, (list, tuple)) or len(hidden_channels) != 3:
            raise ValueError("hidden_channels phải là list/tuple 3 phần tử")
        for c in hidden_channels:
            if type(c) is not int or c <= 0:
                raise ValueError("Mỗi channel phải là số nguyên dương")

        c1, c2, c3 = hidden_channels
        self.hidden_channels = list(hidden_channels)

        # Block 1: (1, 28, 28) -> (c1, 14, 14)
        self.conv1 = nn.Conv2d(1, c1, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(c1)
        self.pool1 = nn.MaxPool2d(2, 2)

        # Block 2: (c1, 14, 14) -> (c2, 7, 7)
        self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(c2)
        self.pool2 = nn.MaxPool2d(2, 2)

        # Block 3: (c2, 7, 7) -> (c3, 7, 7)
        self.conv3 = nn.Conv2d(c2, c3, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(c3)

        # Classifier
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        self.fc1 = nn.Linear(c3 * 7 * 7, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, images):
        if images.ndim != 4:
            raise ValueError(
                f"Expected images with shape [B, 1, 28, 28], received {tuple(images.shape)}"
            )
        if tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError(
                f"Expected each image to have shape [1, 28, 28], received {tuple(images.shape[1:])}"
            )

        x = self.pool1(F.relu(self.bn1(self.conv1(images))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.flatten(x)
        x = self.dropout(x)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits


class BaselineMLP(nn.Module):
    """Mô hình Baseline MLP đơn giản để làm mốc đối chứng (benchmark) với CNN.
    
    Kiến trúc: Flatten -> Linear(784, 128) -> ReLU -> Dropout(0.2) -> Linear(128, 10)
    """

    def __init__(self, hidden_dim=128, num_classes=10):
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(28 * 28, hidden_dim)
        self.dropout = nn.Dropout(0.2)
        self.fc2 = nn.Linear(hidden_dim, num_classes)

    def forward(self, images):
        if images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28):
            raise ValueError(f"Expected shape [B, 1, 28, 28], got {tuple(images.shape)}")
        x = self.flatten(images)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        logits = self.fc2(x)
        return logits
