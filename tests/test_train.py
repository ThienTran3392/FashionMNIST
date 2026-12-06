"""Unit test cho quá trình huấn luyện và cập nhật trọng số."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.lab1.train import train_one_epoch
from src.lab1.model import FashionCNN


def test_train_one_epoch_updates_weights():
    torch.manual_seed(42)
    model = FashionCNN(hidden_channels=[8, 16, 32]).to("cpu")
    initial_weight = model.conv1.weight.clone()

    x = torch.randn(16, 1, 28, 28)
    y = torch.randint(0, 10, (16,))
    loader = DataLoader(TensorDataset(x, y), batch_size=8)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()

    metrics = train_one_epoch(model, loader, loss_fn, optimizer, "cpu")

    assert "loss" in metrics and "accuracy" in metrics
    assert metrics["loss"] > 0
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert not torch.equal(initial_weight, model.conv1.weight), "Trọng số phải thay đổi sau khi backprop & optimizer.step"
