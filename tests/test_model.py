"""Unit test cho kiến trúc mô hình FashionCNN và BaselineMLP."""

import pytest
import torch
from src.lab1.model import FashionCNN, BaselineMLP


def test_fashion_cnn_forward_shape():
    model = FashionCNN(hidden_channels=[16, 32, 64])
    x = torch.randn(8, 1, 28, 28)
    logits = model(x)
    assert logits.shape == (8, 10)
    assert torch.isfinite(logits).all()


def test_fashion_cnn_rejects_wrong_input_shape():
    model = FashionCNN()
    with pytest.raises(ValueError):
        model(torch.randn(8, 28, 28))  # Thiếu channel dimension
    with pytest.raises(ValueError):
        model(torch.randn(8, 3, 28, 28))  # 3 channels thay vì 1


def test_fashion_cnn_rejects_bad_hidden_channels():
    with pytest.raises(ValueError):
        FashionCNN(hidden_channels=[32, 64])  # Thiếu 1 channel
    with pytest.raises(ValueError):
        FashionCNN(hidden_channels=[32, -64, 128])  # Số âm


def test_baseline_mlp_forward_shape():
    model = BaselineMLP(hidden_dim=64, num_classes=10)
    x = torch.randn(4, 1, 28, 28)
    logits = model(x)
    assert logits.shape == (4, 10)
    assert torch.isfinite(logits).all()
