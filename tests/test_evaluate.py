"""Unit test cho module evaluate và collect_predictions."""

import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from src.lab1.evaluate import evaluate, collect_predictions
from src.lab1.model import FashionCNN


def test_evaluate_preserves_weights_and_calculates_metrics():
    model = FashionCNN(hidden_channels=[8, 16, 32]).to("cpu")
    weight_before = model.conv1.weight.clone()

    x = torch.randn(20, 1, 28, 28)
    y = torch.randint(0, 10, (20,))
    loader = DataLoader(TensorDataset(x, y), batch_size=10, shuffle=False)
    loss_fn = nn.CrossEntropyLoss()

    metrics = evaluate(model, loader, loss_fn, "cpu")
    assert 0.0 <= metrics["accuracy"] <= 1.0
    assert metrics["loss"] > 0
    assert torch.equal(weight_before, model.conv1.weight), "Evaluate không được làm thay đổi trọng số"


def test_collect_predictions_preserves_order():
    model = FashionCNN(hidden_channels=[8, 16, 32]).to("cpu")
    x = torch.randn(15, 1, 28, 28)
    y = torch.arange(15) % 10
    loader = DataLoader(TensorDataset(x, y), batch_size=5, shuffle=False)

    preds = collect_predictions(model, loader, "cpu")
    assert preds["true_labels"] == y.tolist()
    assert len(preds["predicted_labels"]) == 15
    assert preds["indices"] == list(range(15))
