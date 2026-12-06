"""Helper utilities cho unit tests."""

import torch
import torch.nn as nn
from src.lab1.model import FashionCNN


def create_dummy_model():
    """Tạo FashionCNN nhỏ với CPU để test nhanh."""
    return FashionCNN(hidden_channels=[8, 16, 32]).to("cpu")


def create_dummy_checkpoint(path, epoch=1, loss=0.5, acc=0.85):
    """Tạo checkpoint hợp lệ phục vụ kiểm thử."""
    model = create_dummy_model()
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "model_config": {
            "model_name": "cnn",
            "hidden_channels": [8, 16, 32],
        },
        "preprocessing": {
            "transform": "to_tensor",
            "data_root": "data",
        },
        "class_names": [f"class_{i}" for i in range(10)],
        "run_id": "test_run",
        "epoch": int(epoch),
        "val_metrics": {
            "loss": float(loss),
            "accuracy": float(acc),
        },
    }
    torch.save(checkpoint, path)
    return path
