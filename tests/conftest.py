"""Cấu hình pytest fixtures dùng chung cho bộ test Lab 1."""

import matplotlib
matplotlib.use("Agg")
import pytest
import torch
from pathlib import Path
from src.lab1 import config
from src.lab1.utils import load_json


@pytest.fixture(scope="session")
def project_root():
    return config.PROJECT_ROOT


@pytest.fixture(scope="session")
def default_config():
    cfg_path = config.CONFIGS_DIR / "A.json"
    if cfg_path.is_file():
        return load_json(cfg_path)
    return {
        "run_id": "test_fixture",
        "data_root": "data",
        "split_indices_path": "outputs/split_indices.json",
        "train_size": 54000,
        "val_size": 6000,
        "seed": 42,
        "batch_size": 64,
        "num_workers": 0,
        "transform": "to_tensor",
        "model_name": "cnn",
        "hidden_channels": [32, 64, 128],
        "optimizer": "adam",
        "learning_rate": 0.001,
        "epochs": 1,
        "device": "cpu",
        "output_root": "outputs"
    }


@pytest.fixture
def dummy_batch():
    """Tạo batch giả định [B=4, C=1, H=28, W=28] và nhãn [B=4]."""
    images = torch.rand(4, 1, 28, 28, dtype=torch.float32)
    labels = torch.tensor([0, 3, 5, 9], dtype=torch.long)
    return images, labels
