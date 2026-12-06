"""Unit test cho module data: kiểm tra chia tập, không rò rỉ dữ liệu, và DataLoader."""

import pytest
import torch
from pathlib import Path
from src.lab1.data import build_dataloaders, prepare_data, CLASS_NAMES
from src.lab1.utils import load_json, validate_split
from src.lab1 import config


def test_class_names_count_and_uniqueness():
    assert len(CLASS_NAMES) == 10
    assert len(set(CLASS_NAMES)) == 10


def test_split_indices_valid_and_disjoint(default_config):
    if not config.SPLIT_INDICES_PATH.is_file():
        prepare_data(default_config)
    split = load_json(config.SPLIT_INDICES_PATH)
    validate_split(split, default_config)

    train_set = set(split["train_indices"])
    val_set = set(split["val_indices"])
    assert len(train_set) == default_config["train_size"]
    assert len(val_set) == default_config["val_size"]
    assert train_set.isdisjoint(val_set)


def test_build_dataloaders_shapes_and_types(default_config):
    train_loader, val_loader, test_loader, names = build_dataloaders(default_config)
    assert len(names) == 10
    images, labels = next(iter(train_loader))

    assert images.ndim == 4
    assert images.shape[1] == 1
    assert images.shape[2] == 28
    assert images.shape[3] == 28
    assert images.dtype == torch.float32
    assert labels.dtype == torch.long
    assert 0.0 <= images.min() and images.max() <= 1.0
