"""Unit test cho trực quan hóa: loss curves và confusion matrix."""

import pytest
import csv
import numpy as np
import tempfile
from pathlib import Path
from src.lab1.plots import plot_history, plot_confusion_matrix, plot_multi_run_curves
from src.lab1.config import CLASS_NAMES


def test_plot_history_generates_file():
    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "history.csv"
        png_path = Path(tmp_dir) / "curves.png"

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_accuracy", "val_loss", "val_accuracy"])
            writer.writeheader()
            for ep in range(1, 4):
                writer.writerow({
                    "epoch": ep,
                    "train_loss": 0.5 / ep,
                    "train_accuracy": 0.7 + 0.1 * ep,
                    "val_loss": 0.6 / ep,
                    "val_accuracy": 0.68 + 0.1 * ep
                })

        out = plot_history(csv_path, png_path)
        assert Path(out).is_file()
        assert Path(out).stat().st_size > 1000


def test_plot_confusion_matrix_generates_file():
    with tempfile.TemporaryDirectory() as tmp_dir:
        png_path = Path(tmp_dir) / "cm.png"
        cm_data = np.random.randint(10, 100, (10, 10))
        out = plot_confusion_matrix(cm_data, CLASS_NAMES, png_path)
        assert Path(out).is_file()
        assert Path(out).stat().st_size > 1000
