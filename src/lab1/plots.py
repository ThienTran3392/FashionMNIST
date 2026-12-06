"""Trực quan hóa kết quả: loss/accuracy curves, confusion matrix, ảnh dự đoán mẫu."""

import csv
import math
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.lab1.utils import project_path


def plot_history(history_csv, output_path):
    """Vẽ train/validation loss và accuracy từ history CSV; trả đường dẫn PNG."""
    history_csv = project_path(history_csv)
    output_path = project_path(output_path)

    with history_csv.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"epoch", "train_loss", "val_loss"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("History thiếu epoch/train_loss/val_loss")
        rows = list(reader)

    if not rows:
        raise ValueError("History không có dữ liệu")

    epochs = [int(row["epoch"]) for row in rows]
    train_losses = [float(row["train_loss"]) for row in rows]
    val_losses = [float(row["val_loss"]) for row in rows]
    has_acc = "train_accuracy" in rows[0] and "val_accuracy" in rows[0]
    if has_acc:
        train_accs = [float(row["train_accuracy"]) for row in rows]
        val_accs = [float(row["val_accuracy"]) for row in rows]

    if epochs != list(range(1, len(epochs) + 1)):
        raise ValueError("Epoch phải liên tiếp từ 1")

    if any(not math.isfinite(v) or v < 0 for v in train_losses + val_losses):
        raise ValueError("Loss phải hữu hạn và không âm")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    if has_acc:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
        ax1.plot(epochs, train_losses, "b-o", label="Train Loss", linewidth=1.5)
        ax1.plot(epochs, val_losses, "r-s", label="Val Loss", linewidth=1.5)
        ax1.set_xlabel("Epoch", fontsize=11)
        ax1.set_ylabel("Cross-Entropy Loss", fontsize=11)
        ax1.set_title("Training & Validation Loss", fontsize=12, fontweight="bold")
        ax1.legend()
        ax1.grid(alpha=0.3)

        ax2.plot(epochs, train_accs, "b-o", label="Train Accuracy", linewidth=1.5)
        ax2.plot(epochs, val_accs, "g-^", label="Val Accuracy", linewidth=1.5)
        ax2.set_xlabel("Epoch", fontsize=11)
        ax2.set_ylabel("Accuracy", fontsize=11)
        ax2.set_title("Training & Validation Accuracy", fontsize=12, fontweight="bold")
        ax2.legend()
        ax2.grid(alpha=0.3)
    else:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(epochs, train_losses, "b-o", label="Train loss", linewidth=1.5)
        ax.plot(epochs, val_losses, "r-s", label="Validation loss", linewidth=1.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Cross-entropy loss")
        ax.set_title("Training and validation loss")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, format="png", dpi=150)
    plt.close(fig)

    return str(output_path.resolve())


def plot_predictions(model, dataset, indices, class_names, device, output_path):
    """Vẽ tối đa 12 mẫu được chọn; trả đường dẫn PNG tuyệt đối."""
    indices = list(indices)
    if not indices:
        raise ValueError("Danh sách indices rỗng")
    if any(type(i) is not int or not 0 <= i < len(dataset) for i in indices):
        raise ValueError("Index phải là số nguyên trong phạm vi dataset")
    if len(class_names) != 10:
        raise ValueError("FashionMNIST cần 10 tên lớp")

    selected = indices[:12]
    images = []
    true_labels = []

    for index in selected:
        image, label = dataset[index]
        images.append(image)
        true_labels.append(int(label))

    images = torch.stack(images)
    if tuple(images.shape[1:]) != (1, 28, 28):
        raise ValueError("Ảnh phải có shape [B, 1, 28, 28]")

    model.eval()
    with torch.no_grad():
        logits = model(images.to(device))
        if tuple(logits.shape) != (len(selected), 10):
            raise ValueError("Model phải trả logits [B, 10]")
        predicted_labels = logits.argmax(dim=1).cpu().tolist()

    output_path = project_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n = len(selected)
    cols = min(4, n)
    rows_count = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows_count, cols, figsize=(3 * cols, 3 * rows_count))
    if rows_count == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()

    for i, ax in enumerate(axes):
        if i >= n:
            ax.axis("off")
            continue
        image = images[i].squeeze().cpu().numpy()
        true_name = class_names[true_labels[i]]
        pred_name = class_names[predicted_labels[i]]
        color = "green" if true_labels[i] == predicted_labels[i] else "red"
        ax.imshow(image, cmap="gray")
        ax.set_title(f"Thật: {true_name}\nDự đoán: {pred_name}", color=color, fontsize=9)
        ax.axis("off")

    fig.suptitle("FashionMNIST - Prediction Results", fontsize=14, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    return str(output_path.resolve())


def plot_confusion_matrix(confusion_matrix_data, class_names, output_path="outputs/confusion_matrix.png"):
    """Vẽ và lưu ma trận nhầm lẫn chuẩn trực quan với heatmap."""
    matrix = np.asarray(confusion_matrix_data)
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("Kích thước ma trận phải khớp với số lớp.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    fig.colorbar(image, ax=ax)

    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Nhãn dự đoán (Predicted)",
        ylabel="Nhãn thực tế (True)",
        title="FashionMNIST - Confusion Matrix (Test Set)",
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    threshold = matrix.max() / 2 if matrix.size else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black", fontsize=9)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def plot_multi_run_curves(run_histories, output_path):
    """Vẽ so sánh các đường cong huấn luyện của nhiều cấu hình (Runs A, B, C, D)."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    colors = {"A": "#1f77b4", "B": "#ff7f0e", "C": "#2ca02c", "D": "#d62728"}

    for run_id, rows in run_histories.items():
        epochs = [int(r["epoch"]) for r in rows]
        val_losses = [float(r["val_loss"]) for r in rows]
        val_accs = [float(r.get("val_accuracy", r.get("val_acc", 0))) for r in rows]
        color = colors.get(run_id, "#333333")

        ax1.plot(epochs, val_losses, marker="o", label=f"Run {run_id}", color=color, linewidth=1.8)
        ax2.plot(epochs, val_accs, marker="s", label=f"Run {run_id}", color=color, linewidth=1.8)

    ax1.set_xlabel("Epoch", fontsize=11)
    ax1.set_ylabel("Validation Loss", fontsize=11)
    ax1.set_title("Validation Loss Comparison (Runs A, B, C, D)", fontsize=12, fontweight="bold")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.set_xlabel("Epoch", fontsize=11)
    ax2.set_ylabel("Validation Accuracy", fontsize=11)
    ax2.set_title("Validation Accuracy Comparison (Runs A, B, C, D)", fontsize=12, fontweight="bold")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)
