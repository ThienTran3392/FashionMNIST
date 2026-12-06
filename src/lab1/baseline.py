"""Mô hình Baseline (MLP) cho FashionMNIST — huấn luyện và đánh giá chuẩn đối chứng."""

import time
import json
from pathlib import Path
import torch
import torch.nn as nn
from torch.optim import Adam
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

from src.lab1.config import (
    BASELINE_REPORT_PATH,
    OUTPUTS_DIR,
    SEED,
    CLASS_NAMES,
)
from src.lab1.model import BaselineMLP
from src.lab1.data import build_dataloaders
from src.lab1.utils import set_seed, resolve_device, save_json


def run_baseline(config=None, epochs=5, lr=0.001, device="auto"):
    """Huấn luyện mô hình Baseline MLP và lưu báo cáo baseline_report.json."""
    if config is None:
        config = {}

    set_seed(config.get("seed", SEED))
    dev = resolve_device(device)

    train_loader, val_loader, test_loader, class_names = build_dataloaders(config)

    model = BaselineMLP(hidden_dim=128, num_classes=10).to(dev)
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss()

    baseline_dir = OUTPUTS_DIR / "baseline"
    baseline_dir.mkdir(parents=True, exist_ok=True)
    baseline_model_path = baseline_dir / "baseline_mlp.pth"

    start_time = time.perf_counter()
    best_val_acc = 0.0
    history = []

    print(f"=== HUẤN LUYỆN BASELINE MLP ({epochs} EPOCHS) TRÊN {dev} ===")
    for epoch in range(1, epochs + 1):
        model.train()
        train_loss, train_correct, train_total = 0.0, 0, 0
        for images, labels in train_loader:
            images = images.to(dev)
            labels = labels.to(dev, dtype=torch.long)
            optimizer.zero_grad()
            logits = model(images)
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()

            bs = labels.size(0)
            train_loss += loss.item() * bs
            train_correct += (logits.argmax(dim=1) == labels).sum().item()
            train_total += bs

        train_acc = train_correct / train_total
        avg_train_loss = train_loss / train_total

        # Validation
        model.eval()
        val_loss, val_correct, val_total = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(dev)
                labels = labels.to(dev, dtype=torch.long)
                logits = model(images)
                loss = loss_fn(logits, labels)
                bs = labels.size(0)
                val_loss += loss.item() * bs
                val_correct += (logits.argmax(dim=1) == labels).sum().item()
                val_total += bs

        val_acc = val_correct / val_total
        avg_val_loss = val_loss / val_total

        history.append({
            "epoch": epoch,
            "train_loss": avg_train_loss,
            "train_acc": train_acc,
            "val_loss": avg_val_loss,
            "val_acc": val_acc
        })

        print(f"Baseline Epoch [{epoch}/{epochs}] train_loss={avg_train_loss:.4f} train_acc={train_acc:.4f} val_loss={avg_val_loss:.4f} val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), baseline_model_path)

    training_time = time.perf_counter() - start_time

    # Đánh giá trên tập test
    model.load_state_dict(torch.load(baseline_model_path, map_location=dev, weights_only=True))
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(dev)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    test_acc = accuracy_score(all_labels, all_preds)
    test_f1 = f1_score(all_labels, all_preds, average="macro")
    test_precision = precision_score(all_labels, all_preds, average="macro")
    test_recall = recall_score(all_labels, all_preds, average="macro")

    baseline_preds_path = baseline_dir / "baseline_test_predictions.json"
    save_json(baseline_preds_path, {
        "model_name": "BaselineMLP",
        "num_samples": len(all_labels),
        "predicted_labels": [int(x) for x in all_preds],
        "correct": [bool(p == t) for p, t in zip(all_preds, all_labels)],
    })

    report = {
        "model_name": "BaselineMLP",
        "architecture": "Flatten(784) -> Linear(128) -> ReLU -> Dropout(0.2) -> Linear(10)",
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "epochs": epochs,
        "learning_rate": lr,
        "training_time_seconds": round(training_time, 2),
        "best_val_accuracy": round(float(best_val_acc), 4),
        "test_metrics": {
            "accuracy": round(float(test_acc), 4),
            "macro_f1": round(float(test_f1), 4),
            "macro_precision": round(float(test_precision), 4),
            "macro_recall": round(float(test_recall), 4)
        },
        "history": history,
        "saved_model_path": str(baseline_model_path),
        "test_predictions_path": str(baseline_preds_path)
    }

    save_json(BASELINE_REPORT_PATH, report)
    print(f"Baseline Test Accuracy: {test_acc:.4f}, Macro-F1: {test_f1:.4f}")
    return report
