"""So sánh cấu hình thí nghiệm và chọn run tốt nhất."""

import csv
import json
import math
from pathlib import Path

from src.lab1.utils import project_path, validate_config, save_json
from src.lab1.model import FashionCNN

VAL_ACC_TIE_TOLERANCE = 0.001


def summarize_and_select(run_dirs, output_root):
    """Đọc config/history/metadata từng run; xuất experiment_results.csv.
    Chọn run theo best_val_accuracy (trong ngưỡng hòa <= 0.001 trên tập val,
    ưu tiên mô hình ít tham số hơn rồi đến best_val_loss thấp hơn).
    Return dict {results_path, selection_path, checkpoint_path}.
    """
    output_root_path = project_path(output_root).resolve()
    final_dir = output_root_path / "final"
    final_dir.mkdir(parents=True, exist_ok=True)

    summarized_runs = []

    for run_dir_input in run_dirs:
        run_dir = project_path(run_dir_input).resolve()
        config_file = run_dir / "config.json"
        metadata_file = run_dir / "metadata.json"
        history_file = run_dir / "history.csv"
        checkpoint_file = run_dir / "best_model.pth"

        if not (history_file.exists() and config_file.exists() and checkpoint_file.exists()):
            continue

        with open(config_file, "r", encoding="utf-8") as f:
            config = json.load(f)
            validate_config(config)

        if not metadata_file.is_file():
            continue

        with metadata_file.open("r", encoding="utf-8") as f:
            metadata = json.load(f)

        if not isinstance(metadata, dict):
            raise ValueError(f"Metadata không phải object: {metadata_file}")
        if metadata.get("status") not in ("trained", "completed"):
            continue
        if metadata.get("training_status", "trained") != "trained":
            continue

        epochs_data = []
        with open(history_file, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                epochs_data.append({
                    "epoch": int(row["epoch"]),
                    "train_loss": float(row["train_loss"]),
                    "train_accuracy": float(row["train_accuracy"]),
                    "val_loss": float(row["val_loss"]),
                    "val_accuracy": float(row["val_accuracy"])
                })
        if not epochs_data:
            continue

        expected_epochs = list(range(1, config["epochs"] + 1))
        actual_epochs = [row["epoch"] for row in epochs_data]
        if actual_epochs != expected_epochs:
            raise ValueError(f"History thiếu/lặp/sai thứ tự epoch: {run_dir}")

        for row in epochs_data:
            for key in ("train_loss", "train_accuracy", "val_loss", "val_accuracy"):
                value = row[key]
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Metric không hợp lệ: {run_dir}, epoch={row['epoch']}, {key}={value}")
            if row["train_accuracy"] > 1 or row["val_accuracy"] > 1:
                raise ValueError(f"Accuracy ngoài [0, 1]: {run_dir}")

        best_epoch_data = max(
            epochs_data,
            key=lambda x: (x["val_accuracy"], -x["val_loss"], -x["epoch"]),
        )

        hidden_channels = config.get("hidden_channels", [32, 64, 128])
        param_count = sum(p.numel() for p in FashionCNN(hidden_channels=hidden_channels).parameters())

        run_info = {
            "run_id": str(config.get("run_id", run_dir.name)),
            "hidden_channels": hidden_channels,
            "param_count": int(param_count),
            "learning_rate": float(config.get("learning_rate", 0.001)),
            "batch_size": int(config.get("batch_size", 64)),
            "epochs": int(config.get("epochs", 15)),
            "seed": int(config.get("seed", 42)),
            "best_epoch": int(best_epoch_data["epoch"]),
            "best_val_accuracy": float(best_epoch_data["val_accuracy"]),
            "best_val_loss": float(best_epoch_data["val_loss"]),
            "duration_seconds": metadata.get("duration_seconds", "N/A"),
            "device": str(metadata.get("device", config.get("device", "auto"))),
            "commit_sha": str(metadata.get("commit_sha", "N/A")),
            "checkpoint_path": str(checkpoint_file.resolve())
        }
        summarized_runs.append(run_info)

    if not summarized_runs:
        raise FileNotFoundError("Không tìm thấy run hợp lệ nào.")

    results_csv_path = output_root_path / "experiment_results.csv"
    csv_headers = [
        "run_id", "hidden_channels", "learning_rate", "batch_size", "epochs",
        "seed", "best_epoch", "best_val_accuracy", "best_val_loss",
        "duration_seconds", "device", "commit_sha", "checkpoint_path"
    ]

    with open(results_csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        for run in summarized_runs:
            writer.writerow({k: run[k] for k in csv_headers})

    max_val_acc = max(run["best_val_accuracy"] for run in summarized_runs)
    near_top_runs = [
        (idx, run) for idx, run in enumerate(summarized_runs)
        if max_val_acc - run["best_val_accuracy"] <= VAL_ACC_TIE_TOLERANCE
    ]
    best_run = min(
        near_top_runs,
        key=lambda item: (item[1]["param_count"], -item[1]["best_val_accuracy"], item[1]["best_val_loss"], item[0])
    )[1]

    selection_data = {
        "run_id": best_run["run_id"],
        "best_epoch": best_run["best_epoch"],
        "checkpoint_path": best_run["checkpoint_path"],
        "val_metrics": {
            "loss": best_run["best_val_loss"],
            "accuracy": best_run["best_val_accuracy"]
        },
        "criterion": "highest best_val_accuracy (within 0.001 tie tolerance on 6,000 val samples, prefer fewest parameters, then lowest best_val_loss)"
    }

    selection_json_path = final_dir / "selection.json"
    save_json(selection_json_path, selection_data)

    return {
        "results_path": str(results_csv_path.resolve()),
        "selection_path": str(selection_json_path.resolve()),
        "checkpoint_path": str(Path(best_run["checkpoint_path"]).resolve())
    }
