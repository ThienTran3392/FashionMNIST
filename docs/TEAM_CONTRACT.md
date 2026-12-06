# CODE INTEGRATION CONTRACT — FashionMNIST CNN

## 1. Shared Data Conventions

- **Dataset:** FashionMNIST: 60,000 original training images, 10,000 test images; original training set split into **54,000 train / 6,000 validation** using `seed = 42`.
- **Tensor:** Float32 images `[B, 1, 28, 28]` scaled to `[0.0, 1.0]` via `ToTensor()`; int64 labels `[B]` with values `0–9`.
- **Model Output:** `FashionCNN` returns raw logits `[B, 10]`; **do not** apply Softmax before `CrossEntropyLoss`.

## 2. Function Interface Contracts

| Responsible Member | Function / Class | Standard Return Value | Consumer |
|---|---|---|---|
| **#2 Bảo** (`038206013299`) | `prepare_data(config)` | `dict` of output paths (`split_indices`, `data_report`) | #1, #4, #5 |
| **#2 Bảo** (`038206013299`) | `build_dataloaders(config)` | `train_loader, val_loader, test_loader, class_names` | #4 (train), #5 (runs), #3 (test) |
| **#4 Bình** (`035206000039`) | `FashionCNN(hidden_channels)`, `forward(images)` | logits `[B, 10]` | #4 (fit), #5 (runs A–D), #3 (eval) |
| **#4 Bình** (`035206000039`) | `train_one_epoch(model, loader, loss_fn, optimizer, device)` | `dict` `{loss, accuracy}` | #4 (`fit`), #1 (`smoke`) |
| **#4 Bình** (`035206000039`) | `fit(model, train_loader, val_loader, config, run_dir)` | `dict` `{history_path, best_checkpoint_path, best_epoch}` | #5 (`02_train_experiments`) |
| **#5 Lê Tuấn Hưng** (`049206005277`) | `run_baseline(config)` / `summarize_and_select(run_dirs, output_root)` | `dict` `{results_path, selection_path, checkpoint_path}` | #3 (Test eval), #1 (report) |
| **#3 Khoa** (`052206011144`) | `evaluate(model, loader, loss_fn, device)` | `dict` `{loss, accuracy}` | #4 (val), #3 (test) |
| **#3 Khoa** (`052206011144`) | `collect_predictions(model, loader, device)` | `dict` `{true_labels, predicted_labels, indices}` | #3 (McNemar, confusion) |
| **#3 Khoa** (`052206011144`) | `evaluate_final(checkpoint_path, device)` / `run_final_evaluation(...)` | `dict` test report, McNemar, errors | #1 (Slides & `REPORT.md`) |
| **#3 Khoa** (`052206011144`) | `plot_history(...)`, `plot_confusion_matrix(...)`, `plot_predictions(...)` | `str` PNG file path | #1 (Slides & Notebook) |
| **#6 Việt** (`086206001452` — **0%**) *(Thiện #1 covered)* | `load_model(checkpoint_path, device)`, `predict_batch(...)`, `check_reload(...)` | `model` (eval mode), `metadata dict`, `top3 probs` | #3 (Test eval), #1 (CLI Demo & QA) |

## 3. Standard Checkpoint Schema

```python
checkpoint = {
    "model_state_dict": model.state_dict(),
    "model_config": {"model_name": "cnn", "hidden_channels": config["hidden_channels"]},
    "preprocessing": {"transform": "to_tensor", "data_root": config["data_root"]},
    "class_names": config["class_names"],
    "run_id": config["run_id"],
    "epoch": epoch,
    "val_metrics": {"loss": float(val_loss), "accuracy": float(val_accuracy)}
}
```

## 4. Fixed Experiment Configurations

| Run | Channels | Learning rate | Epochs | Research Question |
|---|---|---:|---:|---|
| **A** | `[32, 64, 128]` | `0.001` | 10 | Standard baseline configuration (Baseline CNN) |
| **B** | `[32, 64, 128]` | `0.0001` | 10 | 10× smaller learning rate |
| **C** | `[32, 64, 128]` | `0.01` | 10 | 10× larger learning rate |
| **D** | `[64, 128, 256]` | `0.001` | 10 | Doubled channel width (3,584,650 params) |
