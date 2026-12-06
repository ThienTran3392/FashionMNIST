"""Lưu, nạp checkpoint, kiểm tra reload và dự đoán ảnh mới."""

from pathlib import Path
import torch
import torch.nn.functional as F

from src.lab1.utils import project_path, save_json
from src.lab1.model import FashionCNN
from src.lab1.config import CLASS_NAMES, CLASS_NAMES_VI


def validate_checkpoint_metadata(checkpoint):
    """Kiểm schema checkpoint."""
    import math
    from collections.abc import Mapping
    required = {"model_state_dict", "model_config", "preprocessing", "class_names", "run_id", "epoch", "val_metrics"}
    if not isinstance(checkpoint, dict) or required - checkpoint.keys():
        raise ValueError("Checkpoint thiếu khóa")
    if not isinstance(checkpoint["model_state_dict"], Mapping) or not checkpoint["model_state_dict"]:
        raise ValueError("model_state_dict phải là mapping có trọng số")
    cfg = checkpoint["model_config"]
    if not isinstance(cfg, dict) or cfg.get("model_name") != "cnn":
        raise ValueError("model_config phải có model_name='cnn'")
    hc = cfg.get("hidden_channels")
    if not isinstance(hc, list) or len(hc) != 3 or any(type(x) is not int or x <= 0 for x in hc):
        raise ValueError("model_config phải có hidden_channels [c1, c2, c3]")
    preprocessing = checkpoint["preprocessing"]
    if not isinstance(preprocessing, dict) or preprocessing.get("transform") != "to_tensor":
        raise ValueError("Checkpoint chưa có transform to_tensor")
    if not isinstance(preprocessing.get("data_root"), str) or not preprocessing["data_root"]:
        raise ValueError("preprocessing thiếu data_root")
    names = checkpoint["class_names"]
    if not isinstance(names, list) or len(names) != 10 or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != 10:
        raise ValueError("Checkpoint cần 10 tên lớp phân biệt")
    if not isinstance(checkpoint["run_id"], str) or not checkpoint["run_id"]:
        raise ValueError("Checkpoint thiếu run_id")
    if type(checkpoint["epoch"]) is not int or checkpoint["epoch"] < 1:
        raise ValueError("Epoch phải là số nguyên từ 1")
    metrics = checkpoint["val_metrics"]
    if not isinstance(metrics, dict):
        raise ValueError("val_metrics phải là dict")
    for key in ("loss", "accuracy"):
        value = metrics.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"val_metrics.{key} phải hữu hạn, không âm")
    if metrics["accuracy"] > 1:
        raise ValueError("Accuracy trong checkpoint phải ở thang 0–1")
    return checkpoint


def load_model(checkpoint_path, device):
    """Nạp model từ checkpoint; trả model (eval mode) và metadata."""
    path = project_path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Chưa có checkpoint: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    validate_checkpoint_metadata(checkpoint)
    model_config = checkpoint["model_config"]
    model = FashionCNN(hidden_channels=model_config["hidden_channels"]).to(device)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()
    metadata = {k: v for k, v in checkpoint.items() if k != "model_state_dict"}
    return model, metadata


def predict_batch(model, images, device):
    """Dự đoán một batch ảnh; trả logits và nhãn."""
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or tuple(images.shape[1:]) != (1, 28, 28) or images.shape[0] == 0:
        raise ValueError("Ảnh cần tensor không rỗng [B,1,28,28]")
    if images.dtype != torch.float32 or not torch.isfinite(images).all():
        raise ValueError("Ảnh phải float32 và hữu hạn")
    model.eval()
    with torch.no_grad():
        logits = model(images.to(device))
        if tuple(logits.shape) != (images.shape[0], 10) or not torch.isfinite(logits).all():
            raise ValueError("Model cần trả logits hữu hạn [B,10]")
        return {"logits": logits.cpu(), "labels": logits.argmax(dim=1).cpu()}


def predict_single_image(model, image_tensor, device):
    """Dự đoán cho một ảnh duy nhất [1, 28, 28] hoặc [28, 28], trả nhãn và phân bố xác suất."""
    if image_tensor.ndim == 2:
        image_tensor = image_tensor.unsqueeze(0).unsqueeze(0)
    elif image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)

    res = predict_batch(model, image_tensor, device)
    logits = res["logits"][0]
    probs = F.softmax(logits, dim=0).tolist()
    pred_class = int(res["labels"][0])

    top3_indices = torch.topk(logits, 3).indices.tolist()
    top3 = [
        {
            "class_id": idx,
            "class_name": CLASS_NAMES[idx],
            "class_name_vi": CLASS_NAMES_VI[idx],
            "probability": round(float(probs[idx]), 4)
        }
        for idx in top3_indices
    ]

    return {
        "predicted_class_id": pred_class,
        "predicted_class_name": CLASS_NAMES[pred_class],
        "predicted_class_name_vi": CLASS_NAMES_VI[pred_class],
        "confidence": round(float(probs[pred_class]), 4),
        "top3_predictions": top3,
        "all_probabilities": [round(float(p), 4) for p in probs]
    }


def check_reload(model, images, checkpoint_path, device, output_path):
    """So model hiện tại với checkpoint đã lưu; ghi kết quả JSON."""
    before = predict_batch(model, images, device)
    loaded, metadata = load_model(checkpoint_path, device)
    after = predict_batch(loaded, images, device)
    logits_match = torch.allclose(before["logits"], after["logits"], rtol=1e-5, atol=1e-6)
    labels_match = torch.equal(before["labels"], after["labels"])
    result = {
        "logits_match": bool(logits_match),
        "labels_match": bool(labels_match),
        "rtol": 1e-5, "atol": 1e-6,
        "num_samples": int(images.shape[0]),
        "run_id": metadata["run_id"],
        "epoch": metadata["epoch"],
        "checkpoint_path": str(project_path(checkpoint_path)),
        "passed": bool(logits_match and labels_match)
    }
    save_json(output_path, result)
    if not result["passed"]:
        raise ValueError("Reload check thất bại")
    return result
