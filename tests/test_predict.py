"""Unit test cho nạp model và dự đoán."""

import pytest
import torch
import tempfile
from pathlib import Path
from src.lab1.predict import load_model, predict_batch, predict_single_image, check_reload
from tests.helpers import create_dummy_checkpoint, create_dummy_model


def test_predict_batch_output_types_and_shapes():
    model = create_dummy_model()
    images = torch.randn(5, 1, 28, 28)
    res = predict_batch(model, images, "cpu")

    assert res["logits"].shape == (5, 10)
    assert res["labels"].shape == (5,)
    assert res["labels"].dtype == torch.int64


def test_predict_single_image_top3():
    model = create_dummy_model()
    image = torch.randn(1, 28, 28)
    res = predict_single_image(model, image, "cpu")

    assert "predicted_class_id" in res
    assert "confidence" in res
    assert len(res["top3_predictions"]) == 3
    assert len(res["all_probabilities"]) == 10
    assert abs(sum(res["all_probabilities"]) - 1.0) < 1e-3


def test_check_reload_consistency():
    with tempfile.TemporaryDirectory() as tmp_dir:
        ckpt_path = Path(tmp_dir) / "test.pth"
        create_dummy_checkpoint(ckpt_path)

        model, _ = load_model(ckpt_path, "cpu")
        images = torch.randn(4, 1, 28, 28)
        out_json = Path(tmp_dir) / "reload.json"

        reload_res = check_reload(model, images, ckpt_path, "cpu", out_json)
        assert reload_res["passed"] is True
        assert reload_res["logits_match"] is True
        assert reload_res["labels_match"] is True
