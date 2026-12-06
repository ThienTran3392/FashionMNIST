# Section 6: Integration, Inference & Testing — Assigned: Phạm Quốc Việt (`086206001452` — **0%**) | Covered by Leader Trần Ngọc Thiện (`072206002792`)

> **Responsibility Note:** The inference module (`predict.py`, `03_predict_demo.py`) and contract test suite were originally assigned to member #6 **Phạm Quốc Việt (0%)**. As the member did not complete his tasks, **#1 Trần Ngọc Thiện** together with #2 and #4 completed 100% of this work to ensure end-to-end pipeline operation.

## 6.1 CLI Pipeline

```bash
python main.py --mode check
python main.py --mode doctor
python src/01_prepare_data.py
python main.py --mode smoke --config configs/A.json
python src/02_train_experiments.py --stage all
python src/03_predict_demo.py --num-samples 10
python -m pytest -v
```

## 6.2 Save–Load & Reload Verification

- **Checkpoint format:** Stores `model_state_dict`, `model_config` (`hidden_channels`), `preprocessing`, `class_names`, `run_id`, `epoch`, `val_metrics`.
- **Load model:** Uses `weights_only=True`, `strict=True`, and appropriate `map_location`.
- **Check reload:** Logits before and after reloading match within `torch.allclose(rtol=1e-5, atol=1e-6)` with 100% identical predicted labels.
- **Demo CLI:** Correctly predicts **10/10 samples (100.0%)**, saved at `outputs/reports/demo_predictions.json`.
