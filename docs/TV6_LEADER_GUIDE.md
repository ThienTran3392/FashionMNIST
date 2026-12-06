# TV6 / Team Leader Guide — Operations & Integration Handbook

This guide is intended for Team Leader **Trần Ngọc Thiện (`072206002792`)** and Group 10 to enforce quality gates, validate interface contracts, and execute the full pipeline. *(Note: Testing & inference integration originally assigned to member #6 Phạm Quốc Việt - 0% were fully taken over and completed by the Team Leader and active members).*

---

## 1. Clean-Checkout Verification Sequence

After cloning or pulling updates from team members, run the following checks in order:

```bash
# Step 1: Verify required files, Python AST syntax, and member function signatures
python main.py --mode check

# Step 2: Run all 31 automated tests (Pytest + TV6 Contract Tests)
python -m pytest -v

# Step 3: Verify execution environment and hardware availability
python main.py --mode doctor

# Step 4: Prepare dataset and generate fixed split (seed 42)
python src/01_prepare_data.py

# Step 5: Run a 1-batch smoke test to verify end-to-end integration
python main.py --mode smoke --config configs/A.json --report outputs/smoke_report.json
```

---

## 2. Running the 4 Experimental Configurations (A/B/C/D)

Run each training configuration sequentially (or use `src/02_train_experiments.py --stage all`):

```bash
python main.py --mode train --config configs/A.json
python main.py --mode train --config configs/B.json
python main.py --mode train --config configs/C.json
python main.py --mode train --config configs/D.json
```

---

## 3. Model Selection, Test Evaluation & Inference Demo

```bash
# Summarize all 4 runs and persist the optimal model (Run A)
python src/02_train_experiments.py --stage select

# Evaluate the finalized model once on 10,000 Test images + McNemar test
python src/02_train_experiments.py --stage evaluate

# Run live inference on 10 samples for presentation
python src/03_predict_demo.py --num-samples 10 --output outputs/reports/demo_predictions.json
```
