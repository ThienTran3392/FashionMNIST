# AI Usage Declaration

Group 10 for Lab 1 FashionMNIST (Team Leader: **Trần Ngọc Thiện** – Student ID `072206002792`) used AI assistants to support the development and completion of this project. The group is committed to full transparency regarding the scope of AI usage, actual member contributions, and quality control procedures.

## 1. Tools & Execution Environment

- **AI Coding Assistant:** Assisted with suggesting modular project structure, checking syntax errors, drafting unit tests, and formatting technical documentation/HTML.
- **Execution Environment:** All dataset downloads, training of the 4 configurations A/B/C/D (10 epochs/run), evaluation on the 10,000 Test samples, and execution of the 31 unit tests were run directly on a local machine (Windows 11, Python 3.13, PyTorch 2.15).

## 2. Division of Work Between AI and Team Members (Actual Contributions)

| Task Area | AI Assistant Support | Team Member Implementation & Verification |
|---|---|---|
| **Project Architecture & Contracts** | Suggested modular structure, syntax fixes, and interface separation | **#1 Trần Ngọc Thiện (100%)** verified the `TEAM_CONTRACT.md` interfaces, `main.py`, `RULES.md` compliance, and pipeline design rationale. |
| **Data Engineering** | Suggested disjointness check helpers and sample plotting | **#2 Phạm Quốc Bảo (100%)** executed and verified the 54k/6k/10k split (`seed=42`), 10-class distribution, and `test_data.py`. |
| **CNN Model & Training Loop** | Assisted with `nn.Module` boilerplate and training loop scaffolding | **#4 Nguyễn Đức Bình (100%)** designed the 3-block Conv+BN+Dropout architecture, verified tensor shapes, and implemented checkpoint saving. |
| **Experiments A/B/C/D & Baseline** | Assisted with multi-run orchestration scripts and CSV logging | **#5 Lê Tuấn Hưng (`049206005277` · 100%)** ran `BaselineMLP` and configurations A/B/C/D, comparing validation results to select Run A. |
| **Test Evaluation & Plots** | Suggested confusion matrix plotting and McNemar test helpers | **#3 Trần Minh Khoa (100%)** ran the single-pass Test evaluation (92.60%), McNemar test ($\chi^2 = 339.75$), and `Shirt` vs `T-shirt` error analysis. |
| **Inference Demo & Unit Tests** | Generated edge-case test scaffolding and reviewed documentation | **#6 Phạm Quốc Việt (0%)** did not complete his assigned tasks; **#1, #2, #4** directly implemented, reviewed, and verified 31/31 tests PASS. |

## 3. Quality Control Process

1. **Step-by-step Sign-off:** Progress tracked in [docs/plan-progress-status.html](docs/plan-progress-status.html).
2. **Automated Testing:** Executed all 31 tests (`python -m pytest -v`) and AST contract checks (`python main.py --mode check`).
3. **Artifact-Grounded Metrics:** All tables, accuracy figures (`92.60%`), McNemar statistics (`339.75`), and confusion matrices were read directly from generated files in `outputs/reports/` and `outputs/runs/`. Every member understands and can explain the source code logic and empirical results of their assigned components.
