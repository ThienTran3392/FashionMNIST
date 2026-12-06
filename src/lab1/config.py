"""Cấu hình dùng chung cho toàn bộ Lab 1 FashionMNIST.

Mọi đường dẫn đều tính từ thư mục gốc của project (LAB1_FashionMNIST-Git/),
nên chạy script từ thư mục nào hay chạy trong notebook cũng ghi ra cùng một chỗ.
"""

from pathlib import Path

# src/lab1/config.py -> parents[0] = src/lab1, parents[1] = src, parents[2] = LAB1_FashionMNIST-Git
PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "FashionMNIST" / "raw"
SPLITS_DIR = DATA_DIR / "splits"

CONFIGS_DIR = PROJECT_ROOT / "configs"
DOCS_DIR = PROJECT_ROOT / "docs"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
TESTS_DIR = PROJECT_ROOT / "tests"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CHECKPOINTS_DIR = OUTPUTS_DIR / "checkpoints"
FINAL_MODEL_DIR = OUTPUTS_DIR / "final_model"
REPORTS_DIR = OUTPUTS_DIR / "reports"
RUNS_DIR = OUTPUTS_DIR / "runs"

SPLIT_INDICES_PATH = OUTPUTS_DIR / "split_indices.json"
DATA_SUMMARY_PATH = OUTPUTS_DIR / "data_summary.json"
CLASS_DISTRIBUTION_PATH = OUTPUTS_DIR / "class_distribution.csv"

# Báo cáo đầu ra
DATA_REPORT_PATH = REPORTS_DIR / "data_report.json"
BASELINE_REPORT_PATH = REPORTS_DIR / "baseline_report.json"
TRAIN_REPORT_PATH = REPORTS_DIR / "train_report.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "evaluation_report.json"
DEMO_PREDICTIONS_PATH = REPORTS_DIR / "demo_predictions.json"
TEST_PREDICTIONS_PATH = REPORTS_DIR / "test_predictions.csv"
TRAINING_CURVES_PATH = REPORTS_DIR / "training_curves.png"
CONFUSION_MATRIX_PATH = REPORTS_DIR / "confusion_matrices.png"
SAMPLE_IMAGES_PATH = REPORTS_DIR / "sample_images.png"
SMOKE_REPORT_PATH = REPORTS_DIR / "smoke_report.json"
TRAIN_CONSOLE_LOG = REPORTS_DIR / "train_console.log"
EVALUATE_CONSOLE_LOG = REPORTS_DIR / "evaluate_console.log"

FINAL_MODEL_PATH = FINAL_MODEL_DIR / "best_model.pth"
FINAL_CONFIG_PATH = FINAL_MODEL_DIR / "config.json"
FINAL_METADATA_PATH = FINAL_MODEL_DIR / "metadata.json"

# Cài đặt cố định của bài toán
SEED = 42
NUM_CLASSES = 10
INPUT_CHANNELS = 1
IMAGE_SIZE = 28

CLASS_NAMES = [
    "T-shirt/top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Ankle boot",
]

# Tên tiếng Việt của các lớp (hỗ trợ hiển thị UI/HTML)
CLASS_NAMES_VI = [
    "Áo thun (T-shirt/top)",
    "Quần dài (Trouser)",
    "Áo len chui đầu (Pullover)",
    "Váy liền thân (Dress)",
    "Áo khoác dạ (Coat)",
    "Dép quai hậu (Sandal)",
    "Áo sơ mi (Shirt)",
    "Giày thể thao (Sneaker)",
    "Túi xách (Bag)",
    "Ủng thấp cổ (Ankle boot)",
]

# Danh sách 4 cấu hình thực nghiệm A, B, C, D
EXPERIMENT_RUNS = ["A", "B", "C", "D"]
