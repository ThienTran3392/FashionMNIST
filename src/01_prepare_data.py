"""Giai đoạn 1: Chuẩn bị dữ liệu FashionMNIST, kiểm tra phân bố và chia tập train/val/test.

Cách chạy:
    python src/01_prepare_data.py
    python src/01_prepare_data.py --seed 42 --batch-size 64
"""

import argparse
import sys
from pathlib import Path

# Cho phép import trực tiếp package src hoặc lab1
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lab1 import config
from src.lab1.data import prepare_data
from src.lab1.utils import load_json


def parse_args():
    parser = argparse.ArgumentParser(description="Giai đoạn 1: Chuẩn bị dữ liệu FashionMNIST.")
    parser.add_argument("--config", default=str(config.CONFIGS_DIR / "A.json"), help="Đường dẫn file config A.json.")
    parser.add_argument("--seed", type=int, default=config.SEED, help="Random seed.")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size cho loader kiểm tra.")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 60)
    print("GIAI ĐOẠN 1: TẢI & CHUẨN BỊ DỮ LIỆU FASHIONMNIST")
    print("=" * 60)

    cfg = {}
    if Path(args.config).is_file():
        cfg = load_json(args.config)
    cfg["seed"] = args.seed
    cfg["batch_size"] = args.batch_size

    results = prepare_data(cfg)
    print(f"-> Đã tạo/kiểm tra split indices: {results['split_indices']}")
    print(f"-> Thống kê dữ liệu: {results['data_summary']}")
    print(f"-> Phân bố 10 lớp: {results['class_distribution']}")
    print(f"-> Ảnh mẫu: {results['sample_images']}")
    print(f"-> Báo cáo data_report: {results['data_report']}")
    print("XONG GIAI ĐOẠN 1!")


if __name__ == "__main__":
    main()
