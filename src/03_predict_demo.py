"""Giai đoạn 3: Dự đoán nhãn trang phục cho các ảnh mới bằng mô hình FashionCNN tốt nhất.

Cách chạy:
    python src/03_predict_demo.py                                     # Chạy 10 mẫu test ngẫu nhiên
    python src/03_predict_demo.py --num-samples 5                     # Chạy 5 mẫu
    python src/03_predict_demo.py --output outputs/reports/demo_predictions.json
    python src/03_predict_demo.py --interactive                       # Nhập chỉ số ảnh để kiểm tra chi tiết
"""

import argparse
import sys
from pathlib import Path
import torch
from torchvision import datasets, transforms

# Cho phép import trực tiếp package src hoặc lab1
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lab1 import config
from src.lab1.predict import load_model, predict_single_image
from src.lab1.utils import save_json, resolve_device


def parse_args():
    parser = argparse.ArgumentParser(description="Dự đoán nhãn trang phục FashionMNIST bằng mô hình FashionCNN.")
    parser.add_argument("--model-path", default=str(config.FINAL_MODEL_PATH), help="Đường dẫn file checkpoint best_model.pth.")
    parser.add_argument("--num-samples", type=int, default=10, help="Số lượng mẫu test cần dự đoán.")
    parser.add_argument("--interactive", action="store_true", help="Chế độ tương tác nhập chỉ số ảnh.")
    parser.add_argument("--device", default="auto", help="cpu, cuda hoặc auto.")
    parser.add_argument("--output", default=str(config.DEMO_PREDICTIONS_PATH), help="Đường dẫn lưu file JSON kết quả.")
    return parser.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model_path)
    if not model_path.is_file():
        # Fallback thử tìm trong runs nếu chưa có final
        candidate = config.OUTPUTS_DIR / "runs" / "A" / "best_model.pth"
        if candidate.is_file():
            model_path = candidate
        else:
            print(f"Lỗi: Không tìm thấy model tại {model_path}. Hãy chạy huấn luyện trước!")
            sys.exit(1)

    dev = resolve_device(args.device)
    model, metadata = load_model(model_path, dev)
    print(f"-> Đã nạp thành công mô hình FashionCNN từ: {model_path}")
    print(f"   (Run ID: {metadata.get('run_id')}, Epoch: {metadata.get('epoch')}, Best Val Acc: {metadata.get('val_metrics', {}).get('accuracy', 'N/A')})\n")

    # Tải dataset test (chỉ tải khi chưa có raw files cục bộ)
    raw_exists = (config.RAW_DATA_DIR / "t10k-images-idx3-ubyte").is_file()
    test_dataset = datasets.FashionMNIST(
        root=str(config.DATA_DIR),
        train=False,
        download=not raw_exists,
        transform=transforms.ToTensor()
    )

    results = []

    if args.interactive:
        print("=== CHẾ ĐỘ TƯƠNG TÁC DỰ ĐOÁN ===")
        print("Nhập chỉ số mẫu test từ 0 đến 9999 (hoặc gõ 'q' để thoát):")
        while True:
            try:
                line = input("Chỉ số ảnh: ").strip()
                if line.lower() in ("q", "quit", "exit"):
                    break
                idx = int(line)
                if not (0 <= idx < len(test_dataset)):
                    print(f"Vui lòng nhập trong khoảng 0 đến {len(test_dataset) - 1}.")
                    continue

                img, true_label = test_dataset[idx]
                pred = predict_single_image(model, img, dev)
                is_correct = (pred["predicted_class_id"] == true_label)
                status_str = "[CHÍNH XÁC]" if is_correct else "[SAI LỆCH]"

                print("-" * 50)
                print(f"Mẫu #{idx}: {status_str}")
                print(f"  Thực tế: {true_label} - {config.CLASS_NAMES_VI[true_label]} ({config.CLASS_NAMES[true_label]})")
                print(f"  Dự đoán: {pred['predicted_class_id']} - {pred['predicted_class_name_vi']} (Độ tin cậy: {pred['confidence'] * 100:.2f}%)")
                print("  Top 3 khả năng cao nhất:")
                for rank, item in enumerate(pred["top3_predictions"], 1):
                    print(f"    {rank}. {item['class_name_vi']}: {item['probability'] * 100:.2f}%")
                print("-" * 50)
            except ValueError:
                print("Đầu vào không hợp lệ.")
            except (KeyboardInterrupt, EOFError):
                break
        return

    # Chế độ batch mẫu mặc định
    print("=" * 85)
    print(f"{'ID':<6}{'Thực tế (True Label)':<26}{'Dự đoán (Predicted)':<26}{'Tin cậy':<10}{'Kết quả':<10}")
    print("=" * 85)

    num_samples = min(args.num_samples, len(test_dataset))
    correct_count = 0

    for i in range(num_samples):
        img, true_label = test_dataset[i]
        pred = predict_single_image(model, img, dev)
        is_correct = (pred["predicted_class_id"] == true_label)
        if is_correct:
            correct_count += 1

        true_str = f"{true_label}: {config.CLASS_NAMES[true_label]}"
        pred_str = f"{pred['predicted_class_id']}: {pred['predicted_class_name']}"
        conf_str = f"{pred['confidence'] * 100:.1f}%"
        status_str = "✓ ĐÚNG" if is_correct else "✗ SAI"

        print(f"#{i:<5}{true_str:<26}{pred_str:<26}{conf_str:<10}{status_str:<10}")

        results.append({
            "sample_index": i,
            "true_label": true_label,
            "true_class_name": config.CLASS_NAMES[true_label],
            "true_class_name_vi": config.CLASS_NAMES_VI[true_label],
            "predicted_label": pred["predicted_class_id"],
            "predicted_class_name": pred["predicted_class_name"],
            "predicted_class_name_vi": pred["predicted_class_name_vi"],
            "confidence": pred["confidence"],
            "is_correct": is_correct,
            "top3": pred["top3_predictions"]
        })

    print("=" * 85)
    print(f"Tổng kết dự đoán demo: {correct_count}/{num_samples} mẫu chính xác ({correct_count / num_samples * 100:.1f}%)\n")

    if args.output:
        save_json(args.output, {
            "model_path": str(model_path),
            "num_samples": num_samples,
            "accuracy": round(correct_count / num_samples, 4),
            "predictions": results
        })
        print(f"-> Đã lưu chi tiết dự đoán ra: {args.output}")


if __name__ == "__main__":
    main()
