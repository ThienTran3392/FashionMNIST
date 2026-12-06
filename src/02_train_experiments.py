"""Giai đoạn 2: Huấn luyện, so sánh thực nghiệm các cấu hình và đánh giá trên tập test.

Script chạy theo từng giai đoạn (--stage):
    data     – đọc FashionMNIST, chia train/validation/test, lưu split indices và thống kê.
    baseline – huấn luyện mô hình Baseline MLP để đối chứng (không chạm vào tập test lúc tune).
    train    – huấn luyện mạng FashionCNN qua các cấu hình A, B, C, D (hoặc 1 run cụ thể).
               --smoke: chạy thử nghiệm ngắn để kiểm tra pipeline và tính năng toàn vẹn.
    select   – so sánh các cấu hình thực nghiệm và chọn checkpoint tốt nhất theo validation accuracy.
    evaluate – đánh giá mô hình tốt nhất trên tập TEST: tính accuracy, macro-F1, confusion matrix,
               kiểm định McNemar so sánh với Baseline.
    all      – tự động chạy toàn bộ quy trình từ chuẩn bị đến đánh giá cuối cùng.

Cách chạy:
    python src/02_train_experiments.py --stage data
    python src/02_train_experiments.py --stage baseline
    python src/02_train_experiments.py --stage train --smoke
    python src/02_train_experiments.py --stage train --runs A B C D
    python src/02_train_experiments.py --stage select
    python src/02_train_experiments.py --stage evaluate
    python src/02_train_experiments.py --stage all
"""

import argparse
import sys
import shutil
import hashlib
from pathlib import Path

# Cho phép import trực tiếp package src hoặc lab1
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.lab1 import config
from src.lab1.data import prepare_data, build_dataloaders
from src.lab1.model import FashionCNN
from src.lab1.train import fit
from src.lab1.baseline import run_baseline
from src.lab1.experiments import summarize_and_select
from src.lab1.final_evaluation import run_final_evaluation
from src.lab1.plots import plot_history, plot_multi_run_curves
from src.lab1.utils import (
    load_json,
    save_json,
    validate_config,
    resolve_device,
    set_seed,
    collect_environment,
    project_path,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Lab 1 FashionMNIST: Pipeline huấn luyện và đánh giá.")
    parser.add_argument(
        "--stage",
        choices=["data", "baseline", "train", "select", "evaluate", "all"],
        default="train",
        help="Giai đoạn thực thi (mặc định: train)",
    )
    parser.add_argument("--smoke", action="store_true", help="Chạy thử nghiệm nhanh (smoke test)")
    parser.add_argument("--runs", nargs="+", default=["A", "B", "C", "D"], help="Danh sách các run cần train (A, B, C, D)")
    parser.add_argument("--epochs", type=int, default=None, help="Ghi đè số epoch khi train")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Thiết bị tính toán")
    parser.add_argument("--output-root", default=str(config.OUTPUTS_DIR), help="Thư mục xuất kết quả")
    return parser.parse_args()


def stage_data(args):
    print("\n--- [STAGE: DATA] CHUẨN BỊ VÀ PHÂN CHIA TẬP DỮ LIỆU ---")
    cfg = load_json(config.CONFIGS_DIR / "A.json")
    results = prepare_data(cfg)
    print(f"Data ready: {results['split_indices']}")


def stage_baseline(args):
    print("\n--- [STAGE: BASELINE] HUẤN LUYỆN BASELINE MLP ---")
    cfg = load_json(config.CONFIGS_DIR / "A.json")
    epochs = 5 if not args.smoke else 1
    report = run_baseline(cfg, epochs=epochs, lr=0.001, device=args.device)
    print(f"Baseline Report lưu tại: {config.BASELINE_REPORT_PATH}")


def stage_train_single_run(run_id, args):
    cfg_path = config.CONFIGS_DIR / f"{run_id}.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Không tìm thấy config cho run {run_id}: {cfg_path}")

    cfg = validate_config(load_json(cfg_path))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    elif args.smoke:
        cfg["epochs"] = 1

    run_dir = Path(args.output_root) / "runs" / run_id
    if run_dir.exists():
        # Kiểm tra nếu đã train hoàn tất
        if (run_dir / "best_model.pth").is_file() and (run_dir / "history.csv").is_file():
            print(f"Run {run_id} đã có kết quả tại {run_dir}, bỏ qua train lại.")
            return run_dir
        shutil.rmtree(run_dir, ignore_errors=True)

    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    dev = resolve_device(args.device)

    train_loader, val_loader, _, class_names = build_dataloaders(cfg)
    model = FashionCNN(hidden_channels=cfg["hidden_channels"]).to(dev)

    effective_cfg = {**cfg, "resolved_device": str(dev), "class_names": list(class_names)}
    save_json(run_dir / "config.json", effective_cfg)

    metadata = collect_environment()
    metadata.update({
        "run_id": run_id,
        "seed": cfg["seed"],
        "device": str(dev),
        "status": "running"
    })
    save_json(run_dir / "metadata.json", metadata)

    print(f"\n>>> Huấn luyện Run {run_id} ({cfg['epochs']} epochs, lr={cfg['learning_rate']}, channels={cfg['hidden_channels']}) trên {dev}...")
    res = fit(model, train_loader, val_loader, effective_cfg, run_dir)
    print(f">>> Run {run_id} hoàn tất! Best Epoch: {res['best_epoch']}, Checkpoint: {res['best_checkpoint_path']}")

    # Vẽ đồ thị loss curves cho run
    try:
        plot_history(res["history_path"], run_dir / "loss_curves.png")
    except Exception as e:
        print(f"Lưu ý: Không vẽ được đồ thị run {run_id}: {e}")

    return run_dir


def stage_train(args):
    print("\n--- [STAGE: TRAIN] HUẤN LUYỆN CÁC THỰC NGHIỆM CNN ---")
    valid_dirs = []
    histories = {}
    for run_id in args.runs:
        run_dir = stage_train_single_run(run_id, args)
        valid_dirs.append(run_dir)
        history_file = run_dir / "history.csv"
        if history_file.is_file():
            import csv
            with open(history_file, "r", encoding="utf-8") as f:
                histories[run_id] = list(csv.DictReader(f))

    # Vẽ so sánh tổng hợp các run
    if len(histories) > 1:
        plot_multi_run_curves(histories, config.TRAINING_CURVES_PATH)
        print(f"Đồ thị so sánh các runs đã lưu tại: {config.TRAINING_CURVES_PATH}")


def stage_select(args):
    print("\n--- [STAGE: SELECT] CHỌN CHECKPOINT TỐT NHẤT ---")
    run_dirs = [Path(args.output_root) / "runs" / r for r in args.runs]
    for d in run_dirs:
        if not (d / "best_model.pth").is_file():
            raise FileNotFoundError(f"Run {d.name} chưa có best_model.pth. Cần train trước!")

    res = summarize_and_select(run_dirs, args.output_root)
    source_ckpt = Path(res["checkpoint_path"])
    config.FINAL_MODEL_DIR.mkdir(parents=True, exist_ok=True)

    dest_ckpt = config.FINAL_MODEL_PATH
    shutil.copy2(source_ckpt, dest_ckpt)

    # Lưu checksum và provenance
    hasher = hashlib.sha256()
    with open(dest_ckpt, "rb") as f:
        hasher.update(f.read())

    save_json(config.FINAL_MODEL_DIR / "selection_provenance.json", {
        "source_checkpoint": str(source_ckpt),
        "final_checkpoint": str(dest_ckpt),
        "sha256": hasher.hexdigest(),
        "candidate_runs": args.runs,
        "selection_info": load_json(res["selection_path"])
    })

    # Tạo train_report.json chuẩn E3_GROUP10
    sel = load_json(res["selection_path"])
    train_report = {
        "experiment_name": "FashionMNIST_CNN_Comparison",
        "candidate_runs": args.runs,
        "best_run_id": sel["run_id"],
        "best_epoch": sel["best_epoch"],
        "best_val_metrics": sel["val_metrics"],
        "criterion": sel.get("criterion"),
        "final_model_checkpoint": str(dest_ckpt),
        "sha256": hasher.hexdigest()
    }
    save_json(config.TRAIN_REPORT_PATH, train_report)
    print(f"Mô hình được chọn: Run {sel['run_id']} (Val Acc: {sel['val_metrics']['accuracy']:.4f})")
    print(f"Đã lưu tại: {dest_ckpt}")
    print(f"Báo cáo train_report: {config.TRAIN_REPORT_PATH}")


def stage_evaluate(args):
    print("\n--- [STAGE: EVALUATE] ĐÁNH GIÁ TRÊN TẬP TEST VÀ MCNEMAR ---")
    if not config.FINAL_MODEL_PATH.is_file():
        raise FileNotFoundError(f"Chưa có {config.FINAL_MODEL_PATH}. Chạy stage select trước!")

    report = run_final_evaluation(config.FINAL_MODEL_PATH, device=args.device)
    print(f"Báo cáo đánh giá đầy đủ lưu tại: {config.EVALUATION_REPORT_PATH}")
    print(f"Confusion matrix lưu tại: {config.CONFUSION_MATRIX_PATH}")


def main():
    args = parse_args()

    if args.stage == "data":
        stage_data(args)
    elif args.stage == "baseline":
        stage_baseline(args)
    elif args.stage == "train":
        stage_train(args)
    elif args.stage == "select":
        stage_select(args)
    elif args.stage == "evaluate":
        stage_evaluate(args)
    elif args.stage == "all":
        stage_data(args)
        stage_baseline(args)
        stage_train(args)
        stage_select(args)
        stage_evaluate(args)
        print("\n=== HOÀN TẤT TOÀN BỘ PIPELINE THỰC NGHIỆM! ===")


if __name__ == "__main__":
    main()
