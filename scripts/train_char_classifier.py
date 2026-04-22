from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from ultralytics import YOLO


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv8 classification model for plate characters.")
    parser.add_argument("--data-dir", type=Path, default=Path("char_cls_dataset/images"))
    parser.add_argument("--model", type=str, default="yolov8n-cls.pt")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=96)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--project", type=Path, default=Path("runs/char_cls"))
    parser.add_argument("--name", type=str, default="yolov8n_cls")
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


def plot_train_curves(results_csv: Path, output_path: Path) -> None:
    if not results_csv.exists():
        return

    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    epoch_col = "epoch" if "epoch" in df.columns else None
    if epoch_col is None:
        return

    plt.figure(figsize=(12, 8))

    ax1 = plt.subplot(2, 1, 1)
    if "train/loss" in df.columns:
        ax1.plot(df[epoch_col], df["train/loss"], label="train/loss")
    if "val/loss" in df.columns:
        ax1.plot(df[epoch_col], df["val/loss"], label="val/loss")
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2 = plt.subplot(2, 1, 2)
    if "metrics/accuracy_top1" in df.columns:
        ax2.plot(df[epoch_col], df["metrics/accuracy_top1"], label="Top-1")
    if "metrics/accuracy_top5" in df.columns:
        ax2.plot(df[epoch_col], df["metrics/accuracy_top5"], label="Top-5")
    ax2.set_title("Accuracy Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(alpha=0.3)
    ax2.legend()

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    model = YOLO(args.model)

    train_kwargs = dict(
        data=str(args.data_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str(args.project.resolve()),
        name=args.name,
        workers=args.workers,
    )
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    run_dir = Path(results.save_dir)

    model.val(data=str(args.data_dir), split="val")

    results_csv = run_dir / "results.csv"
    custom_plot_path = run_dir / "train_curves_custom.png"
    plot_train_curves(results_csv, custom_plot_path)

    print(f"Training run saved to: {run_dir}")
    print(f"Custom curve: {custom_plot_path}")


if __name__ == "__main__":
    main()
