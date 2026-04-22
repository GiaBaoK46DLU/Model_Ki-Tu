from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def run_step(cmd: list[str]) -> None:
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="End-to-end pipeline for Vietnamese motorbike plate character OCR.")
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--char-map", type=Path, default=Path("config/char_map_vn30.txt"))
    parser.add_argument("--crop-output", type=Path, default=Path("char_cls_dataset"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--imgsz", type=int, default=96)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--model", type=str, default="yolov8n-cls.pt")
    parser.add_argument("--run-name", type=str, default="yolov8n_cls")
    parser.add_argument("--project", type=Path, default=Path("runs/char_cls"))
    parser.add_argument("--device", type=str, default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    py = sys.executable

    run_step(
        [
            py,
            "scripts/prepare_char_crops.py",
            "--dataset-root",
            str(args.dataset_root),
            "--output-root",
            str(args.crop_output),
            "--char-map",
            str(args.char_map),
        ]
    )

    train_cmd = [
        py,
        "scripts/train_char_classifier.py",
        "--data-dir",
        str(args.crop_output / "images"),
        "--model",
        args.model,
        "--epochs",
        str(args.epochs),
        "--imgsz",
        str(args.imgsz),
        "--batch",
        str(args.batch),
        "--project",
        str(args.project),
        "--name",
        args.run_name,
    ]
    if args.device:
        train_cmd.extend(["--device", args.device])

    run_step(train_cmd)

    best_weights = args.project.resolve() / args.run_name / "weights" / "best.pt"
    if not best_weights.exists():
        legacy = Path("runs/classify") / args.project / args.run_name / "weights" / "best.pt"
        if legacy.exists():
            best_weights = legacy
        else:
            raise FileNotFoundError(f"Cannot find trained weights at {best_weights} or {legacy}")
    run_step(
        [
            py,
            "scripts/evaluate_plate_recognition.py",
            "--weights",
            str(best_weights),
            "--dataset-root",
            str(args.dataset_root),
            "--split",
            "val",
            "--char-map",
            str(args.char_map),
            "--output-dir",
            "artifacts/eval",
            "--imgsz",
            str(args.imgsz),
        ]
    )

    print("Pipeline completed.")


if __name__ == "__main__":
    main()
