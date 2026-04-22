from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


@dataclass
class BoxItem:
    class_id: int
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def x_center(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def y_center(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def height(self) -> float:
        return self.y2 - self.y1 + 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate full-plate recognition from character classifier.")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--char-map", type=Path, default=Path("config/char_map_vn30.txt"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/eval"))
    parser.add_argument("--imgsz", type=int, default=96)
    parser.add_argument("--conf", type=float, default=0.0)
    parser.add_argument("--max-success-samples", type=int, default=24)
    return parser.parse_args()


def read_text_lines(path: Path) -> list[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_char_names(char_map_path: Path, num_classes: int) -> list[str]:
    names = read_text_lines(char_map_path)
    if len(names) == num_classes:
        return names
    return [f"class_{idx:02d}" for idx in range(num_classes)]


def imread_unicode(path: Path) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def imwrite_unicode(path: Path, image: np.ndarray) -> bool:
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(path.suffix if path.suffix else ".jpg", image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def yolo_to_xyxy(xc: float, yc: float, w: float, h: float, iw: int, ih: int) -> tuple[int, int, int, int]:
    x = xc * iw
    y = yc * ih
    bw = w * iw
    bh = h * ih
    x1 = max(0, int(round(x - bw / 2)))
    y1 = max(0, int(round(y - bh / 2)))
    x2 = min(iw - 1, int(round(x + bw / 2)))
    y2 = min(ih - 1, int(round(y + bh / 2)))
    return x1, y1, x2, y2


def read_boxes(label_file: Path, image_shape: tuple[int, int, int]) -> list[BoxItem]:
    ih, iw = image_shape[:2]
    boxes: list[BoxItem] = []
    for line in read_text_lines(label_file):
        parts = line.split()
        if len(parts) < 5:
            continue
        class_id = int(parts[0])
        xc, yc, w, h = map(float, parts[1:5])
        x1, y1, x2, y2 = yolo_to_xyxy(xc, yc, w, h, iw, ih)
        if x2 > x1 and y2 > y1:
            boxes.append(BoxItem(class_id=class_id, x1=x1, y1=y1, x2=x2, y2=y2))
    return boxes


def sort_plate_order_indices(boxes: list[BoxItem]) -> list[int]:
    if not boxes:
        return []

    y_centers = np.array([b.y_center for b in boxes], dtype=np.float32)
    mean_h = float(np.mean([b.height for b in boxes]))
    if float(np.max(y_centers) - np.min(y_centers)) < mean_h * 0.8:
        return sorted(range(len(boxes)), key=lambda i: boxes[i].x_center)

    threshold = float(np.median(y_centers))
    top = [i for i, b in enumerate(boxes) if b.y_center <= threshold]
    bottom = [i for i, b in enumerate(boxes) if b.y_center > threshold]

    if not top or not bottom:
        return sorted(range(len(boxes)), key=lambda i: (boxes[i].y_center, boxes[i].x_center))

    top = sorted(top, key=lambda i: boxes[i].x_center)
    bottom = sorted(bottom, key=lambda i: boxes[i].x_center)
    return top + bottom


def predict_char_id(model: YOLO, crop: np.ndarray, imgsz: int, conf: float) -> int:
    res = model.predict(source=crop, imgsz=imgsz, conf=conf, verbose=False)[0]
    return int(res.probs.top1)


def plot_per_class_accuracy(per_class: dict[int, dict[str, int]], names: list[str], out_file: Path) -> None:
    ids = list(range(len(names)))
    acc = []
    for cid in ids:
        correct = per_class[cid]["correct"]
        total = per_class[cid]["total"]
        acc.append((correct / total) if total else 0.0)

    plt.figure(figsize=(16, 6))
    plt.bar(ids, acc)
    plt.xticks(ids, names, rotation=90)
    plt.ylim(0, 1)
    plt.title("Per-Class Character Accuracy")
    plt.xlabel("Character Class")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    out_file.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_file, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    model = YOLO(str(args.weights))

    labels_dir = args.dataset_root / "labels" / args.split
    images_dir = args.dataset_root / "images" / args.split
    label_files = sorted(labels_dir.glob("*.txt"))

    # Infer class count from model metadata when available.
    if hasattr(model.model, "names") and model.model.names:
        inferred_classes = len(model.model.names)
    else:
        inferred_classes = 30
    char_names = load_char_names(args.char_map, inferred_classes)

    output_dir = args.output_dir
    success_dir = output_dir / "successful_samples"
    output_dir.mkdir(parents=True, exist_ok=True)

    plate_records = []
    char_total = 0
    char_correct = 0
    per_class: dict[int, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})

    saved_success = 0

    for label_file in tqdm(label_files, desc=f"Evaluating {args.split}"):
        stem = label_file.stem
        image_path = find_image(images_dir, stem)
        if image_path is None:
            continue

        image = imread_unicode(image_path)
        if image is None:
            continue

        boxes = read_boxes(label_file, image.shape)
        if not boxes:
            continue

        order = sort_plate_order_indices(boxes)

        gt_ids = [boxes[i].class_id for i in order]
        pred_ids: list[int] = []

        for i in order:
            b = boxes[i]
            crop = image[b.y1 : b.y2 + 1, b.x1 : b.x2 + 1]
            if crop.size == 0:
                pred_ids.append(-1)
                continue
            pred_id = predict_char_id(model, crop, args.imgsz, args.conf)
            pred_ids.append(pred_id)

        gt_chars = [char_names[i] if 0 <= i < len(char_names) else f"{i}" for i in gt_ids]
        pred_chars = [char_names[i] if 0 <= i < len(char_names) else f"{i}" for i in pred_ids]

        gt_plate = "".join(gt_chars)
        pred_plate = "".join(pred_chars)
        is_success = gt_plate == pred_plate

        for g, p in zip(gt_ids, pred_ids):
            char_total += 1
            per_class[g]["total"] += 1
            if g == p:
                char_correct += 1
                per_class[g]["correct"] += 1

        plate_records.append(
            {
                "image": str(image_path).replace("\\", "/"),
                "gt_plate": gt_plate,
                "pred_plate": pred_plate,
                "num_chars": len(gt_ids),
                "success": is_success,
            }
        )

        if is_success and saved_success < args.max_success_samples:
            vis = image.copy()
            for idx, i in enumerate(order):
                b = boxes[i]
                g = gt_chars[idx]
                p = pred_chars[idx]
                color = (60, 200, 60) if g == p else (40, 40, 220)
                cv2.rectangle(vis, (b.x1, b.y1), (b.x2, b.y2), color, 2)
                cv2.putText(
                    vis,
                    f"{p}/{g}",
                    (b.x1, max(0, b.y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )

            cv2.putText(
                vis,
                f"GT: {gt_plate} | Pred: {pred_plate}",
                (8, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (20, 220, 20),
                2,
                cv2.LINE_AA,
            )

            out_path = success_dir / f"{stem}_ok.jpg"
            if imwrite_unicode(out_path, vis):
                saved_success += 1

    plates_total = len(plate_records)
    plates_success = sum(1 for x in plate_records if x["success"])

    char_acc = (char_correct / char_total) if char_total else 0.0
    plate_acc = (plates_success / plates_total) if plates_total else 0.0

    df = pd.DataFrame(plate_records)
    df.to_csv(output_dir / "plate_predictions.csv", index=False, encoding="utf-8")

    per_class_rows = []
    for cid in range(len(char_names)):
        total = per_class[cid]["total"]
        correct = per_class[cid]["correct"]
        acc = (correct / total) if total else 0.0
        per_class_rows.append(
            {
                "class_id": cid,
                "class_name": char_names[cid],
                "correct": correct,
                "total": total,
                "accuracy": acc,
            }
        )
    pd.DataFrame(per_class_rows).to_csv(output_dir / "per_class_accuracy.csv", index=False, encoding="utf-8")

    plot_per_class_accuracy(per_class, char_names, output_dir / "plots" / "per_class_accuracy.png")

    report = {
        "split": args.split,
        "character_accuracy": char_acc,
        "plate_exact_match_accuracy": plate_acc,
        "num_characters": char_total,
        "num_plates": plates_total,
        "num_successful_plates": plates_success,
        "successful_samples_saved": saved_success,
        "weights": str(args.weights).replace("\\", "/"),
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
