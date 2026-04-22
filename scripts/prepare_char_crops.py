from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path
from typing import Iterable

import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Crop character boxes from YOLO detection labels into classification dataset."
    )
    parser.add_argument("--dataset-root", type=Path, default=Path("dataset"))
    parser.add_argument("--output-root", type=Path, default=Path("char_cls_dataset"))
    parser.add_argument("--char-map", type=Path, default=Path("config/char_map_vn30.txt"))
    parser.add_argument("--padding", type=float, default=0.05, help="Relative bbox padding")
    parser.add_argument("--min-size", type=int, default=10, help="Minimum crop width/height in pixels")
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
    ext = path.suffix if path.suffix else ".jpg"
    ok, encoded = cv2.imencode(ext, image)
    if not ok:
        return False
    encoded.tofile(str(path))
    return True


def yolo_to_xyxy(
    x_center: float,
    y_center: float,
    width: float,
    height: float,
    image_width: int,
    image_height: int,
    padding: float,
) -> tuple[int, int, int, int]:
    w = width * image_width
    h = height * image_height
    x = x_center * image_width
    y = y_center * image_height

    w *= 1.0 + padding
    h *= 1.0 + padding

    x1 = max(0, int(round(x - w / 2)))
    y1 = max(0, int(round(y - h / 2)))
    x2 = min(image_width - 1, int(round(x + w / 2)))
    y2 = min(image_height - 1, int(round(y + h / 2)))
    return x1, y1, x2, y2


def find_image(images_dir: Path, stem: str) -> Path | None:
    for ext in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    return None


def iter_label_files(labels_dir: Path) -> Iterable[Path]:
    return sorted(labels_dir.glob("*.txt"))


def collect_class_ids(dataset_root: Path, splits: list[str]) -> list[int]:
    class_ids: list[int] = []
    for split in splits:
        for label_file in iter_label_files(dataset_root / "labels" / split):
            for line in read_text_lines(label_file):
                parts = line.split()
                if len(parts) < 5:
                    continue
                class_ids.append(int(parts[0]))
    return sorted(set(class_ids))


def save_distribution_plot(counter: Counter[int], char_names: list[str], output_path: Path) -> None:
    x = list(range(len(char_names)))
    y = [counter.get(i, 0) for i in x]

    plt.figure(figsize=(16, 6))
    plt.bar(x, y)
    plt.xticks(x, char_names, rotation=90)
    plt.title("Character Distribution In Cropped Dataset")
    plt.xlabel("Character Class")
    plt.ylabel("Count")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=180)
    plt.close()


def main() -> None:
    args = parse_args()
    dataset_root: Path = args.dataset_root
    output_root: Path = args.output_root
    splits = ["train", "val"]

    unique_class_ids = collect_class_ids(dataset_root, splits)
    if not unique_class_ids:
        raise RuntimeError("No class ids found in dataset labels.")

    num_classes = max(unique_class_ids) + 1
    char_names = load_char_names(args.char_map, num_classes)

    image_output_root = output_root / "images"
    metadata_path = output_root / "metadata.csv"
    output_root.mkdir(parents=True, exist_ok=True)

    total_counter: Counter[int] = Counter()

    with metadata_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "split",
                "source_image",
                "label_file",
                "index_in_label",
                "class_id",
                "class_name",
                "crop_path",
                "x1",
                "y1",
                "x2",
                "y2",
            ]
        )

        for split in splits:
            labels_dir = dataset_root / "labels" / split
            images_dir = dataset_root / "images" / split
            split_files = list(iter_label_files(labels_dir))

            for label_file in tqdm(split_files, desc=f"Cropping {split}"):
                stem = label_file.stem
                image_path = find_image(images_dir, stem)
                if image_path is None:
                    continue

                image = imread_unicode(image_path)
                if image is None:
                    continue

                img_h, img_w = image.shape[:2]
                lines = read_text_lines(label_file)

                for idx, line in enumerate(lines):
                    parts = line.split()
                    if len(parts) < 5:
                        continue

                    class_id = int(parts[0])
                    x_center, y_center, width, height = map(float, parts[1:5])
                    x1, y1, x2, y2 = yolo_to_xyxy(
                        x_center, y_center, width, height, img_w, img_h, args.padding
                    )

                    if x2 <= x1 or y2 <= y1:
                        continue

                    crop = image[y1 : y2 + 1, x1 : x2 + 1]
                    h, w = crop.shape[:2]
                    if h < args.min_size or w < args.min_size:
                        continue

                    class_name = char_names[class_id] if class_id < len(char_names) else f"class_{class_id:02d}"
                    crop_rel = Path(split) / class_name / f"{stem}_{idx:02d}.jpg"
                    crop_abs = image_output_root / crop_rel
                    if not imwrite_unicode(crop_abs, crop):
                        continue

                    writer.writerow(
                        [
                            split,
                            str(image_path).replace("\\", "/"),
                            str(label_file).replace("\\", "/"),
                            idx,
                            class_id,
                            class_name,
                            str(crop_abs).replace("\\", "/"),
                            x1,
                            y1,
                            x2,
                            y2,
                        ]
                    )
                    total_counter[class_id] += 1

    (output_root / "class_names.txt").write_text("\n".join(char_names) + "\n", encoding="utf-8")

    distribution_csv = output_root / "class_distribution.csv"
    with distribution_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["class_id", "class_name", "count"])
        for class_id, class_name in enumerate(char_names):
            writer.writerow([class_id, class_name, total_counter.get(class_id, 0)])

    save_distribution_plot(total_counter, char_names, output_root / "plots" / "class_distribution.png")

    print(f"Done. Cropped dataset: {image_output_root}")
    print(f"Metadata: {metadata_path}")


if __name__ == "__main__":
    main()
