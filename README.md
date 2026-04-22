# Huấn Luyện YOLOv8 Nhận Diện Ký Tự Biển Số Xe Máy Việt Nam

Pipeline này làm đúng theo mục tiêu của bạn:
1. Crop từng ký tự từ bbox trong ảnh biển số thành ô riêng biệt.
2. Huấn luyện YOLOv8 Classification để phân loại ký tự.
3. Đánh giá lại trên ảnh biển số đầy đủ bằng cách ghép chuỗi ký tự theo thứ tự.
4. Xuất biểu đồ học và ảnh những biển số nhận diện đúng.

## 1) Cài đặt

```powershell
pip install -r requirements.txt
```

## 2) Mapping class id -> ký tự

File mặc định: `config/char_map_vn30.txt` (30 dòng, tương ứng id 0..29).

Nếu dataset của bạn dùng mapping khác, hãy sửa file này cho đúng trước khi train.

## 3) Chạy toàn bộ pipeline (khuyên dùng)

```powershell
python scripts/run_pipeline.py --epochs 80 --imgsz 96 --batch 128
```

Bạn có thể chỉnh model:

```powershell
python scripts/run_pipeline.py --model yolov8s-cls.pt --epochs 100 --imgsz 96
```

## 4) Chạy từng bước riêng lẻ

### Bước A: Crop ký tự

```powershell
python scripts/prepare_char_crops.py --dataset-root dataset --output-root char_cls_dataset --char-map config/char_map_vn30.txt
```

Output chính:
- `char_cls_dataset/images/train/<class_name>/*.jpg`
- `char_cls_dataset/images/val/<class_name>/*.jpg`
- `char_cls_dataset/plots/class_distribution.png`
- `char_cls_dataset/class_distribution.csv`

### Bước B: Train YOLOv8 classification

```powershell
python scripts/train_char_classifier.py --data-dir char_cls_dataset/images --model yolov8n-cls.pt --epochs 80 --imgsz 96 --batch 128
```

Output chính (trong thư mục run):
- `runs/char_cls/yolov8n_cls/results.png`
- `runs/char_cls/yolov8n_cls/results.csv`
- `runs/char_cls/yolov8n_cls/confusion_matrix.png`
- `runs/char_cls/yolov8n_cls/train_curves_custom.png`
- `runs/char_cls/yolov8n_cls/weights/best.pt`

### Bước C: Đánh giá trên biển số đầy đủ + xuất ảnh nhận diện đúng

```powershell
python scripts/evaluate_plate_recognition.py --weights runs/char_cls/yolov8n_cls/weights/best.pt --dataset-root dataset --split val --char-map config/char_map_vn30.txt --output-dir artifacts/eval
```

Output chính:
- `artifacts/eval/summary.json`
- `artifacts/eval/plate_predictions.csv`
- `artifacts/eval/per_class_accuracy.csv`
- `artifacts/eval/plots/per_class_accuracy.png`
- `artifacts/eval/successful_samples/*.jpg`

## 5) Ý nghĩa kết quả

- `character_accuracy`: Độ chính xác ký tự theo từng bbox.
- `plate_exact_match_accuracy`: Tỷ lệ biển số mà toàn bộ chuỗi ký tự dự đoán đúng 100%.
- `successful_samples`: Ảnh biển số được nhận diện thành công, có vẽ bbox và ký tự dự đoán/ground-truth.

## Gợi ý tăng độ chính xác

1. Tăng epoch lên 100-150.
2. Dùng model lớn hơn (`yolov8s-cls.pt`, `yolov8m-cls.pt`) nếu có GPU.
3. Cân bằng dữ liệu cho các class hiếm.
4. Tăng chất lượng crop (padding hợp lý, lọc bbox quá nhỏ).
