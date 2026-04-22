# BÁO CÁO HỆ THỐNG YOLOv8 OCR KÝ TỰ BIỂN SỐ XE MÁY VIỆT NAM

## 1. Mục tiêu hệ thống

Hệ thống được xây dựng để nhận diện từng ký tự trên biển số xe máy Việt Nam theo quy trình 3 giai đoạn:

1. Tách (crop) ký tự từ ảnh biển số gốc dựa trên nhãn YOLO detection.
2. Huấn luyện mô hình YOLOv8 Classification để phân loại ký tự.
3. Đánh giá lại ở mức biển số hoàn chỉnh bằng cách ghép chuỗi ký tự theo đúng thứ tự đọc.

---

## 2. Danh sách đầy đủ các file Python đã sử dụng

| STT | File | Vai trò chính |
|---|---|---|
| 1 | scripts/prepare_char_crops.py | Chuyển dữ liệu detection sang classification bằng cách crop ký tự |
| 2 | scripts/train_char_classifier.py | Huấn luyện YOLOv8 classifier và tạo biểu đồ học |
| 3 | scripts/evaluate_plate_recognition.py | Đánh giá ký tự + đánh giá chuỗi biển số hoàn chỉnh |
| 4 | scripts/run_pipeline.py | Điều phối toàn bộ pipeline từ chuẩn bị dữ liệu đến đánh giá |

---

## 3. Phân tích chi tiết từng file

## 3.1 scripts/prepare_char_crops.py

### Chức năng

File này đọc toàn bộ nhãn YOLO trong dataset gốc (train/val), sau đó crop từng bbox ký tự thành ảnh riêng để tạo bộ dữ liệu cho bài toán phân loại ảnh.

### Luồng xử lý chính

1. Đọc tham số dòng lệnh: đường dẫn dataset, output, mapping ký tự, padding, min-size.
2. Quét class id có trong nhãn để xác định số lớp thực tế.
3. Nạp mapping class id -> ký tự từ file char map.
4. Duyệt từng file nhãn, tìm ảnh tương ứng, chuyển tọa độ YOLO sang pixel.
5. Crop từng ký tự, lọc ảnh quá nhỏ, lưu vào cấu trúc:

```text
char_cls_dataset/images/train/<class_name>/*.jpg
char_cls_dataset/images/val/<class_name>/*.jpg
```

6. Ghi metadata CSV + thống kê phân bố lớp + biểu đồ phân bố lớp.

### Đoạn mã quan trọng

#### a) Hàm chuyển tọa độ YOLO sang pixel

```python
def yolo_to_xyxy(x_center, y_center, width, height, image_width, image_height, padding):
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
```

Ý nghĩa:
- Từ tọa độ chuẩn hóa YOLO (0..1) chuyển sang ảnh gốc theo pixel.
- Có thêm padding để crop rộng hơn một chút, tránh cắt mất nét biên ký tự.

#### b) Xử lý đường dẫn Unicode an toàn trên Windows

```python
def imread_unicode(path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)

def imwrite_unicode(path, image):
    ok, encoded = cv2.imencode(ext, image)
    encoded.tofile(str(path))
```

Ý nghĩa:
- Tránh lỗi khi thư mục có tiếng Việt hoặc ký tự đặc biệt (ví dụ tên thư mục dự án của bạn).

#### c) Lọc ảnh crop quá nhỏ

```python
if h < args.min_size or w < args.min_size:
    continue
```

Ý nghĩa:
- Loại các crop có kích thước quá nhỏ gây nhiễu trong huấn luyện.
- Giá trị hiện tại min-size = 10 giúp giảm cảnh báo ảnh lỗi trong bước train.

---

## 3.2 scripts/train_char_classifier.py

### Chức năng

Huấn luyện mô hình YOLOv8 classification trên bộ ảnh ký tự đã crop, sau đó vẽ thêm biểu đồ học tùy chỉnh từ file results.csv.

### Luồng xử lý chính

1. Nạp model YOLOv8 classifier (mặc định yolov8n-cls.pt).
2. Gọi model.train với data-dir, epochs, imgsz, batch, workers, device.
3. Chạy model.val trên tập val.
4. Đọc results.csv và vẽ 2 nhóm biểu đồ:
- Loss: train/loss, val/loss.
- Accuracy: top1, top5.

### Đoạn mã quan trọng

#### a) Truyền tham số train linh hoạt

```python
train_kwargs = dict(
    data=str(args.data_dir),
    epochs=args.epochs,
    imgsz=args.imgsz,
    batch=args.batch,
    project=str(args.project.resolve()),
    name=args.name,
    workers=args.workers,
)
```

Ý nghĩa:
- Có thể thay đổi nhanh cấu hình train bằng CLI mà không sửa code.
- project.resolve() giúp đường dẫn output ổn định.

#### b) Tự tạo biểu đồ học từ kết quả train

```python
def plot_train_curves(results_csv, output_path):
    df = pd.read_csv(results_csv)
    ...
    ax1.plot(df[epoch_col], df["train/loss"], ...)
    ax1.plot(df[epoch_col], df["val/loss"], ...)
    ax2.plot(df[epoch_col], df["metrics/accuracy_top1"], ...)
    ax2.plot(df[epoch_col], df["metrics/accuracy_top5"], ...)
```

Ý nghĩa:
- Chủ động tạo biểu đồ dễ báo cáo, không phụ thuộc hoàn toàn vào ảnh mặc định của Ultralytics.

---

## 3.3 scripts/evaluate_plate_recognition.py

### Chức năng

Đánh giá mô hình ở mức ứng dụng thực tế:

1. Dự đoán từng ký tự từ các bbox trong ảnh biển số.
2. Sắp thứ tự ký tự theo thứ tự đọc biển số.
3. Ghép thành chuỗi biển số dự đoán.
4. So sánh với ground truth để tính:
- Character accuracy.
- Plate exact-match accuracy.
5. Lưu ảnh minh họa các biển số nhận diện đúng.

### Luồng xử lý chính

1. Đọc model weights.
2. Duyệt toàn bộ label file trong split.
3. Đọc bbox từ nhãn YOLO.
4. Sắp thứ tự bbox theo logic 1 dòng / 2 dòng.
5. Crop từng bbox và phân loại ký tự.
6. Ghép chuỗi, so sánh, tính thống kê.
7. Xuất CSV, JSON, biểu đồ per-class, ảnh successful samples.

### Đoạn mã quan trọng

#### a) Dataclass biểu diễn bbox ký tự

```python
@dataclass
class BoxItem:
    class_id: int
    x1: int
    y1: int
    x2: int
    y2: int
```

Ý nghĩa:
- Chuẩn hóa thông tin bbox để xử lý sắp xếp và crop rõ ràng hơn.

#### b) Heuristic sắp thứ tự đọc biển số

```python
def sort_plate_order_indices(boxes):
    y_centers = np.array([b.y_center for b in boxes], dtype=np.float32)
    mean_h = float(np.mean([b.height for b in boxes]))
    if float(np.max(y_centers) - np.min(y_centers)) < mean_h * 0.8:
        return sorted(..., key=lambda i: boxes[i].x_center)
    threshold = float(np.median(y_centers))
    top = [...]
    bottom = [...]
    return top + bottom
```

Ý nghĩa:
- Nếu chênh cao nhỏ: xem như biển 1 dòng, đọc trái -> phải.
- Nếu chênh cao lớn: tách thành dòng trên + dòng dưới, rồi đọc từng dòng trái -> phải.

Đây là đoạn rất quan trọng vì ảnh hưởng trực tiếp đến plate exact-match.

#### c) Tính đồng thời 2 loại độ chính xác

```python
char_acc = (char_correct / char_total)
plate_acc = (plates_success / plates_total)
```

Ý nghĩa:
- Character accuracy phản ánh chất lượng nhận dạng từng ký tự.
- Plate exact-match phản ánh chất lượng nhận dạng chuỗi biển số hoàn chỉnh (mức khó hơn).

#### d) Lưu ảnh thành công để minh họa kết quả

```python
if is_success and saved_success < args.max_success_samples:
    cv2.rectangle(...)
    cv2.putText(...)
    imwrite_unicode(out_path, vis)
```

Ý nghĩa:
- Tạo bằng chứng trực quan cho báo cáo: ảnh biển số nào đã nhận diện đúng hoàn toàn.

---

## 3.4 scripts/run_pipeline.py

### Chức năng

File điều phối tổng thể. Nó gọi lần lượt 3 script trên bằng subprocess:

1. prepare_char_crops.py
2. train_char_classifier.py
3. evaluate_plate_recognition.py

### Đoạn mã quan trọng

#### a) Hàm run_step

```python
def run_step(cmd):
    print(" ".join(cmd))
    subprocess.run(cmd, check=True)
```

Ý nghĩa:
- Dừng pipeline ngay nếu một bước lỗi (check=True), giúp dễ phát hiện vấn đề.

#### b) Cơ chế fallback đường dẫn best weights

```python
best_weights = args.project.resolve() / args.run_name / "weights" / "best.pt"
if not best_weights.exists():
    legacy = Path("runs/classify") / args.project / args.run_name / "weights" / "best.pt"
```

Ý nghĩa:
- Tăng tính tương thích khi Ultralytics thay đổi cấu trúc thư mục lưu run.

---

## 4. Sơ đồ luồng dữ liệu

```text
dataset/images + dataset/labels
            |
            v
prepare_char_crops.py
            |
            v
char_cls_dataset/images/{train,val}/{class}
            |
            v
train_char_classifier.py
            |
            v
runs/.../weights/best.pt
            |
            v
evaluate_plate_recognition.py
            |
            v
artifacts/eval/{summary.json, csv, plots, successful_samples}
```

---

## 5. Các đầu ra chính phục vụ báo cáo

1. Biểu đồ phân bố dữ liệu sau khi crop:
- char_cls_dataset/plots/class_distribution.png

2. Biểu đồ học của mô hình:
- runs/.../results.png
- runs/.../train_curves_custom.png
- runs/.../confusion_matrix.png

3. Kết quả đánh giá thực tế:
- artifacts/eval/summary.json
- artifacts/eval/per_class_accuracy.csv
- artifacts/eval/plots/per_class_accuracy.png
- artifacts/eval/successful_samples/*.jpg

---

## 6. Kết quả chạy thử hiện tại (smoke test)

Từ file artifacts/eval_smoke/summary.json:

- character_accuracy: 0.7038
- plate_exact_match_accuracy: 0.0405
- num_characters: 6236
- num_plates: 765
- num_successful_plates: 31
- successful_samples_saved: 24

Nhận xét:
- Với 1 epoch, mô hình đã học được đặc trưng cơ bản ở mức ký tự.
- Độ chính xác chuỗi biển số còn thấp do bài toán ghép chuỗi nhạy cảm với sai số từng ký tự.

---

## 7. Đề xuất nâng cao chất lượng

1. Huấn luyện đủ dài 80-150 epochs.
2. Nếu có GPU, thử model lớn hơn: yolov8s-cls hoặc yolov8m-cls.
3. Cân bằng class hiếm (oversampling hoặc augmentation có kiểm soát).
4. Kiểm tra lại mapping class trong config/char_map_vn30.txt.
5. Tối ưu chiến lược sắp thứ tự ký tự với các trường hợp biển số lệch góc mạnh.

---

## 8. Kết luận

Bộ mã Python hiện tại đã hình thành một pipeline OCR ký tự biển số hoàn chỉnh, có thể:

1. Chuẩn bị dữ liệu tự động từ nhãn detection.
2. Huấn luyện mô hình phân loại ký tự bằng YOLOv8.
3. Đánh giá ở mức ứng dụng thực tế (toàn bộ biển số).
4. Xuất đầy đủ biểu đồ, bảng số liệu và ảnh minh họa phục vụ báo cáo/đồ án.
