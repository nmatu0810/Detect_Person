# Detect_Person

Phát hiện người từ camera trên Raspberry Pi 3B+, dùng YOLOv8n lượng tử hóa INT8 (TFLite). Đồ án cuối kỳ môn Lập trình nhúng Python.

Model YOLOv8n gốc (COCO) chạy ở ảnh nhỏ thì sót người nhiều, nên mình fine-tune thêm trên bộ ảnh camera giám sát rồi so sánh lại bằng số đo thật.

## Dữ liệu

Bộ "Surveillance Images for person detection" trên Kaggle (tác giả luiscrmartins, gốc từ Roboflow person-3). 6603 ảnh camera văn phòng 1920x1080, một lớp là người.

Ảnh không đưa vào repo. Script tự tải bằng `kagglehub`.

Mấy điểm khi kiểm tra dữ liệu:
- Gần một nửa số ảnh có ảnh giống hệt đứng cạnh nhau (camera chụp liên tục). Nếu chia train/test ngẫu nhiên thì test bị rò rỉ, nên mình gom ảnh giống nhau thành nhóm rồi chia theo nhóm (4593 / 1025 / 985 ảnh).
- Có 219 cặp ảnh y hệt nhưng nhãn khác nhau. Mình chưa loại bỏ, chỉ ghi lại trong `colab_artifacts/label_conflicts.csv`.
- Chỉ 7 ảnh là ảnh tối, gần như không có ban đêm.
- 47% khung người nhỏ hơn 1% diện tích ảnh.

## Kết quả

Đo trên tập test (985 ảnh), ngưỡng conf 0.4, tất cả là bản INT8 như chạy trên Pi:

| Model | Cỡ ảnh | mAP50 | F1 | Precision | Recall | Tốc độ trên Pi 3B+ |
|---|---|---|---|---|---|---|
| YOLOv8n gốc | 224 | 0.51 | 0.41 | 0.79 | 0.28 | khoảng 15 FPS |
| YOLOv8n gốc | 320 | 0.69 | 0.65 | 0.83 | 0.53 | khoảng 8 FPS |
| YOLOv8n gốc | 640 | 0.84 | 0.83 | 0.86 | 0.80 | chưa đo |
| Fine-tune | 224 | 0.82 | 0.83 | 0.92 | 0.76 | 15 FPS (model 51 ms) |
| Fine-tune | 320 | 0.83 | 0.87 | 0.91 | 0.84 | khoảng 8 FPS |

Tốc độ fine-tune 224 là đo thật trên Pi 3B+ (bản thử có cùng cách lượng tử) với webcam USB 640x480 (model 51 ms/khung, phát hiện 15 FPS, bị giới hạn bởi webcam chỉ ra 15 khung/giây). Các dòng còn lại lấy từ lần đo bản gốc trước đó, cùng kiến trúc nên tốc độ tương đương.

Nhận xét:
- Cùng cỡ 224, fine-tune tăng F1 từ 0.41 lên 0.83. Khoảng tin cậy 95% của mức tăng so với bản gốc float (bootstrap theo ảnh) là +0.41 đến +0.47.
- Fine-tune ở 224 ngang model gốc ở 640 (F1 0.83 và 0.83, mAP50 0.82 và 0.84) nhưng nhanh hơn nhiều trên Pi.
- Báo nhầm trên ảnh nền của bản fine-tune cao hơn bản gốc một chút (0.03 so với 0.0 đến 0.014 lần/ảnh).
- Toàn bộ ảnh từ cùng camera, không có ban đêm, nên chưa biết model chạy thế nào ở cảnh khác.

### Vụ INT8 làm mất độ chính xác

Lúc đầu export INT8 theo cách mặc định của Ultralytics thì bản fine-tune tụt từ mAP50 0.87 (float) xuống 0.68. Mình thử tách từng phần để tìm chỗ gây lỗi (fine-tune, cỡ 224):

| Cách lượng tử | mAP50 | mAP50-95 | F1 | Model trên Pi |
|---|---|---|---|---|
| Float (không lượng tử) | 0.877 | 0.469 | 0.839 | |
| Chỉ trọng số INT8 | 0.874 | 0.452 | 0.837 | |
| INT8 toàn bộ (mặc định Ultralytics) | 0.682 | 0.254 | 0.788 | 51 ms |
| INT8, giữ phần giải mã khung ở float | 0.817 | 0.385 | 0.831 | 51 ms |
| INT8, giữ cả Detect head ở float | 0.872 | 0.465 | 0.839 | 113-131 ms |

Chuyển sang TFLite và lượng tử trọng số không mất gì, lỗi nằm ở activation của phần cuối head: tọa độ khung và điểm 80 lớp bị dồn chung một thang 8 bit nên khung lệch nhiều (mAP50-95 giảm gần một nửa). Giữ riêng các phép giải mã (softmax DFL, cộng anchor, nhân stride, ghép đầu ra) ở float thì lấy lại phần lớn độ chính xác mà tốc độ trên Pi không đổi. Để cả head ở float thì gần bằng float hoàn toàn nhưng chậm gấp đôi, không đáng.

`export_yolov8n.py` giờ mặc định dùng cách giữ giải mã ở float. Muốn quay về cách cũ để so sánh thì thêm `--quantize-decode`. Số liệu của cách cũ để ở `results_final/int8_luong_tu_toan_bo/`.

Số liệu chi tiết nằm trong `results_final/` và `colab_artifacts/results/`.

## Chạy lại

Train và đánh giá trên Colab (cần GPU T4): mở `train_person_colab.ipynb`, chạy lần lượt từng ô. Cuối notebook tải về `artifacts.zip` và `export_kit.zip`.

Trên laptop, export sang TFLite INT8 rồi đo:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# export bản fine-tune ở 224
python export_yolov8n.py --imgsz 224 --calib-dir kit/calib_images \
    --out-dir export_ft --weights colab_artifacts/ft_person/weights/best.pt --name-prefix ft

# đo trên tập test
python finetune_person.py evaluate --weights export_ft/ft_224_int8.tflite \
    --tag ft_int8 --dataset-dir kit --split test --imgsz 224 --results-dir results_final
```

`kit/` là thư mục giải nén từ `export_kit.zip` (ảnh test và 300 ảnh dùng để hiệu chỉnh INT8).

Các lệnh con của `finetune_person.py`: `prepare`, `train`, `evaluate`, `compare`. Xem `--help` của từng lệnh.

## Chạy trên Raspberry Pi

Chép model và script sang Pi:

```bash
scp export_ft/ft_224_int8.tflite <user>@<ip_pi>:~/security-cam/models/
scp pi_person_camera.py <user>@<ip_pi>:~/security-cam/
```

Trên Pi:

```bash
sudo apt install -y python3-opencv python3-numpy
python3 -m venv --system-site-packages ~/security-cam/.venv
source ~/security-cam/.venv/bin/activate
pip install ai-edge-litert

cd ~/security-cam
python pi_person_camera.py --model models/ft_224_int8.tflite --stream --profile
```

Nguồn ảnh mặc định là webcam USB (`--device 0`). Dùng camera ribbon thì thêm `--source picamera`. Với `--stream`, xem trực tiếp ở `http://<ip_pi>:8000` (không có mật khẩu, chỉ nên dùng trong mạng tin cậy).

## Chưa làm / còn dang dở

- Pi đang báo thiếu nguồn (sụt áp) khi chạy, chưa xử lý.
- Webcam chỉ ra 15 khung/giây nên chưa biết model chạy tối đa được bao nhiêu FPS (51 ms tương đương khoảng 19 FPS).
- Bản INT8 vẫn kém bản float một chút (mAP50 0.82 so với 0.87), chủ yếu ở độ khớp vị trí khung.
- Notebook mới chạy trên Colab một lần.

## Các file

| File | Việc |
|---|---|
| `finetune_person.py` | chuẩn bị dữ liệu, train, đánh giá, so sánh |
| `train_person_colab.ipynb` | chạy các bước trên ở Colab |
| `export_yolov8n.py` | export TFLite INT8 |
| `pi_person_camera.py` | chạy phát hiện người trên Pi |
| `colab_artifacts/` | báo cáo dữ liệu, bản chia tập, biểu đồ train, `best.pt` |
| `results_final/` | kết quả đo các model INT8 |
