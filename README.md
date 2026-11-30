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

| Model | Cỡ ảnh | F1 | Precision | Recall | Tốc độ trên Pi 3B+ |
|---|---|---|---|---|---|
| YOLOv8n gốc | 224 | 0.41 | 0.77 | 0.28 | khoảng 14 FPS |
| YOLOv8n gốc | 320 | 0.60 | 0.79 | 0.48 | khoảng 8 FPS |
| YOLOv8n gốc | 640 | 0.75 | 0.74 | 0.75 | chưa đo |
| Fine-tune | 224 | 0.79 | 0.84 | 0.74 | khoảng 14 FPS |
| Fine-tune | 320 | 0.80 | 0.82 | 0.79 | khoảng 8 FPS |

Số FPS là đo bản gốc trên Pi, bản fine-tune có cùng kiến trúc nên mình giả định tốc độ tương đương, chưa đo riêng từng file.

Nhận xét:
- Cùng cỡ 224, fine-tune tăng F1 từ 0.41 lên 0.79. Khoảng tin cậy 95% của mức tăng (bootstrap theo ảnh) là +0.37 đến +0.42.
- Fine-tune ở 224 ngang model gốc ở 640 về F1 (0.79 và 0.75) nhưng nhanh hơn nhiều trên Pi. Về mAP50 và recall người nhỏ thì bản gốc 640 vẫn nhỉnh hơn, nên mình coi là ngang nhau chứ không phải vượt.
- Chuyển sang INT8 làm giảm chất lượng ở mọi model, kể cả bản gốc ở 640 (mAP50 từ 0.89 xuống 0.73). Mình chưa tìm ra nguyên nhân.
- Báo nhầm trên ảnh nền của bản fine-tune cao hơn bản gốc (0.057 so với 0.0 đến 0.014 lần/ảnh).
- Toàn bộ ảnh từ cùng camera, không có ban đêm, nên chưa biết model chạy thế nào ở cảnh khác.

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
- Chưa đo FPS thật của file fine-tune và của webcam trên Pi.
- Bản INT8 kém bản float (F1 0.79 so với 0.85, mAP50 0.68 so với 0.87), chưa tìm cách thu hẹp khoảng này. Bảng kết quả ở trên là số của bản INT8, tức bản chạy trên Pi.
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
