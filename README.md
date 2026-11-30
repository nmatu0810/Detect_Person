# Detect_Person

Phát hiện người từ webcam trên Raspberry Pi 3B+, dùng YOLOv8n INT8 (TFLite). Đồ án cuối kỳ môn Lập trình nhúng Python.

YOLOv8n gốc chạy ở ảnh nhỏ thì sót người nhiều, nên mình fine-tune thêm trên bộ ảnh camera giám sát.

## Dữ liệu

"Surveillance Images for person detection" trên Kaggle (luiscrmartins): 6603 ảnh camera văn phòng 1920x1080, một lớp người. Ảnh không để trong repo, script tự tải bằng `kagglehub`.

Ảnh chụp liên tục nên nhiều ảnh gần giống nhau. Mình gom chúng thành nhóm rồi chia train/val/test theo nhóm (4593 / 1025 / 985 ảnh) để test không bị lẫn ảnh train.

## Kết quả

Tập test 985 ảnh, conf 0.4, bản INT8:

| Model | Cỡ ảnh | mAP50 | F1 | Precision | Recall | Pi 3B+ |
|---|---|---|---|---|---|---|
| YOLOv8n gốc | 224 | 0.51 | 0.41 | 0.79 | 0.28 | 15 FPS |
| YOLOv8n gốc | 320 | 0.69 | 0.65 | 0.83 | 0.53 | 8 FPS |
| YOLOv8n gốc | 640 | 0.84 | 0.83 | 0.86 | 0.80 | |
| Fine-tune | 224 | 0.82 | 0.83 | 0.92 | 0.76 | 15 FPS |
| Fine-tune | 320 | 0.83 | 0.87 | 0.91 | 0.84 | 8 FPS |

Fine-tune ở 224 chính xác ngang model gốc ở 640 nhưng chạy được 15 FPS trên Pi 3B+. Dữ liệu chỉ từ một bộ camera văn phòng, ban ngày.

Số liệu chi tiết trong `results_final/` và `colab_artifacts/`.

## Chạy lại

Train trên Colab: mở `train_person_colab.ipynb`, chạy lần lượt từng ô, cuối notebook tải về `artifacts.zip` và `export_kit.zip` (giải nén `export_kit.zip` thành `kit/`).

Export INT8 và đo trên laptop:

```bash
pip install -r requirements.txt

python export_yolov8n.py --imgsz 224 --calib-dir kit/calib_images \
    --out-dir export_ft --weights colab_artifacts/ft_person/weights/best.pt --name-prefix ft

python finetune_person.py evaluate --weights export_ft/ft_224_int8.tflite \
    --tag ft_int8 --dataset-dir kit --split test --imgsz 224 --results-dir results_final
```

## Chạy trên Raspberry Pi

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
python pi_person_camera.py --stream
```

Xem trực tiếp ở `http://<ip_pi>:8000`. Mặc định dùng webcam USB, camera ribbon thì thêm `--source picamera`.

## Các file

| File | Việc |
|---|---|
| `finetune_person.py` | chuẩn bị dữ liệu, train, đánh giá, so sánh |
| `train_person_colab.ipynb` | chạy các bước trên ở Colab |
| `export_yolov8n.py` | export TFLite INT8 |
| `pi_person_camera.py` | chạy phát hiện người trên Pi |
| `colab_artifacts/` | báo cáo dữ liệu, bản chia tập, biểu đồ train, `best.pt` |
| `results_final/` | kết quả đo |
