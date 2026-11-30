#!/usr/bin/env python3
"""Phát hiện người từ webcam USB (hoặc Pi Camera) bằng YOLOv8n INT8 (.tflite) trên Raspberry Pi.
Đã chạy trên Pi 3B+ với webcam USB 640x480: model 224 mất khoảng 51 ms/khung, phát hiện 15 FPS.

Chỉ cần ai-edge-litert (hoặc tflite-runtime) + OpenCV + NumPy, không cần PyTorch (picamera2 chỉ cần khi dùng
camera ribbon). Model: *_int8.tflite export từ export_yolov8n.py (đầu ra 84 x N, giữ đủ 80 lớp);
script chỉ lấy điểm lớp 0 ("person").

Cài đặt trên Pi (Raspberry Pi OS Bookworm):
    sudo apt update && sudo apt install -y python3-opencv python3-numpy   # thêm python3-picamera2 nếu dùng camera ribbon
    python3 -m venv --system-site-packages ~/security-cam/.venv
    source ~/security-cam/.venv/bin/activate
    pip install ai-edge-litert

Ví dụ:
    python pi_person_camera.py                                # có màn hình: cửa sổ xem trực tiếp, bấm q để thoát
    python pi_person_camera.py --headless --snapshot-dir snapshots   # qua SSH: in số người, lưu ảnh khi thấy người
    python pi_person_camera.py --stream                       # xem trực tiếp trên laptop: http://<IP_PI>:8000
    python pi_person_camera.py --conf 0.3 --size 1280x720
    python pi_person_camera.py --device 1                     # webcam là /dev/video1
    python pi_person_camera.py --source picamera              # dùng camera ribbon thay cho webcam
"""
from __future__ import annotations

import argparse
import os
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:
    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        sys.exit("[LỖI] Thiếu ai-edge-litert hoặc tflite-runtime. Cài bằng: pip install ai-edge-litert")

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "ft_224_int8.tflite"
SNAPSHOT_MIN_INTERVAL = 2.0  # giây, tránh lưu ảnh liên tục khi người đứng yên trước camera
MIN_MATCH_IOU = 0.1   # IoU tối thiểu để coi khung mới và khung cũ là cùng một người
MAX_MATCH_DT = 1.0    # giây, quá lâu giữa hai kết quả thì không tin vận tốc
MAX_PREDICT_S = 0.5   # giây, tối đa dự đoán đi trước kể từ kết quả cuối


def letterbox(img: np.ndarray, size: int):
    """Resize giữ tỉ lệ, đệm viền xám 114 vào giữa; trả về (ảnh, tỉ lệ, lề trái, lề trên) để quy đổi ngược khung.

    Chạy trước khi đổi màu để cvtColor/blob chỉ xử lý ảnh nhỏ (size x size) thay vì cả khung camera.
    """
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


class PersonDetector:
    """Bọc Interpreter: tiền xử lý -> chạy model -> lọc lớp person -> NMS -> khung trên ảnh gốc."""

    def __init__(self, model_path: Path, conf: float, iou: float, threads: int):
        if not model_path.is_file():
            sys.exit(f"[LỖI] Không thấy model: {model_path} (chép sang Pi bằng scp, hoặc dùng --model)")
        self.conf, self.iou = conf, iou
        self.interp = Interpreter(model_path=str(model_path), num_threads=threads)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]

        if np.dtype(self.inp["dtype"]) != np.float32 or np.dtype(self.out["dtype"]) != np.float32:
            sys.exit("[LỖI] Script cần model có input/output float32 (bản INT8 vào/ra float).")
        # Layout input phụ thuộc cách export (LiteRT mới: NCHW; TFLite cũ: NHWC) -> đọc từ shape, không giả định
        shape = tuple(int(v) for v in self.inp["shape"])
        if len(shape) == 4 and shape[1] == 3 and shape[2] == shape[3]:
            self.nchw, self.size = True, shape[2]
        elif len(shape) == 4 and shape[3] == 3 and shape[1] == shape[2]:
            self.nchw, self.size = False, shape[1]
        else:
            sys.exit(f"[LỖI] Input model {shape} không phải NCHW hay NHWC vuông.")
        out_shape = tuple(int(v) for v in self.out["shape"])
        if len(out_shape) != 3 or out_shape[0] != 1 or out_shape[1] != 84:
            sys.exit(f"[LỖI] Output model {out_shape} không đúng dạng (1, 84, N).")
        self.normalized: bool | None = None  # tọa độ 0-1 hay pixel: quyết định theo dữ liệu ở khung hình đầu
        self.timing_ms = {"pre": 0.0, "model": 0.0, "post": 0.0}  # trung bình trượt từng bước (cho --profile)
        print(f"[INFO] Model {model_path.name}: input {shape} ({'NCHW' if self.nchw else 'NHWC'}), output {out_shape}")

    def _record(self, pre: float, model: float, post: float) -> None:
        for k, v in (("pre", pre), ("model", model), ("post", post)):
            old = self.timing_ms[k]
            self.timing_ms[k] = 0.8 * old + 0.2 * v * 1000 if old else v * 1000

    def detect(self, frame_bgr: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        """Trả về danh sách (x1, y1, x2, y2, score) của người, theo pixel ảnh gốc."""
        t0 = time.perf_counter()
        oh, ow = frame_bgr.shape[:2]
        canvas, r, left, top = letterbox(frame_bgr, self.size)
        # blobFromImage gộp BGR->RGB, chia 255 và HWC->CHW trong một lệnh C++ (nhanh hơn chuỗi numpy trên Pi)
        x = cv2.dnn.blobFromImage(canvas, 1.0 / 255.0, swapRB=True)  # (1, 3, s, s) float32
        if not self.nchw:
            x = np.ascontiguousarray(x.transpose(0, 2, 3, 1))
        self.interp.set_tensor(self.inp["index"], x)
        t1 = time.perf_counter()
        self.interp.invoke()
        t2 = time.perf_counter()
        pred = self.interp.get_tensor(self.out["index"])[0]  # (84, N)
        result = self._decode(pred, ow, oh, r, left, top)
        self._record(t1 - t0, t2 - t1, time.perf_counter() - t2)
        return result

    def _decode(self, pred: np.ndarray, ow: int, oh: int, r: float, left: int, top: int):
        """Lọc điểm person, NMS, quy đổi khung về ảnh gốc."""
        boxes, scores = pred[:4], pred[4]  # 4 dòng cx,cy,w,h + điểm lớp 0 (person)
        if self.normalized is None:
            self.normalized = float(boxes.max()) <= 2.0
            print(f"[INFO] Tọa độ output: max={float(boxes.max()):.3f} -> "
                  f"{'chuẩn hóa 0-1 (nhân với size)' if self.normalized else 'pixel'}")
        if self.normalized:
            boxes = boxes * self.size

        mask = scores >= self.conf
        if not mask.any():
            return []
        cx, cy, bw, bh = boxes[:, mask]
        sc = scores[mask]
        rects = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1).tolist()
        keep = np.array(cv2.dnn.NMSBoxes(rects, sc.tolist(), self.conf, self.iou)).flatten().astype(int)

        result = []
        for i in keep:
            # bỏ letterbox: trừ lề rồi chia tỉ lệ, kẹp vào biên ảnh gốc
            x1 = int(np.clip((cx[i] - bw[i] / 2 - left) / r, 0, ow - 1))
            y1 = int(np.clip((cy[i] - bh[i] / 2 - top) / r, 0, oh - 1))
            x2 = int(np.clip((cx[i] + bw[i] / 2 - left) / r, 0, ow - 1))
            y2 = int(np.clip((cy[i] + bh[i] / 2 - top) / r, 0, oh - 1))
            result.append((x1, y1, x2, y2, float(sc[i])))
        return result


def draw(frame: np.ndarray, dets, fps: float, det_fps: float) -> None:
    """Vẽ khung người, FPS video và FPS phát hiện lên ảnh (BGR)."""
    for x1, y1, x2, y2, s in dets:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"person {s:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.putText(frame, f"video {fps:.0f} FPS | detect {det_fps:.1f} FPS | {len(dets)} person", (8, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2, cv2.LINE_AA)


class FrameBuffer:
    """Giữ JPEG mới nhất để các client HTTP lấy; chỉ cần encode khi có người xem (tiết kiệm CPU trên Pi)."""

    def __init__(self):
        self.cond = threading.Condition()
        self.jpeg: bytes | None = None
        self.seq = 0
        self.clients = 0

    def push(self, jpeg: bytes) -> None:
        with self.cond:
            self.jpeg, self.seq = jpeg, self.seq + 1
            self.cond.notify_all()

    def wait_next(self, last_seq: int, timeout: float = 5.0):
        """Chờ khung mới hơn last_seq; trả về (jpeg, seq) hoặc (None, last_seq) nếu hết giờ."""
        with self.cond:
            if not self.cond.wait_for(lambda: self.seq != last_seq, timeout):
                return None, last_seq
            return self.jpeg, self.seq


PAGE = (b"<!doctype html><meta name=viewport content='width=device-width,initial-scale=1'>"
        b"<title>Pi person detector</title><body style='margin:0;background:#111'>"
        b"<img src='/stream.mjpg' style='width:100%;max-width:1280px;display:block;margin:auto'>")


def start_stream_server(port: int) -> FrameBuffer:
    """Chạy server MJPEG ở luồng nền (trình duyệt hiển thị thẳng, không cần plugin)."""
    buf = FrameBuffer()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.send_header("Content-Length", str(len(PAGE)))
                self.end_headers()
                self.wfile.write(PAGE)
            elif self.path == "/stream.mjpg":
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                with buf.cond:
                    buf.clients += 1
                seq = 0
                try:
                    while True:
                        jpeg, seq = buf.wait_next(seq)
                        if jpeg is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                         + f"Content-Length: {len(jpeg)}\r\n\r\n".encode() + jpeg + b"\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass  # client đóng tab
                finally:
                    with buf.cond:
                        buf.clients -= 1
            else:
                self.send_error(404)

        def log_message(self, *args):  # tắt log mỗi request cho đỡ rối terminal
            pass

    try:
        server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    except OSError as e:
        sys.exit(f"[LỖI] Không mở được cổng {port}: {e} (thử --port khác)")
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return buf


def local_ip() -> str:
    """IP LAN của máy để in ra URL (UDP connect không gửi gói tin nào)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
    except OSError:
        return "<IP_PI>"


class WebcamCapture:
    """Webcam USB qua OpenCV (V4L2). Cùng giao diện với Picamera2: capture_array() trả ảnh BGR, stop() để đóng."""

    MAX_FAILS = 30  # số lần đọc hỏng liên tiếp trước khi coi như camera đã mất

    def __init__(self, device, width: int, height: int, fps: int = 30):
        is_index = str(device).isdigit()
        src = int(device) if is_index else str(device)
        self.cap = cv2.VideoCapture(src, cv2.CAP_V4L2) if is_index else cv2.VideoCapture(src)
        if not self.cap.isOpened():
            sys.exit(f"[LỖI] Không mở được webcam '{device}'. Kiểm tra: ls /dev/video*  (và v4l2-ctl --list-devices). "
                     f"Nếu có nhiều thiết bị, thử --device 1 hoặc --device 2, ...")
        if is_index:
            # MJPG: webcam USB thường chỉ đạt 30 FPS ở chế độ này (YUYV bị giới hạn băng thông USB)
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            self.cap.set(cv2.CAP_PROP_FPS, fps)
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # giữ hàng đợi ngắn để khung không bị trễ
        aw, ah = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Webcam {device}: {aw}x{ah} @ {self.cap.get(cv2.CAP_PROP_FPS):.0f} FPS (yêu cầu {width}x{height})")
        if (aw, ah) != (width, height):
            print(f"[CẢNH BÁO] Webcam không hỗ trợ {width}x{height}, đang dùng {aw}x{ah}.")
        self._fails = 0

    def capture_array(self) -> np.ndarray:
        while True:
            ok, frame = self.cap.read()  # trả về mảng mới mỗi lần gọi, an toàn khi luồng phát hiện còn đang đọc ảnh cũ
            if ok:
                self._fails = 0
                return frame
            self._fails += 1
            if self._fails >= self.MAX_FAILS:
                sys.exit("[LỖI] Webcam không trả khung hình (rút cáp? thiết bị đang bị chương trình khác dùng?).")
            time.sleep(0.01)

    def stop(self) -> None:
        self.cap.release()


def open_picamera(width: int, height: int):
    """Mở Pi Camera bằng picamera2 (import muộn để máy không có picamera2 vẫn import được file này)."""
    try:
        from picamera2 import Picamera2
    except ImportError:
        sys.exit("[LỖI] Thiếu picamera2. Cài bằng: sudo apt install -y python3-picamera2 "
                 "(và tạo venv với --system-site-packages để venv thấy được gói này)")
    try:
        cam = Picamera2()
        # Format "RGB888" của Picamera2 cho mảng có thứ tự kênh BGR, đúng cái OpenCV cần
        cam.configure(cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"}))
        cam.start()
    except Exception as e:
        sys.exit(f"[LỖI] Không mở được camera: {e}\nKiểm tra cáp ribbon và chạy "
                 f"`rpicam-hello --list-cameras` (hoặc `libcamera-hello --list-cameras`).")
    return cam


def open_camera(source: str, device, width: int, height: int):
    """Chọn nguồn ảnh: webcam USB (mặc định) hoặc Pi Camera ribbon."""
    return WebcamCapture(device, width, height) if source == "webcam" else open_picamera(width, height)


def box_iou(a, b) -> float:
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


class BoxTracker:
    """Ước lượng vận tốc khung giữa hai lần phát hiện rồi vẽ khung "đi trước" theo thời gian.

    Vì sao: model chỉ ra kết quả ~7 lần/giây và mỗi kết quả đã cũ cỡ thời gian chạy model, nên khung vẽ
    luôn chậm sau người. Đẩy khung theo vận tốc ước lượng (chuyển động đều) bù lại độ trễ đó.
    """

    def __init__(self):
        self.tracks: list[dict] = []
        self.t = 0.0  # thời điểm chụp của khung hình mà kết quả hiện tại được tính trên đó

    def update(self, dets, t: float) -> None:
        """Nhận kết quả phát hiện mới (tính trên khung chụp lúc t), ghép với kết quả trước theo IoU để lấy vận tốc."""
        dt = t - self.t
        pairs = sorted(((box_iou(d[:4], o["box"]), i, j)
                        for i, d in enumerate(dets) for j, o in enumerate(self.tracks)), reverse=True)
        match: dict[int, int] = {}
        used_old: set[int] = set()
        for v, i, j in pairs:
            if v < MIN_MATCH_IOU:
                break
            if i not in match and j not in used_old:
                match[i] = j
                used_old.add(j)
        new = []
        for i, d in enumerate(dets):
            vel = (0.0, 0.0, 0.0, 0.0)
            if i in match and 0 < dt < MAX_MATCH_DT:
                old = self.tracks[match[i]]
                inst = [(d[k] - old["box"][k]) / dt for k in range(4)]
                vel = tuple(0.6 * inst[k] + 0.4 * old["vel"][k] for k in range(4))  # làm mượt để khung bớt giật
            new.append({"box": tuple(d[:4]), "score": d[4], "vel": vel})
        self.tracks, self.t = new, t

    def predict(self, now: float, w: int, h: int, enable: bool = True):
        """Khung ở thời điểm now: vị trí cũ + vận tốc * tuổi kết quả (giới hạn để không bay xa nếu model đứng hình)."""
        age = min(max(now - self.t, 0.0), MAX_PREDICT_S) if enable else 0.0
        out = []
        for tr in self.tracks:
            b = [tr["box"][k] + tr["vel"][k] * age for k in range(4)]
            x1, x2 = (int(np.clip(v, 0, w - 1)) for v in (b[0], b[2]))
            y1, y2 = (int(np.clip(v, 0, h - 1)) for v in (b[1], b[3]))
            out.append((x1, y1, x2, y2, tr["score"]))
        return out


class SharedState:
    """Khung camera mới nhất + kết quả phát hiện mới nhất, chia sẻ giữa luồng camera và luồng phát hiện."""

    def __init__(self):
        self.cond = threading.Condition()
        self.frame: np.ndarray | None = None
        self.frame_seq = 0
        self.frame_t = 0.0  # thời điểm chụp khung `frame`
        self.tracker = BoxTracker()
        self.det_fps = 0.0
        self.stop = threading.Event()


def detection_worker(detector: PersonDetector, state: SharedState) -> None:
    """Luồng riêng chạy model trên khung mới nhất, bỏ qua khung cũ nếu model chậm hơn camera.

    Vì sao tách: video/stream chạy theo tốc độ camera, không phải chờ model (chậm trên Pi 3B+).
    """
    last_seq, last_t = 0, None
    try:
        while not state.stop.is_set():
            with state.cond:
                state.cond.wait_for(lambda: state.frame_seq != last_seq or state.stop.is_set(), timeout=1.0)
                if state.stop.is_set():
                    break
                if state.frame_seq == last_seq:
                    continue
                frame, last_seq, frame_t = state.frame, state.frame_seq, state.frame_t
            dets = detector.detect(frame)
            now = time.perf_counter()
            with state.cond:
                state.tracker.update(dets, frame_t)
                if last_t is not None:
                    inst = 1.0 / max(now - last_t, 1e-6)
                    state.det_fps = 0.8 * state.det_fps + 0.2 * inst if state.det_fps else inst
            last_t = now
    except Exception as e:  # lỗi trong luồng phụ sẽ không tự hiện, nên báo rồi dừng cả chương trình
        print(f"[LỖI] Luồng phát hiện dừng: {e}", file=sys.stderr)
        state.stop.set()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phát hiện người từ Pi Camera bằng YOLOv8n INT8 TFLite.")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"File .tflite (mặc định {DEFAULT_MODEL})")
    p.add_argument("--conf", type=float, default=0.4, help="Ngưỡng điểm tin cậy (mặc định 0.4)")
    p.add_argument("--iou", type=float, default=0.45, help="Ngưỡng IoU cho NMS (mặc định 0.45)")
    p.add_argument("--size", default="640x480", help="Độ phân giải camera, dạng RỘNGxCAO (mặc định 640x480)")
    p.add_argument("--source", choices=("webcam", "picamera"), default="webcam",
                   help="Nguồn ảnh: webcam USB (mặc định) hoặc picamera (camera ribbon của Pi)")
    p.add_argument("--device", default="0",
                   help="Webcam: số thứ tự /dev/videoN (mặc định 0), hoặc đường dẫn file video để thử")
    p.add_argument("--threads", type=int, default=3,
                   help="Số luồng CPU cho TFLite (mặc định 3, chừa nhân cho camera/stream; thử 2-4 xem cái nào nhanh nhất)")
    p.add_argument("--profile", action="store_true", help="In thời gian từng bước của phát hiện (ms)")
    p.add_argument("--no-predict", dest="predict", action="store_false",
                   help="Tắt dự đoán vị trí khung (chỉ vẽ khung của lần phát hiện cuối, sẽ trễ hơn so với người)")
    p.add_argument("--headless", action="store_true", help="Không mở cửa sổ; chỉ in số người ra terminal")
    p.add_argument("--snapshot-dir", type=Path, help="Lưu ảnh đã vẽ khung vào thư mục này khi thấy người")
    p.add_argument("--stream", action="store_true", help="Phát video có khung người qua HTTP để xem bằng trình duyệt")
    p.add_argument("--port", type=int, default=8000, help="Cổng HTTP cho --stream (mặc định 8000)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    try:
        width, height = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        sys.exit(f"[LỖI] --size phải có dạng RỘNGxCAO, ví dụ 640x480 (nhận '{args.size}')")

    # Qua SSH không có màn hình thì cv2.imshow sẽ lỗi -> tự chuyển sang chế độ headless
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    headless = args.headless or not has_display
    if headless and not args.headless:
        print("[INFO] Không thấy màn hình (DISPLAY) -> chạy chế độ headless.")
    if args.snapshot_dir:
        args.snapshot_dir.mkdir(parents=True, exist_ok=True)

    detector = PersonDetector(args.model, args.conf, args.iou, args.threads)
    cam = open_camera(args.source, args.device, width, height)
    stream = start_stream_server(args.port) if args.stream else None
    if stream:
        print(f"[INFO] Xem trực tiếp tại http://{local_ip()}:{args.port}  (ai cùng mạng đều xem được, không có mật khẩu)")
    print("[INFO] Đang chạy, bấm q (cửa sổ) hoặc Ctrl+C để thoát.")

    state = SharedState()
    worker = threading.Thread(target=detection_worker, args=(detector, state), daemon=True)
    worker.start()

    fps, last_t, last_print, last_snap = 0.0, time.perf_counter(), 0.0, 0.0
    try:
        while not state.stop.is_set():
            frame = cam.capture_array()
            now = time.perf_counter()
            fh, fw = frame.shape[:2]
            with state.cond:
                state.frame, state.frame_seq, state.frame_t = frame, state.frame_seq + 1, now
                dets = state.tracker.predict(now, fw, fh, args.predict)
                det_fps = state.det_fps
                state.cond.notify_all()

            fps = 0.9 * fps + 0.1 / max(now - last_t, 1e-6) if fps else 1.0 / max(now - last_t, 1e-6)
            last_t = now
            vis = frame.copy()  # luồng phát hiện đang đọc `frame`, nên vẽ lên bản sao để không làm bẩn ảnh đầu vào model
            draw(vis, dets, fps, det_fps)

            if stream and stream.clients:
                ok, jpg = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    stream.push(jpg.tobytes())

            if dets and args.snapshot_dir and now - last_snap >= SNAPSHOT_MIN_INTERVAL:
                path = args.snapshot_dir / f"person_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
                cv2.imwrite(str(path), vis)
                last_snap = now
                print(f"[SNAP] {path}")

            if headless:
                if now - last_print >= 1.0:
                    line = f"video {fps:5.1f} FPS | detect {det_fps:4.1f} FPS | {len(dets)} người"
                    if args.profile:
                        t = detector.timing_ms
                        line += f" | tiền xử lý {t['pre']:.0f} ms, model {t['model']:.0f} ms, hậu xử lý {t['post']:.0f} ms"
                    print(line)
                    last_print = now
            else:
                cv2.imshow("Pi person detector", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    except KeyboardInterrupt:
        pass
    finally:
        state.stop.set()
        with state.cond:
            state.cond.notify_all()
        worker.join(timeout=2)
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
