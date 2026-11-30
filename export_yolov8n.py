#!/usr/bin/env python3
"""Export YOLOv8n (COCO, 80 lớp) sang TFLite INT8 để chạy trên Raspberry Pi 4/5.

Chạy trên laptop Linux (Python 3.10-3.12, trong venv). Model giữ nguyên 80 lớp,
đầu ra (1, 84, N); việc lọc lớp "person" (lớp 0) làm ở bước hậu xử lý trên Pi.

Cài đặt:
    pip install ultralytics opencv-python
    (lần export đầu tiên ultralytics có thể tự cài thêm tensorflow, onnx2tf, ...)

Ví dụ:
    # Chạy thử nhanh, hiệu chỉnh bằng coco8 (KHÔNG dùng cho sản phẩm thật)
    python export_yolov8n.py

    # Bản thật: hiệu chỉnh bằng ảnh chụp từ camera của đồ án, kèm ảnh test
    python export_yolov8n.py --calib-dir ./calib_images --test-image ./sample.jpg

    # Thêm bản FP32 (mốc so sánh) và NCNN (để benchmark sau), imgsz 416
    python export_yolov8n.py --imgsz 416 --calib-dir ./calib_images --also-fp32 --also-ncnn

Về INT8: khi có --calib-dir, phần giải mã khung ở cuối head (DFL softmax, cộng anchor, nhân stride,
chuẩn hóa tọa độ, sigmoid điểm lớp, ghép đầu ra) được giữ ở float, phần còn lại INT8. Đo trên tập test
của đồ án (imgsz 224): mAP50 0.68 -> 0.81 so với lượng tử toàn bộ, thời gian chạy trên Pi 3B+ gần như
không đổi (51 ms). Dùng --quantize-decode để quay về cách cũ (Ultralytics lượng tử toàn bộ).
"""
from __future__ import annotations

import argparse
import importlib
import os
import shlex
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")  # bớt log rác của TensorFlow

WEIGHTS = "yolov8n.pt"  # đổi được bằng --weights (ví dụ best.pt sau khi fine-tune)
NAME_PREFIX = "yolov8n_person"  # tiền tố tên file kết quả, đổi bằng --name-prefix
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MIN_CALIB_IMAGES = 50
RECOMMENDED_CALIB_IMAGES = 200
CONF_THRES = 0.4
IOU_THRES = 0.45
N_TIMED_RUNS = 20
NUM_CLASSES = 80


def _require(module: str, pip_name: str | None = None, hint: str = ""):
    """Import module, nếu thiếu thì báo cách cài thay vì in traceback dài."""
    try:
        return importlib.import_module(module)
    except ImportError:
        sys.exit(f"[LỖI] Thiếu thư viện '{module}'. Cài bằng: pip install {pip_name or module}. {hint}".rstrip())


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export YOLOv8n sang TFLite INT8 cho Raspberry Pi.")
    p.add_argument("--imgsz", type=int, default=320, help="Kích thước ảnh vào, chia hết cho 32 (mặc định 320)")
    p.add_argument("--calib-dir", help="Thư mục ảnh hiệu chỉnh INT8 (ảnh chụp từ camera thật, nên 200-500 ảnh)")
    p.add_argument("--out-dir", default="./export_out", help="Thư mục chứa kết quả cuối (mặc định ./export_out)")
    p.add_argument("--also-fp32", action="store_true", help="Export thêm bản FP32 làm mốc so sánh")
    p.add_argument("--also-ncnn", action="store_true", help="Export thêm bản NCNN (để benchmark sau)")
    p.add_argument("--test-image", help="Ảnh để chạy thử qua model INT8")
    p.add_argument("--weights", default=WEIGHTS, help="File .pt cần export (mặc định yolov8n.pt gốc; dùng best.pt cho model đã fine-tune)")
    p.add_argument("--quantize-decode", action="store_true",
                   help="Lượng tử cả phần giải mã khung sang INT8 như Ultralytics mặc định (kém chính xác hơn, "
                        "chỉ để so sánh)")
    p.add_argument("--name-prefix", default=NAME_PREFIX,
                   help="Tiền tố tên file kết quả (mặc định yolov8n_person; đặt khác để không đè bản cũ, ví dụ yolov8n_person_ft)")
    return p.parse_args()


def prepare_calib_yaml(calib_dir: str | None, names: dict) -> tuple[str, Path | None]:
    """Sinh dataset yaml tạm trỏ vào thư mục ảnh hiệu chỉnh.

    Vì sao: INT8 cần ảnh thật của camera để chọn thang lượng tử hóa đúng; `names` lấy từ
    model.names để metadata 80 lớp không bị sai. Trả về (đường dẫn yaml, thư mục tạm cần xóa).
    """
    if calib_dir is None:
        print("[CẢNH BÁO] Không có --calib-dir: dùng coco8.yaml (chỉ 8 ảnh COCO). "
              "Bản INT8 này CHỈ ĐỂ CHẠY THỬ, độ chính xác trên camera thật sẽ kém.")
        return "coco8.yaml", None

    d = Path(calib_dir).expanduser().resolve()
    if not d.is_dir():
        sys.exit(f"[LỖI] --calib-dir không phải thư mục: {d}")
    n_img = sum(1 for f in d.rglob("*") if f.suffix.lower() in IMG_EXTS)
    if n_img < MIN_CALIB_IMAGES:
        sys.exit(f"[LỖI] {d} chỉ có {n_img} ảnh, cần ít nhất {MIN_CALIB_IMAGES} "
                 f"(khuyến nghị 200-500 ảnh chụp từ camera thật).")
    if n_img < RECOMMENDED_CALIB_IMAGES:
        print(f"[CẢNH BÁO] Có {n_img} ảnh hiệu chỉnh; khuyến nghị 200-500 ảnh.")

    yaml = _require("yaml", "pyyaml")
    cfg = {
        "path": str(d),
        "train": ".",  # train và val cùng trỏ vào thư mục ảnh hiệu chỉnh
        "val": ".",
        "nc": len(names),
        "names": {int(k): v for k, v in names.items()},
    }
    tmp_dir = Path(tempfile.mkdtemp(prefix="calib_yaml_"))
    yaml_path = tmp_dir / "calib.yaml"
    with open(yaml_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    print(f"[INFO] Dataset hiệu chỉnh: {n_img} ảnh trong {d}")
    return str(yaml_path), tmp_dir


def export_model(imgsz: int, fmt: str, int8: bool = False, data: str | None = None) -> tuple[str, float]:
    """Gọi Ultralytics export. Tạo YOLO mới mỗi lần vì export sửa đổi model tại chỗ.

    Trả về (đường dẫn Ultralytics báo lại, thời điểm bắt đầu) để lọc file mới ở collect_outputs.
    """
    YOLO = _require("ultralytics").YOLO
    model = YOLO(WEIGHTS)
    kwargs: dict = {"format": fmt, "imgsz": imgsz}
    if fmt == "tflite":
        kwargs["int8"] = int8
        if int8 and data:
            kwargs["data"] = data
    print(f"[INFO] Export {fmt} (imgsz={imgsz}, int8={int8}) ...")
    started_at = time.time()
    try:
        result = model.export(**kwargs)
    except Exception:
        print(f"[LỖI] Export {fmt} thất bại. Kiểm tra mạng (tải trọng số/gói phụ thuộc) và các gói "
              f"export của ultralytics (với tflite: litert-torch, ai-edge-litert; "
              f"với ncnn: ncnn); chi tiết ở traceback bên dưới.", file=sys.stderr)
        raise
    return str(result), started_at


# Tensor của phần giải mã khung (sau các conv của Detect head) theo tên litert-torch đặt:
# "...Detect_<i>;<n>" (reshape/concat/decode), "DFL_dfl" (softmax DFL), "_NormalizeCoords;" (chia imgsz)
# và tensor đầu ra. Các conv của head có tên dạng "Detect_<i>/..." nên không bị khớp, vẫn INT8.
DECODE_REGEX = r".*(Detect_\d+;|DFL_dfl|_NormalizeCoords;|serving_default).*"


def _load_calib_samples(calib_dir: Path, imgsz: int) -> list:
    """Ảnh hiệu chỉnh qua đúng tiền xử lý của Pi: letterbox 114 -> RGB -> /255 -> NCHW."""
    cv2 = _require("cv2", "opencv-python")
    np = _require("numpy")
    samples = []
    for f in sorted(p for p in calib_dir.rglob("*") if p.suffix.lower() in IMG_EXTS):
        img = cv2.imread(str(f))
        if img is None:
            print(f"[CẢNH BÁO] Bỏ qua ảnh không đọc được: {f}")
            continue
        canvas, *_ = _letterbox(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), imgsz)
        x = (canvas.astype(np.float32) / 255.0).transpose(2, 0, 1)[None].copy()
        samples.append({"args_0": x})
    return samples


def quantize_int8_float_decode(float_path: Path, calib_dir: Path, imgsz: int, dst: Path) -> Path:
    """Lượng tử tĩnh INT8 (trọng số + activation) nhưng giữ phần giải mã khung ở float.

    Vì sao: activation của phần giải mã (tọa độ khung, điểm 80 lớp) dồn chung một thang INT8 nên khung
    bị lệch nhiều (mAP50-95 0.47 -> 0.25 ở imgsz 224). Các phép ở đó rất nhẹ, để float gần như không tốn
    thời gian, còn các conv nặng vẫn chạy INT8.
    """
    _require("ai_edge_quantizer", "ai-edge-quantizer", "(ultralytics tự cài khi export INT8)")
    from ai_edge_quantizer import qtyping, quantizer, recipe

    samples = _load_calib_samples(calib_dir, imgsz)
    print(f"[INFO] Lượng tử INT8 (giữ giải mã khung ở float) với {len(samples)} ảnh hiệu chỉnh ...")
    no_q = recipe.AlgorithmName.NO_QUANTIZE
    qt = quantizer.Quantizer(str(float_path))
    qt.load_quantization_recipe(recipe.static_wi8_ai8())
    for op in (qtyping.TFLOperationName.INPUT, qtyping.TFLOperationName.OUTPUT):  # vào/ra float như trước
        qt.update_quantization_recipe(regex=".*", operation_name=op, algorithm_key=no_q)
    qt.update_quantization_recipe(regex=DECODE_REGEX, operation_name=qtyping.TFLOperationName.ALL_SUPPORTED,
                                  algorithm_key=no_q)
    result = qt.calibrate({"serving_default": samples})
    qt.quantize(calibration_result=result).export_model(str(dst), overwrite=True)

    # Chép metadata (imgsz, names, ...) từ bản float để Ultralytics đọc lại được file này
    with zipfile.ZipFile(float_path) as zf:
        meta = zf.read("metadata.json") if "metadata.json" in zf.namelist() else None
    if meta is not None:
        with zipfile.ZipFile(dst, "a", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("metadata.json", meta)

    _check_decode_float(dst)
    return dst


def _check_decode_float(path: Path) -> None:
    """Bắt trường hợp bản ultralytics/litert-torch khác đổi tên tensor làm DECODE_REGEX không khớp."""
    np = _require("numpy")
    interp = _open_interpreter(path)
    tensors = {t["index"]: t for t in interp.get_tensor_details()}
    ops = interp._get_ops_details()
    softmax = [o for o in ops if o["op_name"] == "SOFTMAX"]
    convs = [o for o in ops if o["op_name"] == "CONV_2D"]
    soft_float = softmax and all(np.dtype(tensors[o["outputs"][0]]["dtype"]) == np.float32 for o in softmax)
    conv_int8 = sum(np.dtype(tensors[o["outputs"][0]]["dtype"]) == np.int8 for o in convs)
    if not soft_float or conv_int8 < len(convs) // 2:
        sys.exit(f"[LỖI] {path.name}: phần giải mã không ở float hoặc conv không còn INT8 "
                 f"(softmax float: {bool(soft_float)}, conv INT8: {conv_int8}/{len(convs)}). "
                 f"Tên tensor có thể đã đổi theo phiên bản litert-torch; xem DECODE_REGEX.")
    print(f"[INFO] Kiểm tra: softmax DFL ở float, {conv_int8}/{len(convs)} conv ở INT8")


def _open_interpreter(path: Path):
    tf = _require("tensorflow", hint="(ultralytics thường tự cài khi export TFLite)")
    interp = tf.lite.Interpreter(model_path=str(path))
    interp.allocate_tensors()
    return interp


def _probe_tflite(path: Path) -> dict:
    """Đọc thông tin input/output và các dtype tensor bên trong của một file .tflite."""
    np = _require("numpy")
    interp = _open_interpreter(path)
    inner = {np.dtype(t["dtype"]).name for t in interp.get_tensor_details()}
    return {
        "inputs": interp.get_input_details(),
        "outputs": interp.get_output_details(),
        "inner_dtypes": inner,
    }


def _classify(path: Path) -> str:
    """Phân loại file theo nội dung (không tin tên file vì khác nhau giữa các bản ultralytics)."""
    np = _require("numpy")
    if "dynamic_range" in path.name.lower():
        return "dynamic"
    info = _probe_tflite(path)
    if np.dtype(info["inputs"][0]["dtype"]).name in ("int8", "uint8"):
        return "full_int8"  # vào/ra số nguyên: dùng cho Coral
    if "int8" in info["inner_dtypes"]:
        return "int8"  # vào/ra float, bên trong INT8
    if "float16" in info["inner_dtypes"]:
        return "fp16"
    return "fp32"


def _tflite_search_dirs(export_path: Path) -> list[Path]:
    base = export_path if export_path.is_dir() else export_path.parent
    stem = Path(WEIGHTS).stem
    cands = [base, base / f"{stem}_saved_model", Path.cwd() / f"{stem}_saved_model"]
    dirs: list[Path] = []
    for d in cands:
        if d.is_dir() and d.resolve() not in dirs:
            dirs.append(d.resolve())
    return dirs


def collect_outputs(export_path: str, started_at: float, out_dir: Path, imgsz: int,
                    want: list[str], required: list[str]) -> dict[str, Path]:
    """Tìm các .tflite vừa tạo, phân loại theo nội dung rồi chép sang out_dir với tên rõ ràng.

    Vì sao: tên file khác nhau giữa các bản ultralytics (int8 / integer_quant / ...) nên không hard-code;
    chỉ lấy file mới hơn started_at để không nhặt nhầm file cũ từ lần chạy trước.
    """
    dirs = _tflite_search_dirs(Path(export_path))
    files: list[Path] = []
    for d in dirs:
        # chỉ rglob trong thư mục *_saved_model để không quét nhầm cả venv/cwd
        it = d.rglob("*.tflite") if d.name.endswith("_saved_model") else d.glob("*.tflite")
        files += [f for f in it if f.stat().st_mtime >= started_at - 2]
    files = sorted(set(files))
    if not files:
        sys.exit(f"[LỖI] Không tìm thấy file .tflite nào vừa tạo trong: {[str(d) for d in dirs]} "
                 f"(ultralytics báo: {export_path})")

    found: dict[str, Path] = {}
    for f in files:
        kind = _classify(f)
        print(f"  - {f.name}: {kind}")
        found.setdefault(kind, f)

    copied: dict[str, Path] = {}
    for kind in want:
        src = found.get(kind)
        if src is None:
            msg = f"Không có file loại '{kind}' trong các file vừa export: {[f.name for f in files]}"
            if kind in required:
                sys.exit(f"[LỖI] {msg}")
            print(f"[CẢNH BÁO] {msg}")
            continue
        dst = out_dir / f"{NAME_PREFIX}_{imgsz}_{kind}.tflite"
        shutil.copy2(src, dst)
        copied[kind] = dst
        print(f"[INFO] Đã chép {src.name} -> {dst}")
    return copied


def collect_ncnn(export_path: str, out_dir: Path, imgsz: int) -> Path:
    """Chép thư mục NCNN (.param + .bin) sang out_dir."""
    src = Path(export_path)
    if not src.is_dir():
        sys.exit(f"[LỖI] Không tìm thấy thư mục NCNN vừa export: {src}")
    dst = out_dir / f"{NAME_PREFIX}_{imgsz}_ncnn"
    shutil.copytree(src, dst, dirs_exist_ok=True)
    print(f"[INFO] Đã chép {src} -> {dst}")
    return dst


def _fmt_tensor(d: dict) -> str:
    np = _require("numpy")
    scale, zp = d["quantization"]
    q = f"scale={scale:.6g}, zero_point={zp}" if scale else "không lượng tử hóa"
    return f"{d['name']}: shape={[int(v) for v in d['shape']]}, dtype={np.dtype(d['dtype']).name}, quant=({q})"


def inspect_tflite(path: Path, imgsz: int) -> None:
    """In thông tin I/O và kiểm tra dạng output (1, 84, N).

    Vì sao: bắt sớm lỗi sai imgsz/sai layout trước khi chép sang Pi, nơi khó debug hơn nhiều.
    """
    info = _probe_tflite(path)
    print(f"\n=== {path.name} ({path.stat().st_size / 1024 ** 2:.2f} MB) ===")
    for d in info["inputs"]:
        print("  input :", _fmt_tensor(d))
    for d in info["outputs"]:
        print("  output:", _fmt_tensor(d))

    expected_n = sum((imgsz // s) ** 2 for s in (8, 16, 32))
    out_shape = tuple(int(x) for x in info["outputs"][0]["shape"])
    if out_shape != (1, 4 + NUM_CLASSES, expected_n):
        sys.exit(f"[LỖI] Output {out_shape} không đúng dạng (1, {4 + NUM_CLASSES}, {expected_n}) "
                 f"cho imgsz={imgsz}. Kiểm tra lại phiên bản ultralytics/onnx2tf.")
    print(f"  OK: output = (1, {4 + NUM_CLASSES}, {expected_n})")


def _letterbox(img_rgb, size: int):
    """Resize giữ tỉ lệ rồi đệm viền xám 114 vào giữa, trả về (ảnh, tỉ lệ, lề trái, lề trên)."""
    cv2 = _require("cv2", "opencv-python")
    np = _require("numpy")
    h, w = img_rgb.shape[:2]
    r = min(size / h, size / w)
    nw, nh = int(round(w * r)), int(round(h * r))
    resized = cv2.resize(img_rgb, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    left, top = (size - nw) // 2, (size - nh) // 2
    canvas[top:top + nh, left:left + nw] = resized
    return canvas, r, left, top


def run_test_image(model_path: Path, image_path: Path, imgsz: int, out_dir: Path) -> None:
    """Chạy thử đúng pipeline sẽ dùng trên Pi: letterbox -> TFLite -> lọc person -> NMS -> vẽ khung.

    Vì sao: xác nhận model INT8 còn phát hiện được người và biết tọa độ output ở dạng
    pixel hay 0-1 (đọc từ dữ liệu, không giả định) trước khi viết code cho Pi.
    """
    cv2 = _require("cv2", "opencv-python")
    np = _require("numpy")

    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None:
        sys.exit(f"[LỖI] Không đọc được ảnh: {image_path}")
    oh, ow = img_bgr.shape[:2]

    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    canvas, r, left, top = _letterbox(img_rgb, imgsz)
    x = (canvas.astype(np.float32) / 255.0)[None]  # (1, s, s, 3) NHWC, 0-1

    interp = _open_interpreter(model_path)
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    if np.dtype(inp["dtype"]) != np.float32 or np.dtype(out["dtype"]) != np.float32:
        sys.exit("[LỖI] run_test_image cần model có input/output float32 (bản INT8 vào/ra float).")
    # Layout input tùy cách export (LiteRT mới: NCHW, TFLite cũ: NHWC) -> đọc từ shape của model
    in_shape = tuple(int(v) for v in inp["shape"])
    if in_shape == (1, 3, imgsz, imgsz):
        x = x.transpose(0, 3, 1, 2).copy()
        print("  Input model dạng NCHW (1, 3, H, W): đã chuyển HWC -> CHW")
    elif in_shape == (1, imgsz, imgsz, 3):
        print("  Input model dạng NHWC (1, H, W, 3)")
    else:
        sys.exit(f"[LỖI] Input model {in_shape} không phải NCHW hay NHWC của imgsz={imgsz}.")

    interp.set_tensor(inp["index"], x)
    interp.invoke()
    pred = interp.get_tensor(out["index"])[0]  # (84, N)

    # Đo thời gian chỉ riêng invoke(); lần chạy trên đã đóng vai trò khởi động
    times = []
    for _ in range(N_TIMED_RUNS):
        t = time.perf_counter()
        interp.invoke()
        times.append(time.perf_counter() - t)

    print(f"\n=== Chạy thử {image_path.name} ({ow}x{oh}) ===")
    boxes, scores = pred[:4].astype(np.float32), pred[4]  # dòng 4 = điểm lớp 0 (person)
    for name, row in zip(("cx", "cy", "w", "h"), boxes):
        print(f"  {name}: min={row.min():.4f}  max={row.max():.4f}")
    if float(boxes.max()) <= 2.0:
        print("  -> max <= 2: tọa độ đã chuẩn hóa 0-1, nhân với imgsz")
        boxes = boxes * imgsz
    else:
        print("  -> max > 2: tọa độ là pixel trong ảnh imgsz x imgsz")

    mask = scores >= CONF_THRES
    cx, cy, bw, bh = boxes[:, mask]
    sc = scores[mask]
    kept: list[int] = []
    if sc.size:
        rects = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1).tolist()
        idx = cv2.dnn.NMSBoxes(rects, sc.tolist(), CONF_THRES, IOU_THRES)
        kept = np.array(idx).flatten().astype(int).tolist()
    print(f"  Khung có score >= {CONF_THRES}: {int(mask.sum())}; sau NMS (IoU {IOU_THRES}): {len(kept)}")

    for i in kept:
        # bỏ letterbox: trừ lề rồi chia tỉ lệ, kẹp vào biên ảnh gốc
        x1 = int(np.clip((cx[i] - bw[i] / 2 - left) / r, 0, ow - 1))
        y1 = int(np.clip((cy[i] - bh[i] / 2 - top) / r, 0, oh - 1))
        x2 = int(np.clip((cx[i] + bw[i] / 2 - left) / r, 0, ow - 1))
        y2 = int(np.clip((cy[i] + bh[i] / 2 - top) / r, 0, oh - 1))
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_bgr, f"person {sc[i]:.2f}", (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

    result_path = out_dir / "test_result.jpg"
    cv2.imwrite(str(result_path), img_bgr)
    print(f"  Phát hiện {len(kept)} người -> {result_path}")
    print(f"  Thời gian inference TB ({N_TIMED_RUNS} lần): {1000 * sum(times) / len(times):.1f} ms "
          f"(chỉ tham khảo trên laptop, số thật phải đo trên Pi)")


def print_summary(out_dir: Path) -> None:
    """In danh sách file kết quả và lệnh scp mẫu để chép sang Pi."""
    print(f"\n=== Kết quả trong {out_dir} ===")
    to_copy = []
    for p in sorted(out_dir.iterdir()):
        if p.is_dir():
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            print(f"  {p.name}/  ({size / 1024 ** 2:.2f} MB)")
            to_copy.append(p)
        else:
            print(f"  {p.name}  ({p.stat().st_size / 1024 ** 2:.2f} MB)")
            if p.suffix == ".tflite":
                to_copy.append(p)
    if to_copy:
        paths = " ".join(shlex.quote(str(p)) for p in to_copy)
        print("\nChép sang Pi (sửa user/địa chỉ cho đúng):")
        print(f"  scp -r {paths} pi@raspberrypi.local:~/security-cam/models/")


def main() -> None:
    global WEIGHTS, NAME_PREFIX
    args = parse_args()
    WEIGHTS, NAME_PREFIX = args.weights, args.name_prefix
    if WEIGHTS != "yolov8n.pt" and not Path(WEIGHTS).is_file():
        sys.exit(f"[LỖI] Không thấy --weights: {WEIGHTS}")
    if args.imgsz <= 0 or args.imgsz % 32 != 0:
        sys.exit(f"[LỖI] --imgsz phải là số dương chia hết cho 32 (nhận {args.imgsz}), ví dụ 320, 416, 640.")
    if args.test_image and not Path(args.test_image).is_file():
        sys.exit(f"[LỖI] Không thấy --test-image: {args.test_image}")

    # Kiểm tra thư viện trước để không phải chờ export xong mới báo thiếu
    ultralytics = _require("ultralytics")
    _require("tensorflow", hint="(ultralytics thường tự cài khi export TFLite)")
    if args.test_image:
        _require("cv2", "opencv-python")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    names = ultralytics.YOLO(WEIGHTS).names
    if names.get(0) != "person":
        print(f"[CẢNH BÁO] Lớp 0 của model là '{names.get(0)}', không phải 'person'.")

    tmp_dir = None
    copied: dict[str, Path] = {}
    ncnn_dir = None
    try:
        data, tmp_dir = prepare_calib_yaml(args.calib_dir, names)

        if args.calib_dir and not args.quantize_decode:
            # Export float trước, rồi tự lượng tử với giải mã khung giữ float
            res, t0 = export_model(args.imgsz, "tflite", int8=False)
            fp32 = collect_outputs(res, t0, out_dir, args.imgsz, want=["fp32"], required=["fp32"])["fp32"]
            dst = out_dir / f"{NAME_PREFIX}_{args.imgsz}_int8.tflite"
            copied["int8"] = quantize_int8_float_decode(fp32, Path(args.calib_dir).expanduser().resolve(),
                                                        args.imgsz, dst)
            if args.also_fp32:
                copied["fp32"] = fp32
            else:
                fp32.unlink()
        else:
            if not args.calib_dir and not args.quantize_decode:
                print("[CẢNH BÁO] Không có --calib-dir nên dùng cách lượng tử toàn bộ của Ultralytics.")
            res, t0 = export_model(args.imgsz, "tflite", int8=True, data=data)
            copied.update(collect_outputs(res, t0, out_dir, args.imgsz,
                                          want=["int8", "full_int8"], required=["int8"]))

        if args.also_fp32 and "fp32" not in copied:
            res, t0 = export_model(args.imgsz, "tflite", int8=False)
            copied.update(collect_outputs(res, t0, out_dir, args.imgsz,
                                          want=["fp32"], required=["fp32"]))

        if args.also_ncnn:
            res, _ = export_model(args.imgsz, "ncnn")
            ncnn_dir = collect_ncnn(res, out_dir, args.imgsz)
    finally:
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    for path in copied.values():
        inspect_tflite(path, args.imgsz)

    if args.test_image:
        run_test_image(copied["int8"], Path(args.test_image), args.imgsz, out_dir)

    print_summary(out_dir)


if __name__ == "__main__":
    main()
