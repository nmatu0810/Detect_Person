#!/usr/bin/env python3
"""Fine-tune YOLOv8n phát hiện người trên dataset "Surveillance Images for person detection".

Dataset: Roboflow vnpt-wm4cs/person-2ktoq v3 (Kaggle: luiscrmartins/surveillance-images-for-person-detection),
6603 ảnh camera giám sát trong văn phòng, 1 lớp "object" (= người), giấy phép gốc CC BY 4.0.

Quy trình (mỗi bước là một lệnh con):
    prepare   kiểm tra + làm sạch dữ liệu, chia train/val/test KHÔNG rò rỉ, sinh báo cáo và gói export_kit.zip
    evaluate  đo một model (.pt hoặc .tflite) trên tập val/test, lưu số liệu ra JSON
    train     fine-tune từ yolov8n.pt (chọn best.pt theo val, không đụng tới test)
    compare   gộp các JSON thành bảng so sánh kèm khoảng tin cậy bootstrap

Chạy trên Colab (GPU) hoặc laptop:
    pip install ultralytics kagglehub
    python finetune_person.py prepare  --out /content/person_ds
    python finetune_person.py evaluate --weights yolov8n.pt --tag baseline_pt --dataset-dir /content/person_ds
    python finetune_person.py train    --dataset-dir /content/person_ds
    python finetune_person.py evaluate --weights runs/ft_person/weights/best.pt --tag ft_pt --dataset-dir /content/person_ds
    python finetune_person.py compare  --tags baseline_pt ft_pt
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import importlib
import json
import random
import shutil
import sys
import time
from pathlib import Path

KAGGLE_HANDLE = "luiscrmartins/surveillance-images-for-person-detection"
BASE_WEIGHTS = "yolov8n.pt"
SPLITS = ("train", "val", "test")
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MATCH_IOU = 0.5          # IoU để coi một khung dự đoán là khớp với nhãn thật
MIN_BOX_SIDE = 1e-3      # cạnh khung (chuẩn hóa) nhỏ hơn mức này coi là nhãn rác
SIZE_BUCKETS = ((0.0, 0.005, "nhỏ (<0.5% ảnh)"), (0.005, 0.03, "vừa (0.5-3%)"), (0.03, 1.01, "lớn (>=3%)"))


def _require(module: str, pip_name: str | None = None):
    """Import module, thiếu thì báo cách cài thay vì in traceback dài."""
    try:
        return importlib.import_module(module)
    except ImportError:
        sys.exit(f"[LỖI] Thiếu thư viện '{module}'. Cài bằng: pip install {pip_name or module}")


# ---------------------------------------------------------------- prepare ----

def locate_pairs(src: str | None) -> list[tuple[Path, Path]]:
    """Tìm các cặp (thư mục ảnh, thư mục nhãn); tải từ Kaggle nếu chưa có --src.

    Gộp mọi split có sẵn vào một kho chung vì ta tự chia lại theo nhóm ảnh gần trùng.
    """
    if src is None:
        kagglehub = _require("kagglehub")
        print(f"[INFO] Tải dataset từ Kaggle: {KAGGLE_HANDLE} (~1.3 GB)")
        src = kagglehub.dataset_download(KAGGLE_HANDLE)
    root = Path(src)
    pairs = [(d, d.parent / "labels") for d in sorted(root.rglob("images")) if (d.parent / "labels").is_dir()]
    if not pairs:
        sys.exit(f"[LỖI] Không thấy cặp thư mục images/labels trong {root}")
    return pairs


def parse_label_file(path: Path, issues: collections.Counter, classes_seen: set):
    """Đọc nhãn YOLO, sửa/loại dòng lỗi và đếm vào `issues`. Trả về [(cx, cy, w, h)] chuẩn hóa, None nếu thiếu file.

    Vì sao: dữ liệu thực tế hay có dòng đa giác, tọa độ ngoài ảnh, khung rỗng, khung trùng lặp; nếu để nguyên
    sẽ làm loss/metric sai mà không báo lỗi.
    """
    if not path.is_file():
        issues["thiếu file nhãn (loại ảnh)"] += 1
        return None
    boxes, seen = [], set()
    for line in path.read_text().splitlines():
        tok = line.split()
        if not tok:
            continue
        try:
            vals = [float(v) for v in tok]
            if len(tok) == 5:
                cls, cx, cy, w, h = vals
                x1, y1, x2, y2 = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            elif len(tok) >= 7 and len(tok) % 2 == 1:  # đa giác (nhãn segmentation) -> hộp bao
                cls, xs, ys = vals[0], vals[1::2], vals[2::2]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)
                issues["dòng đa giác -> chuyển thành hộp"] += 1
            else:
                issues["dòng sai định dạng (bỏ)"] += 1
                continue
        except ValueError:
            issues["dòng không đọc được (bỏ)"] += 1
            continue
        classes_seen.add(int(cls))
        cx1, cy1, cx2, cy2 = (min(max(v, 0.0), 1.0) for v in (x1, y1, x2, y2))
        if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2) and max(abs(a - b) for a, b in
                                                          zip((cx1, cy1, cx2, cy2), (x1, y1, x2, y2))) > 1e-6:
            issues["khung vượt biên ảnh (đã cắt về trong ảnh)"] += 1
        w, h = cx2 - cx1, cy2 - cy1
        if w < MIN_BOX_SIDE or h < MIN_BOX_SIDE:
            issues["khung rỗng/quá nhỏ (bỏ)"] += 1
            continue
        key = tuple(round(v, 5) for v in (cx1, cy1, cx2, cy2))
        if key in seen:
            issues["khung trùng lặp trong cùng ảnh (bỏ)"] += 1
            continue
        seen.add(key)
        boxes.append(((cx1 + cx2) / 2, (cy1 + cy2) / 2, w, h))
    return boxes


def fingerprint(path: Path):
    """Giải mã ảnh thu nhỏ 1/8 (nhanh) rồi trả về (dHash 64-bit, ảnh xám 64x36, độ sáng TB 0-255); None nếu ảnh hỏng.

    dHash để gom ảnh gần trùng; ảnh xám 64x36 để phân biệt "gần trùng" với "y hệt từng điểm ảnh"; độ sáng để
    kiểm tra thiên lệch mẫu (thiếu ảnh tối).
    """
    cv2, np = _require("cv2", "opencv-python"), _require("numpy")
    g = cv2.imread(str(path), cv2.IMREAD_REDUCED_GRAYSCALE_8)
    if g is None:
        return None
    small = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA)
    h = np.packbits((small[:, 1:] > small[:, :-1]).flatten()).view(np.uint64)[0]
    return h, cv2.resize(g, (64, 36), interpolation=cv2.INTER_AREA), float(g.mean())


_POPCOUNT = None


def _popcount_table():
    global _POPCOUNT
    if _POPCOUNT is None:
        _POPCOUNT = _require("numpy").array([bin(i).count("1") for i in range(256)], dtype="uint8")
    return _POPCOUNT


def hamming_to(H, h):
    """Khoảng cách Hamming từ hash h tới mọi hash trong mảng H."""
    np = _require("numpy")
    x = np.bitwise_xor(H, h).view(np.uint8).reshape(-1, 8)
    return _popcount_table()[x].sum(axis=1)


def group_near_duplicates(H, thr: int) -> list[int]:
    """Gom ảnh có khoảng cách hash <= thr vào cùng nhóm (union-find); trả về nhóm của từng ảnh."""
    np = _require("numpy")
    n = len(H)
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n - 1):
        d = hamming_to(H[i + 1:], H[i])
        for j in np.nonzero(d <= thr)[0] + i + 1:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[ri] = rj
    return [find(i) for i in range(n)]


def assign_splits(groups: list[int], box_bin: list[int], br_bin: list[int], ratios, seed: int, tries: int = 15000):
    """Chia NHÓM ảnh (không chia từng ảnh) vào train/val/test, thử nhiều lần xáo trộn và chọn lần cân bằng nhất.

    Vì sao: ảnh gần trùng mà nằm ở hai tập khác nhau thì test chỉ đo khả năng "nhớ lại", số liệu cao giả. Và nếu
    chỉ cân số ảnh thì một tập có thể toàn cảnh đông người hoặc toàn cảnh sáng; nên độ lệch tính cả tỉ lệ ảnh,
    phân bố số người mỗi ảnh (0,1,2,3,4+) và phân bố độ sáng (tối/mờ/bình thường/sáng) so với toàn bộ dữ liệu.
    """
    np = _require("numpy")
    uniq, gidx = np.unique(groups, return_inverse=True)
    gsize = np.bincount(gidx)
    n = len(groups)
    g_box = np.zeros((len(uniq), 5))
    g_br = np.zeros((len(uniq), 4))
    np.add.at(g_box, (gidx, np.asarray(box_bin)), 1)
    np.add.at(g_br, (gidx, np.asarray(br_bin)), 1)
    glob_box, glob_br = g_box.sum(0) / n, g_br.sum(0) / n
    sizes = gsize.tolist()
    target = [r * n for r in ratios]
    best = None
    for t in range(tries):
        order = list(range(len(uniq)))
        random.Random(seed * 100003 + t).shuffle(order)
        filled = [0.0, 0.0, 0.0]
        ga = np.empty(len(uniq), dtype=int)
        for g in order:
            k = max(range(3), key=lambda q: (target[q] - filled[q]) / target[q])
            ga[g] = k
            filled[k] += sizes[g]
        score = 0.0
        for k in range(3):
            m = ga == k
            if not m.any():
                score += 10
                continue
            ns = gsize[m].sum()
            score += 2 * abs(ns / n - ratios[k]) + np.abs(g_box[m].sum(0) / ns - glob_box).sum() \
                + 0.5 * np.abs(g_br[m].sum(0) / ns - glob_br).sum()
        if best is None or score < best[0]:
            best = (score, ga.copy())
    return best[1][gidx].tolist()


def make_yaml(dataset_dir: Path) -> Path:
    """Sinh data.yaml cho Ultralytics (đường dẫn tuyệt đối theo máy hiện tại), names lấy từ model gốc 80 lớp.

    Vì sao 80 lớp: giữ nguyên đầu ra 84 x N của model gốc để so baseline/fine-tune cùng một cách đo và không phải
    sửa code trên Pi; chỉ lớp 0 (person) có nhãn.
    """
    yaml = _require("yaml", "pyyaml")
    YOLO = _require("ultralytics").YOLO
    names = YOLO(BASE_WEIGHTS).names
    dataset_dir = dataset_dir.resolve()
    existing = [s for s in SPLITS if (dataset_dir / "images" / s).is_dir()]
    if not existing:
        sys.exit(f"[LỖI] {dataset_dir}/images/{{train,val,test}} không tồn tại. Chạy prepare trước.")
    cfg = {"path": str(dataset_dir), "nc": len(names), "names": {int(k): v for k, v in names.items()}}
    for s in SPLITS:  # split thiếu thì trỏ tạm vào split có sẵn (Ultralytics đòi đủ khóa train/val)
        cfg[s] = f"images/{s if s in existing else existing[0]}"
    path = dataset_dir / "data.yaml"
    path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def box_area_percentiles(areas):
    np = _require("numpy")
    if not len(areas):
        return {}
    return {f"p{q}": round(float(np.percentile(areas, q)), 5) for q in (5, 25, 50, 75, 95)}


def find_label_conflicts(records, H, max_diff: float = 0.5):
    """Cặp ảnh y hệt từng điểm ảnh (hash giống hệt và ảnh thu nhỏ lệch < max_diff) nhưng số khung nhãn khác nhau.

    Vì sao: cùng một ảnh mà người gán nhãn đánh khác nhau thì model nhận tín hiệu mâu thuẫn, và nếu rơi vào tập
    test thì điểm đo sai. Chỉ đánh dấu để xem lại, không tự xóa vì có thể một trong hai bản mới đúng.
    """
    np = _require("numpy")
    out = []
    for i in range(len(H) - 1):
        d = hamming_to(H[i + 1:], H[i])
        for j in np.nonzero(d == 0)[0] + i + 1:
            j = int(j)
            if len(records[i]["boxes"]) != len(records[j]["boxes"]) and \
                    np.abs(records[i]["thumb"].astype(np.float32) - records[j]["thumb"]).mean() < max_diff:
                out.append((records[i]["path"].name, len(records[i]["boxes"]), records[j]["path"].name, len(records[j]["boxes"])))
    return out


BRIGHTNESS_BINS = (("toi", 0, 50), ("mo", 50, 90), ("binh_thuong", 90, 130), ("sang", 130, 256))


def eda_summary(records) -> dict:
    """Thống kê mô tả theo tập (EDA): độ sáng, số khung mỗi ảnh, kích thước ảnh gốc."""
    np = _require("numpy")
    out = {}
    for s in SPLITS:
        rs = [r for r in records if r["split"] == s]
        br = np.array([r["bright"] for r in rs]) if rs else np.array([0.0])
        cnt = collections.Counter(min(len(r["boxes"]), 4) for r in rs)
        out[s] = {"do_sang": {name: int(((br >= lo) & (br < hi)).sum()) for name, lo, hi in BRIGHTNESS_BINS},
                  "do_sang_trung_binh": round(float(br.mean()), 1),
                  "khung_moi_anh": {**{str(k): cnt.get(k, 0) for k in range(4)}, "4+": cnt.get(4, 0)},
                  "kich_thuoc_anh_goc": dict(collections.Counter(f"{w}x{h}" for w, h in (r["size"] for r in rs)).most_common(5))}
    return out


def bias_warnings(records, eda) -> list[str]:
    """Cảnh báo thiên lệch mẫu dựa trên số liệu EDA (không sửa dữ liệu, chỉ nói rõ giới hạn)."""
    n = len(records)
    dark = sum(eda[s]["do_sang"]["toi"] for s in SPLITS)
    warns = []
    if dark / n < 0.02:
        warns.append(f"Chỉ {dark}/{n} ảnh ({100 * dark / n:.2f}%) là ảnh tối: dataset gần như không có ban đêm, model "
                     f"không được huấn luyện hay kiểm chứng cho điều kiện thiếu sáng.")
    sizes = collections.Counter(f"{w}x{h}" for w, h in (r["size"] for r in records))
    top, top_n = sizes.most_common(1)[0]
    if top_n / n > 0.9:
        warns.append(f"{100 * top_n / n:.0f}% ảnh cùng độ phân giải {top}: nguồn camera rất đồng nhất.")
    return warns


def save_eda_figure(records, path: Path) -> None:
    """Vẽ biểu đồ EDA (độ sáng, diện tích khung, số khung mỗi ảnh) theo tập; bỏ qua nếu không có matplotlib."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[CẢNH BÁO] Không có matplotlib, bỏ qua eda.png")
        return
    np = _require("numpy")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    for s, color in zip(SPLITS, ("tab:blue", "tab:orange", "tab:green")):
        rs = [r for r in records if r["split"] == s]
        ax[0].hist([r["bright"] for r in rs], bins=np.arange(0, 260, 10), alpha=0.5, density=True, label=s, color=color)
        areas = [bw * bh for r in rs for _, _, bw, bh in r["boxes"]]
        ax[1].hist(np.log10(areas), bins=30, alpha=0.5, density=True, label=s, color=color)
        cnt = collections.Counter(min(len(r["boxes"]), 6) for r in rs)
        ax[2].plot(range(7), [cnt.get(k, 0) / len(rs) for k in range(7)], marker="o", label=s, color=color)
    ax[0].set(title="Độ sáng ảnh (0=tối, 255=sáng)", xlabel="độ sáng trung bình", ylabel="mật độ")
    ax[1].set(title="Diện tích khung / diện tích ảnh", xlabel="log10(diện tích)")
    ax[2].set(title="Số người mỗi ảnh (6 = 6 trở lên)", xlabel="số khung", ylabel="tỉ lệ ảnh")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def cmd_prepare(args) -> None:
    cv2, np = _require("cv2", "opencv-python"), _require("numpy")
    out = Path(args.out).resolve()
    if (out / "images").exists():
        sys.exit(f"[LỖI] {out}/images đã tồn tại; xóa thư mục hoặc dùng --out khác để tránh trộn dữ liệu cũ.")

    # 1) Thu thập ảnh + nhãn, làm sạch nhãn
    items, issues, classes_seen = [], collections.Counter(), set()
    for img_dir, lbl_dir in locate_pairs(args.src):
        for p in sorted(img_dir.iterdir()):
            if p.suffix.lower() in IMG_EXTS:
                items.append((p, lbl_dir / (p.stem + ".txt")))
    print(f"[1/5] Tìm thấy {len(items)} ảnh. Kiểm tra nhãn và ảnh ...")
    records, dropped = [], collections.Counter()
    stems = set()
    for p, lf in items:
        if p.stem in stems:
            dropped["trùng tên file"] += 1
            continue
        stems.add(p.stem)
        boxes = parse_label_file(lf, issues, classes_seen)
        if boxes is None:
            dropped["thiếu file nhãn"] += 1
            continue
        fp = fingerprint(p)
        if fp is None:
            dropped["ảnh hỏng/không đọc được"] += 1
            continue
        records.append({"path": p, "label": lf, "boxes": boxes, "hash": fp[0], "thumb": fp[1], "bright": fp[2]})
    if classes_seen - {0}:
        sys.exit(f"[LỖI] Nhãn có lớp {sorted(classes_seen)}, chỉ mong đợi một lớp id 0. "
                 f"Dataset này khác dự kiến, cần xem lại cách ánh xạ lớp.")
    print(f"      Giữ {len(records)} ảnh; loại: {dict(dropped) or 'không'}")
    print(f"      Vấn đề nhãn đã xử lý: {dict(issues) or 'không'}")

    # 2) Loại ảnh trùng byte-by-byte
    # Bản kê dữ liệu gốc (không sửa gì lên dữ liệu gốc): mã băm từng ảnh/nhãn để tái lập và phát hiện thay đổi
    Image = _require("PIL.Image", "pillow")
    seen_md5, uniq, raw_rows = {}, [], [("name", "md5_image", "md5_label", "width", "height")]
    for r in records:
        m = hashlib.md5(r["path"].read_bytes()).hexdigest()
        with Image.open(r["path"]) as im0:
            r["size"] = im0.size
        raw_rows.append((r["path"].name, m, hashlib.md5(r["label"].read_bytes()).hexdigest(), *r["size"]))
        if m in seen_md5:
            dropped["trùng byte-by-byte"] += 1
            continue
        seen_md5[m] = 1
        uniq.append(r)
    records = uniq
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "raw_manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows(raw_rows)
    raw_fingerprint = hashlib.sha256((out / "raw_manifest.csv").read_bytes()).hexdigest()

    # 3) Gom nhóm ảnh gần trùng rồi chia theo nhóm
    H = np.array([r["hash"] for r in records], dtype=np.uint64)
    print(f"[2/5] Gom nhóm ảnh gần trùng (khoảng cách hash <= {args.dup_hamming}) ...")
    groups = group_near_duplicates(H, args.dup_hamming)
    sizes = sorted(collections.Counter(groups).values(), reverse=True)
    print(f"      {len(sizes)} nhóm; 5 nhóm lớn nhất: {sizes[:5]} ({100 * sizes[0] / len(records):.1f}% ảnh trong nhóm lớn nhất)")
    box_bin = [min(len(r["boxes"]), 4) for r in records]
    br_bin = np.digitize([r["bright"] for r in records], [lo for _, lo, _ in BRIGHTNESS_BINS[1:]]).tolist()
    assign = assign_splits(groups, box_bin, br_bin, args.ratios, args.seed, args.split_tries)
    for r, k, g in zip(records, assign, groups):
        r["split"], r["group"] = SPLITS[k], g

    # 4) Kiểm tra rò rỉ: khoảng cách hash nhỏ nhất giữa val/test và train
    train_idx = [i for i, r in enumerate(records) if r["split"] == "train"]
    leak = {}
    for s in ("val", "test"):
        idx = [i for i, r in enumerate(records) if r["split"] == s]
        mins = [int(hamming_to(H[train_idx], H[i]).min()) for i in idx]
        leak[s] = {"min_hamming_to_train": min(mins), "so_anh_gan_trung_voi_train": sum(m <= args.dup_hamming for m in mins)}
    print(f"[3/5] Kiểm tra rò rỉ train<->val/test: {leak}")
    conflicts = find_label_conflicts(records, H)
    n_conf_images = len({c[0] for c in conflicts} | {c[2] for c in conflicts})
    print(f"      Xung đột nhãn: {len(conflicts)} cặp ảnh y hệt từng điểm ảnh nhưng số khung nhãn khác nhau ({n_conf_images} ảnh liên quan)")
    if any(v["so_anh_gan_trung_voi_train"] for v in leak.values()):
        sys.exit("[LỖI] Còn ảnh gần trùng giữa train và val/test, việc chia nhóm bị sai.")

    # 5) Ghi ảnh (thu về cạnh dài max-side) + nhãn + manifest
    print(f"[4/5] Ghi dataset ra {out} (thu ảnh về cạnh dài {args.max_side}px) ...")
    for s in SPLITS:
        (out / "images" / s).mkdir(parents=True, exist_ok=True)
        (out / "labels" / s).mkdir(parents=True, exist_ok=True)
    stats = {s: {"anh": 0, "anh_co_nguoi": 0, "anh_nen": 0, "khung": 0, "nhom": set(), "dien_tich": []} for s in SPLITS}
    manifest = []
    for n, r in enumerate(records, 1):
        im = cv2.imread(str(r["path"]))
        if im is None:
            dropped["ảnh hỏng khi ghi"] += 1
            continue
        h, w = im.shape[:2]
        if max(h, w) > args.max_side:
            sc = args.max_side / max(h, w)
            im = cv2.resize(im, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
        s = r["split"]
        name = r["path"].stem
        cv2.imwrite(str(out / "images" / s / f"{name}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / s / f"{name}.txt").write_text(
            "".join(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for cx, cy, bw, bh in r["boxes"]))
        st = stats[s]
        st["anh"] += 1
        st["anh_co_nguoi" if r["boxes"] else "anh_nen"] += 1
        st["khung"] += len(r["boxes"])
        st["nhom"].add(r["group"])
        st["dien_tich"] += [bw * bh for _, _, bw, bh in r["boxes"]]
        manifest.append((name, s, r["group"], len(r["boxes"])))
        if n % 1000 == 0:
            print(f"      {n}/{len(records)}")
    with open(out / "split_manifest.csv", "w", newline="") as f:
        csv.writer(f).writerows([("name", "split", "group", "n_boxes"), *manifest])
    make_yaml(out)

    # 6) Báo cáo + gói export (test + ảnh hiệu chỉnh INT8)
    total = sum(st["anh"] for st in stats.values())
    report = {"nguon": KAGGLE_HANDLE, "giay_phep_goc": "CC BY 4.0 (Roboflow vnpt-wm4cs/person-2ktoq v3)",
              "seed": args.seed, "ti_le_chia": list(args.ratios), "dup_hamming": args.dup_hamming, "max_side": args.max_side,
              "anh_ban_dau": len(items), "anh_bi_loai": dict(dropped), "van_de_nhan_da_xu_ly": dict(issues),
              "ro_ri_train_vs_val_test": leak, "tap": {}}
    lines = ["| Tập | Ảnh | % | Ảnh có người | Ảnh nền | Khung | Số nhóm | Diện tích khung/ảnh (p5/p50/p95) |", "|---|---|---|---|---|---|---|---|"]
    for s in SPLITS:
        st = stats[s]
        pct = box_area_percentiles(st["dien_tich"])
        report["tap"][s] = {k: (len(v) if k == "nhom" else v) for k, v in st.items() if k != "dien_tich"} | {"phan_vi_dien_tich_khung": pct}
        lines.append(f"| {s} | {st['anh']} | {100 * st['anh'] / total:.1f} | {st['anh_co_nguoi']} | {st['anh_nen']} | {st['khung']} | "
                     f"{len(st['nhom'])} | {pct.get('p5')}/{pct.get('p50')}/{pct.get('p95')} |")
    eda = eda_summary(records)
    warnings = bias_warnings(records, eda)
    report |= {"dau_van_tay_du_lieu_goc_sha256": raw_fingerprint, "eda": eda, "canh_bao_thien_lech": warnings,
               "xung_dot_nhan": {"so_cap": len(conflicts), "so_anh_lien_quan": n_conf_images,
                                 "ghi_chu": "chỉ đánh dấu để xem lại bằng tay (label_conflicts.csv), không tự xóa"}}
    with open(out / "label_conflicts.csv", "w", newline="") as f:
        csv.writer(f).writerows([("image_a", "n_boxes_a", "image_b", "n_boxes_b"), *conflicts])
    lines += ["", "### Độ sáng ảnh (thang 0-255) theo tập", "", "| Tập | Tối (<50) | Mờ (50-90) | Bình thường (90-130) | Sáng (>=130) | Trung bình |", "|---|---|---|---|---|---|"]
    for s in SPLITS:
        b = eda[s]["do_sang"]
        lines.append(f"| {s} | {b['toi']} | {b['mo']} | {b['binh_thuong']} | {b['sang']} | {eda[s]['do_sang_trung_binh']} |")
    lines += ["", "### Số khung người mỗi ảnh theo tập", "", "| Tập | 0 | 1 | 2 | 3 | 4+ |", "|---|---|---|---|---|---|"]
    for s in SPLITS:
        k = eda[s]["khung_moi_anh"]
        lines.append(f"| {s} | {k['0']} | {k['1']} | {k['2']} | {k['3']} | {k['4+']} |")
    lines += ["", f"Xung đột nhãn (ảnh y hệt, nhãn khác nhau): {len(conflicts)} cặp, {n_conf_images} ảnh; xem `label_conflicts.csv`.",
              f"Dấu vân tay dữ liệu gốc (sha256 của raw_manifest.csv): `{raw_fingerprint}`"]
    if warnings:
        lines += ["", "### Cảnh báo thiên lệch mẫu", ""] + [f"- {w}" for w in warnings]
    (out / "dataset_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (out / "dataset_report.md").write_text("\n".join(lines) + "\n")
    save_eda_figure(records, out / "eda.png")
    print("\n" + "\n".join(lines))

    print("[5/5] Tạo export_kit.zip (tập test + ảnh hiệu chỉnh INT8) ...")
    kit = out / "kit"
    for sub in ("images/test", "labels/test", "calib_images"):
        (kit / sub).mkdir(parents=True, exist_ok=True)
    for f in (out / "images" / "test").iterdir():
        shutil.copy2(f, kit / "images/test" / f.name)
        shutil.copy2(out / "labels" / "test" / (f.stem + ".txt"), kit / "labels/test" / (f.stem + ".txt"))
    train_imgs = sorted((out / "images" / "train").iterdir())
    for f in random.Random(args.seed).sample(train_imgs, min(args.calib_n, len(train_imgs))):
        shutil.copy2(f, kit / "calib_images" / f.name)
    shutil.copy2(out / "split_manifest.csv", kit / "split_manifest.csv")
    shutil.copy2(out / "dataset_report.md", kit / "dataset_report.md")
    for extra in ("eda.png", "label_conflicts.csv", "raw_manifest.csv"):
        if (out / extra).is_file():
            shutil.copy2(out / extra, kit / extra)
    zip_path = shutil.make_archive(str(out / "export_kit"), "zip", kit)
    print(f"      {zip_path} ({Path(zip_path).stat().st_size / 1e6:.0f} MB)")
    print(f"\nXong. Dataset: {out} | data.yaml: {out / 'data.yaml'}")


# ------------------------------------------------------------------ train ----

def _env_info() -> dict:
    info = {"python": sys.version.split()[0]}
    for m in ("ultralytics", "torch", "numpy", "cv2"):
        try:
            info[m] = importlib.import_module(m).__version__
        except Exception:
            pass
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có (CPU)"
    except Exception:
        pass
    return info


def cmd_train(args) -> None:
    YOLO = _require("ultralytics").YOLO
    data = make_yaml(Path(args.dataset_dir))
    runs = Path(args.runs_dir).resolve()
    print(f"[INFO] Fine-tune {BASE_WEIGHTS} | imgsz={args.imgsz} epochs={args.epochs} batch={args.batch} "
          f"patience={args.patience} seed={args.seed} fraction={args.fraction}")
    started = time.time()
    model = YOLO(BASE_WEIGHTS)
    # best.pt được chọn theo val; tập test không được dùng ở bất kỳ bước nào của train
    model.train(data=str(data), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, patience=args.patience,
                seed=args.seed, deterministic=True, project=str(runs), name=args.name, exist_ok=True,
                cache=False if str(args.cache).lower() == "false" else args.cache, workers=args.workers, fraction=args.fraction, plots=True)
    run_dir = runs / args.name
    best = run_dir / "weights" / "best.pt"
    if not best.is_file():
        sys.exit(f"[LỖI] Không thấy {best} sau khi train.")
    (run_dir / "train_info.json").write_text(json.dumps(
        {"args": {k: v for k, v in vars(args).items() if k != "fn"}, "env": _env_info(), "thoi_gian_train_phut": round((time.time() - started) / 60, 1),
         "best_pt_sha256": hashlib.sha256(best.read_bytes()).hexdigest()}, ensure_ascii=False, indent=2))
    print(f"\nXong. best.pt: {best}\nĐường cong train: {run_dir / 'results.png'} | số liệu từng epoch: {run_dir / 'results.csv'}")


# --------------------------------------------------------------- evaluate ----

def _read_gt(label_path: Path, w: int, h: int):
    """Nhãn thật dạng pixel xyxy của ảnh có kích thước w x h."""
    gt = []
    if label_path.is_file():
        for ln in label_path.read_text().splitlines():
            t = ln.split()
            if len(t) == 5:
                _, cx, cy, bw, bh = (float(v) for v in t)
                gt.append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
    return gt


def _iou(a, b) -> float:
    iw, ih = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def threshold_eval(model, img_paths: list[Path], lbl_dir: Path, imgsz: int, conf: float, iou: float, device) -> tuple[dict, list]:
    """Đo ở đúng ngưỡng triển khai (conf, NMS iou): TP/FP/FN từng ảnh, khớp khung theo IoU >= 0.5.

    Vì sao: mAP không nói được "báo nhầm bao nhiêu / sót bao nhiêu" ở ngưỡng thật sự dùng trên Pi.
    """
    per_image, gt_info = [], []
    for i in range(0, len(img_paths), 64):
        chunk = img_paths[i:i + 64]
        results = model.predict([str(p) for p in chunk], imgsz=imgsz, conf=conf, iou=iou, classes=[0],
                                verbose=False, device=device)
        for p, r in zip(chunk, results):
            h, w = r.orig_shape
            gt = _read_gt(lbl_dir / (p.stem + ".txt"), w, h)
            preds = sorted(zip(r.boxes.conf.tolist(), r.boxes.xyxy.tolist()), key=lambda t: -t[0])
            matched = [False] * len(gt)
            tp = fp = 0
            for _, box in preds:
                best, bj = 0.0, -1
                for j, g in enumerate(gt):
                    if not matched[j]:
                        v = _iou(box, g)
                        if v > best:
                            best, bj = v, j
                if best >= MATCH_IOU:
                    matched[bj] = True
                    tp += 1
                else:
                    fp += 1
            per_image.append((p.name, tp, fp, len(gt) - tp, len(gt)))
            gt_info += [((g[2] - g[0]) * (g[3] - g[1]) / (w * h), m) for g, m in zip(gt, matched)]
    TP, FP, FN = (sum(r[k] for r in per_image) for k in (1, 2, 3))
    bg = [r for r in per_image if r[4] == 0]
    out = {"conf": conf, "nms_iou": iou, "TP": TP, "FP": FP, "FN": FN,
           "precision": TP / (TP + FP) if TP + FP else 0.0, "recall": TP / (TP + FN) if TP + FN else 0.0,
           "anh_nen": len(bg), "FP_tren_anh_nen": sum(r[2] for r in bg),
           "FP_moi_anh_nen": sum(r[2] for r in bg) / len(bg) if bg else None, "recall_theo_kich_thuoc": {}}
    out["f1"] = 2 * out["precision"] * out["recall"] / (out["precision"] + out["recall"]) if TP else 0.0
    for lo, hi, label in SIZE_BUCKETS:
        sel = [m for a, m in gt_info if lo <= a < hi]
        out["recall_theo_kich_thuoc"][label] = {"so_khung": len(sel), "recall": (sum(sel) / len(sel)) if sel else None}
    return out, per_image


def cmd_evaluate(args) -> None:
    ultralytics = _require("ultralytics")
    dataset = Path(args.dataset_dir).resolve()
    data = make_yaml(dataset)
    img_dir, lbl_dir = dataset / "images" / args.split, dataset / "labels" / args.split
    if not img_dir.is_dir():
        sys.exit(f"[LỖI] Không thấy {img_dir}")
    img_paths = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS)
    is_tflite = args.weights.endswith(".tflite")
    device = "cpu" if is_tflite else None
    res_dir = Path(args.results_dir)
    res_dir.mkdir(parents=True, exist_ok=True)
    weights_sha = hashlib.sha256(Path(args.weights).read_bytes()).hexdigest() if Path(args.weights).is_file() else None
    model = ultralytics.YOLO(args.weights, task="detect")

    for imgsz in args.imgsz:
        print(f"\n=== {args.tag} | {args.split} ({len(img_paths)} ảnh) | imgsz={imgsz} ===")
        m = model.val(data=str(data), split=args.split, imgsz=imgsz, batch=1 if is_tflite else args.batch,
                      conf=0.001, iou=0.6, plots=False, verbose=False, device=device)
        b = m.box
        if list(b.ap_class_index) != [0]:
            print(f"[CẢNH BÁO] Lớp có nhãn trong tập đo: {list(b.ap_class_index)} (mong đợi [0])")
        ult = {"mAP50": float(b.map50), "mAP50_95": float(b.map), "precision_maxF1": float(b.mp), "recall_maxF1": float(b.mr),
               "toc_do_ms_moi_anh": {k: round(float(v), 2) for k, v in m.speed.items()}}
        thr, per_image = threshold_eval(model, img_paths, lbl_dir, imgsz, args.conf, args.iou, device)
        print(f"  mAP50={ult['mAP50']:.4f}  mAP50-95={ult['mAP50_95']:.4f}  "
              f"| @conf {args.conf}: P={thr['precision']:.3f} R={thr['recall']:.3f} F1={thr['f1']:.3f} "
              f"FP/ảnh nền={thr['FP_moi_anh_nen']}")
        payload = {"tag": args.tag, "split": args.split, "imgsz": imgsz, "so_anh": len(img_paths),
                   "ultralytics_val": ult, "tai_nguong_trien_khai": thr,
                   "per_image": {"name": [r[0] for r in per_image], "tp": [r[1] for r in per_image],
                                 "fp": [r[2] for r in per_image], "fn": [r[3] for r in per_image]},
                   "meta": {"weights": args.weights, "weights_sha256": weights_sha, "env": _env_info(),
                            "ngay": time.strftime("%Y-%m-%d %H:%M:%S"),
                            "luu_y": "tốc độ đo trên máy này, KHÔNG phải trên Raspberry Pi"}}
        out = res_dir / f"{args.tag}__{args.split}__{imgsz}.json"
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        print(f"  -> {out}")


# ---------------------------------------------------------------- compare ----

def _bootstrap_diff(a: dict, b: dict, n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap theo ảnh (ghép cặp): khoảng tin cậy 95% cho hiệu P/R/F1 của b so với a."""
    np = _require("numpy")
    if a["per_image"]["name"] != b["per_image"]["name"]:
        return {}
    A = np.array([a["per_image"][k] for k in ("tp", "fp", "fn")]).T
    B = np.array([b["per_image"][k] for k in ("tp", "fp", "fn")]).T
    rng = np.random.default_rng(seed)

    def prf(M):
        tp, fp, fn = M.sum(axis=0)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        return np.array([p, r, 2 * p * r / (p + r) if p + r else 0.0])

    base = prf(B) - prf(A)
    diffs = np.empty((n_boot, 3))
    for i in range(n_boot):
        idx = rng.integers(0, len(A), len(A))
        diffs[i] = prf(B[idx]) - prf(A[idx])
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    return {name: (float(base[k]), float(lo[k]), float(hi[k])) for k, name in enumerate(("precision", "recall", "f1"))}


def cmd_compare(args) -> None:
    res_dir = Path(args.results_dir)
    runs = []
    for tag in args.tags:
        f = res_dir / f"{tag}__{args.split}__{args.imgsz}.json"
        if not f.is_file():
            sys.exit(f"[LỖI] Không thấy {f}. Chạy evaluate cho tag '{tag}' với --split {args.split} --imgsz {args.imgsz}.")
        runs.append(json.loads(f.read_text()))
    labels = [b[2] for b in SIZE_BUCKETS]
    conf = runs[0]["tai_nguong_trien_khai"]["conf"]
    head = (f"| Model | mAP@0.5 | mAP@0.5:0.95 | P (max-F1) | R (max-F1) | P@{conf} | R@{conf} | F1@{conf} | FP/ảnh nền | "
            + " | ".join(f"R {l}" for l in labels) + " |")
    lines = [f"Tập `{args.split}` ({runs[0]['so_anh']} ảnh), imgsz={args.imgsz}", "", head, "|" + "---|" * (head.count("|") - 1)]
    fmt = lambda v: "-" if v is None else f"{v:.3f}"
    for r in runs:
        u, t = r["ultralytics_val"], r["tai_nguong_trien_khai"]
        rk = t["recall_theo_kich_thuoc"]
        lines.append(f"| {r['tag']} | {u['mAP50']:.3f} | {u['mAP50_95']:.3f} | {u['precision_maxF1']:.3f} | {u['recall_maxF1']:.3f} | "
                     f"{t['precision']:.3f} | {t['recall']:.3f} | {t['f1']:.3f} | {fmt(t['FP_moi_anh_nen'])} | "
                     + " | ".join(f"{fmt(rk[l]['recall'])} (n={rk[l]['so_khung']})" for l in labels) + " |")
    lines += ["", f"Khoảng tin cậy 95% (bootstrap theo ảnh, ghép cặp) cho hiệu số so với `{runs[0]['tag']}` tại conf={conf}:", "",
              "| Model | ΔPrecision | ΔRecall | ΔF1 |", "|---|---|---|---|"]
    for r in runs[1:]:
        d = _bootstrap_diff(runs[0], r)
        if not d:
            lines.append(f"| {r['tag']} | (danh sách ảnh khác nhau, không ghép cặp được) | | |")
            continue
        cell = lambda k: f"{d[k][0]:+.3f} [{d[k][1]:+.3f}, {d[k][2]:+.3f}]"
        lines.append(f"| {r['tag']} | {cell('precision')} | {cell('recall')} | {cell('f1')} |")
    lines += ["", "Ghi chú: khoảng tin cậy không chứa 0 nghĩa là khác biệt có ý nghĩa thống kê trên tập này; mAP chưa có khoảng tin cậy."]
    text = "\n".join(lines)
    print(text)
    out = res_dir / f"comparison__{args.split}__{args.imgsz}.md"
    out.write_text(text + "\n", encoding="utf-8")
    print(f"\n-> {out}")


# -------------------------------------------------------------------- main ----

def main() -> None:
    p = argparse.ArgumentParser(description="Fine-tune YOLOv8n cho phát hiện người (Surveillance Images dataset).")
    sub = p.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("prepare", help="Kiểm tra, làm sạch, chia dữ liệu")
    a.add_argument("--out", required=True, help="Thư mục dataset đầu ra")
    a.add_argument("--src", help="Thư mục dataset đã tải sẵn (mặc định tự tải từ Kaggle)")
    a.add_argument("--ratios", type=float, nargs=3, default=[0.70, 0.15, 0.15], metavar=("TRAIN", "VAL", "TEST"))
    a.add_argument("--dup-hamming", type=int, default=4, help="Khoảng cách hash <= giá trị này coi là ảnh gần trùng (mặc định 4)")
    a.add_argument("--max-side", type=int, default=640, help="Thu ảnh về cạnh dài này (mặc định 640)")
    a.add_argument("--calib-n", type=int, default=300, help="Số ảnh hiệu chỉnh INT8 đưa vào export_kit (mặc định 300)")
    a.add_argument("--split-tries", type=int, default=15000, help="Số lần thử xáo trộn khi chia (càng nhiều càng cân bằng, mặc định 15000)")
    a.add_argument("--seed", type=int, default=0)
    a.set_defaults(fn=cmd_prepare)

    t = sub.add_parser("train", help="Fine-tune từ yolov8n.pt")
    t.add_argument("--dataset-dir", required=True)
    t.add_argument("--imgsz", type=int, default=224, help="Nên trùng imgsz triển khai trên Pi (mặc định 224)")
    t.add_argument("--epochs", type=int, default=60)
    t.add_argument("--batch", type=int, default=64)
    t.add_argument("--patience", type=int, default=15, help="Dừng sớm nếu val không cải thiện sau chừng này epoch")
    t.add_argument("--fraction", type=float, default=1.0, help="Chỉ dùng phần này của tập train (để chạy thử nhanh)")
    t.add_argument("--workers", type=int, default=2)
    t.add_argument("--cache", default="ram", help="ram | disk | False (mặc định ram)")
    t.add_argument("--runs-dir", default="runs")
    t.add_argument("--name", default="ft_person")
    t.add_argument("--seed", type=int, default=0)
    t.set_defaults(fn=cmd_train)

    e = sub.add_parser("evaluate", help="Đo model (.pt/.tflite) trên val/test")
    e.add_argument("--weights", required=True)
    e.add_argument("--tag", required=True, help="Tên ngắn của model trong bảng so sánh, ví dụ baseline_pt, ft_pt, ft_int8")
    e.add_argument("--dataset-dir", required=True)
    e.add_argument("--split", default="test", choices=SPLITS)
    e.add_argument("--imgsz", type=int, nargs="+", default=[224])
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--conf", type=float, default=0.4, help="Ngưỡng triển khai để đếm TP/FP/FN (mặc định 0.4)")
    e.add_argument("--iou", type=float, default=0.45, help="Ngưỡng IoU của NMS (mặc định 0.45)")
    e.add_argument("--results-dir", default="results")
    e.set_defaults(fn=cmd_evaluate)

    c = sub.add_parser("compare", help="Bảng so sánh các model đã đo")
    c.add_argument("--tags", nargs="+", required=True, help="Thứ tự: model gốc (baseline) trước, các model khác sau")
    c.add_argument("--split", default="test", choices=SPLITS)
    c.add_argument("--imgsz", type=int, default=224)
    c.add_argument("--results-dir", default="results")
    c.set_defaults(fn=cmd_compare)

    args = p.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
