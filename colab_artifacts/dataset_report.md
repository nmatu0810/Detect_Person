| Tập | Ảnh | % | Ảnh có người | Ảnh nền | Khung | Số nhóm | Diện tích khung/ảnh (p5/p50/p95) |
|---|---|---|---|---|---|---|---|
| train | 4593 | 69.6 | 3548 | 1045 | 8663 | 1268 | 0.00188/0.01063/0.11403 |
| val | 1025 | 15.5 | 868 | 157 | 2024 | 425 | 0.00244/0.01387/0.14852 |
| test | 985 | 14.9 | 845 | 140 | 2207 | 287 | 0.00179/0.0107/0.10525 |

### Độ sáng ảnh (thang 0-255) theo tập

| Tập | Tối (<50) | Mờ (50-90) | Bình thường (90-130) | Sáng (>=130) | Trung bình |
|---|---|---|---|---|---|
| train | 4 | 250 | 4252 | 87 | 111.0 |
| val | 2 | 54 | 943 | 26 | 112.4 |
| test | 1 | 26 | 940 | 18 | 112.9 |

### Số khung người mỗi ảnh theo tập

| Tập | 0 | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|---|
| train | 1045 | 1446 | 600 | 549 | 953 |
| val | 157 | 412 | 138 | 98 | 220 |
| test | 140 | 329 | 148 | 128 | 240 |

Xung đột nhãn (ảnh y hệt, nhãn khác nhau): 219 cặp, 164 ảnh; xem `label_conflicts.csv`.
Dấu vân tay dữ liệu gốc (sha256 của raw_manifest.csv): `ed8420b095423edae371e56977ba746efbdae5c1fce7fe298101e245a27f14f3`

### Cảnh báo thiên lệch mẫu

- Chỉ 7/6603 ảnh (0.11%) là ảnh tối: dataset gần như không có ban đêm, model không được huấn luyện hay kiểm chứng cho điều kiện thiếu sáng.
- 98% ảnh cùng độ phân giải 1920x1080: nguồn camera rất đồng nhất.
