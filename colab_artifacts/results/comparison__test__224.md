Tập `test` (985 ảnh), imgsz=224

| Model | mAP@0.5 | mAP@0.5:0.95 | P (max-F1) | R (max-F1) | P@0.4 | R@0.4 | F1@0.4 | FP/ảnh nền | R nhỏ (<0.5% ảnh) | R vừa (0.5-3%) | R lớn (>=3%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_pt | 0.534 | 0.240 | 0.567 | 0.526 | 0.830 | 0.257 | 0.392 | 0.021 | 0.000 (n=660) | 0.237 (n=1135) | 0.723 (n=412) |
| ft_pt | 0.874 | 0.467 | 0.868 | 0.828 | 0.923 | 0.785 | 0.848 | 0.036 | 0.682 (n=660) | 0.802 (n=1135) | 0.905 (n=412) |

Khoảng tin cậy 95% (bootstrap theo ảnh, ghép cặp) cho hiệu số so với `baseline_pt` tại conf=0.4:

| Model | ΔPrecision | ΔRecall | ΔF1 |
|---|---|---|---|
| ft_pt | +0.093 [+0.065, +0.120] | +0.528 [+0.503, +0.555] | +0.456 [+0.430, +0.483] |

Ghi chú: khoảng tin cậy không chứa 0 nghĩa là khác biệt có ý nghĩa thống kê trên tập này; mAP chưa có khoảng tin cậy.
