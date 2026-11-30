Tập `test` (985 ảnh), imgsz=640

| Model | mAP@0.5 | mAP@0.5:0.95 | P (max-F1) | R (max-F1) | P@0.4 | R@0.4 | F1@0.4 | FP/ảnh nền | R nhỏ (<0.5% ảnh) | R vừa (0.5-3%) | R lớn (>=3%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline_pt | 0.890 | 0.521 | 0.869 | 0.824 | 0.906 | 0.797 | 0.848 | 0.000 | 0.671 (n=660) | 0.826 (n=1135) | 0.920 (n=412) |
| ft_pt | 0.878 | 0.510 | 0.872 | 0.817 | 0.903 | 0.800 | 0.848 | 0.114 | 0.739 (n=660) | 0.842 (n=1135) | 0.779 (n=412) |

Khoảng tin cậy 95% (bootstrap theo ảnh, ghép cặp) cho hiệu số so với `baseline_pt` tại conf=0.4:

| Model | ΔPrecision | ΔRecall | ΔF1 |
|---|---|---|---|
| ft_pt | -0.002 [-0.018, +0.012] | +0.003 [-0.015, +0.021] | +0.000 [-0.014, +0.014] |

Ghi chú: khoảng tin cậy không chứa 0 nghĩa là khác biệt có ý nghĩa thống kê trên tập này; mAP chưa có khoảng tin cậy.
