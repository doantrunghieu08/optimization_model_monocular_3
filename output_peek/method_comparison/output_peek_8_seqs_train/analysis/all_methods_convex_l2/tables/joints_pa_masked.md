## PA-MPJPE theo khớp (mm, masked, gộp mọi sequence, cặp chung)

| khớp | cặp | mono | Naive | Adaptive-Naive | MUC | Convex-L2 |
|---|---|---|---|---|---|---|
| cổ (giữa 2 vai) | 5236 | 30.05 | 27.38 | 28.08 | 30.89 | 26.39 |
| vai trái | 5236 | 39.25 | 36.15 | 36.93 | 41.36 | 35.03 |
| vai phải | 5236 | 42.41 | 39.69 | 40.48 | 40.81 | 38.96 |
| khuỷu trái | 5236 | 73.97 | 67.89 | 68.84 | 61.12 | 65.14 |
| khuỷu phải | 5236 | 74.49 | 69.93 | 70.05 | 59.61 | 66.19 |
| cổ tay trái | 5236 | 99.27 | 88.33 | 88.26 | 79.61 | 81.02 |
| cổ tay phải | 5236 | 102.88 | 91.44 | 92.30 | 79.18 | 84.38 |
| hông trái | 5236 | 76.81 | 74.44 | 75.12 | 73.71 | 71.29 |
| hông phải | 5236 | 73.17 | 70.84 | 71.42 | 63.67 | 67.85 |
| gối trái | 5236 | 48.68 | 43.89 | 44.75 | 61.40 | 39.03 |
| gối phải | 5236 | 48.46 | 43.53 | 44.53 | 52.81 | 38.31 |
| cổ chân trái | 5236 | 68.13 | 60.55 | 63.36 | 62.54 | 55.34 |
| cổ chân phải | 5236 | 65.93 | 57.52 | 60.10 | 67.76 | 51.27 |

Trung bình theo cặp của sai số từng khớp (cùng frame với sai số chung). Sai số chung ở bảng abs_ là trung bình trên nhóm khớp ưu tiên (priority1) của bộ chấm nên không bằng trung bình cộng các khớp ở đây; cổ = trung điểm hai vai, chỉ để báo cáo. In đậm: phương pháp dung hợp tốt nhất của hàng.
