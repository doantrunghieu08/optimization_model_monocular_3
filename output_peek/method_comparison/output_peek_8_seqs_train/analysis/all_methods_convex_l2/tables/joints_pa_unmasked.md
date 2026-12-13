## PA-MPJPE theo khớp (mm, unmasked, gộp mọi sequence, cặp chung)

| khớp | cặp | mono | Naive | Adaptive-Naive | MUC | Convex-L2 |
|---|---|---|---|---|---|---|
| cổ (giữa 2 vai) | 5236 | 32.51 | 29.26 | 30.63 | 31.53 | 27.78 |
| vai trái | 5236 | 42.43 | 38.45 | 40.21 | 42.30 | 36.91 |
| vai phải | 5236 | 44.90 | 41.40 | 43.01 | 41.33 | 40.33 |
| khuỷu trái | 5236 | 84.17 | 78.29 | 79.45 | 68.87 | 70.23 |
| khuỷu phải | 5236 | 82.38 | 77.94 | 78.27 | 64.93 | 69.79 |
| cổ tay trái | 5236 | 114.31 | 103.26 | 104.18 | 90.87 | 89.46 |
| cổ tay phải | 5236 | 117.13 | 105.45 | 107.36 | 88.33 | 90.76 |
| hông trái | 5236 | 82.06 | 79.01 | 80.38 | 77.16 | 73.75 |
| hông phải | 5236 | 78.18 | 75.26 | 76.44 | 66.56 | 70.21 |
| gối trái | 5236 | 58.87 | 53.60 | 55.14 | 67.57 | 44.37 |
| gối phải | 5236 | 57.20 | 51.65 | 53.49 | 57.72 | 42.52 |
| cổ chân trái | 5236 | 81.21 | 72.02 | 76.64 | 70.28 | 61.14 |
| cổ chân phải | 5236 | 80.66 | 71.27 | 75.13 | 76.43 | 58.06 |

Trung bình theo cặp của sai số từng khớp (cùng frame với sai số chung). Sai số chung ở bảng abs_ là trung bình trên nhóm khớp ưu tiên (priority1) của bộ chấm nên không bằng trung bình cộng các khớp ở đây; cổ = trung điểm hai vai, chỉ để báo cáo. In đậm: phương pháp dung hợp tốt nhất của hàng.
