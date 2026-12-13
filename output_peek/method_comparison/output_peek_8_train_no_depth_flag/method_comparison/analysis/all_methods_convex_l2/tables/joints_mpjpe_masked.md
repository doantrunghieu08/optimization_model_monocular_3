## MPJPE theo khớp (mm, masked, gộp mọi sequence, cặp chung)

| khớp | cặp | mono | Naive | Adaptive-Naive | MUC | Convex-L2 |
|---|---|---|---|---|---|---|
| cổ (giữa 2 vai) | 5218 | 82.36 | 82.69 | 82.58 | 94.62 | 73.19 |
| vai trái | 5218 | 89.67 | 90.13 | 89.88 | 107.91 | 79.80 |
| vai phải | 5218 | 93.70 | 93.52 | 93.72 | 110.26 | 81.91 |
| khuỷu trái | 5218 | 137.34 | 133.02 | 132.82 | 143.23 | 119.96 |
| khuỷu phải | 5218 | 144.39 | 140.47 | 140.24 | 139.65 | 127.58 |
| cổ tay trái | 5218 | 167.72 | 158.50 | 158.17 | 167.91 | 141.33 |
| cổ tay phải | 5218 | 175.87 | 166.02 | 165.81 | 166.43 | 148.21 |
| hông trái | 5218 | 51.47 | 51.50 | 51.46 | 51.60 | 49.79 |
| hông phải | 5218 | 51.47 | 51.50 | 51.46 | 51.60 | 49.79 |
| gối trái | 5218 | 89.24 | 88.19 | 89.29 | 113.11 | 78.75 |
| gối phải | 5218 | 90.02 | 88.76 | 90.39 | 113.31 | 78.95 |
| cổ chân trái | 5218 | 118.85 | 117.21 | 120.58 | 141.02 | 104.94 |
| cổ chân phải | 5218 | 116.42 | 115.29 | 118.63 | 148.74 | 101.40 |

Trung bình theo cặp của sai số từng khớp (cùng frame với sai số chung). Sai số chung ở bảng abs_ là trung bình trên nhóm khớp ưu tiên (priority1) của bộ chấm nên không bằng trung bình cộng các khớp ở đây; cổ = trung điểm hai vai, chỉ để báo cáo. In đậm: phương pháp dung hợp tốt nhất của hàng. MPJPE bỏ master ngoại lai như report_c123.
