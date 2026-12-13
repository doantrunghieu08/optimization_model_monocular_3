## MPJPE theo khớp (mm, unmasked, gộp mọi sequence, cặp chung)

| khớp | cặp | mono | Naive | Adaptive-Naive | MUC | Convex-L2 |
|---|---|---|---|---|---|---|
| cổ (giữa 2 vai) | 5163 | 101.28 | 101.48 | 101.43 | 111.41 | 83.20 |
| vai trái | 5163 | 113.04 | 113.50 | 113.19 | 128.25 | 92.08 |
| vai phải | 5163 | 120.43 | 119.99 | 120.38 | 132.23 | 93.91 |
| khuỷu trái | 5163 | 172.72 | 170.98 | 168.82 | 172.77 | 137.14 |
| khuỷu phải | 5163 | 177.70 | 175.48 | 173.89 | 166.36 | 141.57 |
| cổ tay trái | 5163 | 211.43 | 205.61 | 202.87 | 205.40 | 162.72 |
| cổ tay phải | 5163 | 216.80 | 210.90 | 207.68 | 200.71 | 165.86 |
| hông trái | 5163 | 58.07 | 58.11 | 58.07 | 56.97 | 52.31 |
| hông phải | 5163 | 58.07 | 58.11 | 58.07 | 56.97 | 52.31 |
| gối trái | 5163 | 109.46 | 110.62 | 109.75 | 130.02 | 89.06 |
| gối phải | 5163 | 108.38 | 108.80 | 109.06 | 128.33 | 87.80 |
| cổ chân trái | 5163 | 139.13 | 140.81 | 141.17 | 159.96 | 114.52 |
| cổ chân phải | 5163 | 137.29 | 139.69 | 139.78 | 167.10 | 112.31 |

Trung bình theo cặp của sai số từng khớp (cùng frame với sai số chung). Sai số chung ở bảng abs_ là trung bình trên nhóm khớp ưu tiên (priority1) của bộ chấm nên không bằng trung bình cộng các khớp ở đây; cổ = trung điểm hai vai, chỉ để báo cáo. In đậm: phương pháp dung hợp tốt nhất của hàng. MPJPE bỏ master ngoại lai như report_c123.
