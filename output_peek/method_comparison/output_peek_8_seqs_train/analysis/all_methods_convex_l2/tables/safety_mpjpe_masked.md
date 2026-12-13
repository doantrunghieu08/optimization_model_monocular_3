## MPJPE (masked, 5218 cặp chung, 8 sequence): so với mono

| phương pháp | vai trò | sai số [CI95] | MG [CI95] | WG10 | HR@0 % | HR@1 % | HBR |
|---|---|---|---|---|---|---|---|
| Naive | baseline | 110.18 [106.62, 113.87] | +2.29 [+1.96, +2.63] | -6.71 | 23.8 | 17.4 | 0.266 |
| Adaptive-Naive | baseline | 110.81 [107.07, 114.63] | +1.66 [+1.43, +1.89] | -2.56 | 24.5 | 12.8 | 0.170 |
| MUC | baseline ngoài | 126.92 [123.53, 130.24] | -14.45 [-16.98, -12.02] | -53.86 | 80.8 | 79.7 | 5.486 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | 98.91 [96.87, 101.11] | +13.56 [+10.83, +16.37] | -19.28 | 17.4 | 13.8 | 0.129 |
| Convex-L2 [lambda_accel=4] | độ nhạy | 98.94 [96.91, 101.12] | +13.53 [+10.79, +16.37] | -19.32 | 17.6 | 14.1 | 0.130 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | 98.81 [96.78, 100.99] | +13.66 [+10.93, +16.51] | -19.33 | 17.2 | 13.7 | 0.128 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | 99.00 [96.96, 101.22] | +13.47 [+10.77, +16.29] | -19.17 | 17.3 | 13.7 | 0.129 |
| Convex-L2 w/o 2D-confidence weights | ablation | 99.99 [97.92, 102.23] | +12.49 [+9.85, +15.24] | -22.66 | 19.6 | 16.0 | 0.161 |
| Convex-L2 w/o depth-outlier weights | ablation | 97.28 [95.42, 99.17] | +15.20 [+12.39, +18.07] | -11.25 | 15.4 | 12.1 | 0.071 |
| Convex-L2 w/o FK bone lengths | ablation | 99.20 [97.16, 101.38] | +13.27 [+10.54, +16.12] | -19.50 | 18.7 | 14.9 | 0.134 |
| Convex-L2 w/o temporal term | ablation | 99.27 [97.22, 101.47] | +13.20 [+10.51, +15.99] | -19.53 | 17.9 | 14.2 | 0.134 |
| Convex-L2 w/o occlusion weights | ablation | 100.02 [97.88, 102.32] | +12.45 [+9.81, +15.20] | -23.04 | 18.6 | 14.6 | 0.162 |
| Convex-L2 w/o root smoothing | ablation | 98.83 [96.79, 101.03] | +13.65 [+10.91, +16.49] | -19.22 | 17.3 | 13.6 | 0.128 |
| Convex-L2 w/o SO(3) | ablation | 107.93 [104.38, 111.50] | +4.54 [+3.77, +5.29] | -9.06 | 24.5 | 18.6 | 0.196 |
| Convex-L2 w/o reliability priors | ablation | 109.11 [106.28, 111.92] | +3.36 [+1.71, +5.00] | -51.19 | 29.0 | 26.2 | 0.642 |
| Convex-L2 | đề xuất | 98.83 [96.79, 101.03] | +13.65 [+10.91, +16.49] | -19.22 | 17.3 | 13.6 | 0.128 |

mono = 112.47 mm. MG = trung bình (mono − fused), dương là tốt; WG10 = trung bình 10% cặp tệ nhất; HR@0 / HR@1 = % cặp xấu đi so với mono (> 0 / > 1 mm); HBR = hại/lợi. CI95 bootstrap theo cụm (sequence, person, master).
