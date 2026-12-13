## Accel (unmasked, 5236 cặp chung, 8 sequence): so với mono

| phương pháp | vai trò | sai số [CI95] | MG [CI95] | WG10 | HR@0 % | HR@1 % | HBR |
|---|---|---|---|---|---|---|---|
| Naive | baseline | 28.42 [26.03, 30.97] | +28.92 [+25.68, +32.41] | +8.23 | 0.0 | 0.0 | 0.000 |
| Adaptive-Naive | baseline | 47.93 [42.30, 53.96] | +9.41 [+8.86, +10.00] | +2.41 | 0.4 | 0.1 | 0.000 |
| MUC | baseline ngoài | 196.12 [184.11, 208.13] | -138.78 [-148.35, -129.75] | -325.80 | 99.2 | 99.2 | 562.877 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | 33.33 [30.45, 36.41] | +24.01 [+21.30, +26.97] | +6.68 | 0.1 | 0.0 | 0.000 |
| Convex-L2 [lambda_accel=4] | độ nhạy | 19.84 [18.54, 21.24] | +37.50 [+33.20, +42.19] | +10.42 | 0.0 | 0.0 | 0.000 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | 25.36 [23.38, 27.50] | +31.99 [+28.34, +35.99] | +8.96 | 0.1 | 0.0 | 0.000 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | 24.97 [23.00, 27.07] | +32.38 [+28.71, +36.36] | +9.22 | 0.0 | 0.0 | 0.000 |
| Convex-L2 w/o 2D-confidence weights | ablation | 25.50 [23.52, 27.65] | +31.85 [+28.19, +35.85] | +8.88 | 0.0 | 0.0 | 0.000 |
| Convex-L2 w/o depth-outlier weights | ablation | 25.10 [23.13, 27.22] | +32.24 [+28.58, +36.23] | +9.14 | 0.0 | 0.0 | 0.000 |
| Convex-L2 w/o FK bone lengths | ablation | 25.00 [23.03, 27.09] | +32.34 [+28.69, +36.34] | +9.15 | 0.0 | 0.0 | 0.000 |
| Convex-L2 w/o temporal term | ablation | 60.14 [54.46, 66.11] | -2.79 [-3.08, -2.51] | -10.90 | 93.6 | 71.0 | 29.233 |
| Convex-L2 w/o occlusion weights | ablation | 25.36 [23.40, 27.51] | +31.99 [+28.33, +36.00] | +9.01 | 0.0 | 0.0 | 0.000 |
| Convex-L2 w/o root smoothing | ablation | 56.73 [51.21, 62.58] | +0.62 [+0.38, +0.90] | -3.65 | 18.1 | 9.4 | 0.387 |
| Convex-L2 w/o SO(3) | ablation | 24.73 [22.79, 26.81] | +32.61 [+28.94, +36.63] | +9.22 | 0.0 | 0.0 | 0.000 |
| Convex-L2 w/o reliability priors | ablation | 29.71 [27.43, 32.15] | +27.63 [+24.16, +31.42] | -0.12 | 4.4 | 3.7 | 0.009 |
| Convex-L2 | đề xuất | 25.11 [23.13, 27.23] | +32.24 [+28.58, +36.22] | +9.13 | 0.0 | 0.0 | 0.000 |

mono = 57.35 mm. MG = trung bình (mono − fused), dương là tốt; WG10 = trung bình 10% cặp tệ nhất; HR@0 / HR@1 = % cặp xấu đi so với mono (> 0 / > 1 mm); HBR = hại/lợi. CI95 bootstrap theo cụm (sequence, person, master).
