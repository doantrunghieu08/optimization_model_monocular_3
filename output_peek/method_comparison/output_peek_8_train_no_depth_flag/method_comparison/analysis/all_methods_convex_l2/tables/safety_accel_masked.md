## Accel (masked, 5236 cặp chung, 8 sequence): so với mono

| phương pháp | vai trò | sai số [CI95] | MG [CI95] | WG10 | HR@0 % | HR@1 % | HBR |
|---|---|---|---|---|---|---|---|
| Naive | baseline | 24.08 [22.09, 26.24] | +21.97 [+19.46, +24.91] | +7.01 | 0.2 | 0.2 | 0.001 |
| Adaptive-Naive | baseline | 35.78 [31.29, 40.76] | +10.28 [+9.77, +10.83] | +3.17 | 0.5 | 0.1 | 0.000 |
| MUC | baseline ngoài | 162.72 [154.58, 170.89] | -116.66 [-123.42, -110.01] | -247.86 | 99.2 | 99.2 | 116.798 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | 27.10 [24.83, 29.62] | +18.95 [+16.73, +21.51] | +6.42 | 0.1 | 0.1 | 0.000 |
| Convex-L2 [lambda_accel=4] | độ nhạy | 16.99 [15.99, 18.04] | +29.06 [+25.53, +33.04] | +10.04 | 0.0 | 0.0 | 0.000 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | 20.94 [19.43, 22.60] | +25.11 [+22.13, +28.53] | +8.70 | 0.1 | 0.1 | 0.000 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | 20.89 [19.38, 22.54] | +25.17 [+22.18, +28.60] | +8.77 | 0.1 | 0.1 | 0.000 |
| Convex-L2 w/o 2D-confidence weights | ablation | 21.00 [19.48, 22.66] | +25.06 [+22.09, +28.50] | +8.65 | 0.1 | 0.1 | 0.000 |
| Convex-L2 w/o depth-outlier weights | ablation | 20.84 [19.33, 22.49] | +25.21 [+22.23, +28.64] | +8.76 | 0.1 | 0.1 | 0.000 |
| Convex-L2 w/o FK bone lengths | ablation | 20.86 [19.34, 22.52] | +25.19 [+22.22, +28.62] | +8.76 | 0.1 | 0.1 | 0.000 |
| Convex-L2 w/o temporal term | ablation | 47.90 [43.49, 52.87] | -1.85 [-2.03, -1.67] | -6.18 | 94.3 | 66.0 | 20.525 |
| Convex-L2 w/o occlusion weights | ablation | 20.89 [19.36, 22.55] | +25.17 [+22.19, +28.61] | +8.65 | 0.1 | 0.1 | 0.000 |
| Convex-L2 w/o root smoothing | ablation | 45.31 [40.99, 50.31] | +0.74 [+0.56, +0.96] | -0.92 | 10.6 | 1.9 | 0.111 |
| Convex-L2 w/o SO(3) | ablation | 20.92 [19.40, 22.58] | +25.14 [+22.14, +28.56] | +8.75 | 0.1 | 0.1 | 0.000 |
| Convex-L2 w/o reliability priors | ablation | 21.79 [20.21, 23.48] | +24.26 [+21.37, +27.67] | +5.84 | 0.9 | 0.8 | 0.005 |
| Convex-L2 | đề xuất | 20.89 [19.38, 22.54] | +25.17 [+22.18, +28.59] | +8.75 | 0.1 | 0.1 | 0.000 |

mono = 46.05 mm. MG = trung bình (mono − fused), dương là tốt; WG10 = trung bình 10% cặp tệ nhất; HR@0 / HR@1 = % cặp xấu đi so với mono (> 0 / > 1 mm); HBR = hại/lợi. CI95 bootstrap theo cụm (sequence, person, master).
