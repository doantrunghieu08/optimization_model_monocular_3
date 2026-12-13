## PA-MPJPE (masked, 5236 cặp chung, 8 sequence): so với mono

| phương pháp | vai trò | sai số [CI95] | MG [CI95] | WG10 | HR@0 % | HR@1 % | HBR |
|---|---|---|---|---|---|---|---|
| Naive | baseline | 53.74 [52.93, 54.55] | +5.13 [+4.49, +5.76] | -6.59 | 15.9 | 12.1 | 0.121 |
| Adaptive-Naive | baseline | 54.66 [53.43, 55.94] | +4.20 [+3.94, +4.47] | -0.21 | 4.4 | 1.7 | 0.010 |
| MUC | baseline ngoài | 54.08 [53.27, 54.91] | +4.79 [+3.67, +5.85] | -9.52 | 30.2 | 25.0 | 0.225 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | 50.48 [49.89, 51.08] | +8.38 [+7.41, +9.41] | -1.47 | 6.2 | 3.7 | 0.019 |
| Convex-L2 [lambda_accel=4] | độ nhạy | 50.73 [50.14, 51.33] | +8.13 [+7.16, +9.15] | -1.66 | 7.1 | 4.1 | 0.021 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | 50.50 [49.91, 51.10] | +8.37 [+7.39, +9.39] | -1.45 | 6.3 | 3.7 | 0.019 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | 50.50 [49.91, 51.10] | +8.37 [+7.39, +9.39] | -1.45 | 6.3 | 3.7 | 0.019 |
| Convex-L2 w/o 2D-confidence weights | ablation | 51.00 [50.40, 51.61] | +7.87 [+6.93, +8.84] | -2.50 | 8.1 | 5.2 | 0.031 |
| Convex-L2 w/o depth-outlier weights | ablation | 50.28 [49.68, 50.88] | +8.59 [+7.60, +9.60] | -1.11 | 6.0 | 3.6 | 0.015 |
| Convex-L2 w/o FK bone lengths | ablation | 50.65 [50.06, 51.24] | +8.22 [+7.24, +9.23] | -1.62 | 6.9 | 4.0 | 0.021 |
| Convex-L2 w/o temporal term | ablation | 50.58 [49.98, 51.17] | +8.29 [+7.32, +9.31] | -1.66 | 6.7 | 4.0 | 0.021 |
| Convex-L2 w/o occlusion weights | ablation | 50.44 [49.86, 51.03] | +8.42 [+7.47, +9.43] | -1.63 | 6.2 | 3.8 | 0.021 |
| Convex-L2 w/o root smoothing | ablation | 50.50 [49.91, 51.10] | +8.37 [+7.39, +9.39] | -1.45 | 6.3 | 3.7 | 0.019 |
| Convex-L2 w/o SO(3) | ablation | 50.50 [49.91, 51.10] | +8.37 [+7.39, +9.39] | -1.45 | 6.3 | 3.7 | 0.019 |
| Convex-L2 w/o reliability priors | ablation | 53.12 [52.40, 53.85] | +5.74 [+5.02, +6.48] | -7.24 | 15.8 | 12.2 | 0.119 |
| Convex-L2 | đề xuất | 50.50 [49.91, 51.10] | +8.37 [+7.39, +9.39] | -1.45 | 6.3 | 3.7 | 0.019 |

mono = 58.87 mm. MG = trung bình (mono − fused), dương là tốt; WG10 = trung bình 10% cặp tệ nhất; HR@0 / HR@1 = % cặp xấu đi so với mono (> 0 / > 1 mm); HBR = hại/lợi. CI95 bootstrap theo cụm (sequence, person, master).
