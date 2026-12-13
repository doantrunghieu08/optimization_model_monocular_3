## PA-MPJPE (unmasked, 5236 cặp chung, 8 sequence): so với mono

| phương pháp | vai trò | sai số [CI95] | MG [CI95] | WG10 | HR@0 % | HR@1 % | HBR |
|---|---|---|---|---|---|---|---|
| Naive | baseline | 60.66 [59.23, 62.01] | +5.68 [+4.68, +6.67] | -13.32 | 23.2 | 20.2 | 0.235 |
| Adaptive-Naive | baseline | 62.39 [60.14, 64.57] | +3.94 [+3.65, +4.24] | -1.08 | 5.9 | 2.9 | 0.029 |
| MUC | baseline ngoài | 58.69 [57.56, 59.89] | +7.65 [+6.08, +9.27] | -12.28 | 32.2 | 27.7 | 0.198 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | 54.30 [53.25, 55.32] | +12.04 [+10.50, +13.67] | -2.91 | 8.3 | 5.6 | 0.024 |
| Convex-L2 [lambda_accel=4] | độ nhạy | 54.52 [53.47, 55.57] | +11.82 [+10.30, +13.44] | -2.99 | 8.9 | 5.8 | 0.025 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | 54.31 [53.26, 55.34] | +12.03 [+10.50, +13.67] | -2.85 | 8.2 | 5.6 | 0.023 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | 54.31 [53.26, 55.34] | +12.03 [+10.50, +13.67] | -2.85 | 8.2 | 5.6 | 0.023 |
| Convex-L2 w/o 2D-confidence weights | ablation | 55.40 [54.34, 56.47] | +10.93 [+9.46, +12.47] | -5.05 | 13.0 | 9.9 | 0.045 |
| Convex-L2 w/o depth-outlier weights | ablation | 54.16 [53.10, 55.21] | +12.17 [+10.62, +13.80] | -2.66 | 8.3 | 5.8 | 0.022 |
| Convex-L2 w/o FK bone lengths | ablation | 54.49 [53.45, 55.54] | +11.85 [+10.30, +13.46] | -3.10 | 9.2 | 5.9 | 0.026 |
| Convex-L2 w/o temporal term | ablation | 54.42 [53.36, 55.46] | +11.92 [+10.37, +13.54] | -3.19 | 9.0 | 6.0 | 0.026 |
| Convex-L2 w/o occlusion weights | ablation | 54.47 [53.43, 55.51] | +11.87 [+10.33, +13.47] | -3.24 | 9.7 | 6.8 | 0.027 |
| Convex-L2 w/o root smoothing | ablation | 54.31 [53.26, 55.34] | +12.03 [+10.50, +13.67] | -2.85 | 8.2 | 5.6 | 0.023 |
| Convex-L2 w/o SO(3) | ablation | 54.31 [53.26, 55.34] | +12.03 [+10.50, +13.67] | -2.85 | 8.2 | 5.6 | 0.023 |
| Convex-L2 w/o reliability priors | ablation | 59.79 [58.48, 61.04] | +6.54 [+5.42, +7.67] | -14.29 | 23.2 | 20.4 | 0.223 |
| Convex-L2 | đề xuất | 54.31 [53.26, 55.34] | +12.03 [+10.50, +13.67] | -2.85 | 8.2 | 5.6 | 0.023 |

mono = 66.34 mm. MG = trung bình (mono − fused), dương là tốt; WG10 = trung bình 10% cặp tệ nhất; HR@0 / HR@1 = % cặp xấu đi so với mono (> 0 / > 1 mm); HBR = hại/lợi. CI95 bootstrap theo cụm (sequence, person, master).
