## Convex-L2 đối đầu từng phương pháp (unmasked, gộp mọi sequence)

| so với | vai trò | chỉ số | cặp | Δ (mm) [CI95] | Convex-L2 thắng % | thua % |
|---|---|---|---|---|---|---|
| Naive | baseline | PA-MPJPE | 5236 | +6.35 [+5.70, +7.05] | 68.2 | 9.6 |
| Naive | baseline | MPJPE | 5163 | +27.21 [+22.17, +32.81] | 76.3 | 15.7 |
| Naive | baseline | Accel | 5236 | +3.31 [+2.83, +3.82] | 79.5 | 3.2 |
| Adaptive-Naive | baseline | PA-MPJPE | 5236 | +8.09 [+6.50, +9.72] | 50.6 | 18.2 |
| Adaptive-Naive | baseline | MPJPE | 5163 | +26.68 [+21.42, +32.44] | 70.3 | 20.6 |
| Adaptive-Naive | baseline | Accel | 5236 | +22.82 [+19.06, +26.93] | 94.3 | 0.1 |
| MUC | baseline ngoài | PA-MPJPE | 5236 | +4.38 [+3.90, +4.89] | 73.5 | 14.5 |
| MUC | baseline ngoài | MPJPE | 5163 | +38.51 [+34.34, +43.06] | 90.9 | 8.0 |
| MUC | baseline ngoài | Accel | 5236 | +171.01 [+160.21, +181.71] | 100.0 | 0.0 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | PA-MPJPE | 5236 | -0.01 [-0.03, +0.01] | 0.3 | 0.6 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | MPJPE | 5163 | +0.21 [+0.17, +0.25] | 5.4 | 0.4 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | Accel | 5236 | +8.22 [+7.25, +9.25] | 100.0 | 0.0 |
| Convex-L2 [lambda_accel=4] | độ nhạy | PA-MPJPE | 5236 | +0.21 [+0.18, +0.25] | 4.1 | 0.5 |
| Convex-L2 [lambda_accel=4] | độ nhạy | MPJPE | 5163 | -0.02 [-0.06, +0.02] | 2.7 | 4.8 |
| Convex-L2 [lambda_accel=4] | độ nhạy | Accel | 5236 | -5.27 [-6.01, -4.58] | 0.0 | 96.8 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | MPJPE | 5163 | +0.08 [+0.04, +0.11] | 6.3 | 2.5 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | Accel | 5236 | +0.25 [+0.20, +0.30] | 7.8 | 0.2 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | MPJPE | 5163 | +0.14 [+0.08, +0.21] | 11.3 | 5.7 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | Accel | 5236 | -0.14 [-0.18, -0.10] | 0.6 | 6.0 |
| Convex-L2 w/o 2D-confidence weights | ablation | PA-MPJPE | 5236 | +1.10 [+0.97, +1.23] | 33.4 | 3.2 |
| Convex-L2 w/o 2D-confidence weights | ablation | MPJPE | 5163 | +2.76 [+2.40, +3.16] | 48.8 | 7.9 |
| Convex-L2 w/o 2D-confidence weights | ablation | Accel | 5236 | +0.39 [+0.33, +0.45] | 10.7 | 0.8 |
| Convex-L2 w/o depth-outlier weights | ablation | PA-MPJPE | 5236 | -0.14 [-0.23, -0.06] | 4.4 | 9.6 |
| Convex-L2 w/o depth-outlier weights | ablation | MPJPE | 5163 | -1.07 [-1.61, -0.64] | 8.1 | 17.3 |
| Convex-L2 w/o depth-outlier weights | ablation | Accel | 5236 | -0.01 [-0.02, +0.01] | 1.3 | 0.9 |
| Convex-L2 w/o FK bone lengths | ablation | PA-MPJPE | 5236 | +0.18 [+0.14, +0.23] | 6.6 | 2.0 |
| Convex-L2 w/o FK bone lengths | ablation | MPJPE | 5163 | +0.36 [+0.32, +0.41] | 13.4 | 2.7 |
| Convex-L2 w/o FK bone lengths | ablation | Accel | 5236 | -0.11 [-0.14, -0.08] | 0.0 | 3.3 |
| Convex-L2 w/o temporal term | ablation | PA-MPJPE | 5236 | +0.11 [+0.07, +0.16] | 5.6 | 4.6 |
| Convex-L2 w/o temporal term | ablation | MPJPE | 5163 | +0.83 [+0.70, +0.96] | 25.4 | 1.4 |
| Convex-L2 w/o temporal term | ablation | Accel | 5236 | +35.03 [+31.33, +38.99] | 100.0 | 0.0 |
| Convex-L2 w/o occlusion weights | ablation | PA-MPJPE | 5236 | +0.17 [+0.06, +0.27] | 21.8 | 16.3 |
| Convex-L2 w/o occlusion weights | ablation | MPJPE | 5163 | +2.15 [+1.78, +2.53] | 50.1 | 17.8 |
| Convex-L2 w/o occlusion weights | ablation | Accel | 5236 | +0.25 [+0.18, +0.31] | 9.3 | 1.6 |
| Convex-L2 w/o root smoothing | ablation | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 w/o root smoothing | ablation | MPJPE | 5163 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 w/o root smoothing | ablation | Accel | 5236 | +31.62 [+28.00, +35.52] | 100.0 | 0.0 |
| Convex-L2 w/o SO(3) | ablation | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 w/o SO(3) | ablation | MPJPE | 5163 | +24.43 [+19.34, +30.17] | 64.1 | 14.9 |
| Convex-L2 w/o SO(3) | ablation | Accel | 5236 | -0.38 [-0.50, -0.26] | 5.3 | 12.7 |
| Convex-L2 w/o reliability priors | ablation | PA-MPJPE | 5236 | +5.49 [+4.96, +6.07] | 63.9 | 11.3 |
| Convex-L2 w/o reliability priors | ablation | MPJPE | 5163 | +29.53 [+26.54, +32.85] | 71.0 | 14.9 |
| Convex-L2 w/o reliability priors | ablation | Accel | 5236 | +4.60 [+4.09, +5.13] | 45.9 | 2.1 |

Δ = sai số của phương pháp kia − sai số của Convex-L2, trên các cặp có cả hai; dương = Convex-L2 tốt hơn. Thắng / thua: chênh hơn 1 mm.
