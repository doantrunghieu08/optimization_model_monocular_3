## Convex-L2 đối đầu từng phương pháp (masked, gộp mọi sequence)

| so với | vai trò | chỉ số | cặp | Δ (mm) [CI95] | Convex-L2 thắng % | thua % |
|---|---|---|---|---|---|---|
| Naive | baseline | PA-MPJPE | 5236 | +3.24 [+2.84, +3.65] | 61.1 | 10.2 |
| Naive | baseline | MPJPE | 5218 | +11.35 [+8.73, +14.08] | 73.5 | 16.3 |
| Naive | baseline | Accel | 5236 | +3.19 [+2.71, +3.74] | 80.1 | 0.5 |
| Adaptive-Naive | baseline | PA-MPJPE | 5236 | +4.16 [+3.24, +5.16] | 47.8 | 16.5 |
| Adaptive-Naive | baseline | MPJPE | 5218 | +11.98 [+9.19, +14.89] | 71.1 | 19.6 |
| Adaptive-Naive | baseline | Accel | 5236 | +14.89 [+11.90, +18.36] | 93.2 | 0.8 |
| MUC | baseline ngoài | PA-MPJPE | 5236 | +3.58 [+3.16, +4.02] | 72.1 | 13.7 |
| MUC | baseline ngoài | MPJPE | 5218 | +28.09 [+25.59, +30.69] | 92.6 | 6.0 |
| MUC | baseline ngoài | Accel | 5236 | +141.83 [+134.49, +149.31] | 100.0 | 0.0 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | PA-MPJPE | 5236 | -0.02 [-0.03, -0.00] | 0.2 | 0.3 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | MPJPE | 5218 | +0.09 [+0.06, +0.12] | 2.3 | 0.6 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | Accel | 5236 | +6.21 [+5.44, +7.10] | 100.0 | 0.0 |
| Convex-L2 [lambda_accel=4] | độ nhạy | PA-MPJPE | 5236 | +0.23 [+0.20, +0.26] | 3.6 | 0.4 |
| Convex-L2 [lambda_accel=4] | độ nhạy | MPJPE | 5218 | +0.12 [+0.08, +0.16] | 4.0 | 1.7 |
| Convex-L2 [lambda_accel=4] | độ nhạy | Accel | 5236 | -3.90 [-4.56, -3.34] | 0.0 | 95.7 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | MPJPE | 5218 | -0.01 [-0.04, +0.01] | 1.8 | 1.6 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | Accel | 5236 | +0.05 [+0.04, +0.07] | 1.0 | 0.1 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | MPJPE | 5218 | +0.17 [+0.12, +0.22] | 7.4 | 1.8 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | Accel | 5236 | -0.00 [-0.02, +0.01] | 0.2 | 0.8 |
| Convex-L2 w/o 2D-confidence weights | ablation | PA-MPJPE | 5236 | +0.50 [+0.43, +0.58] | 16.9 | 2.2 |
| Convex-L2 w/o 2D-confidence weights | ablation | MPJPE | 5218 | +1.16 [+0.87, +1.49] | 31.0 | 8.9 |
| Convex-L2 w/o 2D-confidence weights | ablation | Accel | 5236 | +0.11 [+0.09, +0.13] | 2.3 | 0.2 |
| Convex-L2 w/o depth-outlier weights | ablation | PA-MPJPE | 5236 | -0.22 [-0.29, -0.16] | 2.5 | 9.6 |
| Convex-L2 w/o depth-outlier weights | ablation | MPJPE | 5218 | -1.55 [-2.29, -0.97] | 7.1 | 16.4 |
| Convex-L2 w/o depth-outlier weights | ablation | Accel | 5236 | -0.05 [-0.08, -0.03] | 0.4 | 0.5 |
| Convex-L2 w/o FK bone lengths | ablation | PA-MPJPE | 5236 | +0.15 [+0.12, +0.18] | 4.3 | 1.4 |
| Convex-L2 w/o FK bone lengths | ablation | MPJPE | 5218 | +0.37 [+0.33, +0.41] | 10.8 | 1.3 |
| Convex-L2 w/o FK bone lengths | ablation | Accel | 5236 | -0.03 [-0.04, -0.01] | 0.0 | 0.5 |
| Convex-L2 w/o temporal term | ablation | PA-MPJPE | 5236 | +0.08 [+0.04, +0.11] | 2.1 | 2.8 |
| Convex-L2 w/o temporal term | ablation | MPJPE | 5218 | +0.45 [+0.35, +0.55] | 13.3 | 2.4 |
| Convex-L2 w/o temporal term | ablation | Accel | 5236 | +27.01 [+24.05, +30.40] | 99.9 | 0.0 |
| Convex-L2 w/o occlusion weights | ablation | PA-MPJPE | 5236 | -0.06 [-0.13, +0.02] | 13.2 | 16.7 |
| Convex-L2 w/o occlusion weights | ablation | MPJPE | 5218 | +1.19 [+0.83, +1.61] | 36.2 | 20.1 |
| Convex-L2 w/o occlusion weights | ablation | Accel | 5236 | -0.00 [-0.03, +0.03] | 1.9 | 0.3 |
| Convex-L2 w/o root smoothing | ablation | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 w/o root smoothing | ablation | MPJPE | 5218 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 w/o root smoothing | ablation | Accel | 5236 | +24.43 [+21.44, +27.75] | 99.9 | 0.1 |
| Convex-L2 w/o SO(3) | ablation | PA-MPJPE | 5236 | +0.00 [+0.00, +0.00] | 0.0 | 0.0 |
| Convex-L2 w/o SO(3) | ablation | MPJPE | 5218 | +9.11 [+6.50, +11.73] | 64.5 | 12.9 |
| Convex-L2 w/o SO(3) | ablation | Accel | 5236 | +0.03 [-0.02, +0.07] | 2.4 | 1.7 |
| Convex-L2 w/o reliability priors | ablation | PA-MPJPE | 5236 | +2.62 [+2.32, +2.92] | 55.6 | 12.0 |
| Convex-L2 w/o reliability priors | ablation | MPJPE | 5218 | +10.29 [+8.60, +11.98] | 64.1 | 17.4 |
| Convex-L2 w/o reliability priors | ablation | Accel | 5236 | +0.90 [+0.71, +1.10] | 15.6 | 1.4 |

Δ = sai số của phương pháp kia − sai số của Convex-L2, trên các cặp có cả hai; dương = Convex-L2 tốt hơn. Thắng / thua: chênh hơn 1 mm.
