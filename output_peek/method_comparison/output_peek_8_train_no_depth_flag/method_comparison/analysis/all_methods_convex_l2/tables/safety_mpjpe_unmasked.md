## MPJPE (unmasked, 5163 cặp chung, 8 sequence): so với mono

| phương pháp | vai trò | sai số [CI95] | MG [CI95] | WG10 | HR@0 % | HR@1 % | HBR |
|---|---|---|---|---|---|---|---|
| Naive | baseline | 139.37 [132.23, 147.70] | +0.89 [+0.47, +1.31] | -12.63 | 33.5 | 28.4 | 0.693 |
| Adaptive-Naive | baseline | 138.84 [131.58, 147.36] | +1.42 [+1.20, +1.65] | -3.29 | 26.3 | 13.6 | 0.232 |
| MUC | baseline ngoài | 150.68 [144.54, 157.65] | -10.41 [-13.72, -7.24] | -54.10 | 75.0 | 73.9 | 2.631 |
| Convex-L2 [lambda_accel=0.25] | độ nhạy | 112.37 [108.47, 116.79] | +27.89 [+22.71, +33.66] | -27.88 | 19.7 | 16.3 | 0.095 |
| Convex-L2 [lambda_accel=4] | độ nhạy | 112.15 [108.25, 116.55] | +28.12 [+22.92, +33.89] | -27.60 | 19.2 | 16.2 | 0.093 |
| Convex-L2 [lambda_ori_accel=1] | độ nhạy | 112.24 [108.33, 116.68] | +28.02 [+22.82, +33.81] | -28.29 | 19.5 | 16.1 | 0.096 |
| Convex-L2 [lambda_ori_accel=16] | độ nhạy | 112.30 [108.41, 116.70] | +27.96 [+22.79, +33.72] | -27.01 | 19.2 | 15.8 | 0.092 |
| Convex-L2 w/o 2D-confidence weights | ablation | 114.93 [110.93, 119.44] | +25.34 [+20.37, +30.81] | -33.57 | 24.1 | 21.1 | 0.129 |
| Convex-L2 w/o depth-outlier weights | ablation | 111.10 [107.38, 115.24] | +29.17 [+23.94, +34.94] | -22.67 | 17.6 | 14.7 | 0.075 |
| Convex-L2 w/o FK bone lengths | ablation | 112.53 [108.63, 116.91] | +27.74 [+22.54, +33.53] | -27.83 | 20.6 | 17.3 | 0.096 |
| Convex-L2 w/o temporal term | ablation | 112.99 [109.05, 117.43] | +27.27 [+22.17, +32.93] | -28.50 | 20.4 | 17.0 | 0.100 |
| Convex-L2 w/o occlusion weights | ablation | 114.31 [110.33, 118.78] | +25.95 [+20.93, +31.55] | -31.14 | 22.5 | 18.9 | 0.116 |
| Convex-L2 w/o root smoothing | ablation | 112.16 [108.26, 116.56] | +28.10 [+22.90, +33.89] | -27.67 | 19.2 | 16.0 | 0.094 |
| Convex-L2 w/o SO(3) | ablation | 136.59 [129.44, 145.08] | +3.67 [+2.73, +4.60] | -15.75 | 28.2 | 22.7 | 0.350 |
| Convex-L2 w/o reliability priors | ablation | 141.69 [136.10, 148.15] | -1.43 [-4.34, +1.58] | -97.36 | 37.0 | 35.2 | 1.102 |
| Convex-L2 | đề xuất | 112.16 [108.26, 116.56] | +28.10 [+22.90, +33.89] | -27.67 | 19.2 | 16.0 | 0.094 |

mono = 140.26 mm. MG = trung bình (mono − fused), dương là tốt; WG10 = trung bình 10% cặp tệ nhất; HR@0 / HR@1 = % cặp xấu đi so với mono (> 0 / > 1 mm); HBR = hại/lợi. CI95 bootstrap theo cụm (sequence, person, master).
