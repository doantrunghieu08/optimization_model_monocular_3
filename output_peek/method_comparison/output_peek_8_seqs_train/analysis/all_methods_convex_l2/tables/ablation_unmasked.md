## Ablation: bỏ từng thành phần của Convex-L2 (unmasked, gộp mọi sequence)

| biến thể | thành phần bị bỏ | Δ PA-MPJPE [CI95] | Δ MPJPE [CI95] | Δ MBLE [CI95] | Δ Accel [CI95] | cặp |
|---|---|---|---|---|---|---|
| Convex-L2 w/o 2D-confidence weights | − trọng số confidence 2D | +1.10 [+0.97, +1.23] | +2.76 [+2.40, +3.16] | +0.00 [+0.00, +0.00] | +0.39 [+0.33, +0.45] | 5236 |
| Convex-L2 w/o depth-outlier weights | − hạ trọng số frame nổ depth | -0.14 [-0.23, -0.06] | -1.07 [-1.61, -0.64] | +0.00 [+0.00, +0.00] | -0.01 [-0.02, +0.01] | 5236 |
| Convex-L2 w/o FK bone lengths | − chiếu FK theo chiều dài xương Master (đổi MBLE) | +0.18 [+0.14, +0.23] | +0.36 [+0.32, +0.41] | +2.79 [+2.61, +2.98] | -0.11 [-0.14, -0.08] | 5236 |
| Convex-L2 w/o temporal term | − làm mượt gia tốc D2 (kéo theo tắt làm mượt gốc) | +0.11 [+0.07, +0.16] | +0.83 [+0.70, +0.96] | +0.00 [+0.00, +0.00] | +35.03 [+31.33, +38.99] | 5236 |
| Convex-L2 w/o occlusion weights | − hạ trọng số khớp bị che (mesh) | +0.17 [+0.06, +0.27] | +2.15 [+1.78, +2.53] | +0.00 [+0.00, +0.00] | +0.25 [+0.18, +0.31] | 5236 |
| Convex-L2 w/o root smoothing | − làm mượt quỹ đạo gốc (chỉ đổi Accel) | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +31.62 [+28.00, +35.52] | 5236 |
| Convex-L2 w/o SO(3) | − hướng toàn cục SO(3) tách rời (R_cam tĩnh) | +0.00 [+0.00, +0.00] | +24.43 [+19.34, +30.17] | +0.00 [+0.00, +0.00] | -0.38 [-0.50, -0.26] | 5236 |
| Convex-L2 w/o reliability priors | − mọi prior tin cậy (aM = aS = 1) | +5.49 [+4.96, +6.07] | +29.53 [+26.54, +32.85] | +0.00 [+0.00, +0.00] | +4.60 [+4.09, +5.13] | 5236 |

Δ = sai số của biến thể − sai số của Convex-L2 đầy đủ (mm; Accel mm/frame²), trên các cặp có cả hai; dương = thành phần bị bỏ có ích, âm = bỏ đi lại tốt hơn; in đậm: CI95 bootstrap cụm không chứa 0. MBLE/Accel cho thấy các thành phần chỉ tác động lên chúng (chiếu FK, làm mượt gốc).
