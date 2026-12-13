## Ablation: bỏ từng thành phần của Convex-L2 (masked, gộp mọi sequence)

| biến thể | thành phần bị bỏ | Δ PA-MPJPE [CI95] | Δ MPJPE [CI95] | Δ MBLE [CI95] | Δ Accel [CI95] | cặp |
|---|---|---|---|---|---|---|
| Convex-L2 w/o 2D-confidence weights | − trọng số confidence 2D | +0.50 [+0.43, +0.58] | +1.16 [+0.87, +1.49] | +0.00 [+0.00, +0.00] | +0.11 [+0.09, +0.13] | 5236 |
| Convex-L2 w/o depth-outlier weights | − hạ trọng số frame nổ depth | -0.22 [-0.29, -0.16] | -1.55 [-2.29, -0.97] | +0.00 [+0.00, +0.00] | -0.05 [-0.08, -0.03] | 5236 |
| Convex-L2 w/o FK bone lengths | − chiếu FK theo chiều dài xương Master (đổi MBLE) | +0.15 [+0.12, +0.18] | +0.37 [+0.33, +0.41] | +2.17 [+2.06, +2.29] | -0.03 [-0.04, -0.01] | 5236 |
| Convex-L2 w/o temporal term | − làm mượt gia tốc D2 (kéo theo tắt làm mượt gốc) | +0.08 [+0.04, +0.11] | +0.45 [+0.35, +0.55] | +0.00 [+0.00, +0.00] | +27.01 [+24.05, +30.40] | 5236 |
| Convex-L2 w/o occlusion weights | − hạ trọng số khớp bị che (mesh) | -0.06 [-0.13, +0.02] | +1.19 [+0.83, +1.61] | +0.00 [+0.00, +0.00] | -0.00 [-0.03, +0.03] | 5236 |
| Convex-L2 w/o root smoothing | − làm mượt quỹ đạo gốc (chỉ đổi Accel) | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +0.00 [+0.00, +0.00] | +24.43 [+21.44, +27.75] | 5236 |
| Convex-L2 w/o SO(3) | − hướng toàn cục SO(3) tách rời (R_cam tĩnh) | +0.00 [+0.00, +0.00] | +9.11 [+6.50, +11.73] | +0.00 [+0.00, +0.00] | +0.03 [-0.02, +0.07] | 5236 |
| Convex-L2 w/o reliability priors | − mọi prior tin cậy (aM = aS = 1) | +2.62 [+2.32, +2.92] | +10.29 [+8.60, +11.98] | +0.00 [+0.00, +0.00] | +0.90 [+0.71, +1.10] | 5236 |

Δ = sai số của biến thể − sai số của Convex-L2 đầy đủ (mm; Accel mm/frame²), trên các cặp có cả hai; dương = thành phần bị bỏ có ích, âm = bỏ đi lại tốt hơn; in đậm: CI95 bootstrap cụm không chứa 0. MBLE/Accel cho thấy các thành phần chỉ tác động lên chúng (chiếu FK, làm mượt gốc).
