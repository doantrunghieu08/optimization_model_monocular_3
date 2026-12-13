## Độ nhạy theo λ của Convex-L2 (unmasked, gộp mọi sequence)

| tham số | giá trị | × mặc định | PA-MPJPE | Δ PA-MPJPE [CI95] | MPJPE | Δ MPJPE [CI95] | Accel | Δ Accel [CI95] | cặp |
|---|---|---|---|---|---|---|---|---|---|
| λ_accel (gia tốc D2 của khớp và gốc) | 0 | ×0 | 54.42 | +0.11 [+0.07, +0.16] | 112.99 | +0.83 [+0.70, +0.96] | 60.14 | +35.03 [+31.33, +38.99] | 5236 |
| λ_accel (gia tốc D2 của khớp và gốc) | 0.25 | ×0.25 | 54.30 | -0.01 [-0.03, +0.01] | 112.37 | +0.21 [+0.17, +0.25] | 33.33 | +8.22 [+7.25, +9.25] | 5236 |
| λ_accel (gia tốc D2 của khớp và gốc) | 1 (mặc định) | ×1 | 54.31 | 0 | 112.16 | 0 | 25.11 | 0 | 5236 |
| λ_accel (gia tốc D2 của khớp và gốc) | 4 | ×4 | 54.52 | +0.21 [+0.18, +0.25] | 112.15 | -0.02 [-0.06, +0.02] | 19.84 | -5.27 [-6.01, -4.58] | 5236 |
| λ_ori (gia tốc hướng SO(3)) | 1 | ×0.25 | 54.31 | +0.00 [+0.00, +0.00] | 112.24 | +0.08 [+0.04, +0.11] | 25.36 | +0.25 [+0.20, +0.30] | 5236 |
| λ_ori (gia tốc hướng SO(3)) | 4 (mặc định) | ×1 | 54.31 | 0 | 112.16 | 0 | 25.11 | 0 | 5236 |
| λ_ori (gia tốc hướng SO(3)) | 16 | ×4 | 54.31 | +0.00 [+0.00, +0.00] | 112.30 | +0.14 [+0.08, +0.21] | 24.97 | -0.14 [-0.18, -0.10] | 5236 |

Mỗi λ đổi riêng, các tham số khác giữ mặc định; mỗi λ trên các cặp có đủ mọi điểm của nó. Δ = sai số ở giá trị đó − sai số ở giá trị mặc định (mm; Accel mm/frame²), dương = kém hơn mặc định; in đậm: CI95 bootstrap cụm không chứa 0. λ = 0 là ablation (tắt hẳn số hạng; λ_accel = 0 tắt luôn làm mượt gốc).
