## Độ nhạy theo λ của Convex-L2 (masked, gộp mọi sequence)

| tham số | giá trị | × mặc định | PA-MPJPE | Δ PA-MPJPE [CI95] | MPJPE | Δ MPJPE [CI95] | Accel | Δ Accel [CI95] | cặp |
|---|---|---|---|---|---|---|---|---|---|
| λ_accel (gia tốc D2 của khớp và gốc) | 0 | ×0 | 50.58 | +0.08 [+0.04, +0.11] | 99.27 | +0.45 [+0.35, +0.55] | 47.90 | +27.01 [+24.05, +30.40] | 5236 |
| λ_accel (gia tốc D2 của khớp và gốc) | 0.25 | ×0.25 | 50.48 | -0.02 [-0.03, -0.00] | 98.91 | +0.09 [+0.06, +0.12] | 27.10 | +6.21 [+5.44, +7.10] | 5236 |
| λ_accel (gia tốc D2 của khớp và gốc) | 1 (mặc định) | ×1 | 50.50 | 0 | 98.83 | 0 | 20.89 | 0 | 5236 |
| λ_accel (gia tốc D2 của khớp và gốc) | 4 | ×4 | 50.73 | +0.23 [+0.20, +0.26] | 98.94 | +0.12 [+0.08, +0.16] | 16.99 | -3.90 [-4.56, -3.34] | 5236 |
| λ_ori (gia tốc hướng SO(3)) | 1 | ×0.25 | 50.50 | +0.00 [+0.00, +0.00] | 98.81 | -0.01 [-0.04, +0.01] | 20.94 | +0.05 [+0.04, +0.07] | 5236 |
| λ_ori (gia tốc hướng SO(3)) | 4 (mặc định) | ×1 | 50.50 | 0 | 98.83 | 0 | 20.89 | 0 | 5236 |
| λ_ori (gia tốc hướng SO(3)) | 16 | ×4 | 50.50 | +0.00 [+0.00, +0.00] | 99.00 | +0.17 [+0.12, +0.22] | 20.89 | -0.00 [-0.02, +0.01] | 5236 |

Mỗi λ đổi riêng, các tham số khác giữ mặc định; mỗi λ trên các cặp có đủ mọi điểm của nó. Δ = sai số ở giá trị đó − sai số ở giá trị mặc định (mm; Accel mm/frame²), dương = kém hơn mặc định; in đậm: CI95 bootstrap cụm không chứa 0. λ = 0 là ablation (tắt hẳn số hạng; λ_accel = 0 tắt luôn làm mượt gốc).
