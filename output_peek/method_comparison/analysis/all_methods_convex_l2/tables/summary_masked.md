## Convex-L2 so với baseline ngoài và baseline (masked, gộp 8 sequence)

| so với | vai trò | cặp | PA: mono / phương pháp / Convex-L2 | MPJPE: mono / phương pháp / Convex-L2 | Accel: mono / phương pháp / Convex-L2 | Accel trung vị: mono / phương pháp / Convex-L2 | ΔPA [CI95] | ΔMPJPE [CI95] | ΔAccel [CI95] | Convex-L2 thắng / thua % (PA) |
|---|---|---|---|---|---|---|---|---|---|---|
| MUC | baseline ngoài | 5236 | 58.87 / 54.08 / 50.50 | 112.47 / 126.92 / 98.83 | 46.05 / 162.72 / 20.89 | 33.48 / 140.10 / 16.71 | +3.58 [+3.16, +4.02] | +28.09 [+25.59, +30.69] | +141.83 [+134.49, +149.31] | 72 / 14 |
| Naive | baseline | 5236 | 58.87 / 53.74 / 50.50 | 112.47 / 110.18 / 98.83 | 46.05 / 24.08 / 20.89 | 33.48 / 18.73 / 16.71 | +3.24 [+2.84, +3.65] | +11.35 [+8.73, +14.08] | +3.19 [+2.71, +3.74] | 61 / 10 |
| Adaptive-Naive | baseline | 5236 | 58.87 / 54.66 / 50.50 | 112.47 / 110.81 / 98.83 | 46.05 / 35.78 / 20.89 | 33.48 / 22.93 / 16.71 | +4.16 [+3.24, +5.16] | +11.98 [+9.19, +14.89] | +14.89 [+11.90, +18.36] | 48 / 16 |

Giá trị tuyệt đối (mm; Accel mm/frame²): trung bình (hoặc trung vị) trên các cặp có cả hai phương pháp; MPJPE bỏ master ngoại lai nên có thể ít cặp hơn cột 'cặp'. Accel trung vị: trung vị theo cặp của Accel trung bình mỗi cặp, ít bị vài cặp có Accel rất lớn kéo lên hơn trung bình. Δ = sai số của phương pháp − sai số của Convex-L2 trên các cặp có cả hai; dương = Convex-L2 tốt hơn; in đậm: CI95 (bootstrap theo cụm sequence, person, master) không chứa 0. Thắng / thua: chênh PA hơn 1 mm.
