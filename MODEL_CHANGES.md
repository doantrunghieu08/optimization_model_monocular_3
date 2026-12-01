# Lịch sử thay đổi mô hình (MODEL_CHANGES)

Tài liệu ghi lại các thay đổi kiến trúc, số liệu đối chứng thực tế, các thử nghiệm bị loại và kiểm toán leakage theo từng đợt.

---

## Đợt 2026-12-01 (nhánh `aotr/gvhmr`): Hỗ trợ GVHMR & `convex_l2` tách rời hướng toàn cục `SO(3)`

### 1. Chẩn đoán khi chuyển từ WHAM sang GVHMR
Chạy kiểm tra trực tiếp trên dữ liệu GVHMR thật (`003_grappling2` 40 cặp & `013_grappling2` 24 cặp, COCO-17, MPJPE theo extrinsics COLMAP thật) cho thấy 3 nút thắt khiến kết quả ban đầu chưa chạm trần:

1. **Frame inpaint (`observed_mask = False`) của GVHMR chi phối sai số:**
   - Khi người bị che khuất hoặc mất track, GVHMR tự nội suy toàn chuỗi (chiếm ~20–24% số frame).
   - Trên `003_grappling2`: frame quan sát được có PA **68.43 mm / MPJPE 159.13 mm**, còn frame inpaint vọt lên **139.23 mm / 347.77 mm**. Khi Master inpaint còn Slave thấy (`n = 3,318` frame), Slave giảm thẳng từ **138.80 / 348.98 → 77.95 / 198.50 mm**.
   - Trên `013_grappling2`: frame quan sát **65.02 / 117.01 mm** vs inpaint **158.70 / 454.97 mm**; nhóm cứu được (`n = 1,836` frame) giảm từ **156.11 / 452.16 → 78.43 / 157.79 mm**.
2. **`aotr` (mặc định cũ) không tận dụng được GVHMR:**
   - Gần **40% frame** tụt khỏi `two_view_2d` về `3d_surrogate` (chủ yếu do `insufficient_torso_anchors` và `cross_view_pose_mismatch`), chỉ cải thiện ~+4.7 đến +5.2 mm PA, **MPJPE gần như đứng yên hoặc tệ hơn baseline (-1.0 mm trên `003`)**, và chạy tốn **~83 giây/cặp**.
3. **`convex_l2` cũ ăn rất mạnh PA-MPJPE (+16.4 mm) nhưng bị khóa trần MPJPE (+6–7 mm):**
   - Do ước lượng xoay Kabsch `R_t` độc lập từng frame để kéo Slave về khung Master, `convex_l2` cũ kế thừa toàn bộ sai số hướng toàn cục (`global_orient`) của Master trên các frame bị che khuất/inpaint.

---

### 2. Thay đổi đã triển khai

#### A. Hỗ trợ đầu vào GVHMR xuyên suốt pipeline (`compat.py`, `calib.py`, `extract_2d.py`, `executor.py`, `label_persons.py`, `run_drive_benchmark.py`)
- Tự giải gói bundle đa người GVHMR (`{'format', 'people', 'K_fullimg'}`), tổng hợp đỉnh mesh SMPL theo nhu cầu (`smpl_verts_from_params`) cho ray-casting che khuất tự thân & đa người.
- Nạp `keypoints_2d_<pid>.npz` theo từng người và **gán confidence = 0.0 trên các frame `observed_mask = False`** để loại 2D giả do ViTPose chạy trên bbox nội suy.
- Ưu tiên `K_fullimg` của GVHMR khi không có `calib.txt`.
- Thay bộ config Drive sang 14 chuỗi `configs/*_grappling2.yml` từ tab `GVHMR_All`, kèm tải `colmap/workplace/{images.txt, scale.npy, ...}` trong `colab_drive_benchmark.ipynb` để chấm MPJPE đúng extrinsics COLMAP thật.

#### B. Nâng cấp `convex_l2`: tách rời hình dáng cục bộ và hướng toàn cục `SO(3)` ([fusion_pipeline/convex_l2.py](fusion_pipeline/convex_l2.py))
Giải quyết triệt để đánh đổi giữa PA-MPJPE và MPJPE bằng kiến trúc 2 tầng (0% GT, 0 training, ~0.24s/cặp):

1. **Tầng 1 — Hình dáng cục bộ (`X_shape`):** giữ nguyên `convex_l2` gốc (Kabsch theo frame + làm mượt gia tốc `D2` giải đóng O(T) bằng `solveh_banded` + chiếu FK giữ chính xác chiều dài xương Master), dùng trọng số vật lý zero-GT (`depth_outlier`, `vis_mesh`, `conf_2d`).
2. **Tầng 2 — Hướng toàn cục tách rời (`static_orientation: true`, `lambda_ori_accel: 4.0`):**
   - Ước lượng **1 phép xoay camera tĩnh** `R_cam` (`Slave → Master`) từ các frame cùng quan sát tốt (`w_pair = sqrt(aM * aS)`) bằng weighted medoid + 3 vòng IRLS Kabsch (`_estimate_static_rotation`).
   - Tại mỗi frame `t`, độ lệch hướng toàn cục của Slave (trong hệ Master) so với Master là $\Delta R_t = R_{\text{cam}} R_t^\top$.
   - Trộn $I$ (trọng số $w^M_t = \overline{a^M_t}$) và $\Delta R_t$ (trọng số $w^S_t = \overline{a^S_t}$), làm mượt gia tốc bậc 2 theo thời gian bằng `solveh_banded` với `lambda_ori_accel = 4.0`, chiếu trực giao về $Q_t \in \mathrm{SO}(3)$, rồi xoay cứng quanh `pelvis`:
     $$X_{\text{final}, t} = c^M_t + Q_t (X_{\text{shape}, t} - c^M_t)$$
   - **Tính chất toán học:** vì $Q_t \in \mathrm{SO}(3)$ là phép xoay cứng quanh tâm hông, **PA-MPJPE và MBLE bất biến 100%** so với Tầng 1, trong khi **MPJPE giảm mạnh +25 đến +40 mm** và **Accel tiếp tục giảm** nhờ làm mượt `D2` trên quỹ đạo xoay.

#### C. Mặc định mới
- [configs/pipeline.yml](configs/pipeline.yml): `fusion.method: convex_l2`, `convex_l2.static_orientation: true`, `convex_l2.lambda_ori_accel: 4.0`, `convex_l2.smooth_root: true` (làm mượt quỹ đạo `pelvis` sau FK bằng cùng `solveh_banded` `D2` → giữ nguyên tuyệt đối PA/MPJPE/MBLE, giảm Accel camera-frame thật >50%: `003` 55.0 → **25.96 mm/f²**, `013` 97.3 → **39.20 mm/f²**).
- [colab_drive_benchmark.ipynb](colab_drive_benchmark.ipynb): mặc định `FUSION_METHOD = "convex_l2"`, `STATIC_CAMERA = True`, nối `STATIC_CAMERA` vào `convex_l2.static_orientation`, tự tải `colmap/workplace`.

---

### 3. Kết quả thực nghiệm GVHMR (Dev / Validation, COCO-17 + COLMAP seq-MPJPE)

#### `003_grappling2` (5 cam × 2 người = 40 cặp, 416 frame)
| Phương pháp | PA-MPJPE ↓ | MPJPE ↓ | MBLE ↓ | Accel ↓ | ΔPA vs base | ΔMP vs base | Thắng PA | Thắng MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (GVHMR mono) | 85.70 | 205.16 | 34.13 | 21.19 | — | — | — | — |
| `aotr` (mẫu 4 cặp) | ~80.59 | ~212.74 | 34.13 | — | +4.74 | -1.00 | — | — |
| `naive` | 78.29 | 205.00 | 34.13 | 16.54 | +7.41 | +0.15 | 30/40 | 24/40 |
| `partwise` | 79.12 | 198.85 | 34.13 | 18.47 | +6.59 | +6.31 | 37/40 | 37/40 |
| `partwise` (`static_camera=true`) | 79.12 | 191.08 | 34.13 | 27.66 | +6.59 | +14.08 | 37/40 | 31/40 |
| `convex_l2` (cũ, không SO(3)) | 69.20 | 198.88 | 34.13 | 14.80 | +16.50 | +6.28 | 38/40 | 30/40 |
| **`convex_l2` (mới, +SO(3))** | **69.20** | **173.59** | **34.13** | **14.77** | **+16.50** | **+31.57** | **38/40** | **30/40** |
| *(Tham chiếu)* `oracle_best_cam` | 77.08 | 176.38 | 31.65 | 18.77 | +8.63 | +28.77 | 20/40 | 20/40 |

#### `013_grappling2` (4 cam × 2 người = 24 cặp, 534 frame)
| Phương pháp | PA-MPJPE ↓ | MPJPE ↓ | MBLE ↓ | Accel ↓ | ΔPA vs base | ΔMP vs base | Thắng PA | Thắng MP |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (GVHMR mono) | 83.26 | 182.83 | 38.01 | 23.28 | — | — | — | — |
| `aotr` (mẫu 4 cặp) | ~82.11 | ~186.89 | 38.01 | — | +5.18 | +1.82 | — | — |
| `naive` | 76.03 | 181.12 | 38.01 | 17.98 | +7.23 | +1.71 | 21/24 | 18/24 |
| `partwise` | 77.53 | 176.59 | 38.01 | 19.89 | +5.73 | +6.24 | 24/24 | 22/24 |
| `partwise` (`static_camera=true`) | 77.53 | 160.78 | 38.01 | 31.44 | +5.73 | +22.06 | 24/24 | 19/24 |
| `convex_l2` (cũ, không SO(3)) | 66.93 | 175.62 | 38.01 | 16.42 | +16.33 | +7.22 | 24/24 | 19/24 |
| **`convex_l2` (mới, +SO(3))** | **66.93** | **135.25** | **38.01** | **16.07** | **+16.33** | **+47.59** | **24/24** | **22/24** |
| *(Tham chiếu)* `oracle_best_cam` | 76.46 | 158.00 | 37.13 | 20.44 | +6.80 | +24.83 | 12/24 | 12/24 |

---

### 4. Kết quả âm trên GVHMR (đã thử, không giữ)

| Ý tưởng đã thử | Kết quả đo được (003 / 013) | Lý do loại |
|---|---|---|
| Trộn trực tiếp 3D với `R_cam` cứng (không tách rời `X_shape`) | PA xấu đi **+6.06 mm** trên `003` (`69.20 → 75.26`), **+2.82 mm** trên `013` (`66.93 → 69.75`) | Khi 2 camera lệch góc lớn (30–180°), lấy trung bình tọa độ 3D làm co dẹp khung xương. Tách rời `SO(3)` lấy trọn lợi MPJPE mà không mất 1 mm PA nào |
| Ép `R_cam` theo trục trọng lực `smpl_params_global` của GVHMR | MPJPE tệ hơn **+1.15 mm** (`003`: `173.33 → 174.48`) và **+2.43 mm** (`013`: `135.14 → 137.57`) | Trục trọng lực ước lượng đơn cam của GVHMR có sai lệch trung vị ~5° giữa 2 cam |
| Siết mạnh trọng số 2D (`conf_2d_power=2`, `min_conf_w=0.02`, `frame_conf`, `self_reproj`, `accel_spike`) | PA tệ hơn **+0.94 đến +1.15 mm** trên cả 2 chuỗi (`69.20 → 70.35`, `66.93 → 68.08`) | Quá sắc làm mất lợi ích khử phương sai khi trộn 2 view trên các frame cùng quan sát tốt |
| Bỏ chiếu FK (`fk_project=false`) | PA tệ hơn **+1.22 mm**, MBLE vọt từ **34.13 → 40.42 mm** (`003`) và **38.01 → 42.98 mm** (`013`) | Trung bình 3D trực tiếp làm ngắn xương ở khớp gập |
| `partwise` bật `static_camera_orientation` | MPJPE giảm (+14 / +22 mm) nhưng Accel nổ từ **18.47 → 27.66** (`003`) và **19.89 → 31.44** (`013`) | Xoay sau bước làm mượt gây giật khung hình; `convex_l2` làm mượt `D2` trực tiếp trên `SO(3)` nên Accel còn giảm thêm |

---

### 5. Kiểm toán leakage & phạm vi tổng quát hóa (2026-12-01)

- **GT / COLMAP trong `fusion_pipeline/`:** **0%**. Toàn bộ `R_cam`, `aM`, `aS` tính hoàn toàn từ 3D dự đoán, SMPL mesh và ViTPose 2D của 2 camera. COLMAP chỉ dùng trong `evaluation_pipeline/`.
- **Cách ly cache:** `aotr_benchmark.py` hash toàn bộ dict `fusion.convex_l2`, nên `static_orientation: true` + `lambda_ori_accel: 4.0` tự sinh file báo cáo CSV riêng.
- **Tách split sạch:** `003_grappling2` và `013_grappling2` được coi là **dev/validation**; **12 chuỗi `*_grappling2` còn lại** chưa hề đụng tới là **held-out test** cho lần chạy Colab tới.
- **Lưu ý offline vs online:** `convex_l2` tối ưu offline toàn chuỗi `[0..T-1]` (cùng giả thiết với `partwise`, `aotr_stability`, `naive + stability`). Với camera di động, tắt `static_orientation: false`.

---

## Lưu trữ đợt trước (2026-11-18, WHAM / Hugging 002)

Tóm tắt các quyết định và sửa lỗi nền tảng từ giai đoạn WHAM (được giữ nguyên trong codebase):

- **Tắt `anatomical_calibration`:** ước lượng chiều cao từ chuỗi khớp thiếu đỉnh đầu/gót (~12%) khiến scale chi phồng ×1.137 và làm MBLE tăng gấp đôi (`22.4 → 41.5 mm` trên 53/53 cặp Hugging). Đã khóa chiều dài xương bằng Master/baseline từng frame.
- **Chuẩn hóa đánh giá Harmony4D:** mặc định `joint_set: coco17` (12 khớp thân + 5 điểm mặt từ đỉnh SMPL qua `fusion_pipeline/face.py`), `mpjpe_alignment: sequence` (1 phép xoay cố định/camera ưu tiên extrinsics COLMAP), và lọc frame tráo track bằng `evaluation.identity_mask` (`build_identity_mask.py`) + gán tên track bằng `preprocessing_data/label_persons.py`.
- **Kết quả lịch sử trên Hugging 002 (WHAM, chấm cũ `priority1` + `frame`, held-out aria02 12 cặp, mask T=10 mm):**
  - `WHAM mono`: PA 51.47 / MPJPE 64.91 / MBLE 22.43 / Accel 22.11
  - `aotr`: PA 46.16 / MPJPE 58.54 / MBLE 22.43 / Accel 13.16
  - `partwise` (depth-logit fit trên design aria01): PA 39.30 / MPJPE 47.98 / MBLE 22.43 / Accel 12.85 (phần lớn lợi thế nằm ở 3 cặp cam20 làm Master; trên chấm mới `sequence` MPJPE giữ nguyên ~113 mm do khóa hướng Master — nay đã được giải quyết bằng tầng `SO(3)` tách rời ở đợt 2026-12-01).
- **Kết quả âm giai đoạn WHAM đã loại:** hiệu chỉnh offset khớp học trên aria01 (không tổng quát sang aria02, MPJPE tệ thêm 6–9 mm), chọn cứng view từng frame (không ổn định), siết góc chỉnh trong `aotr_3d` (không vượt `aotr` gốc), và các mô hình trọng số phi tuyến `sym_mlp` / `temporal_mlp` cho `partwise` (xem `docs/nonlinear_weight_fusion_results.md`, chưa thắng đồng thời `naive` trên cả PA và MPJPE).
