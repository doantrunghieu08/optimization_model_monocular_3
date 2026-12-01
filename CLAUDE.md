# Dự án: AOTR — dung hợp pose 3D từ hai camera đơn (Harmony4D, đầu vào WHAM)

Trả lời bằng tiếng Việt.

## Ràng buộc (người dùng đã chốt)
- Suy luận/fusion **không được dùng nội tại và ngoại tại thật** của camera, với mọi phương pháp. Calib thật chỉ dùng để chấm. Đề xuất rectify fisheye đã bị bác và rollback.
- GT không bao giờ đi vào fusion.
- Config do người dùng sửa tay: hỏi trước khi ghi đè; bản thử để trong scratchpad.
- Không sửa `venv311/`. Chỉ commit khi được yêu cầu.
- Không `git add`: `venv311/`, `inputs/` (nhiều GB), `models/*.pth.tar`.

## Luồng chạy
`run_method_comparison.py run` → preprocess → `pose_pipeline` → `fusion_pipeline` → `evaluation_pipeline` → `results_w*.csv` → `report_c123.py`.
- Tham số: `configs/pipeline.yml`. Danh sách camera: `configs/<seq>.yml`.
- Biến thể ablation: `method@key=value,key2=value2` (ghi vào `fusion.<method>`).
- Bộ chính: `aotr naive adaptive_naive`.
- Chạy nặng trên RunPod; máy local (macOS, `venv311/bin/python`) không có đủ dữ liệu của mọi sequence. `venv311` chưa cài pytest.

## Phương pháp
- **aotr:** `fusion_pipeline/aotr.py`, `aotr_3d.py`; làm mượt ở `aotr_stability.py`. K ước lượng bằng f = sqrt(W²+H²), trừ khi có `calib.txt`.
- **naive:** Kabsch trên mọi khớp, trung bình 50/50, không gate.
- **adaptive_naive:** trộn hướng xương theo q = c^p·exp(−j/τ) (c: confidence 2D, j: độ rung), FK theo chiều dài xương master; có tuỳ chọn `torso_gate`.
- `use_aotr_stability` cho baseline dùng chung bước làm mượt của AOTR (ablation: tắt đi).

## Giao thức chấm (chi tiết: `docs/danh_gia_frame_va_bodyid.md`, đọc trước khi trả lời về frame/bodyID/mask)
- Đơn vị: (người, master, slave). Chấm pose master trên frame có track của người đó ở cả hai camera và có GT.
- Mapping `trackID = người`; nhiều track của một người được gộp, track dài nhất thắng khi chồng frame.
- **masked** (chính) loại frame có margin identity > 10 mm (`build_identity_mask.py`, dùng GT); **unmasked** luôn được chấm kèm.
- `EXT=1`: GT đổi sang hệ camera bằng extrinsic trong YAML, gốc là tâm hông. `EXT=0`: xoay theo COLMAP hoặc xoay fit theo GT. PA: Procrustes từng frame.
- Khớp: `coco17`; report theo 13 khớp (neck = trung điểm hai vai).
- Trung bình: khớp → frame → cặp; sequence/GỘP trung bình phẳng theo cặp; MACRO theo sequence.
- Gain = mono − fused (dương là tốt). MG: trung bình gain; WG10: trung bình 10% tệ nhất; HR@1: % cặp xấu đi > 1 mm; HBR: hại/lợi. CI95: bootstrap theo cụm (person, master).

## Report
```bash
venv311/bin/python output/method_comparison/analysis/scripts/report_c123.py --auto \
  --txt output/method_comparison/analysis/report_all.txt
```
Có: C1, C2, C3, theo khớp, ablation, masked vs unmasked, độ phủ frame.
- C1: AOTR an toàn hơn hai baseline. C2: chọn slave trước khi dung hợp (không GT). C3: giao thức đánh giá.

## Trạng thái (2026-12-01)
- Report 9 sequence EXT=1: 001_mma5, 001_sword3, 002_mma5, 003_sword3, 007_ballroom2, 009_ballroom2, 010_sword2, 013_mma5, 016_mma4. AOTR có MG PA và MPJPE cao hơn hai baseline ở 9/9, cả masked lẫn unmasked.
- Chưa có: sót@M / sót@cặp (cần chạy lại bằng runner mới); độ nhạy theo ngưỡng mask.
- Cần kiểm tra: làm mượt coi các frame đứt quãng là liền nhau; `identity_mask_005_sword3.json` nghi bị ghi đè do pkl trùng tên (xem mục 6 trong tài liệu trên).

## Lịch sử chat cũ
Phiên chính về AOTR: `~/.claude/projects/-Users-thanhnt/a5e9a1ed-ac1f-4991-8841-cf2e9584d25f.jsonl` (rất lớn; chỉ grep khi cần).
