#!/usr/bin/env python3
"""Một lệnh cho baseline MUC (Mixture of Uncalibrated Cameras, AAAI'25) trên các sequence GVHMR, ở workspace GPU riêng.

Đọc config như run_gvhmr_pipeline.py (--seq configs/<seq>.yml, hoặc --segments <tệp gộp> như harmony4d_segments.yml:
tách thành configs/<seq>.yml, thiếu pkl / keypoints / GT / COLMAP thì tự tải), gán nhãn người, identity mask, rồi
chạy MUC (env muc, GPU) cho mọi cặp camera có thứ tự và chấm bằng ĐÚNG bộ đánh giá của nhánh này (fusion.method=muc:
cùng pose export, mono, frame, identity mask, EXT=1). Ghi cùng định dạng (results_w*.csv, summary.md) vào
output_muc/method_comparison/<seq>_muc_ext; tệp dự đoán ở output_muc/predictions.

Hai workspace (mỗi pod RunPod chỉ gắn được một network volume):
  * workspace CPU (vd workspace-2, volume có repo này): đề xuất + ablation
      venv311/bin/python run_gvhmr_pipeline.py --segments configs/harmony4d_segments.yml --seq '0*_grappling2'
    -> output_gvhmr/method_comparison/<seq>_convex_ext
  * workspace GPU (volume có MUC_BK + miniconda3/envs/muc; clone repo này lên đó, chuẩn bị một lần bằng
    bash muc_baseline/setup_workspace.sh /workspace):
      venv311/bin/python run_muc_compare.py --segments configs/harmony4d_segments.yml --seq 013_grappling2 --smoke \\
          --muc-selftest 4                                                # thử 1 cặp + kiểm tra MUC tách view
      nohup venv311/bin/python run_muc_compare.py --segments configs/harmony4d_segments.yml --seq '0*_grappling2' \\
          --stop-pod > logs_muc.out 2>&1 &
    -> output_muc/method_comparison/<seq>_muc_ext
    Xong mọi sequence (trước --stop-pod), nếu output_gvhmr/method_comparison/<seq>_convex_ext có trên pod này (pod GPU
    gắn cả volume của workspace CPU) thì tự chạy run_c123.py cho các sequence của lượt này: gộp + bảng / hình / HTML ở
    output_all/method_comparison/analysis (report_all_methods_convex_l2.html: đầu trang là tóm tắt đề xuất so với MUC
    và baseline; hình png/pdf ở all_methods_convex_l2/figs). --no-compare để bỏ.
  * gom + báo cáo (ở đâu cũng được, thường là workspace CPU): run_c123.py kéo output_muc về (S3 của volume GPU
    hoặc thư mục đã chép), kiểm tra mono từng cặp khớp nhau, gộp vào output_all/ rồi làm mọi bảng / hình.
Video: MUC cần ảnh RGB, tệp segments KHÔNG có video. Nguồn: video_local / video trong config, bảng --muc-videos
(mặc định configs/harmony4D-train.xlsx, đủ 30 sequence train; cột action, cam, original_video: Drive ID hay link
tệp, tải về <data>/<seq>/exo/<cam>/images/ rồi xoá sau khi chạy; link THƯ MỤC Drive chưa dùng được, báo thiếu),
hoặc --muc-video-dir. Phải là video GVHMR đã chạy (frame_ids của GVHMR là chỉ số frame của video đó): jobs so tên
tệp video với source_path ghi trong pkl GVHMR và cảnh báo nếu khác; camera có hai dòng video khác nhau dùng dòng đầu.
Ổ đầy (Errno 122): --backup /workspace-4 đặt thư mục lớn của sequence (dữ liệu, video, kết quả, log, dự đoán MUC) ở
/workspace-4/OPT/<cùng đường dẫn> bằng symlink khi ổ chính sắp / đã đầy (xem run_gvhmr_pipeline.py --help).
Mọi tuỳ chọn khác như run_gvhmr_pipeline.py (--workers, --dry-run, --smoke, --stop-pod, --root, ...).
"""
import sys

import run_gvhmr_pipeline as pipeline

DEFAULTS = ["--methods", "muc", "--out-name", "{seq}_muc_ext", "--report-mode", "muc",
            "--root", "output_muc/method_comparison", "--muc-pred-dir", "output_muc/predictions"]

if __name__ == "__main__":
    pipeline.__doc__ = __doc__ + "\n" + pipeline.__doc__   # --help hiện cả hai
    pipeline.main(DEFAULTS + sys.argv[1:])                # tuỳ chọn người dùng đứng sau nên thắng
