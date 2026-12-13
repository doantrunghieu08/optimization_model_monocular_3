# Gom 008_grappling2

- gốc: `output_gvhmr/method_comparison/008_grappling2_convex_ext` (5086 hàng, phương pháp naive, adaptive_naive, convex_l2, convex_l2@static_orientation=false, config_sha de66364be4f7, commit 766dc47)
- `output_gvhmr/method_comparison_vs_MUC/008_grappling2_abl_ext`: giữ 8652 hàng (convex_l2@use_prior=false, convex_l2@conf_2d_power=0, convex_l2@occluded_joint_weight=1.0, convex_l2@depth_outlier_weight=1.0, convex_l2@lambda_accel=0, convex_l2@smooth_root=false, convex_l2@fk_project=false), bỏ 28: 28 × cặp không có (ok) ở nguồn gốc
- `output_gvhmr/method_comparison_vs_MUC/008_grappling2_sens_ext`: giữ 4944 hàng (convex_l2@lambda_accel=0.25, convex_l2@lambda_accel=4, convex_l2@lambda_ori_accel=1, convex_l2@lambda_ori_accel=16), bỏ 16: 16 × cặp không có (ok) ở nguồn gốc
- `output_muc/method_comparison/008_grappling2_muc_ext`: giữ 1236 hàng (muc), bỏ 4: 4 × cặp không có (ok) ở nguồn gốc
