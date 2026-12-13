# Gom 012_grappling2

- gốc: `output_gvhmr/method_comparison/012_grappling2_convex_ext` (5282 hàng, phương pháp naive, adaptive_naive, convex_l2, convex_l2@static_orientation=false, config_sha de66364be4f7, commit db3cc4e)
- `output_gvhmr/method_comparison_vs_MUC/012_grappling2_abl_ext`: giữ 9044 hàng (convex_l2@use_prior=false, convex_l2@conf_2d_power=0, convex_l2@occluded_joint_weight=1.0, convex_l2@depth_outlier_weight=1.0, convex_l2@lambda_accel=0, convex_l2@smooth_root=false, convex_l2@fk_project=false), bỏ 84: 84 × cặp không có (ok) ở nguồn gốc
- `output_gvhmr/method_comparison_vs_MUC/012_grappling2_sens_ext`: giữ 5168 hàng (convex_l2@lambda_accel=0.25, convex_l2@lambda_accel=4, convex_l2@lambda_ori_accel=1, convex_l2@lambda_ori_accel=16), bỏ 48: 48 × cặp không có (ok) ở nguồn gốc
- `output_muc/method_comparison/012_grappling2_muc_ext`: giữ 1292 hàng (muc), bỏ 12: 12 × cặp không có (ok) ở nguồn gốc
