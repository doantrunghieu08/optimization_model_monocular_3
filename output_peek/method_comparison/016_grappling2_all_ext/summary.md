# Method comparison: 016_grappling2_all_ext

```json
{
 "commit": "db3cc4e",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/016_grappling2.yml",
 "mask": [
  "configs/identity_mask_016_grappling2.json"
 ],
 "mask_margin_mm": 10.0,
 "splits": null,
 "methods": [
  "naive",
  "adaptive_naive",
  "convex_l2",
  "convex_l2@static_orientation=false",
  "convex_l2@use_prior=false",
  "convex_l2@conf_2d_power=0",
  "convex_l2@occluded_joint_weight=1.0",
  "convex_l2@depth_outlier_weight=1.0",
  "convex_l2@lambda_accel=0",
  "convex_l2@smooth_root=false",
  "convex_l2@fk_project=false",
  "convex_l2@lambda_accel=0.25",
  "convex_l2@lambda_accel=4",
  "convex_l2@lambda_ori_accel=1",
  "convex_l2@lambda_ori_accel=16",
  "muc"
 ],
 "use_pair_modes": false,
 "units_total": 760,
 "merged_from": [
  {
   "dir": "output_gvhmr/method_comparison/016_grappling2_convex_ext",
   "rows": 6080,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/016_grappling2_abl_ext",
   "rows": 10640,
   "dropped": {},
   "methods": [
    "convex_l2@use_prior=false",
    "convex_l2@conf_2d_power=0",
    "convex_l2@occluded_joint_weight=1.0",
    "convex_l2@depth_outlier_weight=1.0",
    "convex_l2@lambda_accel=0",
    "convex_l2@smooth_root=false",
    "convex_l2@fk_project=false"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/016_grappling2_sens_ext",
   "rows": 6080,
   "dropped": {},
   "methods": [
    "convex_l2@lambda_accel=0.25",
    "convex_l2@lambda_accel=4",
    "convex_l2@lambda_ori_accel=1",
    "convex_l2@lambda_ori_accel=16"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  },
  {
   "dir": "output_muc/method_comparison/016_grappling2_muc_ext",
   "rows": 1520,
   "dropped": {},
   "methods": [
    "muc"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  }
 ],
 "merged_at": "2026-12-08T02:31:28"
}
```

### split=all, masked  (runs=760)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 52.78 | 110.14 | 27.82 | 64.06 | — |
| naive | 48.57 | 108.53 | 27.82 | 35.38 | 633/760 |
| adaptive_naive | 48.96 | 108.45 | 27.82 | 53.06 | 747/760 |
| convex_l2 | 45.27 | 95.40 | 27.82 | 29.97 | 730/760 |
| convex_l2@static_orientation=false | 45.27 | 106.56 | 27.82 | 30.08 | 730/760 |
| convex_l2@use_prior=false | 47.95 | 105.89 | 27.82 | 31.29 | 643/760 |
| convex_l2@conf_2d_power=0 | 45.60 | 96.26 | 27.82 | 30.05 | 712/760 |
| convex_l2@occluded_joint_weight=1.0 | 45.58 | 96.36 | 27.82 | 30.03 | 720/760 |
| convex_l2@depth_outlier_weight=1.0 | 44.64 | 92.08 | 27.82 | 29.87 | 738/760 |
| convex_l2@lambda_accel=0 | 45.37 | 95.95 | 27.82 | 64.80 | 731/760 |
| convex_l2@smooth_root=false | 45.27 | 95.40 | 27.82 | 63.39 | 730/760 |
| convex_l2@fk_project=false | 45.38 | 95.76 | 29.50 | 30.03 | 726/760 |
| convex_l2@lambda_accel=0.25 | 45.27 | 95.56 | 27.82 | 39.00 | 732/760 |
| convex_l2@lambda_accel=4 | 45.59 | 95.41 | 27.82 | 23.83 | 724/760 |
| convex_l2@lambda_ori_accel=1 | 45.27 | 95.33 | 27.82 | 30.01 | 730/760 |
| convex_l2@lambda_ori_accel=16 | 45.27 | 95.68 | 27.82 | 29.99 | 730/760 |
| muc | 46.25 | 129.28 | 27.22 | 170.53 | 619/760 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.39 [-0.04, +0.81] | -0.08 [-0.36, +0.17] | +17.68 [+14.92, +20.64] | 453/760 | 0.00341 |
| convex_l2 | naive | -3.30 [-3.69, -2.92] | -13.13 [-15.27, -11.04] | -5.41 [-6.05, -4.83] | 531/760 | 1.08e-47 |
| convex_l2@static_orientation=false | naive | -3.30 [-3.69, -2.92] | -1.97 [-2.39, -1.56] | -5.30 [-5.92, -4.73] | 531/760 | 1.08e-47 |
| convex_l2@use_prior=false | naive | -0.62 [-0.70, -0.54] | -2.64 [-4.06, -1.15] | -4.09 [-4.72, -3.49] | 556/760 | 8.12e-48 |
| convex_l2@conf_2d_power=0 | naive | -2.97 [-3.36, -2.60] | -12.27 [-14.40, -10.20] | -5.33 [-5.97, -4.75] | 524/760 | 1.17e-40 |
| convex_l2@occluded_joint_weight=1.0 | naive | -2.99 [-3.39, -2.61] | -12.17 [-14.29, -10.12] | -5.35 [-5.99, -4.77] | 548/760 | 1.49e-42 |
| convex_l2@depth_outlier_weight=1.0 | naive | -3.94 [-4.30, -3.58] | -16.45 [-18.43, -14.49] | -5.51 [-6.14, -4.93] | 631/760 | 4.17e-94 |
| convex_l2@lambda_accel=0 | naive | -3.20 [-3.60, -2.81] | -12.58 [-14.70, -10.53] | +29.42 [+26.83, +32.17] | 505/760 | 3.41e-42 |
| convex_l2@smooth_root=false | naive | -3.30 [-3.69, -2.92] | -13.13 [-15.27, -11.04] | +28.01 [+25.39, +30.80] | 531/760 | 1.08e-47 |
| convex_l2@fk_project=false | naive | -3.19 [-3.58, -2.80] | -12.77 [-14.90, -10.69] | -5.35 [-5.98, -4.77] | 516/760 | 2.61e-42 |
| convex_l2@lambda_accel=0.25 | naive | -3.30 [-3.70, -2.92] | -12.97 [-15.11, -10.90] | +3.62 [+3.25, +4.00] | 529/760 | 2.02e-47 |
| convex_l2@lambda_accel=4 | naive | -2.98 [-3.38, -2.60] | -13.12 [-15.26, -11.03] | -11.55 [-12.73, -10.45] | 486/760 | 2.05e-34 |
| convex_l2@lambda_ori_accel=1 | naive | -3.30 [-3.69, -2.92] | -13.20 [-15.34, -11.11] | -5.37 [-6.00, -4.79] | 531/760 | 1.08e-47 |
| convex_l2@lambda_ori_accel=16 | naive | -3.30 [-3.69, -2.92] | -12.85 [-14.98, -10.78] | -5.39 [-6.03, -4.81] | 531/760 | 1.08e-47 |
| muc | naive | -2.32 [-2.69, -1.95] | +20.75 [+19.49, +22.01] | +135.15 [+128.25, +142.30] | 450/760 | 6.91e-21 |
| naive | mono | -4.21 [-4.64, -3.76] | -1.61 [-1.88, -1.33] | -28.68 [-31.49, -26.04] | 633/760 | 2.99e-62 |
| adaptive_naive | mono | -3.81 [-3.99, -3.63] | -1.70 [-1.87, -1.52] | -11.00 [-11.34, -10.66] | 747/760 | 1.28e-125 |
| convex_l2 | mono | -7.50 [-8.14, -6.87] | -14.74 [-16.92, -12.62] | -34.08 [-37.47, -30.95] | 730/760 | 3.23e-122 |
| convex_l2@static_orientation=false | mono | -7.50 [-8.14, -6.87] | -3.58 [-4.02, -3.14] | -33.97 [-37.33, -30.84] | 730/760 | 3.23e-122 |
| convex_l2@use_prior=false | mono | -4.83 [-5.32, -4.33] | -4.25 [-5.82, -2.59] | -32.76 [-36.04, -29.68] | 643/760 | 8.47e-63 |
| convex_l2@conf_2d_power=0 | mono | -7.18 [-7.81, -6.55] | -13.88 [-16.03, -11.78] | -34.01 [-37.37, -30.87] | 712/760 | 2.65e-116 |
| convex_l2@occluded_joint_weight=1.0 | mono | -7.20 [-7.83, -6.57] | -13.79 [-15.93, -11.70] | -34.03 [-37.40, -30.89] | 720/760 | 5.08e-118 |
| convex_l2@depth_outlier_weight=1.0 | mono | -8.14 [-8.77, -7.51] | -18.06 [-20.09, -16.07] | -34.18 [-37.57, -31.05] | 738/760 | 4.01e-124 |
| convex_l2@lambda_accel=0 | mono | -7.40 [-8.04, -6.77] | -14.20 [-16.34, -12.12] | +0.74 [+0.64, +0.84] | 731/760 | 5.88e-120 |
| convex_l2@smooth_root=false | mono | -7.50 [-8.14, -6.87] | -14.74 [-16.92, -12.62] | -0.67 [-0.72, -0.62] | 730/760 | 3.23e-122 |
| convex_l2@fk_project=false | mono | -7.39 [-8.04, -6.75] | -14.38 [-16.56, -12.28] | -34.02 [-37.39, -30.89] | 726/760 | 1.56e-121 |
| convex_l2@lambda_accel=0.25 | mono | -7.51 [-8.15, -6.87] | -14.59 [-16.76, -12.48] | -25.06 [-27.55, -22.72] | 732/760 | 5.53e-122 |
| convex_l2@lambda_accel=4 | mono | -7.19 [-7.82, -6.56] | -14.73 [-16.91, -12.62] | -40.23 [-44.10, -36.61] | 724/760 | 4.12e-120 |
| convex_l2@lambda_ori_accel=1 | mono | -7.50 [-8.14, -6.87] | -14.81 [-16.98, -12.69] | -34.04 [-37.42, -30.91] | 730/760 | 3.23e-122 |
| convex_l2@lambda_ori_accel=16 | mono | -7.50 [-8.14, -6.87] | -14.47 [-16.63, -12.36] | -34.07 [-37.45, -30.93] | 730/760 | 3.23e-122 |
| muc | mono | -6.53 [-7.16, -5.88] | +19.14 [+17.92, +20.36] | +106.48 [+99.13, +113.87] | 619/760 | 4.04e-87 |

### split=all, unmasked  (runs=760)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 57.98 | 127.08 | 28.24 | 80.95 | — |
| naive | 53.55 | 126.19 | 28.24 | 41.80 | 595/760 |
| adaptive_naive | 54.45 | 125.52 | 28.24 | 71.00 | 747/760 |
| convex_l2 | 47.19 | 100.53 | 28.24 | 36.13 | 733/760 |
| convex_l2@static_orientation=false | 47.19 | 123.81 | 28.24 | 36.14 | 733/760 |
| convex_l2@use_prior=false | 52.74 | 124.53 | 28.24 | 40.06 | 603/760 |
| convex_l2@conf_2d_power=0 | 48.07 | 102.97 | 28.24 | 36.34 | 698/760 |
| convex_l2@occluded_joint_weight=1.0 | 47.94 | 102.94 | 28.24 | 36.32 | 707/760 |
| convex_l2@depth_outlier_weight=1.0 | 46.55 | 96.61 | 28.24 | 36.02 | 735/760 |
| convex_l2@lambda_accel=0 | 47.35 | 101.46 | 28.24 | 82.48 | 719/760 |
| convex_l2@smooth_root=false | 47.19 | 100.53 | 28.24 | 80.35 | 733/760 |
| convex_l2@fk_project=false | 47.30 | 100.93 | 30.17 | 36.19 | 723/760 |
| convex_l2@lambda_accel=0.25 | 47.19 | 100.77 | 28.24 | 48.22 | 731/760 |
| convex_l2@lambda_accel=4 | 47.53 | 100.52 | 28.24 | 27.55 | 728/760 |
| convex_l2@lambda_ori_accel=1 | 47.19 | 100.58 | 28.24 | 36.19 | 733/760 |
| convex_l2@lambda_ori_accel=16 | 47.19 | 100.88 | 28.24 | 36.14 | 733/760 |
| muc | 49.24 | 147.07 | 27.60 | 226.58 | 598/760 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.90 [+0.24, +1.54] | -0.67 [-1.05, -0.29] | +29.20 [+25.75, +32.81] | 437/760 | 0.491 |
| convex_l2 | naive | -6.36 [-6.93, -5.81] | -25.67 [-28.75, -22.55] | -5.67 [-6.21, -5.17] | 598/760 | 5.49e-85 |
| convex_l2@static_orientation=false | naive | -6.36 [-6.93, -5.81] | -2.39 [-2.92, -1.86] | -5.67 [-6.19, -5.18] | 598/760 | 5.49e-85 |
| convex_l2@use_prior=false | naive | -0.81 [-0.94, -0.68] | -1.66 [-3.94, +0.66] | -1.74 [-2.37, -1.12] | 510/760 | 5.93e-29 |
| convex_l2@conf_2d_power=0 | naive | -5.48 [-6.01, -4.96] | -23.22 [-26.22, -20.19] | -5.46 [-6.00, -4.96] | 579/760 | 3.91e-74 |
| convex_l2@occluded_joint_weight=1.0 | naive | -5.62 [-6.17, -5.08] | -23.25 [-26.24, -20.22] | -5.48 [-6.02, -4.98] | 616/760 | 1.24e-76 |
| convex_l2@depth_outlier_weight=1.0 | naive | -7.01 [-7.56, -6.47] | -29.59 [-32.71, -26.47] | -5.78 [-6.31, -5.27] | 659/760 | 1.75e-107 |
| convex_l2@lambda_accel=0 | naive | -6.21 [-6.77, -5.65] | -24.73 [-27.77, -21.66] | +40.68 [+37.36, +44.15] | 579/760 | 1.06e-79 |
| convex_l2@smooth_root=false | naive | -6.36 [-6.93, -5.81] | -25.67 [-28.75, -22.55] | +38.55 [+35.24, +42.00] | 598/760 | 5.49e-85 |
| convex_l2@fk_project=false | naive | -6.25 [-6.82, -5.69] | -25.26 [-28.33, -22.16] | -5.61 [-6.15, -5.11] | 579/760 | 2.47e-79 |
| convex_l2@lambda_accel=0.25 | naive | -6.36 [-6.93, -5.80] | -25.42 [-28.50, -22.32] | +6.41 [+5.87, +6.99] | 596/760 | 2.15e-84 |
| convex_l2@lambda_accel=4 | naive | -6.02 [-6.58, -5.48] | -25.67 [-28.75, -22.55] | -14.25 [-15.50, -13.07] | 568/760 | 1.73e-75 |
| convex_l2@lambda_ori_accel=1 | naive | -6.36 [-6.93, -5.81] | -25.62 [-28.71, -22.50] | -5.62 [-6.15, -5.11] | 598/760 | 5.49e-85 |
| convex_l2@lambda_ori_accel=16 | naive | -6.36 [-6.93, -5.81] | -25.31 [-28.36, -22.23] | -5.66 [-6.19, -5.15] | 598/760 | 5.49e-85 |
| muc | naive | -4.31 [-4.82, -3.82] | +20.88 [+19.51, +22.25] | +184.78 [+175.29, +194.35] | 506/760 | 1.57e-42 |
| naive | mono | -4.43 [-5.06, -3.77] | -0.89 [-1.26, -0.50] | -39.14 [-42.63, -35.79] | 595/760 | 6.92e-38 |
| adaptive_naive | mono | -3.53 [-3.69, -3.36] | -1.55 [-1.71, -1.39] | -9.95 [-10.29, -9.61] | 747/760 | 1.36e-125 |
| convex_l2 | mono | -10.79 [-11.74, -9.85] | -26.55 [-29.72, -23.38] | -44.81 [-48.80, -40.98] | 733/760 | 3.65e-122 |
| convex_l2@static_orientation=false | mono | -10.79 [-11.74, -9.85] | -3.27 [-3.83, -2.69] | -44.81 [-48.79, -41.01] | 733/760 | 3.65e-122 |
| convex_l2@use_prior=false | mono | -5.23 [-5.97, -4.47] | -2.55 [-5.05, +0.03] | -40.88 [-44.86, -37.08] | 603/760 | 1.78e-37 |
| convex_l2@conf_2d_power=0 | mono | -9.91 [-10.83, -8.99] | -24.11 [-27.22, -20.99] | -44.61 [-48.62, -40.79] | 698/760 | 2.02e-107 |
| convex_l2@occluded_joint_weight=1.0 | mono | -10.04 [-10.97, -9.11] | -24.13 [-27.24, -20.99] | -44.63 [-48.63, -40.81] | 707/760 | 2.57e-111 |
| convex_l2@depth_outlier_weight=1.0 | mono | -11.43 [-12.38, -10.50] | -30.47 [-33.65, -27.29] | -44.92 [-48.94, -41.09] | 735/760 | 9.56e-124 |
| convex_l2@lambda_accel=0 | mono | -10.63 [-11.58, -9.69] | -25.62 [-28.74, -22.48] | +1.54 [+1.35, +1.73] | 719/760 | 1.11e-118 |
| convex_l2@smooth_root=false | mono | -10.79 [-11.74, -9.85] | -26.55 [-29.72, -23.38] | -0.60 [-0.70, -0.49] | 733/760 | 3.65e-122 |
| convex_l2@fk_project=false | mono | -10.68 [-11.64, -9.73] | -26.15 [-29.31, -22.99] | -44.76 [-48.75, -40.93] | 723/760 | 2.46e-120 |
| convex_l2@lambda_accel=0.25 | mono | -10.78 [-11.74, -9.85] | -26.30 [-29.46, -23.14] | -32.73 [-35.68, -29.89] | 731/760 | 2.45e-121 |
| convex_l2@lambda_accel=4 | mono | -10.45 [-11.38, -9.53] | -26.56 [-29.72, -23.38] | -53.40 [-58.09, -48.92] | 728/760 | 4.2e-121 |
| convex_l2@lambda_ori_accel=1 | mono | -10.79 [-11.74, -9.85] | -26.50 [-29.67, -23.33] | -44.76 [-48.77, -40.93] | 733/760 | 3.65e-122 |
| convex_l2@lambda_ori_accel=16 | mono | -10.79 [-11.74, -9.85] | -26.20 [-29.34, -23.04] | -44.80 [-48.79, -40.97] | 733/760 | 3.65e-122 |
| muc | mono | -8.74 [-9.66, -7.81] | +19.99 [+18.65, +21.36] | +145.63 [+136.56, +154.73] | 598/760 | 1.19e-69 |

Units: 760 ok, 0 skipped, 0 errors.
