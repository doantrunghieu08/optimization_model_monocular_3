# Method comparison: 012_grappling2_all_ext

```json
{
 "commit": "db3cc4e",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/012_grappling2.yml",
 "mask": [
  "configs/identity_mask_012_grappling2.json"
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
   "dir": "output_gvhmr/method_comparison/012_grappling2_convex_ext",
   "rows": 5282,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/012_grappling2_abl_ext",
   "rows": 9044,
   "dropped": {
    "c\u1eb7p kh\u00f4ng c\u00f3 (ok) \u1edf ngu\u1ed3n g\u1ed1c": 84
   },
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
   "dir": "output_gvhmr/method_comparison_vs_MUC/012_grappling2_sens_ext",
   "rows": 5168,
   "dropped": {
    "c\u1eb7p kh\u00f4ng c\u00f3 (ok) \u1edf ngu\u1ed3n g\u1ed1c": 48
   },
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
   "dir": "output_muc/method_comparison/012_grappling2_muc_ext",
   "rows": 1292,
   "dropped": {
    "c\u1eb7p kh\u00f4ng c\u00f3 (ok) \u1edf ngu\u1ed3n g\u1ed1c": 12
   },
   "methods": [
    "muc"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  }
 ],
 "merged_at": "2026-12-08T02:31:27"
}
```

### split=all, masked  (runs=646)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 63.89 | 116.29 | 26.11 | 51.28 | — |
| naive | 57.80 | 113.25 | 26.11 | 25.84 | 581/646 |
| adaptive_naive | 59.58 | 114.41 | 26.11 | 41.70 | 629/646 |
| convex_l2 | 53.97 | 100.73 | 26.11 | 22.09 | 635/646 |
| convex_l2@static_orientation=false | 53.97 | 110.91 | 26.11 | 22.09 | 635/646 |
| convex_l2@use_prior=false | 57.06 | 110.99 | 26.11 | 22.75 | 584/646 |
| convex_l2@conf_2d_power=0 | 54.39 | 101.09 | 26.11 | 22.19 | 628/646 |
| convex_l2@occluded_joint_weight=1.0 | 53.72 | 100.24 | 26.11 | 21.99 | 630/646 |
| convex_l2@depth_outlier_weight=1.0 | 53.91 | 100.71 | 26.11 | 22.09 | 634/646 |
| convex_l2@lambda_accel=0 | 54.06 | 101.36 | 26.11 | 53.97 | 631/646 |
| convex_l2@smooth_root=false | 53.97 | 100.73 | 26.11 | 50.35 | 635/646 |
| convex_l2@fk_project=false | 54.00 | 101.15 | 29.09 | 22.00 | 635/646 |
| convex_l2@lambda_accel=0.25 | 53.93 | 100.81 | 26.11 | 29.16 | 634/646 |
| convex_l2@lambda_accel=4 | 54.26 | 100.97 | 26.11 | 17.80 | 633/646 |
| convex_l2@lambda_ori_accel=1 | 53.97 | 100.69 | 26.11 | 22.18 | 635/646 |
| convex_l2@lambda_ori_accel=16 | 53.97 | 100.99 | 26.11 | 22.08 | 635/646 |
| muc | 59.16 | 130.92 | 25.56 | 189.63 | 450/646 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +1.78 [+1.29, +2.29] | +1.15 [+0.83, +1.49] | +15.86 [+14.81, +16.94] | 278/646 | 5.57e-09 |
| convex_l2 | naive | -3.82 [-4.12, -3.53] | -12.52 [-14.01, -11.09] | -3.75 [-3.94, -3.55] | 580/646 | 3.84e-93 |
| convex_l2@static_orientation=false | naive | -3.82 [-4.12, -3.53] | -2.34 [-2.83, -1.85] | -3.75 [-3.93, -3.56] | 580/646 | 3.84e-93 |
| convex_l2@use_prior=false | naive | -0.74 [-0.81, -0.68] | -2.26 [-4.32, +0.09] | -3.09 [-3.48, -2.63] | 509/646 | 2.96e-69 |
| convex_l2@conf_2d_power=0 | naive | -3.41 [-3.67, -3.15] | -12.16 [-13.63, -10.74] | -3.65 [-3.84, -3.45] | 585/646 | 1.61e-95 |
| convex_l2@occluded_joint_weight=1.0 | naive | -4.08 [-4.35, -3.82] | -13.01 [-14.48, -11.60] | -3.84 [-4.04, -3.65] | 615/646 | 5.37e-104 |
| convex_l2@depth_outlier_weight=1.0 | naive | -3.89 [-4.18, -3.60] | -12.54 [-14.03, -11.11] | -3.74 [-3.94, -3.55] | 592/646 | 9.64e-96 |
| convex_l2@lambda_accel=0 | naive | -3.74 [-4.03, -3.44] | -11.89 [-13.38, -10.47] | +28.13 [+27.05, +29.23] | 570/646 | 3.2e-93 |
| convex_l2@smooth_root=false | naive | -3.82 [-4.12, -3.53] | -12.52 [-14.01, -11.09] | +24.52 [+23.48, +25.59] | 580/646 | 3.84e-93 |
| convex_l2@fk_project=false | naive | -3.80 [-4.09, -3.50] | -12.11 [-13.60, -10.67] | -3.84 [-4.05, -3.63] | 581/646 | 8.11e-93 |
| convex_l2@lambda_accel=0.25 | naive | -3.87 [-4.16, -3.58] | -12.44 [-13.93, -11.01] | +3.33 [+3.10, +3.55] | 580/646 | 6.75e-95 |
| convex_l2@lambda_accel=4 | naive | -3.54 [-3.84, -3.25] | -12.28 [-13.77, -10.85] | -8.04 [-8.37, -7.70] | 560/646 | 3.27e-85 |
| convex_l2@lambda_ori_accel=1 | naive | -3.82 [-4.12, -3.53] | -12.56 [-14.06, -11.10] | -3.66 [-3.86, -3.46] | 580/646 | 3.84e-93 |
| convex_l2@lambda_ori_accel=16 | naive | -3.82 [-4.12, -3.53] | -12.27 [-13.72, -10.86] | -3.76 [-3.95, -3.57] | 580/646 | 3.84e-93 |
| muc | naive | +1.36 [+0.83, +1.89] | +17.67 [+16.06, +19.28] | +163.79 [+158.25, +169.60] | 272/646 | 2.6e-07 |
| naive | mono | -6.09 [-6.59, -5.61] | -3.03 [-3.39, -2.68] | -25.44 [-26.51, -24.41] | 581/646 | 3.53e-81 |
| adaptive_naive | mono | -4.32 [-4.55, -4.08] | -1.88 [-2.09, -1.68] | -9.58 [-9.96, -9.20] | 629/646 | 2.21e-105 |
| convex_l2 | mono | -9.92 [-10.54, -9.31] | -15.56 [-17.14, -14.00] | -29.19 [-30.38, -28.04] | 635/646 | 1.24e-106 |
| convex_l2@static_orientation=false | mono | -9.92 [-10.54, -9.31] | -5.38 [-5.94, -4.82] | -29.19 [-30.38, -28.04] | 635/646 | 1.24e-106 |
| convex_l2@use_prior=false | mono | -6.84 [-7.37, -6.32] | -5.30 [-7.44, -2.90] | -28.53 [-29.76, -27.32] | 584/646 | 4.12e-84 |
| convex_l2@conf_2d_power=0 | mono | -9.50 [-10.11, -8.90] | -15.20 [-16.78, -13.65] | -29.09 [-30.28, -27.94] | 628/646 | 1.5e-105 |
| convex_l2@occluded_joint_weight=1.0 | mono | -10.18 [-10.80, -9.56] | -16.05 [-17.63, -14.51] | -29.29 [-30.48, -28.13] | 630/646 | 2.27e-106 |
| convex_l2@depth_outlier_weight=1.0 | mono | -9.99 [-10.61, -9.38] | -15.58 [-17.16, -14.03] | -29.19 [-30.38, -28.04] | 634/646 | 1.88e-106 |
| convex_l2@lambda_accel=0 | mono | -9.83 [-10.45, -9.21] | -14.93 [-16.50, -13.39] | +2.69 [+2.55, +2.83] | 631/646 | 3.53e-106 |
| convex_l2@smooth_root=false | mono | -9.92 [-10.54, -9.31] | -15.56 [-17.14, -14.00] | -0.92 [-1.05, -0.80] | 635/646 | 1.24e-106 |
| convex_l2@fk_project=false | mono | -9.89 [-10.52, -9.27] | -15.14 [-16.74, -13.58] | -29.28 [-30.48, -28.13] | 635/646 | 1.58e-106 |
| convex_l2@lambda_accel=0.25 | mono | -9.96 [-10.59, -9.35] | -15.48 [-17.06, -13.92] | -22.12 [-23.04, -21.23] | 634/646 | 1.42e-106 |
| convex_l2@lambda_accel=4 | mono | -9.64 [-10.26, -9.03] | -15.31 [-16.90, -13.76] | -33.48 [-34.81, -32.18] | 633/646 | 2.08e-106 |
| convex_l2@lambda_ori_accel=1 | mono | -9.92 [-10.54, -9.31] | -15.60 [-17.19, -14.03] | -29.10 [-30.29, -27.96] | 635/646 | 1.24e-106 |
| convex_l2@lambda_ori_accel=16 | mono | -9.92 [-10.54, -9.31] | -15.30 [-16.87, -13.77] | -29.20 [-30.39, -28.06] | 635/646 | 1.24e-106 |
| muc | mono | -4.73 [-5.50, -3.96] | +14.63 [+12.95, +16.35] | +138.35 [+133.58, +143.38] | 450/646 | 7.61e-28 |

### split=all, unmasked  (runs=646)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 76.90 | 170.55 | 26.25 | 67.58 | — |
| naive | 69.98 | 169.69 | 26.25 | 32.01 | 500/646 |
| adaptive_naive | 72.83 | 169.06 | 26.25 | 58.31 | 616/646 |
| convex_l2 | 62.85 | 135.97 | 26.25 | 28.80 | 574/646 |
| convex_l2@static_orientation=false | 62.85 | 168.25 | 26.25 | 27.39 | 574/646 |
| convex_l2@use_prior=false | 68.75 | 172.60 | 26.25 | 35.16 | 502/646 |
| convex_l2@conf_2d_power=0 | 63.91 | 139.28 | 26.25 | 29.32 | 556/646 |
| convex_l2@occluded_joint_weight=1.0 | 62.79 | 136.86 | 26.25 | 29.10 | 569/646 |
| convex_l2@depth_outlier_weight=1.0 | 62.75 | 135.82 | 26.25 | 28.75 | 577/646 |
| convex_l2@lambda_accel=0 | 63.09 | 137.73 | 26.25 | 73.06 | 573/646 |
| convex_l2@smooth_root=false | 62.85 | 135.97 | 26.25 | 67.42 | 574/646 |
| convex_l2@fk_project=false | 62.96 | 136.40 | 30.55 | 28.42 | 571/646 |
| convex_l2@lambda_accel=0.25 | 62.84 | 136.42 | 26.25 | 38.82 | 579/646 |
| convex_l2@lambda_accel=4 | 63.07 | 135.79 | 26.25 | 22.64 | 573/646 |
| convex_l2@lambda_ori_accel=1 | 62.85 | 136.24 | 26.25 | 29.58 | 574/646 |
| convex_l2@lambda_ori_accel=16 | 62.85 | 135.93 | 26.25 | 28.27 | 574/646 |
| muc | 67.34 | 176.78 | 25.52 | 244.10 | 461/646 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +2.85 [+2.05, +3.68] | -0.62 [-1.10, -0.14] | +26.29 [+24.92, +27.63] | 280/646 | 1.9e-08 |
| convex_l2 | naive | -7.13 [-7.71, -6.55] | -33.72 [-38.86, -28.71] | -3.21 [-3.51, -2.91] | 567/646 | 1.55e-85 |
| convex_l2@static_orientation=false | naive | -7.13 [-7.71, -6.55] | -1.44 [-2.22, -0.65] | -4.62 [-4.81, -4.43] | 567/646 | 1.55e-85 |
| convex_l2@use_prior=false | naive | -1.23 [-1.40, -1.07] | +2.92 [-1.14, +6.95] | +3.15 [+2.41, +3.90] | 474/646 | 6.4e-40 |
| convex_l2@conf_2d_power=0 | naive | -6.07 [-6.56, -5.58] | -30.41 [-35.48, -25.46] | -2.70 [-3.00, -2.38] | 570/646 | 1.26e-85 |
| convex_l2@occluded_joint_weight=1.0 | naive | -7.18 [-7.70, -6.66] | -32.82 [-37.87, -27.90] | -2.92 [-3.22, -2.61] | 595/646 | 6.22e-97 |
| convex_l2@depth_outlier_weight=1.0 | naive | -7.22 [-7.79, -6.64] | -33.86 [-39.01, -28.84] | -3.26 [-3.55, -2.97] | 579/646 | 3.51e-88 |
| convex_l2@lambda_accel=0 | naive | -6.88 [-7.45, -6.30] | -31.96 [-37.09, -26.96] | +41.05 [+39.72, +42.37] | 564/646 | 1.37e-83 |
| convex_l2@smooth_root=false | naive | -7.13 [-7.71, -6.55] | -33.72 [-38.86, -28.71] | +35.41 [+34.10, +36.71] | 567/646 | 1.55e-85 |
| convex_l2@fk_project=false | naive | -7.02 [-7.61, -6.43] | -33.29 [-38.44, -28.27] | -3.59 [-3.91, -3.28] | 562/646 | 6.73e-83 |
| convex_l2@lambda_accel=0.25 | naive | -7.14 [-7.72, -6.56] | -33.26 [-38.41, -28.25] | +6.81 [+6.47, +7.16] | 567/646 | 6.61e-86 |
| convex_l2@lambda_accel=4 | naive | -6.91 [-7.48, -6.33] | -33.90 [-39.04, -28.89] | -9.38 [-9.83, -8.92] | 561/646 | 2.07e-82 |
| convex_l2@lambda_ori_accel=1 | naive | -7.13 [-7.71, -6.55] | -33.45 [-38.61, -28.41] | -2.43 [-2.78, -2.07] | 567/646 | 1.55e-85 |
| convex_l2@lambda_ori_accel=16 | naive | -7.13 [-7.71, -6.55] | -33.76 [-38.87, -28.75] | -3.75 [-4.00, -3.49] | 567/646 | 1.55e-85 |
| muc | naive | -2.64 [-3.29, -1.99] | +7.09 [+4.81, +9.33] | +212.08 [+204.76, +219.59] | 398/646 | 6.08e-12 |
| naive | mono | -6.92 [-7.76, -6.10] | -0.87 [-1.42, -0.32] | -35.56 [-36.85, -34.27] | 500/646 | 3.43e-45 |
| adaptive_naive | mono | -4.07 [-4.39, -3.75] | -1.49 [-1.72, -1.26] | -9.27 [-9.77, -8.79] | 616/646 | 1.91e-99 |
| convex_l2 | mono | -14.05 [-15.18, -12.93] | -34.58 [-39.72, -29.58] | -38.78 [-40.22, -37.33] | 574/646 | 5.17e-87 |
| convex_l2@static_orientation=false | mono | -14.05 [-15.18, -12.93] | -2.30 [-3.32, -1.31] | -40.18 [-41.62, -38.73] | 574/646 | 5.17e-87 |
| convex_l2@use_prior=false | mono | -8.15 [-9.10, -7.21] | +2.05 [-2.27, +6.32] | -32.42 [-33.94, -30.92] | 502/646 | 7.5e-46 |
| convex_l2@conf_2d_power=0 | mono | -12.99 [-14.08, -11.91] | -31.27 [-36.30, -26.32] | -38.26 [-39.71, -36.81] | 556/646 | 1.76e-80 |
| convex_l2@occluded_joint_weight=1.0 | mono | -14.10 [-15.22, -13.02] | -33.69 [-38.71, -28.77] | -38.48 [-39.92, -37.04] | 569/646 | 6.5e-89 |
| convex_l2@depth_outlier_weight=1.0 | mono | -14.14 [-15.27, -13.03] | -34.73 [-39.84, -29.72] | -38.83 [-40.26, -37.38] | 577/646 | 7.32e-88 |
| convex_l2@lambda_accel=0 | mono | -13.80 [-14.92, -12.68] | -32.83 [-37.94, -27.82] | +5.49 [+5.19, +5.80] | 573/646 | 8.24e-85 |
| convex_l2@smooth_root=false | mono | -14.05 [-15.18, -12.93] | -34.58 [-39.72, -29.58] | -0.16 [-0.42, +0.10] | 574/646 | 5.17e-87 |
| convex_l2@fk_project=false | mono | -13.94 [-15.08, -12.82] | -34.15 [-39.30, -29.14] | -39.16 [-40.62, -37.69] | 571/646 | 1.59e-85 |
| convex_l2@lambda_accel=0.25 | mono | -14.06 [-15.19, -12.94] | -34.13 [-39.27, -29.12] | -28.75 [-29.87, -27.63] | 579/646 | 1.13e-86 |
| convex_l2@lambda_accel=4 | mono | -13.83 [-14.95, -12.71] | -34.77 [-39.90, -29.78] | -44.94 [-46.60, -43.29] | 573/646 | 3.47e-86 |
| convex_l2@lambda_ori_accel=1 | mono | -14.05 [-15.18, -12.93] | -34.31 [-39.47, -29.27] | -38.00 [-39.45, -36.54] | 574/646 | 5.17e-87 |
| convex_l2@lambda_ori_accel=16 | mono | -14.05 [-15.18, -12.93] | -34.62 [-39.72, -29.66] | -39.31 [-40.75, -37.88] | 574/646 | 5.17e-87 |
| muc | mono | -9.56 [-10.76, -8.36] | +6.23 [+3.79, +8.65] | +176.52 [+169.89, +183.41] | 461/646 | 3.46e-42 |

Units: 646 ok, 0 skipped, 114 errors.
