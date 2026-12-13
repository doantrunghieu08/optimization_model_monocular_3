# Method comparison: 014_grappling2_all_ext

```json
{
 "commit": "db3cc4e",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/014_grappling2.yml",
 "mask": [
  "configs/identity_mask_014_grappling2.json"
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
   "dir": "output_gvhmr/method_comparison/014_grappling2_convex_ext",
   "rows": 4890,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/014_grappling2_abl_ext",
   "rows": 8260,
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
   "dir": "output_gvhmr/method_comparison_vs_MUC/014_grappling2_sens_ext",
   "rows": 4720,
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
   "dir": "output_muc/method_comparison/014_grappling2_muc_ext",
   "rows": 1180,
   "dropped": {},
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

### split=all, masked  (runs=590)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 59.79 | 106.12 | 27.90 | 49.96 | — |
| naive | 55.21 | 103.29 | 27.90 | 24.00 | 465/590 |
| adaptive_naive | 55.80 | 104.44 | 27.90 | 34.30 | 532/590 |
| convex_l2 | 53.24 | 98.42 | 27.90 | 21.51 | 484/590 |
| convex_l2@static_orientation=false | 53.24 | 104.57 | 27.90 | 21.56 | 484/590 |
| convex_l2@use_prior=false | 54.76 | 100.60 | 27.90 | 21.23 | 461/590 |
| convex_l2@conf_2d_power=0 | 54.21 | 99.53 | 27.90 | 21.61 | 469/590 |
| convex_l2@occluded_joint_weight=1.0 | 53.26 | 99.23 | 27.90 | 21.41 | 487/590 |
| convex_l2@depth_outlier_weight=1.0 | 52.68 | 96.84 | 27.90 | 21.47 | 487/590 |
| convex_l2@lambda_accel=0 | 53.53 | 98.91 | 27.90 | 53.28 | 475/590 |
| convex_l2@smooth_root=false | 53.24 | 98.42 | 27.90 | 49.60 | 484/590 |
| convex_l2@fk_project=false | 53.26 | 98.60 | 29.48 | 21.49 | 478/590 |
| convex_l2@lambda_accel=0.25 | 53.27 | 98.49 | 27.90 | 28.87 | 483/590 |
| convex_l2@lambda_accel=4 | 53.44 | 98.59 | 27.90 | 16.86 | 473/590 |
| convex_l2@lambda_ori_accel=1 | 53.24 | 98.47 | 27.90 | 21.56 | 484/590 |
| convex_l2@lambda_ori_accel=16 | 53.24 | 98.44 | 27.90 | 21.50 | 484/590 |
| muc | 59.82 | 132.70 | 27.39 | 187.96 | 278/590 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.59 [+0.06, +1.11] | +1.15 [+0.73, +1.56] | +10.30 [+9.36, +11.25] | 296/590 | 0.0957 |
| convex_l2 | naive | -1.97 [-2.45, -1.49] | -4.87 [-6.23, -3.56] | -2.50 [-2.63, -2.36] | 380/590 | 2.06e-18 |
| convex_l2@static_orientation=false | naive | -1.97 [-2.45, -1.49] | +1.28 [+0.25, +2.36] | -2.44 [-2.57, -2.32] | 380/590 | 2.06e-18 |
| convex_l2@use_prior=false | naive | -0.45 [-0.65, -0.27] | -2.68 [-3.74, -1.65] | -2.77 [-2.91, -2.64] | 380/590 | 1.8e-12 |
| convex_l2@conf_2d_power=0 | naive | -1.00 [-1.41, -0.59] | -3.76 [-5.01, -2.53] | -2.40 [-2.53, -2.26] | 346/590 | 1.95e-07 |
| convex_l2@occluded_joint_weight=1.0 | naive | -1.95 [-2.40, -1.50] | -4.06 [-5.33, -2.81] | -2.60 [-2.73, -2.46] | 437/590 | 2.64e-32 |
| convex_l2@depth_outlier_weight=1.0 | naive | -2.54 [-3.03, -2.07] | -6.45 [-7.82, -5.14] | -2.54 [-2.68, -2.40] | 402/590 | 3.44e-27 |
| convex_l2@lambda_accel=0 | naive | -1.68 [-2.16, -1.22] | -4.38 [-5.72, -3.08] | +29.28 [+28.01, +30.55] | 368/590 | 5.87e-13 |
| convex_l2@smooth_root=false | naive | -1.97 [-2.45, -1.49] | -4.87 [-6.23, -3.56] | +25.60 [+24.41, +26.84] | 380/590 | 2.06e-18 |
| convex_l2@fk_project=false | naive | -1.96 [-2.44, -1.47] | -4.69 [-6.04, -3.38] | -2.52 [-2.65, -2.38] | 390/590 | 9.9e-18 |
| convex_l2@lambda_accel=0.25 | naive | -1.94 [-2.42, -1.47] | -4.80 [-6.15, -3.48] | +4.86 [+4.67, +5.06] | 384/590 | 3.08e-18 |
| convex_l2@lambda_accel=4 | naive | -1.77 [-2.25, -1.29] | -4.70 [-6.06, -3.37] | -7.14 [-7.47, -6.81] | 368/590 | 2.2e-12 |
| convex_l2@lambda_ori_accel=1 | naive | -1.97 [-2.45, -1.49] | -4.82 [-6.16, -3.50] | -2.44 [-2.58, -2.30] | 380/590 | 2.06e-18 |
| convex_l2@lambda_ori_accel=16 | naive | -1.97 [-2.45, -1.49] | -4.85 [-6.20, -3.53] | -2.50 [-2.63, -2.37] | 380/590 | 2.06e-18 |
| muc | naive | +4.61 [+3.84, +5.39] | +29.41 [+26.98, +31.81] | +163.95 [+157.94, +170.31] | 134/590 | 9.66e-36 |
| naive | mono | -4.58 [-5.20, -3.95] | -2.83 [-3.30, -2.33] | -25.95 [-27.19, -24.77] | 465/590 | 1.61e-45 |
| adaptive_naive | mono | -3.99 [-4.27, -3.70] | -1.67 [-1.90, -1.44] | -15.66 [-16.56, -14.78] | 532/590 | 2.72e-85 |
| convex_l2 | mono | -6.55 [-7.42, -5.68] | -7.70 [-9.23, -6.20] | -28.45 [-29.78, -27.20] | 484/590 | 1.14e-58 |
| convex_l2@static_orientation=false | mono | -6.55 [-7.42, -5.68] | -1.55 [-2.74, -0.29] | -28.40 [-29.71, -27.15] | 484/590 | 1.14e-58 |
| convex_l2@use_prior=false | mono | -5.03 [-5.81, -4.26] | -5.51 [-6.92, -4.12] | -28.72 [-30.05, -27.47] | 461/590 | 3.35e-43 |
| convex_l2@conf_2d_power=0 | mono | -5.58 [-6.44, -4.72] | -6.58 [-8.09, -5.13] | -28.35 [-29.67, -27.10] | 469/590 | 1.57e-49 |
| convex_l2@occluded_joint_weight=1.0 | mono | -6.53 [-7.39, -5.66] | -6.88 [-8.40, -5.41] | -28.55 [-29.87, -27.30] | 487/590 | 3.56e-60 |
| convex_l2@depth_outlier_weight=1.0 | mono | -7.12 [-7.99, -6.25] | -9.28 [-10.82, -7.80] | -28.49 [-29.82, -27.23] | 487/590 | 5.54e-63 |
| convex_l2@lambda_accel=0 | mono | -6.27 [-7.13, -5.40] | -7.21 [-8.74, -5.71] | +3.32 [+3.03, +3.63] | 475/590 | 1.45e-55 |
| convex_l2@smooth_root=false | mono | -6.55 [-7.42, -5.68] | -7.70 [-9.23, -6.20] | -0.35 [-0.39, -0.31] | 484/590 | 1.14e-58 |
| convex_l2@fk_project=false | mono | -6.54 [-7.42, -5.66] | -7.52 [-9.05, -6.03] | -28.47 [-29.79, -27.21] | 478/590 | 8.55e-57 |
| convex_l2@lambda_accel=0.25 | mono | -6.52 [-7.39, -5.65] | -7.63 [-9.15, -6.13] | -21.09 [-22.15, -20.07] | 483/590 | 2.29e-58 |
| convex_l2@lambda_accel=4 | mono | -6.35 [-7.23, -5.48] | -7.52 [-9.05, -6.03] | -33.09 [-34.61, -31.66] | 473/590 | 2.16e-56 |
| convex_l2@lambda_ori_accel=1 | mono | -6.55 [-7.42, -5.68] | -7.64 [-9.18, -6.14] | -28.39 [-29.72, -27.14] | 484/590 | 1.14e-58 |
| convex_l2@lambda_ori_accel=16 | mono | -6.55 [-7.42, -5.68] | -7.68 [-9.19, -6.18] | -28.45 [-29.78, -27.20] | 484/590 | 1.14e-58 |
| muc | mono | +0.03 [-1.03, +1.11] | +26.59 [+24.16, +28.96] | +138.00 [+133.02, +143.27] | 278/590 | 0.0238 |

### split=all, unmasked  (runs=590)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 62.70 | 112.70 | 27.83 | 51.25 | — |
| naive | 57.81 | 109.66 | 27.83 | 24.12 | 456/590 |
| adaptive_naive | 58.66 | 110.94 | 27.83 | 36.06 | 529/590 |
| convex_l2 | 55.41 | 102.59 | 27.83 | 21.60 | 472/590 |
| convex_l2@static_orientation=false | 55.41 | 110.79 | 27.83 | 21.63 | 472/590 |
| convex_l2@use_prior=false | 57.36 | 106.19 | 27.83 | 21.30 | 449/590 |
| convex_l2@conf_2d_power=0 | 56.41 | 103.68 | 27.83 | 21.70 | 459/590 |
| convex_l2@occluded_joint_weight=1.0 | 55.38 | 103.13 | 27.83 | 21.49 | 477/590 |
| convex_l2@depth_outlier_weight=1.0 | 54.99 | 101.69 | 27.83 | 21.57 | 473/590 |
| convex_l2@lambda_accel=0 | 55.73 | 103.11 | 27.83 | 54.80 | 466/590 |
| convex_l2@smooth_root=false | 55.41 | 102.59 | 27.83 | 50.92 | 472/590 |
| convex_l2@fk_project=false | 55.40 | 102.76 | 29.70 | 21.57 | 468/590 |
| convex_l2@lambda_accel=0.25 | 55.45 | 102.67 | 27.83 | 29.19 | 471/590 |
| convex_l2@lambda_accel=4 | 55.57 | 102.73 | 27.83 | 16.86 | 463/590 |
| convex_l2@lambda_ori_accel=1 | 55.41 | 102.67 | 27.83 | 21.68 | 472/590 |
| convex_l2@lambda_ori_accel=16 | 55.41 | 102.57 | 27.83 | 21.59 | 472/590 |
| muc | 62.40 | 139.22 | 27.30 | 194.28 | 275/590 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.85 [+0.21, +1.47] | +1.29 [+0.76, +1.79] | +11.94 [+10.86, +13.03] | 299/590 | 0.22 |
| convex_l2 | naive | -2.40 [-2.94, -1.86] | -7.07 [-8.86, -5.30] | -2.52 [-2.66, -2.39] | 381/590 | 2.59e-18 |
| convex_l2@static_orientation=false | naive | -2.40 [-2.94, -1.86] | +1.13 [+0.02, +2.27] | -2.49 [-2.62, -2.36] | 381/590 | 2.59e-18 |
| convex_l2@use_prior=false | naive | -0.45 [-0.65, -0.26] | -3.47 [-4.99, -1.99] | -2.82 [-2.96, -2.69] | 372/590 | 8.88e-11 |
| convex_l2@conf_2d_power=0 | naive | -1.39 [-1.86, -0.93] | -5.98 [-7.68, -4.29] | -2.42 [-2.56, -2.29] | 349/590 | 8.81e-09 |
| convex_l2@occluded_joint_weight=1.0 | naive | -2.42 [-2.92, -1.92] | -6.53 [-8.27, -4.82] | -2.63 [-2.77, -2.50] | 439/590 | 8.01e-34 |
| convex_l2@depth_outlier_weight=1.0 | naive | -2.81 [-3.36, -2.27] | -7.96 [-9.78, -6.21] | -2.56 [-2.69, -2.42] | 392/590 | 3.08e-22 |
| convex_l2@lambda_accel=0 | naive | -2.08 [-2.62, -1.54] | -6.55 [-8.33, -4.79] | +30.68 [+29.37, +32.01] | 372/590 | 2.76e-13 |
| convex_l2@smooth_root=false | naive | -2.40 [-2.94, -1.86] | -7.07 [-8.86, -5.30] | +26.79 [+25.54, +28.10] | 381/590 | 2.59e-18 |
| convex_l2@fk_project=false | naive | -2.41 [-2.96, -1.86] | -6.89 [-8.69, -5.12] | -2.55 [-2.68, -2.42] | 390/590 | 5.33e-18 |
| convex_l2@lambda_accel=0.25 | naive | -2.36 [-2.90, -1.82] | -6.99 [-8.77, -5.21] | +5.07 [+4.86, +5.28] | 386/590 | 4.04e-18 |
| convex_l2@lambda_accel=4 | naive | -2.24 [-2.79, -1.70] | -6.93 [-8.73, -5.15] | -7.26 [-7.61, -6.92] | 368/590 | 3.44e-13 |
| convex_l2@lambda_ori_accel=1 | naive | -2.40 [-2.94, -1.86] | -6.99 [-8.78, -5.21] | -2.44 [-2.58, -2.31] | 381/590 | 2.59e-18 |
| convex_l2@lambda_ori_accel=16 | naive | -2.40 [-2.94, -1.86] | -7.09 [-8.87, -5.31] | -2.54 [-2.67, -2.41] | 381/590 | 2.59e-18 |
| muc | naive | +4.59 [+3.80, +5.40] | +29.56 [+27.01, +32.06] | +170.16 [+163.85, +176.73] | 148/590 | 6.13e-31 |
| naive | mono | -4.89 [-5.62, -4.15] | -3.04 [-3.62, -2.44] | -27.12 [-28.43, -25.87] | 456/590 | 1.49e-39 |
| adaptive_naive | mono | -4.04 [-4.35, -3.73] | -1.76 [-2.00, -1.52] | -15.19 [-16.10, -14.31] | 529/590 | 3.71e-85 |
| convex_l2 | mono | -7.29 [-8.30, -6.29] | -10.11 [-12.18, -8.08] | -29.65 [-31.04, -28.32] | 472/590 | 1.73e-54 |
| convex_l2@static_orientation=false | mono | -7.29 [-8.30, -6.29] | -1.91 [-3.24, -0.54] | -29.61 [-31.00, -28.29] | 472/590 | 1.73e-54 |
| convex_l2@use_prior=false | mono | -5.34 [-6.23, -4.46] | -6.51 [-8.44, -4.59] | -29.95 [-31.33, -28.62] | 449/590 | 1.79e-37 |
| convex_l2@conf_2d_power=0 | mono | -6.28 [-7.28, -5.31] | -9.02 [-11.08, -7.02] | -29.54 [-30.93, -28.22] | 459/590 | 2.28e-45 |
| convex_l2@occluded_joint_weight=1.0 | mono | -7.31 [-8.30, -6.32] | -9.57 [-11.66, -7.55] | -29.76 [-31.14, -28.44] | 477/590 | 1.68e-56 |
| convex_l2@depth_outlier_weight=1.0 | mono | -7.71 [-8.71, -6.71] | -11.01 [-13.06, -8.99] | -29.68 [-31.07, -28.36] | 473/590 | 2.37e-56 |
| convex_l2@lambda_accel=0 | mono | -6.97 [-7.97, -5.97] | -9.59 [-11.66, -7.55] | +3.55 [+3.25, +3.87] | 466/590 | 7.77e-51 |
| convex_l2@smooth_root=false | mono | -7.29 [-8.30, -6.29] | -10.11 [-12.18, -8.08] | -0.33 [-0.37, -0.29] | 472/590 | 1.73e-54 |
| convex_l2@fk_project=false | mono | -7.30 [-8.31, -6.29] | -9.94 [-12.01, -7.92] | -29.67 [-31.06, -28.35] | 468/590 | 5.16e-53 |
| convex_l2@lambda_accel=0.25 | mono | -7.25 [-8.25, -6.25] | -10.03 [-12.11, -8.01] | -22.06 [-23.17, -21.00] | 471/590 | 5.58e-54 |
| convex_l2@lambda_accel=4 | mono | -7.13 [-8.15, -6.13] | -9.97 [-12.04, -7.95] | -34.38 [-35.96, -32.87] | 463/590 | 8.62e-53 |
| convex_l2@lambda_ori_accel=1 | mono | -7.29 [-8.30, -6.29] | -10.03 [-12.11, -8.01] | -29.57 [-30.95, -28.24] | 472/590 | 1.73e-54 |
| convex_l2@lambda_ori_accel=16 | mono | -7.29 [-8.30, -6.29] | -10.13 [-12.19, -8.11] | -29.66 [-31.05, -28.34] | 472/590 | 1.73e-54 |
| muc | mono | -0.30 [-1.48, +0.89] | +26.52 [+23.94, +29.00] | +143.04 [+137.85, +148.44] | 275/590 | 0.0821 |

Units: 590 ok, 0 skipped, 170 errors.
