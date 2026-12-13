# Method comparison: 005_grappling2_all_ext

```json
{
 "commit": "43a0694",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/005_grappling2.yml",
 "mask": [
  "configs/identity_mask_005_grappling2.json"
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
   "dir": "output_gvhmr/method_comparison/005_grappling2_convex_ext",
   "rows": 3700,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/005_grappling2_abl_ext",
   "rows": 5880,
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
   "commit": "49fd8e5"
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/005_grappling2_sens_ext",
   "rows": 3360,
   "dropped": {},
   "methods": [
    "convex_l2@lambda_accel=0.25",
    "convex_l2@lambda_accel=4",
    "convex_l2@lambda_ori_accel=1",
    "convex_l2@lambda_ori_accel=16"
   ],
   "config_sha": "de66364be4f7",
   "commit": "49fd8e5"
  },
  {
   "dir": "output_muc/method_comparison/005_grappling2_muc_ext",
   "rows": 840,
   "dropped": {},
   "methods": [
    "muc"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  }
 ],
 "merged_at": "2026-12-08T02:31:24"
}
```

### split=all, masked  (runs=420)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 65.53 | 134.80 | 29.23 | 59.55 | — |
| naive | 60.03 | 133.73 | 29.23 | 31.79 | 337/420 |
| adaptive_naive | 62.34 | 133.59 | 29.23 | 50.76 | 415/420 |
| convex_l2 | 54.19 | 124.15 | 29.23 | 27.67 | 408/420 |
| convex_l2@static_orientation=false | 54.19 | 131.25 | 29.23 | 27.08 | 408/420 |
| convex_l2@use_prior=false | 58.94 | 138.94 | 29.23 | 30.50 | 344/420 |
| convex_l2@conf_2d_power=0 | 54.97 | 126.17 | 29.23 | 27.99 | 400/420 |
| convex_l2@occluded_joint_weight=1.0 | 54.11 | 126.87 | 29.23 | 28.02 | 411/420 |
| convex_l2@depth_outlier_weight=1.0 | 54.22 | 114.55 | 29.23 | 27.32 | 407/420 |
| convex_l2@lambda_accel=0 | 54.01 | 124.31 | 29.23 | 62.22 | 411/420 |
| convex_l2@smooth_root=false | 54.19 | 124.15 | 29.23 | 59.41 | 408/420 |
| convex_l2@fk_project=false | 54.51 | 124.64 | 32.97 | 27.62 | 404/420 |
| convex_l2@lambda_accel=0.25 | 54.01 | 124.10 | 29.23 | 35.64 | 409/420 |
| convex_l2@lambda_accel=4 | 54.84 | 124.59 | 29.23 | 22.80 | 402/420 |
| convex_l2@lambda_ori_accel=1 | 54.19 | 124.17 | 29.23 | 27.99 | 408/420 |
| convex_l2@lambda_ori_accel=16 | 54.19 | 124.47 | 29.23 | 27.47 | 408/420 |
| muc | 57.32 | 148.33 | 26.69 | 198.18 | 340/420 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +2.31 [+1.57, +3.04] | -0.14 [-0.62, +0.32] | +18.97 [+17.37, +20.66] | 157/420 | 1.28e-09 |
| convex_l2 | naive | -5.84 [-6.37, -5.32] | -9.58 [-15.70, -3.31] | -4.13 [-4.43, -3.82] | 389/420 | 1.07e-64 |
| convex_l2@static_orientation=false | naive | -5.84 [-6.37, -5.32] | -2.47 [-3.02, -1.92] | -4.72 [-4.93, -4.50] | 389/420 | 1.07e-64 |
| convex_l2@use_prior=false | naive | -1.09 [-1.21, -0.97] | +5.21 [+0.52, +10.16] | -1.29 [-1.89, -0.62] | 372/420 | 1.08e-55 |
| convex_l2@conf_2d_power=0 | naive | -5.07 [-5.55, -4.59] | -7.55 [-13.69, -1.31] | -3.80 [-4.12, -3.49] | 391/420 | 7.95e-65 |
| convex_l2@occluded_joint_weight=1.0 | naive | -5.92 [-6.43, -5.43] | -6.86 [-13.50, -0.14] | -3.77 [-4.18, -3.34] | 406/420 | 3.76e-68 |
| convex_l2@depth_outlier_weight=1.0 | naive | -5.81 [-6.28, -5.34] | -19.17 [-24.32, -13.65] | -4.47 [-4.74, -4.21] | 399/420 | 1.18e-68 |
| convex_l2@lambda_accel=0 | naive | -6.03 [-6.56, -5.50] | -9.41 [-15.49, -3.16] | +30.43 [+28.84, +32.08] | 400/420 | 1.18e-66 |
| convex_l2@smooth_root=false | naive | -5.84 [-6.37, -5.32] | -9.58 [-15.70, -3.31] | +27.62 [+26.06, +29.27] | 389/420 | 1.07e-64 |
| convex_l2@fk_project=false | naive | -5.53 [-6.04, -5.01] | -9.09 [-15.18, -2.85] | -4.17 [-4.47, -3.87] | 381/420 | 2.63e-62 |
| convex_l2@lambda_accel=0.25 | naive | -6.03 [-6.56, -5.50] | -9.63 [-15.73, -3.37] | +3.84 [+3.44, +4.26] | 401/420 | 1.83e-66 |
| convex_l2@lambda_accel=4 | naive | -5.19 [-5.72, -4.68] | -9.13 [-15.24, -2.88] | -8.99 [-9.45, -8.52] | 372/420 | 9.56e-57 |
| convex_l2@lambda_ori_accel=1 | naive | -5.84 [-6.37, -5.32] | -9.56 [-15.69, -3.28] | -3.80 [-4.15, -3.44] | 389/420 | 1.07e-64 |
| convex_l2@lambda_ori_accel=16 | naive | -5.84 [-6.37, -5.32] | -9.26 [-15.34, -2.99] | -4.33 [-4.59, -4.06] | 389/420 | 1.07e-64 |
| muc | naive | -2.71 [-3.27, -2.15] | +14.60 [+12.32, +16.85] | +166.38 [+161.66, +171.29] | 254/420 | 6.05e-15 |
| naive | mono | -5.50 [-6.25, -4.75] | -1.08 [-1.54, -0.59] | -27.76 [-29.38, -26.22] | 337/420 | 9.66e-37 |
| adaptive_naive | mono | -3.19 [-3.36, -3.03] | -1.21 [-1.35, -1.09] | -8.79 [-9.12, -8.46] | 415/420 | 3.56e-70 |
| convex_l2 | mono | -11.34 [-12.34, -10.37] | -10.65 [-16.87, -4.27] | -31.89 [-33.61, -30.25] | 408/420 | 5.36e-69 |
| convex_l2@static_orientation=false | mono | -11.34 [-12.34, -10.37] | -3.55 [-4.07, -3.00] | -32.48 [-34.19, -30.82] | 408/420 | 5.36e-69 |
| convex_l2@use_prior=false | mono | -6.59 [-7.43, -5.77] | +4.14 [-0.79, +9.31] | -29.05 [-30.78, -27.35] | 344/420 | 9.28e-41 |
| convex_l2@conf_2d_power=0 | mono | -10.57 [-11.53, -9.63] | -8.63 [-14.88, -2.24] | -31.57 [-33.29, -29.92] | 400/420 | 6.9e-67 |
| convex_l2@occluded_joint_weight=1.0 | mono | -11.42 [-12.41, -10.48] | -7.93 [-14.69, -1.15] | -31.53 [-33.26, -29.88] | 411/420 | 3.7e-68 |
| convex_l2@depth_outlier_weight=1.0 | mono | -11.31 [-12.26, -10.36] | -20.25 [-25.56, -14.64] | -32.23 [-33.95, -30.58] | 407/420 | 8.19e-69 |
| convex_l2@lambda_accel=0 | mono | -11.53 [-12.52, -10.56] | -10.49 [-16.68, -4.15] | +2.67 [+2.45, +2.90] | 411/420 | 5.88e-69 |
| convex_l2@smooth_root=false | mono | -11.34 [-12.34, -10.37] | -10.65 [-16.87, -4.27] | -0.14 [-0.35, +0.07] | 408/420 | 5.36e-69 |
| convex_l2@fk_project=false | mono | -11.03 [-12.02, -10.06] | -10.16 [-16.38, -3.81] | -31.93 [-33.65, -30.29] | 404/420 | 2.64e-68 |
| convex_l2@lambda_accel=0.25 | mono | -11.53 [-12.53, -10.56] | -10.70 [-16.92, -4.34] | -23.92 [-25.24, -22.65] | 409/420 | 3.55e-69 |
| convex_l2@lambda_accel=4 | mono | -10.69 [-11.68, -9.73] | -10.21 [-16.43, -3.85] | -36.75 [-38.70, -34.88] | 402/420 | 1.18e-67 |
| convex_l2@lambda_ori_accel=1 | mono | -11.34 [-12.34, -10.37] | -10.63 [-16.87, -4.24] | -31.56 [-33.29, -29.91] | 408/420 | 5.36e-69 |
| convex_l2@lambda_ori_accel=16 | mono | -11.34 [-12.34, -10.37] | -10.33 [-16.53, -3.99] | -32.09 [-33.80, -30.45] | 408/420 | 5.36e-69 |
| muc | mono | -8.21 [-9.25, -7.22] | +13.53 [+11.09, +15.87] | +138.62 [+134.45, +142.97] | 340/420 | 1.24e-45 |

### split=all, unmasked  (runs=420)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 85.88 | 224.42 | 29.83 | 82.69 | — |
| naive | 78.72 | 226.71 | 29.83 | 40.23 | 312/420 |
| adaptive_naive | 82.84 | 224.87 | 29.83 | 75.28 | 360/420 |
| convex_l2 | 69.88 | 194.26 | 29.83 | 37.10 | 392/420 |
| convex_l2@static_orientation=false | 69.88 | 223.71 | 29.83 | 34.27 | 392/420 |
| convex_l2@use_prior=false | 77.20 | 239.01 | 29.83 | 48.45 | 323/420 |
| convex_l2@conf_2d_power=0 | 70.98 | 199.21 | 29.83 | 38.38 | 377/420 |
| convex_l2@occluded_joint_weight=1.0 | 69.64 | 198.91 | 29.83 | 38.49 | 384/420 |
| convex_l2@depth_outlier_weight=1.0 | 70.25 | 190.17 | 29.83 | 37.30 | 386/420 |
| convex_l2@lambda_accel=0 | 69.95 | 195.65 | 29.83 | 90.05 | 388/420 |
| convex_l2@smooth_root=false | 69.88 | 194.26 | 29.83 | 84.41 | 392/420 |
| convex_l2@fk_project=false | 70.20 | 194.32 | 36.10 | 36.59 | 388/420 |
| convex_l2@lambda_accel=0.25 | 69.82 | 194.65 | 29.83 | 49.32 | 389/420 |
| convex_l2@lambda_accel=4 | 70.31 | 194.09 | 29.83 | 29.67 | 389/420 |
| convex_l2@lambda_ori_accel=1 | 69.88 | 194.48 | 29.83 | 38.38 | 392/420 |
| convex_l2@lambda_ori_accel=16 | 69.88 | 194.36 | 29.83 | 36.21 | 392/420 |
| muc | 72.91 | 229.55 | 27.23 | 246.09 | 333/420 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +4.12 [+3.04, +5.20] | -1.84 [-2.40, -1.29] | +35.05 [+32.19, +38.06] | 161/420 | 9.21e-12 |
| convex_l2 | naive | -8.84 [-9.66, -8.02] | -32.45 [-38.92, -26.11] | -3.13 [-3.69, -2.58] | 365/420 | 5.42e-54 |
| convex_l2@static_orientation=false | naive | -8.84 [-9.66, -8.02] | -3.00 [-4.02, -2.00] | -5.96 [-6.39, -5.57] | 365/420 | 5.42e-54 |
| convex_l2@use_prior=false | naive | -1.52 [-1.66, -1.40] | +12.30 [+7.92, +16.60] | +8.22 [+7.46, +8.96] | 374/420 | 8.29e-58 |
| convex_l2@conf_2d_power=0 | naive | -7.74 [-8.49, -7.02] | -27.50 [-33.86, -21.35] | -1.85 [-2.42, -1.29] | 363/420 | 7.94e-56 |
| convex_l2@occluded_joint_weight=1.0 | naive | -9.08 [-9.85, -8.34] | -27.80 [-34.25, -21.49] | -1.74 [-2.34, -1.14] | 388/420 | 1.96e-61 |
| convex_l2@depth_outlier_weight=1.0 | naive | -8.47 [-9.23, -7.71] | -36.54 [-42.40, -30.72] | -2.93 [-3.50, -2.38] | 366/420 | 1.91e-55 |
| convex_l2@lambda_accel=0 | naive | -8.77 [-9.59, -7.95] | -31.06 [-37.48, -24.73] | +49.81 [+47.10, +52.68] | 366/420 | 5.32e-54 |
| convex_l2@smooth_root=false | naive | -8.84 [-9.66, -8.02] | -32.45 [-38.92, -26.11] | +44.17 [+41.49, +47.01] | 365/420 | 5.42e-54 |
| convex_l2@fk_project=false | naive | -8.52 [-9.34, -7.71] | -32.39 [-38.83, -26.08] | -3.64 [-4.19, -3.10] | 360/420 | 1.36e-52 |
| convex_l2@lambda_accel=0.25 | naive | -8.91 [-9.73, -8.08] | -32.06 [-38.53, -25.71] | +9.09 [+8.62, +9.57] | 364/420 | 1.57e-54 |
| convex_l2@lambda_accel=4 | naive | -8.41 [-9.22, -7.59] | -32.62 [-39.10, -26.30] | -10.56 [-11.47, -9.70] | 358/420 | 1.27e-51 |
| convex_l2@lambda_ori_accel=1 | naive | -8.84 [-9.66, -8.02] | -32.23 [-38.74, -25.88] | -1.85 [-2.48, -1.24] | 365/420 | 5.42e-54 |
| convex_l2@lambda_ori_accel=16 | naive | -8.84 [-9.66, -8.02] | -32.35 [-38.80, -26.02] | -4.02 [-4.53, -3.53] | 365/420 | 5.42e-54 |
| muc | naive | -5.81 [-6.46, -5.15] | +2.84 [+0.44, +5.09] | +205.85 [+200.29, +211.30] | 335/420 | 7.32e-44 |
| naive | mono | -7.15 [-8.23, -6.07] | +2.29 [+1.70, +2.88] | -42.46 [-45.30, -39.74] | 312/420 | 5.67e-29 |
| adaptive_naive | mono | -3.03 [-3.60, -2.48] | +0.44 [+0.16, +0.74] | -7.42 [-7.85, -6.99] | 360/420 | 1.29e-29 |
| convex_l2 | mono | -15.99 [-17.40, -14.57] | -30.16 [-36.93, -23.54] | -45.59 [-48.91, -42.43] | 392/420 | 1.25e-59 |
| convex_l2@static_orientation=false | mono | -15.99 [-17.40, -14.57] | -0.71 [-1.84, +0.42] | -48.42 [-51.68, -45.34] | 392/420 | 1.25e-59 |
| convex_l2@use_prior=false | mono | -8.68 [-9.85, -7.50] | +14.59 [+9.79, +19.32] | -34.24 [-37.50, -31.15] | 323/420 | 7.36e-34 |
| convex_l2@conf_2d_power=0 | mono | -14.90 [-16.28, -13.53] | -25.21 [-31.90, -18.71] | -44.31 [-47.63, -41.17] | 377/420 | 5.38e-58 |
| convex_l2@occluded_joint_weight=1.0 | mono | -16.24 [-17.63, -14.87] | -25.51 [-32.26, -18.94] | -44.20 [-47.53, -41.06] | 384/420 | 2.22e-61 |
| convex_l2@depth_outlier_weight=1.0 | mono | -15.63 [-16.99, -14.24] | -34.25 [-40.32, -28.20] | -45.39 [-48.69, -42.25] | 386/420 | 3.52e-59 |
| convex_l2@lambda_accel=0 | mono | -15.92 [-17.34, -14.50] | -28.77 [-35.53, -22.15] | +7.35 [+6.93, +7.80] | 388/420 | 1.89e-59 |
| convex_l2@smooth_root=false | mono | -15.99 [-17.40, -14.57] | -30.16 [-36.93, -23.54] | +1.71 [+1.39, +2.05] | 392/420 | 1.25e-59 |
| convex_l2@fk_project=false | mono | -15.67 [-17.07, -14.25] | -30.10 [-36.85, -23.52] | -46.10 [-49.41, -42.94] | 388/420 | 5.59e-59 |
| convex_l2@lambda_accel=0.25 | mono | -16.06 [-17.47, -14.64] | -29.78 [-36.56, -23.16] | -33.37 [-35.99, -30.90] | 389/420 | 1.05e-59 |
| convex_l2@lambda_accel=4 | mono | -15.56 [-16.96, -14.14] | -30.33 [-37.10, -23.73] | -53.02 [-56.72, -49.51] | 389/420 | 8.72e-59 |
| convex_l2@lambda_ori_accel=1 | mono | -15.99 [-17.40, -14.57] | -29.94 [-36.75, -23.30] | -44.32 [-47.65, -41.13] | 392/420 | 1.25e-59 |
| convex_l2@lambda_ori_accel=16 | mono | -15.99 [-17.40, -14.57] | -30.06 [-36.81, -23.45] | -46.48 [-49.78, -43.34] | 392/420 | 1.25e-59 |
| muc | mono | -12.96 [-14.30, -11.61] | +5.12 [+2.58, +7.56] | +163.39 [+159.09, +167.73] | 333/420 | 2.8e-47 |

Units: 420 ok, 0 skipped, 340 errors.
