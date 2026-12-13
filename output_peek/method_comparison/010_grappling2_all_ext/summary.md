# Method comparison: 010_grappling2_all_ext

```json
{
 "commit": "db3cc4e",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/010_grappling2.yml",
 "mask": [
  "configs/identity_mask_010_grappling2.json"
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
   "dir": "output_gvhmr/method_comparison/010_grappling2_convex_ext",
   "rows": 5800,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/010_grappling2_abl_ext",
   "rows": 10080,
   "dropped": {
    "c\u1eb7p kh\u00f4ng c\u00f3 (ok) \u1edf ngu\u1ed3n g\u1ed1c": 28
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
   "commit": "49fd8e5"
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/010_grappling2_sens_ext",
   "rows": 5760,
   "dropped": {
    "c\u1eb7p kh\u00f4ng c\u00f3 (ok) \u1edf ngu\u1ed3n g\u1ed1c": 16
   },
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
   "dir": "output_muc/method_comparison/010_grappling2_muc_ext",
   "rows": 1440,
   "dropped": {
    "c\u1eb7p kh\u00f4ng c\u00f3 (ok) \u1edf ngu\u1ed3n g\u1ed1c": 4
   },
   "methods": [
    "muc"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  }
 ],
 "merged_at": "2026-12-08T02:31:26"
}
```

### split=all, masked  (runs=720)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 58.09 | 117.57 | 28.91 | 43.45 | — |
| naive | 52.98 | 115.71 | 28.91 | 22.38 | 574/720 |
| adaptive_naive | 53.58 | 115.86 | 28.91 | 33.73 | 657/720 |
| convex_l2 | 49.71 | 98.60 | 28.91 | 19.22 | 625/720 |
| convex_l2@static_orientation=false | 49.71 | 111.82 | 28.91 | 19.32 | 625/720 |
| convex_l2@use_prior=false | 52.38 | 113.16 | 28.91 | 20.00 | 566/720 |
| convex_l2@conf_2d_power=0 | 50.17 | 100.02 | 28.91 | 19.32 | 607/720 |
| convex_l2@occluded_joint_weight=1.0 | 49.58 | 101.19 | 28.91 | 19.23 | 635/720 |
| convex_l2@depth_outlier_weight=1.0 | 49.61 | 98.41 | 28.91 | 19.21 | 628/720 |
| convex_l2@lambda_accel=0 | 49.82 | 98.90 | 28.91 | 44.47 | 621/720 |
| convex_l2@smooth_root=false | 49.71 | 98.60 | 28.91 | 41.99 | 625/720 |
| convex_l2@fk_project=false | 49.88 | 98.96 | 31.02 | 19.20 | 622/720 |
| convex_l2@lambda_accel=0.25 | 49.72 | 98.67 | 28.91 | 25.08 | 625/720 |
| convex_l2@lambda_accel=4 | 49.85 | 98.72 | 28.91 | 15.24 | 622/720 |
| convex_l2@lambda_ori_accel=1 | 49.71 | 98.60 | 28.91 | 19.23 | 625/720 |
| convex_l2@lambda_ori_accel=16 | 49.71 | 98.75 | 28.91 | 19.25 | 625/720 |
| muc | 52.80 | 122.49 | 26.90 | 150.91 | 451/720 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.60 [+0.08, +1.16] | +0.15 [-0.14, +0.45] | +11.35 [+8.51, +14.54] | 449/720 | 8.35e-07 |
| convex_l2 | naive | -3.26 [-3.68, -2.87] | -17.11 [-20.31, -14.16] | -3.16 [-3.67, -2.70] | 521/720 | 1.84e-52 |
| convex_l2@static_orientation=false | naive | -3.26 [-3.68, -2.87] | -3.89 [-4.50, -3.30] | -3.06 [-3.57, -2.60] | 521/720 | 1.84e-52 |
| convex_l2@use_prior=false | naive | -0.60 [-0.73, -0.47] | -2.55 [-4.69, -0.48] | -2.38 [-2.89, -1.91] | 446/720 | 1.17e-17 |
| convex_l2@conf_2d_power=0 | naive | -2.81 [-3.20, -2.45] | -15.69 [-18.81, -12.90] | -3.05 [-3.55, -2.61] | 509/720 | 8.9e-45 |
| convex_l2@occluded_joint_weight=1.0 | naive | -3.40 [-3.80, -3.02] | -14.52 [-17.80, -11.38] | -3.15 [-3.65, -2.70] | 605/720 | 2e-85 |
| convex_l2@depth_outlier_weight=1.0 | naive | -3.36 [-3.78, -2.97] | -17.30 [-20.50, -14.35] | -3.17 [-3.68, -2.71] | 532/720 | 1.93e-58 |
| convex_l2@lambda_accel=0 | naive | -3.15 [-3.57, -2.75] | -16.81 [-19.96, -13.90] | +22.10 [+19.41, +25.07] | 507/720 | 9.21e-46 |
| convex_l2@smooth_root=false | naive | -3.26 [-3.68, -2.87] | -17.11 [-20.31, -14.16] | +19.62 [+16.96, +22.57] | 521/720 | 1.84e-52 |
| convex_l2@fk_project=false | naive | -3.10 [-3.51, -2.70] | -16.75 [-19.94, -13.81] | -3.18 [-3.69, -2.73] | 497/720 | 6.92e-44 |
| convex_l2@lambda_accel=0.25 | naive | -3.26 [-3.68, -2.86] | -17.04 [-20.24, -14.09] | +2.70 [+2.27, +3.19] | 520/720 | 2.73e-51 |
| convex_l2@lambda_accel=4 | naive | -3.12 [-3.54, -2.74] | -16.99 [-20.18, -14.06] | -7.14 [-8.43, -5.99] | 504/720 | 5.74e-47 |
| convex_l2@lambda_ori_accel=1 | naive | -3.26 [-3.68, -2.87] | -17.11 [-20.32, -14.16] | -3.15 [-3.66, -2.69] | 521/720 | 1.84e-52 |
| convex_l2@lambda_ori_accel=16 | naive | -3.26 [-3.68, -2.87] | -16.96 [-20.12, -14.04] | -3.13 [-3.63, -2.67] | 521/720 | 1.84e-52 |
| muc | naive | -0.18 [-0.64, +0.27] | +6.78 [+3.98, +9.36] | +128.53 [+124.29, +133.00] | 349/720 | 0.564 |
| naive | mono | -5.11 [-5.77, -4.48] | -1.86 [-2.25, -1.47] | -21.08 [-24.13, -18.36] | 574/720 | 1.03e-51 |
| adaptive_naive | mono | -4.51 [-4.80, -4.23] | -1.71 [-1.98, -1.45] | -9.72 [-10.00, -9.43] | 657/720 | 1.49e-107 |
| convex_l2 | mono | -8.38 [-9.26, -7.54] | -18.97 [-22.29, -15.91] | -24.24 [-27.75, -21.10] | 625/720 | 1e-94 |
| convex_l2@static_orientation=false | mono | -8.38 [-9.26, -7.54] | -5.76 [-6.55, -4.98] | -24.14 [-27.66, -21.00] | 625/720 | 1e-94 |
| convex_l2@use_prior=false | mono | -5.71 [-6.47, -4.98] | -4.42 [-6.76, -2.13] | -23.46 [-26.98, -20.31] | 566/720 | 7.62e-50 |
| convex_l2@conf_2d_power=0 | mono | -7.92 [-8.78, -7.09] | -17.56 [-20.81, -14.59] | -24.13 [-27.65, -21.00] | 607/720 | 6.13e-83 |
| convex_l2@occluded_joint_weight=1.0 | mono | -8.51 [-9.38, -7.67] | -16.39 [-19.78, -13.16] | -24.23 [-27.74, -21.11] | 635/720 | 1.41e-96 |
| convex_l2@depth_outlier_weight=1.0 | mono | -8.48 [-9.36, -7.64] | -19.17 [-22.48, -16.09] | -24.24 [-27.76, -21.11] | 628/720 | 2.05e-96 |
| convex_l2@lambda_accel=0 | mono | -8.27 [-9.15, -7.42] | -18.67 [-21.96, -15.63] | +1.02 [+0.83, +1.20] | 621/720 | 1.3e-91 |
| convex_l2@smooth_root=false | mono | -8.38 [-9.26, -7.54] | -18.97 [-22.29, -15.91] | -1.46 [-1.77, -1.18] | 625/720 | 1e-94 |
| convex_l2@fk_project=false | mono | -8.21 [-9.09, -7.37] | -18.62 [-21.93, -15.56] | -24.26 [-27.77, -21.13] | 622/720 | 1.4e-91 |
| convex_l2@lambda_accel=0.25 | mono | -8.37 [-9.25, -7.53] | -18.90 [-22.22, -15.84] | -18.37 [-20.99, -16.07] | 625/720 | 3.54e-94 |
| convex_l2@lambda_accel=4 | mono | -8.24 [-9.11, -7.41] | -18.85 [-22.16, -15.80] | -28.21 [-32.51, -24.36] | 622/720 | 8.28e-93 |
| convex_l2@lambda_ori_accel=1 | mono | -8.38 [-9.26, -7.54] | -18.97 [-22.31, -15.90] | -24.22 [-27.75, -21.09] | 625/720 | 1e-94 |
| convex_l2@lambda_ori_accel=16 | mono | -8.38 [-9.26, -7.54] | -18.82 [-22.11, -15.79] | -24.20 [-27.72, -21.07] | 625/720 | 1e-94 |
| muc | mono | -5.29 [-6.21, -4.41] | +4.92 [+2.08, +7.56] | +107.46 [+104.00, +111.04] | 451/720 | 9.01e-22 |

### split=all, unmasked  (runs=720)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 61.03 | 129.31 | 29.16 | 49.18 | — |
| naive | 55.74 | 127.87 | 29.16 | 24.50 | 563/720 |
| adaptive_naive | 56.57 | 127.67 | 29.16 | 39.80 | 656/720 |
| convex_l2 | 50.81 | 100.86 | 29.16 | 21.52 | 624/720 |
| convex_l2@static_orientation=false | 50.81 | 123.82 | 29.16 | 21.49 | 624/720 |
| convex_l2@use_prior=false | 54.96 | 127.15 | 29.16 | 25.18 | 553/720 |
| convex_l2@conf_2d_power=0 | 51.70 | 103.23 | 29.16 | 21.78 | 582/720 |
| convex_l2@occluded_joint_weight=1.0 | 50.80 | 104.23 | 29.16 | 21.58 | 622/720 |
| convex_l2@depth_outlier_weight=1.0 | 50.72 | 100.70 | 29.16 | 21.51 | 627/720 |
| convex_l2@lambda_accel=0 | 50.88 | 101.47 | 29.16 | 50.73 | 618/720 |
| convex_l2@smooth_root=false | 50.81 | 100.86 | 29.16 | 47.89 | 624/720 |
| convex_l2@fk_project=false | 51.04 | 101.26 | 31.54 | 21.48 | 615/720 |
| convex_l2@lambda_accel=0.25 | 50.81 | 101.05 | 29.16 | 28.64 | 624/720 |
| convex_l2@lambda_accel=4 | 50.95 | 100.86 | 29.16 | 16.78 | 619/720 |
| convex_l2@lambda_ori_accel=1 | 50.81 | 100.82 | 29.16 | 21.61 | 624/720 |
| convex_l2@lambda_ori_accel=16 | 50.81 | 101.16 | 29.16 | 21.52 | 624/720 |
| muc | 54.84 | 132.69 | 27.12 | 160.15 | 442/720 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.83 [+0.12, +1.57] | -0.19 [-0.57, +0.18] | +15.30 [+12.56, +18.32] | 457/720 | 4.06e-07 |
| convex_l2 | naive | -4.94 [-5.51, -4.40] | -27.01 [-31.52, -22.79] | -2.99 [-3.39, -2.62] | 531/720 | 4.33e-58 |
| convex_l2@static_orientation=false | naive | -4.94 [-5.51, -4.40] | -4.04 [-4.74, -3.35] | -3.01 [-3.42, -2.63] | 531/720 | 4.33e-58 |
| convex_l2@use_prior=false | naive | -0.79 [-0.96, -0.62] | -0.72 [-3.83, +2.35] | +0.67 [+0.14, +1.23] | 436/720 | 2.85e-15 |
| convex_l2@conf_2d_power=0 | naive | -4.04 [-4.55, -3.57] | -24.63 [-28.96, -20.58] | -2.72 [-3.11, -2.37] | 520/720 | 3.32e-51 |
| convex_l2@occluded_joint_weight=1.0 | naive | -4.94 [-5.48, -4.43] | -23.64 [-28.03, -19.47] | -2.93 [-3.32, -2.57] | 615/720 | 2.24e-90 |
| convex_l2@depth_outlier_weight=1.0 | naive | -5.02 [-5.59, -4.48] | -27.17 [-31.66, -22.94] | -2.99 [-3.39, -2.62] | 541/720 | 5.8e-63 |
| convex_l2@lambda_accel=0 | naive | -4.86 [-5.44, -4.31] | -26.40 [-30.80, -22.25] | +26.23 [+23.63, +29.10] | 516/720 | 6.16e-52 |
| convex_l2@smooth_root=false | naive | -4.94 [-5.51, -4.40] | -27.01 [-31.52, -22.79] | +23.39 [+20.87, +26.19] | 531/720 | 4.33e-58 |
| convex_l2@fk_project=false | naive | -4.70 [-5.27, -4.17] | -26.61 [-31.08, -22.40] | -3.02 [-3.43, -2.65] | 509/720 | 2.36e-51 |
| convex_l2@lambda_accel=0.25 | naive | -4.93 [-5.50, -4.38] | -26.82 [-31.29, -22.62] | +4.14 [+3.66, +4.66] | 529/720 | 5.12e-57 |
| convex_l2@lambda_accel=4 | naive | -4.79 [-5.36, -4.25] | -27.01 [-31.50, -22.77] | -7.72 [-8.86, -6.70] | 513/720 | 2.96e-53 |
| convex_l2@lambda_ori_accel=1 | naive | -4.94 [-5.51, -4.40] | -27.05 [-31.56, -22.81] | -2.90 [-3.29, -2.53] | 531/720 | 4.33e-58 |
| convex_l2@lambda_ori_accel=16 | naive | -4.94 [-5.51, -4.40] | -26.71 [-31.13, -22.54] | -2.99 [-3.38, -2.62] | 531/720 | 4.33e-58 |
| muc | naive | -0.91 [-1.36, -0.46] | +4.82 [+2.29, +7.13] | +135.64 [+130.45, +141.37] | 392/720 | 0.0047 |
| naive | mono | -5.29 [-6.10, -4.49] | -1.45 [-1.90, -0.99] | -24.68 [-27.58, -22.06] | 563/720 | 3e-38 |
| adaptive_naive | mono | -4.46 [-4.75, -4.17] | -1.64 [-1.90, -1.38] | -9.38 [-9.67, -9.09] | 656/720 | 5.12e-107 |
| convex_l2 | mono | -10.23 [-11.36, -9.13] | -28.46 [-33.13, -24.06] | -27.67 [-30.96, -24.69] | 624/720 | 3.01e-92 |
| convex_l2@static_orientation=false | mono | -10.23 [-11.36, -9.13] | -5.49 [-6.37, -4.64] | -27.69 [-31.00, -24.70] | 624/720 | 3.01e-92 |
| convex_l2@use_prior=false | mono | -6.07 [-7.06, -5.14] | -2.17 [-5.59, +1.21] | -24.01 [-27.15, -21.19] | 553/720 | 1.04e-37 |
| convex_l2@conf_2d_power=0 | mono | -9.33 [-10.43, -8.26] | -26.08 [-30.62, -21.83] | -27.41 [-30.69, -24.45] | 582/720 | 2.36e-72 |
| convex_l2@occluded_joint_weight=1.0 | mono | -10.23 [-11.36, -9.14] | -25.09 [-29.63, -20.79] | -27.61 [-30.90, -24.64] | 622/720 | 4.61e-92 |
| convex_l2@depth_outlier_weight=1.0 | mono | -10.31 [-11.44, -9.21] | -28.62 [-33.24, -24.20] | -27.67 [-30.97, -24.70] | 627/720 | 1.34e-93 |
| convex_l2@lambda_accel=0 | mono | -10.15 [-11.29, -9.04] | -27.84 [-32.41, -23.53] | +1.55 [+1.33, +1.76] | 618/720 | 8.24e-89 |
| convex_l2@smooth_root=false | mono | -10.23 [-11.36, -9.13] | -28.46 [-33.13, -24.06] | -1.29 [-1.62, -1.00] | 624/720 | 3.01e-92 |
| convex_l2@fk_project=false | mono | -9.99 [-11.12, -8.89] | -28.05 [-32.71, -23.66] | -27.71 [-31.00, -24.72] | 615/720 | 2.03e-88 |
| convex_l2@lambda_accel=0.25 | mono | -10.22 [-11.36, -9.12] | -28.26 [-32.90, -23.89] | -20.54 [-22.93, -18.37] | 624/720 | 1.56e-91 |
| convex_l2@lambda_accel=4 | mono | -10.08 [-11.21, -8.99] | -28.45 [-33.11, -24.04] | -32.41 [-36.45, -28.76] | 619/720 | 1.54e-90 |
| convex_l2@lambda_ori_accel=1 | mono | -10.23 [-11.36, -9.13] | -28.49 [-33.18, -24.08] | -27.58 [-30.85, -24.61] | 624/720 | 3.01e-92 |
| convex_l2@lambda_ori_accel=16 | mono | -10.23 [-11.36, -9.13] | -28.16 [-32.74, -23.81] | -27.67 [-30.96, -24.69] | 624/720 | 3.01e-92 |
| muc | mono | -6.19 [-7.30, -5.13] | +3.37 [+0.71, +5.80] | +110.96 [+106.92, +115.31] | 442/720 | 1.3e-18 |

Units: 720 ok, 0 skipped, 40 errors.
