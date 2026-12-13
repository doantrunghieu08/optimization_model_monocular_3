# Method comparison: 001_grappling2_all_ext

```json
{
 "commit": "db3cc4e",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/001_grappling2.yml",
 "mask": [
  "configs/identity_mask_001_grappling2.json"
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
   "dir": "output_gvhmr/method_comparison/001_grappling2_convex_ext",
   "rows": 5814,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/001_grappling2_abl_ext",
   "rows": 10108,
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
   "dir": "output_gvhmr/method_comparison_vs_MUC/001_grappling2_sens_ext",
   "rows": 5776,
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
   "dir": "output_muc/method_comparison/001_grappling2_muc_ext",
   "rows": 1444,
   "dropped": {},
   "methods": [
    "muc"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  }
 ],
 "merged_at": "2026-12-08T02:31:22"
}
```

### split=all, masked  (runs=722)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 55.73 | 104.53 | 27.38 | 28.45 | — |
| naive | 50.23 | 101.61 | 27.38 | 15.20 | 663/722 |
| adaptive_naive | 50.69 | 102.77 | 27.38 | 19.84 | 700/722 |
| convex_l2 | 48.57 | 91.93 | 27.38 | 13.64 | 714/722 |
| convex_l2@static_orientation=false | 48.57 | 99.44 | 27.38 | 13.74 | 714/722 |
| convex_l2@use_prior=false | 49.83 | 101.55 | 27.38 | 14.14 | 652/722 |
| convex_l2@conf_2d_power=0 | 48.97 | 94.01 | 27.38 | 13.74 | 705/722 |
| convex_l2@occluded_joint_weight=1.0 | 48.11 | 93.27 | 27.38 | 13.64 | 716/722 |
| convex_l2@depth_outlier_weight=1.0 | 48.49 | 91.84 | 27.38 | 13.65 | 710/722 |
| convex_l2@lambda_accel=0 | 48.64 | 92.36 | 27.38 | 30.25 | 712/722 |
| convex_l2@smooth_root=false | 48.57 | 91.93 | 27.38 | 27.66 | 714/722 |
| convex_l2@fk_project=false | 48.92 | 92.41 | 29.44 | 13.58 | 705/722 |
| convex_l2@lambda_accel=0.25 | 48.60 | 92.07 | 27.38 | 17.30 | 715/722 |
| convex_l2@lambda_accel=4 | 48.61 | 91.88 | 27.38 | 11.53 | 712/722 |
| convex_l2@lambda_ori_accel=1 | 48.57 | 91.92 | 27.38 | 13.63 | 714/722 |
| convex_l2@lambda_ori_accel=16 | 48.57 | 92.02 | 27.38 | 13.67 | 714/722 |
| muc | 52.84 | 116.30 | 25.93 | 122.95 | 486/722 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.46 [+0.19, +0.73] | +1.16 [+0.95, +1.37] | +4.63 [+3.92, +5.43] | 427/722 | 0.0205 |
| convex_l2 | naive | -1.66 [-1.87, -1.45] | -9.67 [-10.96, -8.48] | -1.56 [-1.65, -1.47] | 504/722 | 5.15e-41 |
| convex_l2@static_orientation=false | naive | -1.66 [-1.87, -1.45] | -2.16 [-2.60, -1.71] | -1.47 [-1.55, -1.38] | 504/722 | 5.15e-41 |
| convex_l2@use_prior=false | naive | -0.40 [-0.47, -0.33] | -0.06 [-1.60, +1.79] | -1.06 [-1.32, -0.68] | 448/722 | 2.02e-19 |
| convex_l2@conf_2d_power=0 | naive | -1.26 [-1.45, -1.07] | -7.60 [-9.01, -6.13] | -1.46 [-1.54, -1.37] | 487/722 | 3.18e-30 |
| convex_l2@occluded_joint_weight=1.0 | naive | -2.12 [-2.31, -1.94] | -8.34 [-9.55, -7.12] | -1.56 [-1.65, -1.48] | 646/722 | 3.88e-99 |
| convex_l2@depth_outlier_weight=1.0 | naive | -1.74 [-1.96, -1.54] | -9.76 [-11.03, -8.58] | -1.55 [-1.64, -1.46] | 515/722 | 3.73e-46 |
| convex_l2@lambda_accel=0 | naive | -1.59 [-1.82, -1.37] | -9.25 [-10.52, -8.08] | +15.04 [+14.29, +15.85] | 488/722 | 1.62e-33 |
| convex_l2@smooth_root=false | naive | -1.66 [-1.87, -1.45] | -9.67 [-10.96, -8.48] | +12.46 [+11.75, +13.23] | 504/722 | 5.15e-41 |
| convex_l2@fk_project=false | naive | -1.31 [-1.51, -1.11] | -9.20 [-10.47, -8.02] | -1.62 [-1.73, -1.53] | 476/722 | 6.25e-28 |
| convex_l2@lambda_accel=0.25 | naive | -1.63 [-1.85, -1.42] | -9.54 [-10.82, -8.35] | +2.10 [+1.90, +2.31] | 502/722 | 3.61e-39 |
| convex_l2@lambda_accel=4 | naive | -1.62 [-1.84, -1.42] | -9.72 [-11.00, -8.53] | -3.67 [-3.90, -3.46] | 492/722 | 7.83e-39 |
| convex_l2@lambda_ori_accel=1 | naive | -1.66 [-1.87, -1.45] | -9.69 [-10.98, -8.49] | -1.57 [-1.67, -1.47] | 504/722 | 5.15e-41 |
| convex_l2@lambda_ori_accel=16 | naive | -1.66 [-1.87, -1.45] | -9.59 [-10.86, -8.40] | -1.53 [-1.62, -1.44] | 504/722 | 5.15e-41 |
| muc | naive | +2.61 [+2.36, +2.85] | +14.69 [+13.31, +16.03] | +107.75 [+105.51, +109.97] | 136/722 | 3.95e-67 |
| naive | mono | -5.50 [-5.85, -5.16] | -2.93 [-3.15, -2.70] | -13.25 [-14.00, -12.55] | 663/722 | 1.01e-106 |
| adaptive_naive | mono | -5.04 [-5.29, -4.80] | -1.77 [-1.94, -1.59] | -8.61 [-8.83, -8.40] | 700/722 | 7.3e-117 |
| convex_l2 | mono | -7.16 [-7.62, -6.71] | -12.60 [-13.99, -11.29] | -14.80 [-15.61, -14.05] | 714/722 | 1.32e-119 |
| convex_l2@static_orientation=false | mono | -7.16 [-7.62, -6.71] | -5.09 [-5.63, -4.55] | -14.71 [-15.51, -13.97] | 714/722 | 1.32e-119 |
| convex_l2@use_prior=false | mono | -5.90 [-6.29, -5.52] | -2.98 [-4.63, -1.04] | -14.31 [-15.13, -13.53] | 652/722 | 1.92e-104 |
| convex_l2@conf_2d_power=0 | mono | -6.77 [-7.21, -6.33] | -10.53 [-12.05, -8.95] | -14.70 [-15.50, -13.95] | 705/722 | 1.21e-117 |
| convex_l2@occluded_joint_weight=1.0 | mono | -7.63 [-8.08, -7.18] | -11.26 [-12.58, -9.93] | -14.81 [-15.61, -14.06] | 716/722 | 2.01e-119 |
| convex_l2@depth_outlier_weight=1.0 | mono | -7.25 [-7.70, -6.80] | -12.69 [-14.06, -11.40] | -14.79 [-15.60, -14.04] | 710/722 | 3.36e-119 |
| convex_l2@lambda_accel=0 | mono | -7.10 [-7.57, -6.64] | -12.18 [-13.55, -10.89] | +1.80 [+1.70, +1.90] | 712/722 | 1.82e-119 |
| convex_l2@smooth_root=false | mono | -7.16 [-7.62, -6.71] | -12.60 [-13.99, -11.29] | -0.78 [-0.89, -0.69] | 714/722 | 1.32e-119 |
| convex_l2@fk_project=false | mono | -6.81 [-7.26, -6.37] | -12.13 [-13.50, -10.83] | -14.87 [-15.67, -14.11] | 705/722 | 5.21e-119 |
| convex_l2@lambda_accel=0.25 | mono | -7.14 [-7.60, -6.68] | -12.47 [-13.85, -11.17] | -11.15 [-11.70, -10.63] | 715/722 | 1.41e-119 |
| convex_l2@lambda_accel=4 | mono | -7.13 [-7.59, -6.68] | -12.65 [-14.04, -11.34] | -16.92 [-17.87, -16.03] | 712/722 | 1.64e-119 |
| convex_l2@lambda_ori_accel=1 | mono | -7.16 [-7.62, -6.71] | -12.62 [-14.01, -11.31] | -14.81 [-15.61, -14.06] | 714/722 | 1.32e-119 |
| convex_l2@lambda_ori_accel=16 | mono | -7.16 [-7.62, -6.71] | -12.51 [-13.89, -11.22] | -14.78 [-15.58, -14.02] | 714/722 | 1.32e-119 |
| muc | mono | -2.89 [-3.35, -2.44] | +11.76 [+10.34, +13.13] | +94.50 [+92.34, +96.69] | 486/722 | 8e-28 |

### split=all, unmasked  (runs=722)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 59.75 | 127.84 | 27.46 | 35.08 | — |
| naive | 53.83 | 126.14 | 27.46 | 18.49 | 582/722 |
| adaptive_naive | 55.17 | 126.18 | 27.46 | 27.60 | 700/722 |
| convex_l2 | 49.55 | 94.79 | 27.46 | 16.35 | 711/722 |
| convex_l2@static_orientation=false | 49.55 | 123.45 | 27.46 | 16.40 | 711/722 |
| convex_l2@use_prior=false | 53.29 | 128.39 | 27.46 | 19.73 | 571/722 |
| convex_l2@conf_2d_power=0 | 50.46 | 98.07 | 27.46 | 16.58 | 665/722 |
| convex_l2@occluded_joint_weight=1.0 | 49.26 | 96.98 | 27.46 | 16.43 | 698/722 |
| convex_l2@depth_outlier_weight=1.0 | 49.49 | 94.70 | 27.46 | 16.36 | 706/722 |
| convex_l2@lambda_accel=0 | 49.55 | 95.21 | 27.46 | 36.74 | 706/722 |
| convex_l2@smooth_root=false | 49.55 | 94.79 | 27.46 | 34.09 | 711/722 |
| convex_l2@fk_project=false | 49.91 | 95.26 | 29.67 | 16.28 | 698/722 |
| convex_l2@lambda_accel=0.25 | 49.55 | 94.92 | 27.46 | 21.10 | 709/722 |
| convex_l2@lambda_accel=4 | 49.63 | 94.79 | 27.46 | 13.43 | 705/722 |
| convex_l2@lambda_ori_accel=1 | 49.55 | 94.80 | 27.46 | 16.35 | 711/722 |
| convex_l2@lambda_ori_accel=16 | 49.55 | 94.87 | 27.46 | 16.35 | 711/722 |
| muc | 54.67 | 130.88 | 26.01 | 142.73 | 456/722 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +1.34 [+0.76, +1.94] | +0.05 [-0.25, +0.33] | +9.11 [+8.13, +10.15] | 427/722 | 0.436 |
| convex_l2 | naive | -4.28 [-4.68, -3.89] | -31.34 [-35.49, -27.40] | -2.14 [-2.36, -1.94] | 546/722 | 1.74e-66 |
| convex_l2@static_orientation=false | naive | -4.28 [-4.68, -3.89] | -2.69 [-3.20, -2.18] | -2.09 [-2.31, -1.88] | 546/722 | 1.74e-66 |
| convex_l2@use_prior=false | naive | -0.53 [-0.62, -0.45] | +2.25 [-0.81, +5.44] | +1.24 [+0.85, +1.64] | 459/722 | 1.44e-23 |
| convex_l2@conf_2d_power=0 | naive | -3.37 [-3.70, -3.05] | -28.07 [-32.08, -24.23] | -1.91 [-2.12, -1.71] | 534/722 | 7.58e-59 |
| convex_l2@occluded_joint_weight=1.0 | naive | -4.57 [-4.93, -4.22] | -29.16 [-33.15, -25.38] | -2.06 [-2.28, -1.86] | 659/722 | 8.96e-106 |
| convex_l2@depth_outlier_weight=1.0 | naive | -4.34 [-4.73, -3.95] | -31.44 [-35.58, -27.51] | -2.13 [-2.35, -1.92] | 556/722 | 5.36e-70 |
| convex_l2@lambda_accel=0 | naive | -4.28 [-4.69, -3.88] | -30.93 [-35.09, -27.00] | +18.25 [+17.31, +19.25] | 530/722 | 2.58e-61 |
| convex_l2@smooth_root=false | naive | -4.28 [-4.68, -3.89] | -31.34 [-35.49, -27.40] | +15.60 [+14.70, +16.56] | 546/722 | 1.74e-66 |
| convex_l2@fk_project=false | naive | -3.91 [-4.31, -3.53] | -30.88 [-35.03, -26.94] | -2.21 [-2.43, -2.00] | 533/722 | 1.51e-59 |
| convex_l2@lambda_accel=0.25 | naive | -4.28 [-4.68, -3.89] | -31.22 [-35.39, -27.27] | +2.61 [+2.42, +2.80] | 543/722 | 3.06e-65 |
| convex_l2@lambda_accel=4 | naive | -4.20 [-4.60, -3.81] | -31.35 [-35.50, -27.42] | -5.06 [-5.51, -4.64] | 538/722 | 1.11e-64 |
| convex_l2@lambda_ori_accel=1 | naive | -4.28 [-4.68, -3.89] | -31.33 [-35.49, -27.39] | -2.14 [-2.36, -1.93] | 546/722 | 1.74e-66 |
| convex_l2@lambda_ori_accel=16 | naive | -4.28 [-4.68, -3.89] | -31.27 [-35.42, -27.33] | -2.14 [-2.37, -1.94] | 546/722 | 1.74e-66 |
| muc | naive | +0.85 [+0.45, +1.22] | +4.74 [+1.89, +7.36] | +124.24 [+119.81, +128.75] | 246/722 | 6.51e-10 |
| naive | mono | -5.93 [-6.55, -5.31] | -1.71 [-2.02, -1.39] | -16.59 [-17.55, -15.68] | 582/722 | 1.39e-58 |
| adaptive_naive | mono | -4.58 [-4.82, -4.35] | -1.66 [-1.81, -1.51] | -7.48 [-7.69, -7.27] | 700/722 | 3.09e-116 |
| convex_l2 | mono | -10.21 [-11.04, -9.41] | -33.05 [-37.25, -29.07] | -18.74 [-19.88, -17.65] | 711/722 | 2.34e-119 |
| convex_l2@static_orientation=false | mono | -10.21 [-11.04, -9.41] | -4.40 [-4.99, -3.79] | -18.68 [-19.83, -17.60] | 711/722 | 2.34e-119 |
| convex_l2@use_prior=false | mono | -6.46 [-7.14, -5.78] | +0.55 [-2.74, +3.99] | -15.36 [-16.41, -14.35] | 571/722 | 2.51e-58 |
| convex_l2@conf_2d_power=0 | mono | -9.30 [-10.09, -8.52] | -29.78 [-33.85, -25.92] | -18.50 [-19.64, -17.42] | 665/722 | 2.93e-106 |
| convex_l2@occluded_joint_weight=1.0 | mono | -10.50 [-11.31, -9.72] | -30.87 [-34.90, -27.07] | -18.65 [-19.80, -17.57] | 698/722 | 6.31e-118 |
| convex_l2@depth_outlier_weight=1.0 | mono | -10.27 [-11.10, -9.48] | -33.14 [-37.33, -29.14] | -18.72 [-19.87, -17.64] | 706/722 | 1.21e-118 |
| convex_l2@lambda_accel=0 | mono | -10.20 [-11.05, -9.39] | -32.64 [-36.84, -28.66] | +1.66 [+1.55, +1.77] | 706/722 | 9.78e-119 |
| convex_l2@smooth_root=false | mono | -10.21 [-11.04, -9.41] | -33.05 [-37.25, -29.07] | -0.99 [-1.10, -0.88] | 711/722 | 2.34e-119 |
| convex_l2@fk_project=false | mono | -9.84 [-10.66, -9.05] | -32.58 [-36.77, -28.60] | -18.80 [-19.95, -17.72] | 698/722 | 4.55e-118 |
| convex_l2@lambda_accel=0.25 | mono | -10.21 [-11.05, -9.41] | -32.92 [-37.12, -28.94] | -13.98 [-14.78, -13.23] | 709/722 | 2.88e-119 |
| convex_l2@lambda_accel=4 | mono | -10.13 [-10.95, -9.34] | -33.06 [-37.26, -29.09] | -21.66 [-23.04, -20.35] | 705/722 | 4.98e-119 |
| convex_l2@lambda_ori_accel=1 | mono | -10.21 [-11.04, -9.41] | -33.04 [-37.24, -29.05] | -18.73 [-19.87, -17.66] | 711/722 | 2.34e-119 |
| convex_l2@lambda_ori_accel=16 | mono | -10.21 [-11.04, -9.41] | -32.97 [-37.16, -29.01] | -18.74 [-19.89, -17.66] | 711/722 | 2.34e-119 |
| muc | mono | -5.08 [-5.92, -4.28] | +3.04 [+0.12, +5.73] | +107.64 [+103.40, +112.06] | 456/722 | 3.87e-21 |

Units: 722 ok, 0 skipped, 38 errors.
