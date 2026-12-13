# Method comparison: 008_grappling2_all_ext

```json
{
 "commit": "766dc47",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/008_grappling2.yml",
 "mask": [
  "configs/identity_mask_008_grappling2.json"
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
   "dir": "output_gvhmr/method_comparison/008_grappling2_convex_ext",
   "rows": 5086,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/008_grappling2_abl_ext",
   "rows": 8652,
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
   "dir": "output_gvhmr/method_comparison_vs_MUC/008_grappling2_sens_ext",
   "rows": 4944,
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
   "dir": "output_muc/method_comparison/008_grappling2_muc_ext",
   "rows": 1236,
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
 "merged_at": "2026-12-08T02:31:25"
}
```

### split=all, masked  (runs=618)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 57.31 | 109.12 | 32.10 | 35.91 | — |
| naive | 52.21 | 106.61 | 32.10 | 19.24 | 537/618 |
| adaptive_naive | 53.01 | 107.38 | 32.10 | 26.75 | 597/618 |
| convex_l2 | 49.81 | 96.92 | 32.10 | 16.78 | 572/618 |
| convex_l2@static_orientation=false | 49.81 | 105.39 | 32.10 | 16.86 | 572/618 |
| convex_l2@use_prior=false | 51.71 | 105.09 | 32.10 | 17.70 | 534/618 |
| convex_l2@conf_2d_power=0 | 50.07 | 97.29 | 32.10 | 16.86 | 569/618 |
| convex_l2@occluded_joint_weight=1.0 | 49.65 | 97.56 | 32.10 | 16.73 | 587/618 |
| convex_l2@depth_outlier_weight=1.0 | 49.60 | 96.61 | 32.10 | 16.77 | 581/618 |
| convex_l2@lambda_accel=0 | 49.81 | 97.35 | 32.10 | 37.66 | 569/618 |
| convex_l2@smooth_root=false | 49.81 | 96.92 | 32.10 | 35.41 | 572/618 |
| convex_l2@fk_project=false | 49.85 | 97.31 | 34.30 | 16.75 | 573/618 |
| convex_l2@lambda_accel=0.25 | 49.77 | 97.01 | 32.10 | 21.17 | 573/618 |
| convex_l2@lambda_accel=4 | 50.07 | 97.00 | 32.10 | 14.33 | 563/618 |
| convex_l2@lambda_ori_accel=1 | 49.81 | 96.89 | 32.10 | 16.81 | 572/618 |
| convex_l2@lambda_ori_accel=16 | 49.81 | 97.10 | 32.10 | 16.80 | 572/618 |
| muc | 53.53 | 124.43 | 28.00 | 149.62 | 428/618 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +0.80 [+0.49, +1.12] | +0.76 [+0.55, +0.98] | +7.51 [+6.84, +8.24] | 315/618 | 0.00322 |
| convex_l2 | naive | -2.40 [-2.72, -2.10] | -9.69 [-11.03, -8.45] | -2.45 [-2.62, -2.29] | 461/618 | 2.72e-48 |
| convex_l2@static_orientation=false | naive | -2.40 [-2.72, -2.10] | -1.22 [-1.57, -0.85] | -2.38 [-2.54, -2.22] | 461/618 | 2.72e-48 |
| convex_l2@use_prior=false | naive | -0.51 [-0.57, -0.44] | -1.53 [-2.84, -0.06] | -1.54 [-1.78, -1.28] | 431/618 | 3.41e-35 |
| convex_l2@conf_2d_power=0 | naive | -2.14 [-2.42, -1.88] | -9.32 [-10.63, -8.13] | -2.38 [-2.55, -2.22] | 458/618 | 1.33e-46 |
| convex_l2@occluded_joint_weight=1.0 | naive | -2.57 [-2.85, -2.30] | -9.05 [-10.37, -7.85] | -2.51 [-2.68, -2.35] | 534/618 | 1.73e-69 |
| convex_l2@depth_outlier_weight=1.0 | naive | -2.61 [-2.91, -2.32] | -10.00 [-11.33, -8.78] | -2.47 [-2.64, -2.31] | 481/618 | 4.33e-59 |
| convex_l2@lambda_accel=0 | naive | -2.41 [-2.72, -2.11] | -9.26 [-10.57, -8.06] | +18.42 [+17.75, +19.15] | 463/618 | 3.54e-47 |
| convex_l2@smooth_root=false | naive | -2.40 [-2.72, -2.10] | -9.69 [-11.03, -8.45] | +16.17 [+15.52, +16.88] | 461/618 | 2.72e-48 |
| convex_l2@fk_project=false | naive | -2.36 [-2.67, -2.06] | -9.30 [-10.64, -8.07] | -2.48 [-2.65, -2.32] | 450/618 | 4.42e-46 |
| convex_l2@lambda_accel=0.25 | naive | -2.44 [-2.76, -2.14] | -9.61 [-10.95, -8.38] | +1.93 [+1.76, +2.08] | 463/618 | 1.31e-49 |
| convex_l2@lambda_accel=4 | naive | -2.14 [-2.45, -1.85] | -9.61 [-10.96, -8.37] | -4.91 [-5.15, -4.67] | 432/618 | 8.47e-39 |
| convex_l2@lambda_ori_accel=1 | naive | -2.40 [-2.72, -2.10] | -9.72 [-11.07, -8.48] | -2.43 [-2.60, -2.27] | 461/618 | 2.72e-48 |
| convex_l2@lambda_ori_accel=16 | naive | -2.40 [-2.72, -2.10] | -9.51 [-10.85, -8.29] | -2.44 [-2.60, -2.28] | 461/618 | 2.72e-48 |
| muc | naive | +1.32 [+1.04, +1.58] | +17.82 [+16.88, +18.79] | +130.38 [+127.48, +133.48] | 174/618 | 2.33e-23 |
| naive | mono | -5.10 [-5.48, -4.73] | -2.51 [-2.74, -2.28] | -16.67 [-17.36, -16.04] | 537/618 | 8.23e-82 |
| adaptive_naive | mono | -4.30 [-4.51, -4.08] | -1.74 [-1.91, -1.58] | -9.16 [-9.40, -8.92] | 597/618 | 5.07e-101 |
| convex_l2 | mono | -7.50 [-8.05, -6.97] | -12.20 [-13.56, -10.94] | -19.13 [-19.91, -18.40] | 572/618 | 1.3e-93 |
| convex_l2@static_orientation=false | mono | -7.50 [-8.05, -6.97] | -3.73 [-4.20, -3.25] | -19.05 [-19.83, -18.33] | 572/618 | 1.3e-93 |
| convex_l2@use_prior=false | mono | -5.60 [-6.03, -5.19] | -4.03 [-5.50, -2.43] | -18.21 [-18.92, -17.55] | 534/618 | 1.99e-80 |
| convex_l2@conf_2d_power=0 | mono | -7.24 [-7.77, -6.73] | -11.83 [-13.16, -10.60] | -19.06 [-19.84, -18.33] | 569/618 | 1.15e-93 |
| convex_l2@occluded_joint_weight=1.0 | mono | -7.67 [-8.20, -7.16] | -11.56 [-12.89, -10.31] | -19.18 [-19.96, -18.45] | 587/618 | 1.89e-96 |
| convex_l2@depth_outlier_weight=1.0 | mono | -7.71 [-8.25, -7.19] | -12.51 [-13.86, -11.25] | -19.14 [-19.92, -18.41] | 581/618 | 5.55e-96 |
| convex_l2@lambda_accel=0 | mono | -7.51 [-8.06, -6.98] | -11.77 [-13.09, -10.53] | +1.75 [+1.64, +1.86] | 569/618 | 6.67e-94 |
| convex_l2@smooth_root=false | mono | -7.50 [-8.05, -6.97] | -12.20 [-13.56, -10.94] | -0.50 [-0.56, -0.44] | 572/618 | 1.3e-93 |
| convex_l2@fk_project=false | mono | -7.46 [-8.01, -6.93] | -11.81 [-13.16, -10.55] | -19.16 [-19.94, -18.43] | 573/618 | 1.56e-93 |
| convex_l2@lambda_accel=0.25 | mono | -7.54 [-8.10, -7.02] | -12.11 [-13.47, -10.85] | -14.75 [-15.37, -14.17] | 573/618 | 5.31e-94 |
| convex_l2@lambda_accel=4 | mono | -7.24 [-7.79, -6.72] | -12.12 [-13.49, -10.85] | -21.58 [-22.46, -20.76] | 563/618 | 1.72e-91 |
| convex_l2@lambda_ori_accel=1 | mono | -7.50 [-8.05, -6.97] | -12.23 [-13.60, -10.96] | -19.10 [-19.89, -18.37] | 572/618 | 1.3e-93 |
| convex_l2@lambda_ori_accel=16 | mono | -7.50 [-8.05, -6.97] | -12.02 [-13.37, -10.77] | -19.11 [-19.89, -18.38] | 572/618 | 1.3e-93 |
| muc | mono | -3.78 [-4.31, -3.28] | +15.31 [+14.37, +16.28] | +113.71 [+111.13, +116.41] | 428/618 | 6.86e-34 |

### split=all, unmasked  (runs=618)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 65.43 | 139.38 | 32.38 | 45.36 | — |
| naive | 59.63 | 138.84 | 32.38 | 22.82 | 465/618 |
| adaptive_naive | 61.43 | 137.73 | 32.38 | 37.12 | 597/618 |
| convex_l2 | 52.55 | 103.30 | 32.38 | 19.95 | 577/618 |
| convex_l2@static_orientation=false | 52.55 | 136.04 | 32.38 | 19.92 | 577/618 |
| convex_l2@use_prior=false | 58.71 | 140.64 | 32.38 | 25.45 | 465/618 |
| convex_l2@conf_2d_power=0 | 53.83 | 106.28 | 32.38 | 20.56 | 536/618 |
| convex_l2@occluded_joint_weight=1.0 | 52.86 | 106.09 | 32.38 | 20.37 | 571/618 |
| convex_l2@depth_outlier_weight=1.0 | 52.58 | 103.30 | 32.38 | 19.95 | 576/618 |
| convex_l2@lambda_accel=0 | 52.55 | 104.02 | 32.38 | 47.40 | 572/618 |
| convex_l2@smooth_root=false | 52.55 | 103.30 | 32.38 | 44.62 | 577/618 |
| convex_l2@fk_project=false | 52.62 | 103.73 | 35.11 | 19.90 | 575/618 |
| convex_l2@lambda_accel=0.25 | 52.51 | 103.47 | 32.38 | 25.85 | 576/618 |
| convex_l2@lambda_accel=4 | 52.79 | 103.31 | 32.38 | 16.51 | 572/618 |
| convex_l2@lambda_ori_accel=1 | 52.55 | 103.34 | 32.38 | 20.03 | 577/618 |
| convex_l2@lambda_ori_accel=16 | 52.55 | 103.50 | 32.38 | 19.92 | 577/618 |
| muc | 57.28 | 150.45 | 28.19 | 183.39 | 402/618 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +1.80 [+0.96, +2.67] | -1.12 [-1.53, -0.71] | +14.30 [+12.96, +15.70] | 323/618 | 0.0294 |
| convex_l2 | naive | -7.08 [-7.76, -6.42] | -35.54 [-40.02, -31.35] | -2.87 [-3.08, -2.66] | 497/618 | 5.18e-72 |
| convex_l2@static_orientation=false | naive | -7.08 [-7.76, -6.42] | -2.80 [-3.48, -2.12] | -2.90 [-3.10, -2.72] | 497/618 | 5.18e-72 |
| convex_l2@use_prior=false | naive | -0.92 [-1.06, -0.79] | +1.80 [-1.51, +5.10] | +2.63 [+2.14, +3.14] | 423/618 | 6.73e-32 |
| convex_l2@conf_2d_power=0 | naive | -5.80 [-6.39, -5.23] | -32.57 [-36.93, -28.45] | -2.26 [-2.49, -2.04] | 496/618 | 7.16e-69 |
| convex_l2@occluded_joint_weight=1.0 | naive | -6.77 [-7.40, -6.17] | -32.76 [-37.18, -28.61] | -2.45 [-2.68, -2.22] | 562/618 | 8.23e-87 |
| convex_l2@depth_outlier_weight=1.0 | naive | -7.05 [-7.71, -6.43] | -35.55 [-39.98, -31.37] | -2.87 [-3.08, -2.67] | 519/618 | 1.77e-81 |
| convex_l2@lambda_accel=0 | naive | -7.08 [-7.77, -6.42] | -34.82 [-39.25, -30.66] | +24.58 [+23.30, +25.91] | 495/618 | 5.92e-71 |
| convex_l2@smooth_root=false | naive | -7.08 [-7.76, -6.42] | -35.54 [-40.02, -31.35] | +21.80 [+20.56, +23.10] | 497/618 | 5.18e-72 |
| convex_l2@fk_project=false | naive | -7.01 [-7.70, -6.37] | -35.11 [-39.58, -30.92] | -2.92 [-3.13, -2.72] | 500/618 | 1.71e-72 |
| convex_l2@lambda_accel=0.25 | naive | -7.12 [-7.81, -6.47] | -35.37 [-39.84, -31.18] | +3.03 [+2.85, +3.23] | 500/618 | 2.23e-72 |
| convex_l2@lambda_accel=4 | naive | -6.84 [-7.51, -6.19] | -35.53 [-40.01, -31.33] | -6.31 [-6.70, -5.93] | 487/618 | 1.54e-67 |
| convex_l2@lambda_ori_accel=1 | naive | -7.08 [-7.76, -6.42] | -35.50 [-40.00, -31.29] | -2.79 [-3.01, -2.59] | 497/618 | 5.18e-72 |
| convex_l2@lambda_ori_accel=16 | naive | -7.08 [-7.76, -6.42] | -35.35 [-39.79, -31.17] | -2.90 [-3.10, -2.70] | 497/618 | 5.18e-72 |
| muc | naive | -2.35 [-2.91, -1.81] | +11.61 [+10.29, +12.90] | +160.57 [+154.10, +167.56] | 303/618 | 2.11e-07 |
| naive | mono | -5.80 [-6.71, -4.92] | -0.53 [-0.96, -0.10] | -22.54 [-23.86, -21.26] | 465/618 | 9.29e-32 |
| adaptive_naive | mono | -4.00 [-4.23, -3.77] | -1.65 [-1.81, -1.49] | -8.24 [-8.50, -7.97] | 597/618 | 2.45e-100 |
| convex_l2 | mono | -12.88 [-14.12, -11.71] | -36.08 [-40.54, -31.83] | -25.40 [-26.92, -23.95] | 577/618 | 1.13e-95 |
| convex_l2@static_orientation=false | mono | -12.88 [-14.12, -11.71] | -3.34 [-4.07, -2.59] | -25.44 [-26.94, -24.00] | 577/618 | 1.13e-95 |
| convex_l2@use_prior=false | mono | -6.72 [-7.72, -5.75] | +1.27 [-2.35, +4.89] | -19.90 [-21.34, -18.53] | 465/618 | 2.27e-33 |
| convex_l2@conf_2d_power=0 | mono | -11.60 [-12.79, -10.47] | -33.10 [-37.50, -28.96] | -24.80 [-26.30, -23.36] | 536/618 | 4.56e-80 |
| convex_l2@occluded_joint_weight=1.0 | mono | -12.57 [-13.79, -11.42] | -33.29 [-37.73, -29.10] | -24.98 [-26.49, -23.55] | 571/618 | 1.1e-92 |
| convex_l2@depth_outlier_weight=1.0 | mono | -12.85 [-14.07, -11.69] | -36.08 [-40.52, -31.89] | -25.41 [-26.92, -23.95] | 576/618 | 1.07e-94 |
| convex_l2@lambda_accel=0 | mono | -12.88 [-14.14, -11.70] | -35.36 [-39.78, -31.18] | +2.04 [+1.92, +2.16] | 572/618 | 1.11e-94 |
| convex_l2@smooth_root=false | mono | -12.88 [-14.12, -11.71] | -36.08 [-40.54, -31.83] | -0.73 [-0.87, -0.61] | 577/618 | 1.13e-95 |
| convex_l2@fk_project=false | mono | -12.81 [-14.05, -11.64] | -35.64 [-40.09, -31.41] | -25.46 [-26.97, -24.01] | 575/618 | 6.3e-95 |
| convex_l2@lambda_accel=0.25 | mono | -12.92 [-14.17, -11.75] | -35.91 [-40.37, -31.67] | -19.51 [-20.70, -18.36] | 576/618 | 1.34e-95 |
| convex_l2@lambda_accel=4 | mono | -12.64 [-13.86, -11.48] | -36.07 [-40.52, -31.83] | -28.85 [-30.55, -27.21] | 572/618 | 1.24e-94 |
| convex_l2@lambda_ori_accel=1 | mono | -12.88 [-14.12, -11.71] | -36.04 [-40.52, -31.80] | -25.33 [-26.84, -23.88] | 577/618 | 1.13e-95 |
| convex_l2@lambda_ori_accel=16 | mono | -12.88 [-14.12, -11.71] | -35.88 [-40.32, -31.68] | -25.44 [-26.95, -23.99] | 577/618 | 1.13e-95 |
| muc | mono | -8.15 [-9.34, -6.99] | +11.08 [+9.71, +12.37] | +138.03 [+132.49, +143.93] | 402/618 | 1.03e-27 |

Units: 618 ok, 0 skipped, 142 errors.
