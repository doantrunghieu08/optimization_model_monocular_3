# Method comparison: 004_grappling2_all_ext

```json
{
 "commit": "0456bb3",
 "ext": true,
 "input_model": "gvhmr",
 "config": "configs/pipeline.yml",
 "config_sha": "de66364be4f7",
 "brute": "configs/004_grappling2.yml",
 "mask": [
  "configs/identity_mask_004_grappling2.json"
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
   "dir": "output_gvhmr/method_comparison/004_grappling2_convex_ext",
   "rows": 6080,
   "base": true
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/004_grappling2_abl_ext",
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
   "commit": "49fd8e5"
  },
  {
   "dir": "output_gvhmr/method_comparison_vs_MUC/004_grappling2_sens_ext",
   "rows": 6080,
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
   "dir": "output_muc/method_comparison/004_grappling2_muc_ext",
   "rows": 1520,
   "dropped": {},
   "methods": [
    "muc"
   ],
   "config_sha": "de66364be4f7",
   "commit": "64b1753"
  }
 ],
 "merged_at": "2026-12-08T02:31:23"
}
```

### split=all, masked  (runs=760)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 61.25 | 115.00 | 33.86 | 40.56 | — |
| naive | 56.13 | 112.84 | 33.86 | 21.09 | 614/760 |
| adaptive_naive | 57.21 | 113.55 | 33.86 | 30.74 | 724/760 |
| convex_l2 | 51.75 | 96.15 | 33.86 | 18.36 | 737/760 |
| convex_l2@static_orientation=false | 51.75 | 108.16 | 33.86 | 18.47 | 737/760 |
| convex_l2@use_prior=false | 55.45 | 110.74 | 33.86 | 19.39 | 624/760 |
| convex_l2@conf_2d_power=0 | 52.29 | 97.66 | 33.86 | 18.44 | 723/760 |
| convex_l2@occluded_joint_weight=1.0 | 52.01 | 97.59 | 33.86 | 18.31 | 723/760 |
| convex_l2@depth_outlier_weight=1.0 | 51.69 | 95.91 | 33.86 | 18.35 | 737/760 |
| convex_l2@lambda_accel=0 | 51.82 | 96.64 | 33.86 | 42.12 | 733/760 |
| convex_l2@smooth_root=false | 51.75 | 96.15 | 33.86 | 39.81 | 737/760 |
| convex_l2@fk_project=false | 51.93 | 96.49 | 35.57 | 18.34 | 733/760 |
| convex_l2@lambda_accel=0.25 | 51.74 | 96.22 | 33.86 | 23.43 | 738/760 |
| convex_l2@lambda_accel=4 | 51.90 | 96.24 | 33.86 | 15.37 | 734/760 |
| convex_l2@lambda_ori_accel=1 | 51.75 | 96.15 | 33.86 | 18.38 | 737/760 |
| convex_l2@lambda_ori_accel=16 | 51.75 | 96.29 | 33.86 | 18.38 | 737/760 |
| muc | 54.17 | 122.29 | 32.26 | 152.46 | 604/760 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +1.08 [+0.58, +1.60] | +0.70 [+0.43, +0.98] | +9.65 [+8.21, +11.25] | 418/760 | 0.774 |
| convex_l2 | naive | -4.38 [-4.79, -4.00] | -16.69 [-19.07, -14.44] | -2.73 [-2.92, -2.54] | 709/760 | 2.73e-117 |
| convex_l2@static_orientation=false | naive | -4.38 [-4.79, -4.00] | -4.69 [-5.10, -4.29] | -2.61 [-2.80, -2.44] | 709/760 | 2.73e-117 |
| convex_l2@use_prior=false | naive | -0.68 [-0.78, -0.58] | -2.10 [-4.09, -0.02] | -1.70 [-2.00, -1.37] | 551/760 | 9.92e-53 |
| convex_l2@conf_2d_power=0 | naive | -3.84 [-4.20, -3.49] | -15.18 [-17.54, -12.93] | -2.64 [-2.83, -2.47] | 695/760 | 2.38e-115 |
| convex_l2@occluded_joint_weight=1.0 | naive | -4.12 [-4.53, -3.73] | -15.25 [-17.59, -13.05] | -2.78 [-2.97, -2.60] | 719/760 | 1.12e-119 |
| convex_l2@depth_outlier_weight=1.0 | naive | -4.44 [-4.84, -4.06] | -16.94 [-19.33, -14.69] | -2.74 [-2.93, -2.55] | 715/760 | 4.73e-119 |
| convex_l2@lambda_accel=0 | naive | -4.31 [-4.72, -3.93] | -16.21 [-18.54, -14.00] | +21.04 [+19.63, +22.57] | 700/760 | 4.16e-115 |
| convex_l2@smooth_root=false | naive | -4.38 [-4.79, -4.00] | -16.69 [-19.07, -14.44] | +18.72 [+17.40, +20.17] | 709/760 | 2.73e-117 |
| convex_l2@fk_project=false | naive | -4.20 [-4.61, -3.82] | -16.35 [-18.73, -14.10] | -2.74 [-2.94, -2.56] | 684/760 | 1.34e-112 |
| convex_l2@lambda_accel=0.25 | naive | -4.39 [-4.80, -4.00] | -16.62 [-18.99, -14.37] | +2.34 [+2.09, +2.61] | 708/760 | 3.21e-117 |
| convex_l2@lambda_accel=4 | naive | -4.23 [-4.64, -3.85] | -16.60 [-18.99, -14.35] | -5.72 [-6.11, -5.35] | 690/760 | 1.24e-113 |
| convex_l2@lambda_ori_accel=1 | naive | -4.38 [-4.79, -4.00] | -16.69 [-19.09, -14.44] | -2.71 [-2.90, -2.53] | 709/760 | 2.73e-117 |
| convex_l2@lambda_ori_accel=16 | naive | -4.38 [-4.79, -4.00] | -16.55 [-18.91, -14.32] | -2.71 [-2.90, -2.53] | 709/760 | 2.73e-117 |
| muc | naive | -1.96 [-2.38, -1.55] | +9.45 [+8.06, +10.82] | +131.37 [+128.02, +135.01] | 450/760 | 1.64e-13 |
| naive | mono | -5.12 [-5.67, -4.59] | -2.16 [-2.50, -1.81] | -19.47 [-20.97, -18.09] | 614/760 | 3.53e-66 |
| adaptive_naive | mono | -4.04 [-4.28, -3.81] | -1.45 [-1.66, -1.26] | -9.82 [-10.04, -9.60] | 724/760 | 2.66e-120 |
| convex_l2 | mono | -9.51 [-10.29, -8.77] | -18.85 [-21.32, -16.53] | -22.20 [-23.82, -20.71] | 737/760 | 4.02e-124 |
| convex_l2@static_orientation=false | mono | -9.51 [-10.29, -8.77] | -6.84 [-7.38, -6.32] | -22.08 [-23.69, -20.61] | 737/760 | 4.02e-124 |
| convex_l2@use_prior=false | mono | -5.80 [-6.42, -5.20] | -4.26 [-6.41, -2.05] | -21.17 [-22.78, -19.69] | 624/760 | 1.87e-69 |
| convex_l2@conf_2d_power=0 | mono | -8.97 [-9.72, -8.26] | -17.34 [-19.77, -15.02] | -22.12 [-23.73, -20.63] | 723/760 | 3.6e-118 |
| convex_l2@occluded_joint_weight=1.0 | mono | -9.24 [-10.03, -8.50] | -17.41 [-19.81, -15.14] | -22.25 [-23.87, -20.76] | 723/760 | 5.55e-121 |
| convex_l2@depth_outlier_weight=1.0 | mono | -9.56 [-10.35, -8.83] | -19.09 [-21.57, -16.79] | -22.21 [-23.82, -20.72] | 737/760 | 9.31e-124 |
| convex_l2@lambda_accel=0 | mono | -9.43 [-10.22, -8.70] | -18.36 [-20.80, -16.10] | +1.57 [+1.47, +1.66] | 733/760 | 9.91e-124 |
| convex_l2@smooth_root=false | mono | -9.51 [-10.29, -8.77] | -18.85 [-21.32, -16.53] | -0.75 [-0.82, -0.68] | 737/760 | 4.02e-124 |
| convex_l2@fk_project=false | mono | -9.32 [-10.11, -8.59] | -18.51 [-20.98, -16.19] | -22.21 [-23.83, -20.73] | 733/760 | 2.13e-123 |
| convex_l2@lambda_accel=0.25 | mono | -9.51 [-10.30, -8.78] | -18.78 [-21.24, -16.47] | -17.13 [-18.40, -15.96] | 738/760 | 4.51e-124 |
| convex_l2@lambda_accel=4 | mono | -9.35 [-10.13, -8.62] | -18.76 [-21.23, -16.45] | -25.19 [-27.04, -23.50] | 734/760 | 1.31e-123 |
| convex_l2@lambda_ori_accel=1 | mono | -9.51 [-10.29, -8.77] | -18.85 [-21.33, -16.53] | -22.18 [-23.80, -20.69] | 737/760 | 4.02e-124 |
| convex_l2@lambda_ori_accel=16 | mono | -9.51 [-10.29, -8.77] | -18.71 [-21.17, -16.41] | -22.18 [-23.80, -20.69] | 737/760 | 4.02e-124 |
| muc | mono | -7.08 [-7.88, -6.31] | +7.29 [+5.88, +8.67] | +111.90 [+109.49, +114.51] | 604/760 | 3.14e-74 |

### split=all, unmasked  (runs=760)

| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |
|---|---|---|---|---|---|
| mono | 69.76 | 144.77 | 34.11 | 54.41 | — |
| naive | 64.03 | 144.45 | 34.11 | 26.51 | 549/760 |
| adaptive_naive | 66.22 | 143.48 | 34.11 | 45.96 | 721/760 |
| convex_l2 | 53.96 | 101.90 | 34.11 | 22.98 | 724/760 |
| convex_l2@static_orientation=false | 53.96 | 138.02 | 34.11 | 23.10 | 724/760 |
| convex_l2@use_prior=false | 63.13 | 144.44 | 34.11 | 28.15 | 557/760 |
| convex_l2@conf_2d_power=0 | 55.60 | 105.50 | 34.11 | 23.25 | 681/760 |
| convex_l2@occluded_joint_weight=1.0 | 54.58 | 104.59 | 34.11 | 23.07 | 701/760 |
| convex_l2@depth_outlier_weight=1.0 | 53.94 | 101.85 | 34.11 | 22.99 | 722/760 |
| convex_l2@lambda_accel=0 | 54.02 | 102.76 | 34.11 | 55.93 | 721/760 |
| convex_l2@smooth_root=false | 53.96 | 101.90 | 34.11 | 52.95 | 724/760 |
| convex_l2@fk_project=false | 54.23 | 102.31 | 36.27 | 22.95 | 716/760 |
| convex_l2@lambda_accel=0.25 | 53.95 | 102.08 | 34.11 | 30.32 | 725/760 |
| convex_l2@lambda_accel=4 | 54.11 | 101.89 | 34.11 | 18.36 | 719/760 |
| convex_l2@lambda_ori_accel=1 | 53.96 | 101.90 | 34.11 | 23.04 | 724/760 |
| convex_l2@lambda_ori_accel=16 | 53.96 | 102.16 | 34.11 | 22.99 | 724/760 |
| muc | 58.63 | 145.63 | 32.41 | 193.88 | 581/760 |

Paired differences (method − reference; negative = better), mean [bootstrap 95% CI], wins, Wilcoxon p:

| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |
|---|---|---|---|---|---|---|
| adaptive_naive | naive | +2.19 [+1.16, +3.22] | -0.97 [-1.52, -0.43] | +19.45 [+17.48, +21.55] | 401/760 | 0.0946 |
| convex_l2 | naive | -10.07 [-10.83, -9.34] | -42.55 [-46.76, -38.48] | -3.52 [-3.77, -3.30] | 734/760 | 1.44e-121 |
| convex_l2@static_orientation=false | naive | -10.07 [-10.83, -9.34] | -6.42 [-6.97, -5.91] | -3.41 [-3.63, -3.20] | 734/760 | 1.44e-121 |
| convex_l2@use_prior=false | naive | -0.90 [-1.01, -0.80] | -0.01 [-3.05, +3.00] | +1.64 [+1.28, +2.01] | 561/760 | 4.49e-64 |
| convex_l2@conf_2d_power=0 | naive | -8.43 [-9.08, -7.80] | -38.95 [-43.04, -34.99] | -3.25 [-3.49, -3.03] | 726/760 | 9.85e-121 |
| convex_l2@occluded_joint_weight=1.0 | naive | -9.45 [-10.19, -8.74] | -39.86 [-43.99, -35.88] | -3.43 [-3.67, -3.21] | 738/760 | 4.38e-122 |
| convex_l2@depth_outlier_weight=1.0 | naive | -10.09 [-10.85, -9.37] | -42.60 [-46.84, -38.53] | -3.52 [-3.76, -3.29] | 736/760 | 1.27e-123 |
| convex_l2@lambda_accel=0 | naive | -10.02 [-10.78, -9.29] | -41.69 [-45.84, -37.67] | +29.42 [+27.56, +31.42] | 730/760 | 5e-121 |
| convex_l2@smooth_root=false | naive | -10.07 [-10.83, -9.34] | -42.55 [-46.76, -38.48] | +26.44 [+24.68, +28.33] | 734/760 | 1.44e-121 |
| convex_l2@fk_project=false | naive | -9.80 [-10.56, -9.08] | -42.14 [-46.36, -38.08] | -3.56 [-3.80, -3.33] | 729/760 | 6.14e-121 |
| convex_l2@lambda_accel=0.25 | naive | -10.08 [-10.84, -9.35] | -42.37 [-46.56, -38.31] | +3.81 [+3.54, +4.11] | 735/760 | 1.52e-121 |
| convex_l2@lambda_accel=4 | naive | -9.92 [-10.68, -9.19] | -42.56 [-46.77, -38.49] | -8.15 [-8.72, -7.63] | 727/760 | 1.07e-120 |
| convex_l2@lambda_ori_accel=1 | naive | -10.07 [-10.83, -9.34] | -42.55 [-46.76, -38.48] | -3.47 [-3.71, -3.25] | 734/760 | 1.44e-121 |
| convex_l2@lambda_ori_accel=16 | naive | -10.07 [-10.83, -9.34] | -42.29 [-46.49, -38.24] | -3.52 [-3.76, -3.30] | 734/760 | 1.44e-121 |
| muc | naive | -5.41 [-5.96, -4.88] | +1.18 [-0.87, +3.17] | +167.37 [+161.89, +173.04] | 573/760 | 5.59e-67 |
| naive | mono | -5.72 [-6.76, -4.68] | -0.33 [-0.90, +0.26] | -27.90 [-29.91, -26.03] | 549/760 | 2.3e-29 |
| adaptive_naive | mono | -3.54 [-3.77, -3.32] | -1.29 [-1.48, -1.12] | -8.45 [-8.69, -8.22] | 721/760 | 7.64e-119 |
| convex_l2 | mono | -15.80 [-17.17, -14.47] | -42.88 [-47.23, -38.64] | -31.43 [-33.65, -29.35] | 724/760 | 2.11e-120 |
| convex_l2@static_orientation=false | mono | -15.80 [-17.17, -14.47] | -6.75 [-7.28, -6.24] | -31.31 [-33.52, -29.25] | 724/760 | 2.11e-120 |
| convex_l2@use_prior=false | mono | -6.62 [-7.71, -5.53] | -0.34 [-3.78, +3.05] | -26.26 [-28.38, -24.29] | 557/760 | 7.92e-33 |
| convex_l2@conf_2d_power=0 | mono | -14.15 [-15.46, -12.88] | -39.27 [-43.51, -35.15] | -31.16 [-33.37, -29.08] | 681/760 | 4.21e-102 |
| convex_l2@occluded_joint_weight=1.0 | mono | -15.18 [-16.54, -13.86] | -40.19 [-44.48, -36.04] | -31.34 [-33.56, -29.26] | 701/760 | 5.71e-115 |
| convex_l2@depth_outlier_weight=1.0 | mono | -15.82 [-17.18, -14.50] | -42.92 [-47.27, -38.70] | -31.42 [-33.65, -29.34] | 722/760 | 8.32e-120 |
| convex_l2@lambda_accel=0 | mono | -15.74 [-17.12, -14.42] | -42.02 [-46.31, -37.85] | +1.51 [+1.39, +1.65] | 721/760 | 2.09e-119 |
| convex_l2@smooth_root=false | mono | -15.80 [-17.17, -14.47] | -42.88 [-47.23, -38.64] | -1.46 [-1.63, -1.31] | 724/760 | 2.11e-120 |
| convex_l2@fk_project=false | mono | -15.52 [-16.90, -14.19] | -42.47 [-46.81, -38.24] | -31.46 [-33.68, -29.38] | 716/760 | 7.24e-119 |
| convex_l2@lambda_accel=0.25 | mono | -15.81 [-17.18, -14.48] | -42.69 [-47.04, -38.46] | -24.09 [-25.83, -22.47] | 725/760 | 2.87e-120 |
| convex_l2@lambda_accel=4 | mono | -15.64 [-17.01, -14.32] | -42.88 [-47.23, -38.66] | -36.06 [-38.61, -33.67] | 719/760 | 7.05e-120 |
| convex_l2@lambda_ori_accel=1 | mono | -15.80 [-17.17, -14.47] | -42.88 [-47.24, -38.64] | -31.37 [-33.60, -29.30] | 724/760 | 2.11e-120 |
| convex_l2@lambda_ori_accel=16 | mono | -15.80 [-17.17, -14.47] | -42.62 [-46.94, -38.39] | -31.42 [-33.65, -29.35] | 724/760 | 2.11e-120 |
| muc | mono | -11.13 [-12.41, -9.89] | +0.86 [-1.24, +2.86] | +139.47 [+135.11, +143.91] | 581/760 | 5.39e-61 |

Units: 760 ok, 0 skipped, 0 errors.
