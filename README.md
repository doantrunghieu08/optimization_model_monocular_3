# Two-View Monocular 3D Human Pose Fusion (GVHMR / WHAM)

Fuses two independent monocular 3D pose estimates (**GVHMR** or **WHAM**) of the same person from two uncalibrated cameras into one improved skeleton for the first camera (*Master*). No camera extrinsics, no training, and **0% ground truth at inference**.

See [MODEL_CHANGES.md](MODEL_CHANGES.md) for the complete experiment log, ablations, negative results, and leakage audit.

---

## Pipeline

| Stage | Module | What it does |
|---|---|---|
| Input compat | `compat.py` | Unifies WHAM PKLs and GVHMR multi-person bundles (`people`, `K_fullimg`, `smpl_params_incam`, `observed_mask`), loads per-person `keypoints_2d_*.npz` (zeroing confidences on unobserved/inpainted frames), and synthesizes SMPL vertices on demand |
| Preprocess | `preprocess_pipeline/` | Frame-offset sync, 2D keypoint profiles, camera intrinsics (`calib.txt` > GVHMR `K_fullimg` > image-size fallback) |
| Pose export | `pose_pipeline/` | Batched SMPL → 21 camera-frame joints + 5 COCO face vertices (`<cam>_face`) for the target person |
| Fusion | `fusion_pipeline/` | `fusion.method: convex_l2` (default), `aotr`, `partwise`, `naive`, or `adaptive_naive`; modifies `camera1` only |
| Evaluation | `evaluation_pipeline/` | COCO-17 PA-MPJPE, sequence-aligned MPJPE (real COLMAP extrinsics when available), MBLE, and Accel; **only stage that reads GT** |
| Dataset prep | `preprocessing_data/`, `build_identity_mask.py` | Offline track→person naming (`*_person_mapping.txt`) and identity masks |

### Scoring protocol (`configs/pipeline.yml`)
- **Joint set** (`evaluation.joint_set: coco17`): 12 body joints + nose/eyes/ears (face points follow the fused `neck → head` bone via `fusion_pipeline/face.py`).
- **MPJPE** (`evaluation.mpjpe_alignment: sequence`): hip-midpoint centered with **one fixed camera→world rotation per camera** (real COLMAP extrinsics from `colmap/workplace/images.txt` + `scale.npy` or `configs/harmony4d_extrinsics.json`), so per-frame global-orientation errors are fully measured.
- **PA-MPJPE**: full Procrustes alignment (proper rotation `det(R)=+1`, scale, translation).
- **MBLE**: mean absolute bone-length error (mm).
- **Accel**: second-difference acceleration error over consecutive frames (mm/frame²).

---

## Fusion Methods

1. **`convex_l2` (default, recommended for GVHMR)** — [fusion_pipeline/convex_l2.py](fusion_pipeline/convex_l2.py)
   - Calibration-free, training-free, **0% GT**, ~0.24s per camera pair (~350× faster than `aotr`).
   - **Local shape:** alternates per-frame weighted Kabsch rotation `R_t` with exact O(T) banded `D2` acceleration smoothing (`scipy.linalg.solveh_banded`) using zero-GT reliability priors (depth explosion, self/inter-person SMPL mesh ray-casting occlusion, ViTPose 2D confidence), then FK-projects onto Master bone lengths (`MBLE == baseline`).
   - **Decoupled global orientation (`static_orientation: true`):** estimates one static camera rotation `R_cam` across jointly reliable frames (weighted medoid + IRLS), blends `I` vs `R_cam @ R_t^T` with banded `D2` smoothing (`lambda_ori_accel: 4.0`), projects to `SO(3)`, and rigidly rotates the fused skeleton around `pelvis`. Because `Q_t ∈ SO(3)` is rigid, **PA-MPJPE and MBLE are mathematically invariant** while MPJPE gains +25 to +40 mm by rescuing global orientation on occluded/inpainted Master frames.
   - **Root smoothing (`smooth_root: true`):** applies the same banded `D2` smoother to the pelvis trajectory (`cm`) after FK/rotation — mathematically invariant for PA-MPJPE/MPJPE/MBLE while cutting camera-frame Accel jitter by >50%.
   - Set `static_orientation: false` for moving cameras.
2. **`aotr`** — [fusion_pipeline/aotr.py](fusion_pipeline/aotr.py), [fusion_pipeline/aotr_3d.py](fusion_pipeline/aotr_3d.py): per-bone 1D trust-region orientation search (`two_view_2d` or `3d_surrogate`) + `aotr_stability.py`.
3. **`partwise`** — [fusion_pipeline/partwise.py](fusion_pipeline/partwise.py): upper/lower torso part-frame alignment + depth-logit or learned linear/MLP weights + `aotr_stability.py`.
4. **`naive`** — [fusion_pipeline/naive.py](fusion_pipeline/naive.py): per-frame pelvis-centered Kabsch + 50/50 average (+ AOTR stability pass when `use_aotr_stability: true`). Minimum baseline every method must beat.
5. **`adaptive_naive`** — [fusion_pipeline/adaptive_naive.py](fusion_pipeline/adaptive_naive.py): closed-form confidence + jitter weighting under AOTR's torso gate.

---

## GVHMR Results (Dev / Validation)

Evaluated under the current default protocol (**COCO-17**, real COLMAP extrinsics for sequence MPJPE). These two sequences were used for ablation/design; the remaining **12 `configs/*_grappling2.yml` sequences are untouched held-out test sets**.

### `003_grappling2` (5 cameras × 2 persons = 40 pairs, 416 frames)
| Method | PA-MPJPE (mm) ↓ | MPJPE (mm) ↓ | MBLE (mm) ↓ | Accel (mm/f²) ↓ | ΔPA vs base | ΔMPJPE vs base | PA wins | MPJPE wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (GVHMR mono) | 85.70 | 205.16 | 34.13 | 21.19 | — | — | — | — |
| `aotr` (4-pair sample) | ~80.59 | ~212.74 | 34.13 | — | +4.74 | -1.00 | — | — |
| `naive` | 78.29 | 205.00 | 34.13 | 16.54 | +7.41 | +0.15 | 30/40 | 24/40 |
| `partwise` | 79.12 | 198.85 | 34.13 | 18.47 | +6.59 | +6.31 | 37/40 | 37/40 |
| `convex_l2` (`static_orientation=false`) | 69.20 | 198.88 | 34.13 | 14.80 | +16.50 | +6.28 | 38/40 | 30/40 |
| **`convex_l2` (default, `+SO(3)`)** | **69.20** | **173.59** | **34.13** | **14.77** | **+16.50** | **+31.57** | **38/40** | **30/40** |
| *(Ref)* `oracle_best_cam` | 77.08 | 176.38 | 31.65 | 18.77 | +8.63 | +28.77 | 20/40 | 20/40 |

### `013_grappling2` (4 cameras × 2 persons = 24 pairs, 534 frames)
| Method | PA-MPJPE (mm) ↓ | MPJPE (mm) ↓ | MBLE (mm) ↓ | Accel (mm/f²) ↓ | ΔPA vs base | ΔMPJPE vs base | PA wins | MPJPE wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (GVHMR mono) | 83.26 | 182.83 | 38.01 | 23.28 | — | — | — | — |
| `aotr` (4-pair sample) | ~82.11 | ~186.89 | 38.01 | — | +5.18 | +1.82 | — | — |
| `naive` | 76.03 | 181.12 | 38.01 | 17.98 | +7.23 | +1.71 | 21/24 | 18/24 |
| `partwise` | 77.53 | 176.59 | 38.01 | 19.89 | +5.73 | +6.24 | 24/24 | 22/24 |
| `convex_l2` (`static_orientation=false`) | 66.93 | 175.62 | 38.01 | 16.42 | +16.33 | +7.22 | 24/24 | 19/24 |
| **`convex_l2` (default, `+SO(3)`)** | **66.93** | **135.25** | **38.01** | **16.07** | **+16.33** | **+47.59** | **24/24** | **22/24** |
| *(Ref)* `oracle_best_cam` | 76.46 | 158.00 | 37.13 | 20.44 | +6.80 | +24.83 | 12/24 | 12/24 |

---

## Ground-Truth & Leakage Policy

| Component | Uses GT? | Notes |
|---|---|---|
| `convex_l2`, `aotr`, `naive`, `adaptive_naive` at inference | **No (0%)** | Never read `poses3d`, `ground_truth_dir`, or `colmap`. `R_cam` is estimated solely from the two views' own 3D predictions |
| `partwise` (`depth_logit` / `weight_model`) | **Fitted on WHAM design/train GT**, frozen at inference | Not zero-GT; legacy WHAM calibration |
| `colmap/workplace` | **Evaluation only** | Used in `evaluation_pipeline/` identically for every method |
| `preprocessing_data.label_persons` | **Naming only** | Assigns one track→person label (`p0/p1 → aria01/aria02`) per camera when Drive PKLs lack names; never modifies poses or repairs switches |
| `evaluation.identity_mask` | **Evaluation only** | Drops track-swap frames identically across all methods |

---

## Usage

### 1. Google Colab (recommended for GVHMR Drive benchmark)
Open [colab_drive_benchmark.ipynb](colab_drive_benchmark.ipynb) on branch `aotr/gvhmr`:
- Defaults are ready: `FUSION_METHOD = "convex_l2"`, `STATIC_CAMERA = True`, `USE_GVHMR_SHEET = True`, `TRAINED_CONFIG_PATH = ""`.
- Optionally filter sequences via `CONFIGS` (e.g. `001_grappling2 004_grappling2`), or leave blank to run all 14 `GVHMR_All` sequences.
- Run **Cell 1 → Cell 2 → Cell 3**. Cell 2 automatically stages PKLs, `keypoints_2d_*.npz`, GT, and `colmap/workplace`, compares against `naive`, and syncs results + `compare` tab to Google Sheets.

### 2. Local CLI
```bash
# Single camera pair (set inputs.* in configs/pipeline.yml)
python main.py --config configs/pipeline.yml

# Full Drive benchmark on one or more GVHMR configs
python run_drive_benchmark.py configs/003_grappling2.yml --workers 6
python run_drive_benchmark.py --local-only configs/003_grappling2.yml --workers 6

# Brute-force all pairs of a local staged config
python brute_force_runner.py --config configs/pipeline.yml --brute-config configs/brute_force.yml --workers 6

# Run unit tests
python -m unittest discover -s tests -p "test_convex_l2.py" -v
python -m unittest discover -s tests -p "test_gvhmr_support.py" -v
python -m unittest discover -s tests -p "test_colab_drive_benchmark.py" -v
```

Each method and parameter set writes an isolated report `output/brute_force_report_<method>_<hash>.csv` (protocol hash covers method config, occlusion settings, identity mask contents, and scoring protocol — stale caches are never mixed).

---

## Project Structure

```text
compat.py                          GVHMR/WHAM loader, bundle unwrap, SMPL verts, 2D .npz resolver
configs/
  pipeline.yml                     Main config (default: fusion.method=convex_l2, static_orientation=true)
  *_grappling2.yml                 14 GVHMR_All Harmony4D Drive configs (PKL + keypoints_2d + GT + colmap)
  harmony4d_extrinsics.json        Bundled 0%-GT COLMAP extrinsics (evaluation only)
preprocess_pipeline/               Offset sync, 2D keypoint extraction, intrinsics (calib.txt / K_fullimg)
pose_pipeline/                     Batched SMPL joint & face export
fusion_pipeline/
  convex_l2.py                     Default: weighted Kabsch + O(T) banded D2 + FK + decoupled SO(3) R_cam
  aotr.py, aotr_3d.py              AOTR 2D/3D trust-region + aotr_stability.py
  partwise.py                      Part-wise fusion (+ optional learned linear/MLP weights)
  naive.py, adaptive_naive.py      Baselines & controls
  detector.py                      Self + inter-person SMPL mesh ray-casting visibility
  aotr_benchmark.py                Protocol hashing & execution verification
evaluation_pipeline/               COCO-17 PA-MPJPE, COLMAP seq-MPJPE, MBLE, Accel
run_drive_benchmark.py             Drive staging + multi-worker pair benchmark
colab_drive_benchmark.ipynb        1-click Colab GVHMR benchmark → Google Sheets
colab_train_v4.ipynb               Colab trainer for partwise weight_model
build_colab_v4.py                  Rebuilds & syncs runtime snapshots into Colab notebooks
tests/                             Unit & regression test suite
```
