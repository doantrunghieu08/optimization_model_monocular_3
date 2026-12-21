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
6. **`muc`** (external uncalibrated multi-view baseline, MUC, AAAI'25) — [fusion_pipeline/muc.py](fusion_pipeline/muc.py) reads a precomputed pair file; [muc_baseline/](muc_baseline/) makes it on a GPU with the released MUC code (`MUC_BK`, conda env `muc`):
   - stage 1 per (person, camera): MUC's RICH test crop from GVHMR's 2D keypoints, SMPLer-X-B encoder and Fusion_Net's per-view head (attention logits + local pose); stage 2 per ordered pair: MUC's softmax over the two views. Exactly MUC's forward, split so each view runs once (`infer.py --selftest N` checks it against the original `Fusion_Net.forward`).
   - Released `fuse.py` overwrites the fused shape/expression with `softmax(ones) = 1/V` (line 398), so fused betas = expression = 0.5 for every input; kept as released.
   - `association.method: track_assoc`: the Slave view is cropped on the track that track-assoc matched to the Master's (the same call as the evaluator), not on the Slave's mapping. These pair files go to `<pred-dir>/<seq>/track_assoc/`, next to the oracle ones; views are shared.
   - Two files the released code needs are not in the repo; `infer.py` works around them at load without editing `MUC_BK` (each is logged as a `note:`). `transformer.py` imports `common.pose_nets.config_old`, which it never uses, so the name is aliased to `config.py`. The encoder config's `_base_` (`common/pose_nets/_base_/`, `main/_base_/` in SMPLer-X) is missing; those bases only feed the training `data` section, so the encoder is built from a copy without them. Checked with mmcv 1.7.1: the `model` dict is identical to a load with SMPLer-X's real `_base_` files.
   - MUC has no common frame and no translation: root pose from the Master view, turned from the crop camera into the full camera (`shared.full_camera_root`: the smallest rotation taking the optical axis to the crop centre's ray, estimated K, no GT); the body is placed in the Master camera with the same estimated K the fusion uses (`shared.real_camera_translation`: the pelvis keeps its pixel and image scale). SMPL-X → SMPL by deformation transfer, then the evaluator's own joint regressor and face vertices, so mono and MUC use the same joint definition.
   - One command: `run_muc_compare.py` (see Usage), on its own GPU workspace; results `output_muc/method_comparison/<seq>_muc_ext`, report `muc_report.md` next to them. `run_c123.py` merges them with the CPU workspace's results (pair by pair, only where the monocular scores match) and reports every method together.
7. **`kineo`** (external calibrated two-view baseline: self-calibration + triangulation of GVHMR's 2D keypoints) — [fusion_pipeline/kineo.py](fusion_pipeline/kineo.py) reads one precomputed file per ordered pair; [kineo_baseline.py](kineo_baseline.py) makes it when `--kineo-repo <kineo-BK folder>` is given. Add `kineo` to `--methods`; needs `association.method: track_assoc`. Guide: [docs/kineo_baseline.md](docs/kineo_baseline.md).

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

# MUC baseline (GPU pod that sees this repo + MUC_BK + miniconda3/envs/muc): MUC stage + the same evaluator
python run_muc_compare.py --seq 013_grappling2 --smoke --muc-selftest 4   # videos: configs/harmony4D-train.xlsx
python run_muc_compare.py --seq '0*_grappling2' --stop-pod

# N-MPJPE, 3DPCK@150, AUC, PCP per frame, person and joint (12 body joints, no nose/eyes/ears): one CSV per method and camera pair, sent to Google Drive;
# --ablation / --sensitivity also run the convex_l2 variants. Guide: docs/extra_metrics.md
python extra_metrics.py run --ablation --sensitivity --disable-depth-flag --drive-hook <hook file> --drive-folder-id <ID> \
    --brute configs/001_mma5.yml --methods convex_l2 \
    --mask configs/identity_mask_001_mma5.json --split a1=aria01:cam19,cam20 --split a2=aria02:cam19,cam20 \
    --out output_assoc/001_mma5_cam19_cam20_abl
# Every camera pair of the sequences of a segments file; pairs already on Drive are not run again (also on another machine)
python extra_metrics.py sweep --segments configs/segments/harmony4d_full_test_segments.yml --disable-depth-flag \
    --drive-hook <hook file> --drive-folder-id <ID> --out output_assoc/sweep_alignfuse --n-workers 4   # --dry-run: count only

# Run unit tests
python -m unittest discover -s tests -p "test_convex_l2.py" -v
python -m unittest discover -s tests -p "test_muc_baseline.py" -v
python -m unittest discover -s tests -p "test_segments_c123.py" -v
python -m unittest discover -s tests -p "test_gvhmr_support.py" -v
python -m unittest discover -s tests -p "test_colab_drive_benchmark.py" -v
```

### 3. Two RunPod workspaces: proposed + ablations on CPU, MUC on GPU, one report
A pod mounts one network volume, so the CPU runs and MUC live on two volumes. Both read the same combined segments
file ([configs/harmony4d_segments.yml](configs/harmony4d_segments.yml), exported from the `GVHMR_All`
sheet and kept in git so both workspaces read the same copy after `git pull`; re-export it there when the sheet
changes): `--segments` splits it into
`configs/<seq>.yml` ([preprocessing_data/segments.py](preprocessing_data/segments.py)); an existing config with the
same Drive IDs is reused (keeps its `*_local` paths). One with different IDs is kept and run as it is, with a
warning in the log and in the final summary (008/010/013_grappling2: the files behind both sets of IDs were checked
to be identical, or within 0.01 mm for 013's GVHMR re-run). `--segments-replace` overwrites it instead (old file
kept as `.bak-<time>`; old results of that sequence are not resumed). Both workspaces must make the same choice, or
`run_c123.py` drops the MUC rows whose mono numbers no longer match. Missing pkl,
keypoints, GT and COLMAP are downloaded. A sequence with fewer than two cameras (e.g. `003_mma3`) has no
Master/Slave pair and is skipped before anything is downloaded. The segments file has no videos: MUC reads them from
[configs/harmony4D-train.xlsx](configs/harmony4D-train.xlsx) by default (columns `action`, `cam`,
`original_video`: the videos GVHMR ran on, every camera of the 30 sequences; `--muc-videos` / `--muc-video-dir` or
`video` in the config override it). A camera listed twice with different videos (008/010/013_grappling2: the old
and the second upload, whose GVHMR results agree within 0.01 mm) uses the first row and the job log notes it; the job
also warns when the video file name differs from the `source_path` GVHMR stored in the pkl. Drive **folder** links
(the mma sequences) are not videos and are reported as missing.

Each sequence runs in three stages that resume independently: the main methods (`--methods`, default `naive`,
`adaptive_naive`, `convex_l2`, `convex_l2@static_orientation=false`) into `<seq>_convex_ext`, then the convex_l2
ablations (`--abl-methods`, default `ABLATION_METHODS` in `run_gvhmr_pipeline.py`) into `<seq>_abl_ext`, then the
sensitivity sweep (`--sens-methods`, default `SENSITIVITY_METHODS`) into `<seq>_sens_ext`. A sequence whose main stage
is already finished only runs the later stages. Each ablation removes exactly one part of convex_l2:

| Variant | Part removed | Expected to change |
|---|---|---|
| `convex_l2@static_orientation=false` | decoupled global orientation on SO(3) (static R_cam) | MPJPE |
| `convex_l2@use_prior=false` | every reliability prior (aM = aS = 1) | PA, MPJPE |
| `convex_l2@conf_2d_power=0` | 2D-confidence weights | PA, MPJPE |
| `convex_l2@occluded_joint_weight=1.0` | down-weighting of mesh-occluded joints | PA, MPJPE |
| `convex_l2@depth_outlier_weight=1.0` | down-weighting of depth-explosion frames | PA, MPJPE |
| `convex_l2@lambda_accel=0` | D2 acceleration term (also turns off root smoothing) | Accel, PA, MPJPE |
| `convex_l2@smooth_root=false` | root-trajectory smoothing | Accel only |
| `convex_l2@fk_project=false` | FK projection onto Master bone lengths | MBLE |

The sensitivity sweep moves one weight at a time, ×¼ and ×4 around its default (chosen on dev 003/013), the others
fixed. A variant `convex_l2@<λ>=<v>` with `<λ>` in `report_c123.SENSITIVITY_KEYS` and `v > 0` is a sensitivity point,
not an ablation; `λ = 0` (the ablation) is drawn as the first point of its curve:

| Weight | Default | Values run | Acts on |
|---|---|---|---|
| `lambda_accel` | 1.0 | 0 (ablation), 0.25, 4 | D2 acceleration of joints and root: Accel vs PA/MPJPE |
| `lambda_ori_accel` | 4.0 | 1, 16 | D2 acceleration of the global SO(3) orientation: MPJPE, Accel (PA invariant) |

Both later stages are added only when `--methods` is the default (so `run_muc_compare.py` gets none);
`--no-ablations` / `--no-sensitivity` turn them off. `run_c123.py` merges `<seq>_abl_ext` and `<seq>_sens_ext` with
`<seq>_convex_ext` (same mono check as for MUC).

**Sensitivity table on its own (`sens_table.py`).** For a run that only has the two weights
(`--methods convex_l2 'convex_l2@lambda_accel=0.25' ... --out-name '{seq}_sens_ext'`): on the pod,
`venv311/bin/python sens_table.py` reads `output_gvhmr/method_comparison/<seq>_sens_ext` (read-only, safe while workers run)
and writes one file to download, `sens_out.zip`: the LaTeX table (with and without CI95 under each Δ), the numbers as CSV, the
per-pair errors and `check.txt` (which sequences are complete, which are left out and why). `sens_table.py --from sens_out.zip`
rebuilds the table anywhere. Runs split over machines: each side runs the script (`--seq '*' --out sens_may2`), then
`sens_table.py --from sens_out.zip sens_may2.zip --out sens_all` makes one table over all sequences. It refuses to mix configs
or depth-flag settings, and `--ref output_all/method_comparison_test_masked_ext0` compares PA per pair with the earlier masked
run to catch different data or person labels. Unfinished sequences are left out; a folder from an older run without `convex_l2` takes it from
`<seq>_convex_ext` when config and EXT match. Same definitions as `report_all_methods.py` and `hr_tau.py`.

**Without the depth flag (`--disable-depth-flag`).** Reruns every stage with `fusion.convex_l2.depth_outlier_weight = 1.0`
(no frame is down-weighted for a depth explosion) for every convex_l2 variant: the main method, the other ablations and
the sensitivity points. It goes through a copy of `configs/pipeline.yml` that differs in that one key only
(`<root>/pipeline_nodepth.yml`, written again on each run and checked with `config_loader`; `configs/pipeline.yml` is
not touched) and is passed to the workers with `--config`. The variant `convex_l2@depth_outlier_weight=1.0` would equal
convex_l2 and is dropped. `naive` / `adaptive_naive` do not use the flag; they run again so the folder is a complete
set. Results go to their own root, `output_gvhmr/method_comparison_nodepth/<seq>_{convex,abl,sens}_nodepth_ext`.
It must differ from `output_gvhmr/method_comparison`, because `c123_all.py` takes the newest folder of each sequence
in `--root`, so a shared root would mix the two runs. MUC is unchanged (it has no such flag), so
`run_c123.py --disable-depth-flag` merges these folders with the existing `output_muc/.../<seq>_muc_ext` into
`output_all/method_comparison_nodepth`. CPU only; no GPU pod is needed.

**Masked scoring only (`--masked-only`).** By default every pair is scored twice, masked (primary) and unmasked, so
each method writes two rows per pair. With `--masked-only` (in `run_gvhmr_pipeline.py`, `runpod.sh gvhmr` and
`run_method_comparison.py run`, where it needs `--mask`) only the masked scoring runs. Fusion still runs once per pair,
so this saves only the second evaluator run. The choice is stored in `pipeline.json` and `run_meta.json`; a folder
already run with the other choice is not resumed (unmasked rows would exist for only some pairs): keep the old
choice or use another `--out-name` / `--abl-out-name` / `--sens-out-name`. `c123_all.py` and `report_all_methods.py`
still run; their unmasked tables and the masked-vs-unmasked figures are empty, and `run_c123.py` drops MUC's unmasked
rows (listed in `merge.md`) because the GVHMR folder has none to match.

**Unmasked scoring only (`--unmasked-only`).** The reverse: only the unmasked scoring runs (every frame both tracks
cover, wrong-person frames included), no masked rows. Same places, same resume rule (`unmasked_only` in
`pipeline.json` / `run_meta.json`); the two flags exclude each other. `c123_all.py` builds C1–C3 from masked rows
only, so the pipeline's report step writes `summary.md` per folder (`run_method_comparison.py summarize`, tables per
split × mask) instead; progress: `peek_progress.py <seq> --mask unmasked`.
```bash
# CPU workspace (e.g. workspace-2): main methods, ablations, sensitivity, for every sequence of the file
venv311/bin/python run_gvhmr_pipeline.py --segments configs/harmony4d_segments.yml --stop-pod
#   more variants later: own folder, add it to run_c123.py with --source
venv311/bin/python run_gvhmr_pipeline.py --segments configs/harmony4d_segments.yml --no-sensitivity \
    --abl-methods 'convex_l2@lambda_accel=0.5' 'convex_l2@lambda_accel=2' --abl-out-name '{seq}_abl2_ext'
#   every stage again without the depth flag -> output_gvhmr/method_comparison_nodepth, then merge with MUC
venv311/bin/python run_gvhmr_pipeline.py --segments configs/harmony4d_segments.yml --seq '0*_grappling2' \
    --disable-depth-flag --stop-pod
venv311/bin/python peek_progress.py 001_grappling2 --disable-depth-flag   # while it runs
venv311/bin/python run_c123.py --disable-depth-flag --seq '0*_grappling2' # -> output_all/method_comparison_nodepth

# GPU workspace (volume with MUC_BK + miniconda3/envs/muc; clone this repo there once)
bash muc_baseline/setup_workspace.sh /workspace        # venv311 via conda, numpy<2 in env muc, checks
venv311/bin/python run_muc_compare.py --segments configs/harmony4d_segments.yml --seq '0*_grappling2' \
    --stop-pod                                              # -> output_muc/method_comparison/<seq>_muc_ext
# at the end (before --stop-pod) it runs run_c123.py itself when output_gvhmr/<seq>_convex_ext is on this pod
# (GPU pod mounting the CPU workspace's volume too): -> output_all/method_comparison/analysis/*.html; --no-compare skips

# Anywhere (usually the CPU workspace): fetch MUC results, merge, every table and figure
venv311/bin/python run_c123.py \
    --fetch s3://<GPU volume id>/optimization_model_monocular_3/output_muc/method_comparison output_muc/method_comparison \
    --aws-profile runpod --s3-region EUR-IS-1 --s3-endpoint https://s3api-eur-is-1.runpod.io
```
`run_c123.py` copies each `output_gvhmr/.../<seq>_convex_ext` (the reference) into `output_all/method_comparison/<seq>_all_ext`
and adds the rows of every other `--source` (default: `<seq>_abl_ext`, `<seq>_sens_ext`, then
`output_muc/.../<seq>_muc_ext`) whose pair has the same monocular scores (PA, MPJPE, MBLE, Accel within
`--tol` mm) and frame count; dropped rows are listed in `merge.md`. Then
`output/method_comparison/analysis/scripts/report_all_methods.py` (mono, baselines, MUC, ablations, proposed on the
pairs all of them share: absolute errors, MG/WG10/HR/HBR with cluster-bootstrap CI, head-to-head, per sequence, and
the ablation table and `ablation_forest` figure with PA/MPJPE/MBLE/Accel, the sensitivity table and
`sensitivity_lambda` figure, per-joint PA-MPJPE/MPJPE over the 13 report joints (`joints_<met>_<mask>`: mono and
the compared methods, figure `joints_abs`; `joints_var_<met>_<mask>`: Δ of every ablation/sensitivity variant vs the
proposed method per joint, figure `joints_variants`); tables md/csv/tex, figures png/pdf,
`report_all_methods_<main>.html`) and `c123_all.py` (C1–C3; MUC is an external baseline
there, not an ablation variant). The per-joint numbers come from the `<met>_mono_<joint>` / `<met>_<joint>` columns
every run already writes to `results_w*.csv`, so they need no rerun.
The HTML opens with a summary (`summary_masked`): the proposed method against MUC first, then each baseline, on the
pairs both share (mono / method / proposed: mean PA, MPJPE, Accel and the median over pairs of Accel; ΔPA/ΔMPJPE/ΔAccel
with CI95; % of pairs won / lost by more than 1 mm). Figures are embedded in the page and also saved as png/pdf under `all_methods_<main>/figs`
(`scatter_muc`: per-pair PA, MUC vs proposed).

While a run is going (it does not touch the pipeline), compare the finished pairs of each variant with convex_l2 of
the main stage on the same pairs:
```bash
venv311/bin/python peek_progress.py 001_grappling2            # overall PA/MPJPE/MBLE/Accel, progress, ETA
venv311/bin/python peek_progress.py 001_grappling2 --joints   # + per-joint PA-MPJPE/MPJPE tables
venv311/bin/python peek_progress.py 028_grappling2 025_grappling2 034_grappling2   # several: pooled over their pairs
venv311/bin/python peek_progress.py '03*_grappling2' --joints                     # shell pattern (quote it)
```
With several sequences it prints the progress of each one, then one set of tables over all their finished pairs
(a plain mean over pairs, so a sequence with more pairs weighs more; no CI). Each variant is still compared with
convex_l2 of the same sequence and pair. For CI and figures use `run_c123.py --seq ...` once the stages are done.

**Slow network volume (local staging).** The RunPod volume is MooseFS over FUSE. On a bad day every file operation
waits on the network: the workers sit in `request_wait_answer`, and the pod uses about 1 of its 16 vCPUs. On 2026-12-08
fusion ran at 8 frames/s instead of 57. Each pair opens thousands of small files: the GT is one `.npy` per frame, read
by 8 evaluations, plus the per-frame pose and fusion JSONs. So when `--runs-dir` is a local disk (the default
`/root/runs` on a pod), `run_gvhmr_pipeline.py` copies the sequence's inputs to `<runs-dir>/../stage/<seq>` before
starting the workers. That is pkl, 2D, GT and COLMAP, without videos; about 150 MB for 013. The workers then read
from that copy through `run_method_comparison.py --path-map OLD=NEW`, which applies a path only when the local file
exists, and keep their per-pair scratch folders directly on the local disk with `--runs-root`. Workers also run with
`TQDM_DISABLE=1`, because tqdm flushed the log on the volume at every frame. Only where files are read changes:
a staged and an unstaged run of one 013 pair matched in all 79 columns of all 28 rows, and resuming is unaffected.
`--no-stage` reads from the volume as before. Only one sequence is staged at a time (the container disk is about 5 GB).
With staging, one 001 pair (4 methods) took 17–22 s instead of about 300 s. Worker start-up still reads Python and its
libraries from the volume, which took about 4.5 min per launch. All workers of one `--out` read and write
`run_meta.json` at start-up. That file is now written atomically (temp file + `os.replace`, skipped when unchanged), and
an empty file is read again: with a plain `write_text`, worker 0 once read a truncated file and died (`JSONDecodeError`).
`results_w<k>.csv` is also written through a temp file + `os.replace`. A worker killed while writing (pod stopped, or the
pipeline stopped) therefore leaves the previous complete CSV, never a cut one. Resume is per pair, so killing the
pipeline (SIGTERM, not `-9`) and rerunning the same command only redoes the pairs that were running.

**Full disk / second volume.** A full RunPod network volume shows up as `OSError: [Errno 122] Disk quota exceeded`
(an ordinary disk gives `Errno 28`). Both pipelines (`run_gvhmr_pipeline.py`, `run_muc_compare.py`) now treat it as
"disk full", never as a Drive download error. Before, the word "quota" made the pipeline retry the download every
5 minutes forever, so `--stop-pod` never fired. Pairs that failed because the disk was full do not count as done, so
they run again. Give a second volume with `--backup`:
```bash
nohup /workspace/venv311_gpu/bin/python run_muc_compare.py --segments configs/segments/harmony4d_segments.yml \
    --backup /workspace-4 --seq 001_grappling2 004_grappling2 --stop-pod > logs_muc.out 2>&1 &
```
- **When it switches.** It switches before a sequence when `statvfs` reports less than `--min-free-gb` free on the
  main volume (default 30; `0` = only on an error), or as soon as a disk-full error happens. On a network volume
  `statvfs` may report the free space of the whole cluster rather than your quota, so the error trigger is the one
  to rely on. `--backup-always` switches from the first sequence.
- **Where files go.** A sequence's large directories move to `/workspace-4/OPT/<same path in the repo>`, and the old
  path becomes a symlink to the new place:
  - `inputs/drive/<seq>`: pkl, 2D keypoints, GT, COLMAP;
  - the MUC video folders `.../<seq>/exo/<cam>/images`, even when the rest of the data stays on the main volume;
  - `<seq>_*_ext`: `results_w*.csv` and `w*.log`;
  - `logs_pipeline/<seq>`;
  - `output_muc/predictions/<seq>`.

  Resume, `run_c123.py` and `peek_progress.py` work as before through these links. Log lines that cannot be written
  to a full disk go to `/workspace-4/OPT/logs/`.
- **After a disk-full error.** The sequence that hit it is moved to the backup and run once more (half-downloaded
  gdown `*.part` files are deleted), and every later sequence writes straight to the backup. If the backup is full
  too, or there is no `--backup`, the whole run stops and lists the sequences not run. `--stop-pod` still fires.
- **Other pods.** A pod that does not mount the backup volume sees dangling links. `run_c123.py` says so
  ("volume --backup chưa gắn") instead of silently skipping the sequence.
- **Videos.** MUC deletes its downloaded videos after inference whether inference succeeded or failed, unless
  `--muc-keep-videos`.

Each method and parameter set writes an isolated report `output/brute_force_report_<method>_<hash>.csv` (protocol hash covers method config, occlusion settings, identity mask contents, and scoring protocol — stale caches are never mixed).

---

## Project Structure

```text
compat.py                          GVHMR/WHAM loader, bundle unwrap, SMPL verts, 2D .npz resolver
configs/
  pipeline.yml                     Main config (default: fusion.method=convex_l2, static_orientation=true)
  harmony4d_segments.yml           Combined segments file (sheet GVHMR_All, 30 sequences) for --segments
  harmony4D-train.xlsx             Videos GVHMR ran on (action, cam, original_video), default MUC video table
  *_grappling2.yml                 14 GVHMR_All Harmony4D Drive configs (PKL + keypoints_2d + GT + colmap)
  harmony4d_extrinsics.json        Bundled 0%-GT COLMAP extrinsics (evaluation only)
preprocess_pipeline/               Offset sync, 2D keypoint extraction, intrinsics (calib.txt / K_fullimg)
pose_pipeline/                     Batched SMPL joint & face export
fusion_pipeline/
  convex_l2.py                     Default: weighted Kabsch + O(T) banded D2 + FK + decoupled SO(3) R_cam
  aotr.py, aotr_3d.py              AOTR 2D/3D trust-region + aotr_stability.py
  partwise.py                      Part-wise fusion (+ optional learned linear/MLP weights)
  naive.py, adaptive_naive.py      Baselines & controls
  muc.py                           fusion.method=muc: camera1 from a precomputed MUC pair file
  detector.py                      Self + inter-person SMPL mesh ray-casting visibility
  aotr_benchmark.py                Protocol hashing & execution verification
evaluation_pipeline/               COCO-17 PA-MPJPE, COLMAP seq-MPJPE, MBLE, Accel
run_drive_benchmark.py             Drive staging + multi-worker pair benchmark
run_gvhmr_pipeline.py              One command per GVHMR sequence: data -> mask -> main methods, ablations, sensitivity -> report
                                   (--backup DIR: spill large dirs to DIR/OPT via symlinks when the disk is full;
                                   --disable-depth-flag: every convex_l2 variant with depth_outlier_weight=1.0
                                   -> output_gvhmr/method_comparison_nodepth; --masked-only: no unmasked scoring;
                                   --unmasked-only: no masked scoring, report = summary.md;
                                   inputs staged to the local disk, --no-stage reads the volume)
run_muc_compare.py                 Same, for the MUC baseline (MUC stage on GPU, then the same evaluator) -> output_muc/
muc_baseline/                      MUC stage: jobs.py (venv311: crops, K, videos), infer.py (MUC env, GPU),
                                   shared.py (crop boxes, camera placement, video table), report.py,
                                   setup_workspace.sh (one-time GPU workspace setup)
preprocessing_data/segments.py     Combined segments file (many sequences) -> configs/<seq>.yml, keeps a differing config unless --segments-replace
run_c123.py                        Fetch + merge results of all workspaces into output_all/, then every report
                                   (--disable-depth-flag: the *_nodepth_ext folders + MUC -> output_all/method_comparison_nodepth)
sens_table.py                      <seq>_sens_ext folders -> LaTeX sensitivity table + one zip to download (numpy only)
peek_progress.py                   Read-only look at running sequence(s): each variant vs convex_l2, overall and per joint
output/method_comparison/analysis/scripts/
  c123_all.py, report_c123.py      C1–C3 report (proposed vs naive, adaptive_naive; ablations)
  report_all_methods.py            Every method incl. MUC on common pairs: tables + figures + HTML (incl. per joint)
colab_drive_benchmark.ipynb        1-click Colab GVHMR benchmark → Google Sheets
colab_train_v4.ipynb               Colab trainer for partwise weight_model
build_colab_v4.py                  Rebuilds & syncs runtime snapshots into Colab notebooks
tests/                             Unit & regression test suite
```
