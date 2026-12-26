"""Compare fusion methods on the same camera pairs with the CURRENT scoring.

Mono (WHAM camera1, the `posed_*` columns) comes for free; every listed fusion method
(default: aotr, partwise, naive) runs on the same pose export and frames. Each method is
scored twice with the official evaluator:
  * masked   (primary): evaluation.identity_mask applied INSIDE the evaluator, so the
                        sequence-aligned MPJPE rotation is fitted without swapped frames;
  * unmasked (secondary); skipped with --masked-only (fusion runs once per pair either way, so this
               saves only the second scoring). --unmasked-only is the reverse: only the unmasked scoring.
Only `inputs` and output paths change per pair; everything else comes from --config.

Run (split into workers, resumable). Resuming skips pairs already 'ok' in results_w*.csv, and is
refused if configs/pipeline.yml changed since (config_sha in run_meta.json): then pass --fresh to
rerun everything (old CSVs go to <out>/old/), or --redo-masters camXX to recompute some masters.
  python run_method_comparison.py run --brute configs/brute_force.yml \
      --mask configs/identity_mask_hugging_002.json \
      --split design=aria01:cam02,cam04,cam13,cam19 \
      --split heldout=aria02:cam03,cam05,cam17,cam20 \
      --out output/method_comparison/hugging_002 --worker 0 --n-workers 4

Without --split, every segment x every ordered camera pair is used, with the person taken
from the segment's target_person (or --persons).

Summarize (means, win counts, paired Wilcoxon, bootstrap CI):
  python run_method_comparison.py summarize --out output/method_comparison/hugging_002

GVHMR input (configs/*_grappling2.yml) is detected from the pkl and takes the same arguments.
Prepare it once, then run; results go to output_gvhmr/method_comparison/<sequence>[_ext]:
  python -m preprocessing_data.label_persons configs/013_grappling2.yml --persons 2 \\
      --data-dir inputs/drive_gvhmr
  python build_identity_mask.py configs/013_grappling2.yml configs/identity_mask_013_grappling2.json
  EXT=1 python run_method_comparison.py run --brute configs/013_grappling2.yml \\
      --mask configs/identity_mask_013_grappling2.json --methods aotr naive adaptive_naive

A method may carry parameter overrides for fusion.<method>, which is how a grid is run
on a train split (each variant is its own row label and its own protocol hash):
  --methods aotr adaptive_naive adaptive_naive@confidence_power=2,jitter_scale=0.5

Method muc (MUC, AAAI'25) is precomputed on a GPU by the MUC stage and only read here:
  EXT=1 python run_method_comparison.py run --brute configs/013_grappling2.yml --methods muc \\
      --muc-pred output_muc/predictions --mask configs/identity_mask_013_grappling2.json
(run_muc_compare.py does the MUC stage and this step in one command.)

Kineo baseline (docs/kineo_baseline.md): add kineo to --methods and --kineo-repo <kineo-BK folder>; Kineo then runs
once per ordered pair, in its own environment, and its files are kept in --kineo-pred. Without --kineo-repo the files
must already be there. Needs association.method: track_assoc.

Cameras and GT are read from pkl_local / video_local / ground_truth_dir_local when those
exist on disk (current brute configs keep Drive file IDs in pkl / video / ground_truth_dir);
nothing is downloaded. --segments restricts a brute config with one segment per person.

Slow network volume: --path-map OLD=NEW reads every brute-config path under OLD from NEW instead (a local copy of the
sequence's inputs: pkl, 2D, GT, COLMAP), and --runs-root DIR puts the per-pair scratch folders in DIR instead of
<out>/runs. Only where files are read and written changes, never their content, so results are identical and
resuming is unaffected (run_gvhmr_pipeline.py stages a sequence to the pod's local disk and passes both).
"""
import argparse
import copy
import itertools
import json
import os
import re
import shutil
import subprocess
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent
METRICS = ("pa", "mpjpe", "mble", "accel")
# Per-joint columns <metric>_mono_<joint>, <metric>_<joint> (mm) in results_w*.csv.
REPORT_JOINTS = ("neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                 "left_wrist", "right_wrist", "left_hip", "right_hip",
                 "left_knee", "right_knee", "left_ankle", "right_ankle")
# Frame accounting per pair from the evaluator's coverage.json (see evaluation_pipeline._write_coverage).
COVERAGE_COLS = ("gt_frames", "master_track_frames", "slave_track_frames",
                 "paired_frames", "mask_excluded", "evaluated")


# ----------------------------------------------------------------------------- units
def parse_split(text):
    """'heldout=aria02:cam03,cam05' -> ('heldout', 'aria02', ['cam03', 'cam05'])."""
    name, rest = text.split("=", 1)
    person, cams = rest.split(":", 1)
    return name.strip(), person.strip().lower(), [c.strip() for c in cams.split(",") if c.strip()]


def parse_method(spec):
    """'adaptive_naive@confidence_power=2,jitter_scale=0.5' -> ('adaptive_naive', {...})."""
    base, _, rest = spec.partition("@")
    overrides = {}
    for item in filter(None, (x.strip() for x in rest.split(","))):
        key, sep, value = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"bad method override {item!r} in {spec!r}; use key=value")
        overrides[key.strip()] = yaml.safe_load(value.strip())
    return base.strip().lower(), overrides


def _local_or(entry, key):
    """entry[key + '_local'] when that path exists, else entry[key]."""
    local = entry.get(f"{key}_local")
    if local and Path(str(local)).expanduser().exists():
        return str(Path(str(local)).expanduser())
    return entry.get(key)


def _local_video(entry):
    """Existing local video file or None. Videos are optional: they are never downloaded and
    a missing/commented video only means the frame size falls back (calib.resolve_intrinsics)."""
    for key in ("video_local", "video"):
        value = entry.get(key)
        if value and Path(str(value)).expanduser().is_file():
            return str(Path(str(value)).expanduser())
    return None


def remap_paths(obj, maps):
    """--path-map: every string equal to OLD or under OLD/ becomes NEW + the rest (first matching pair wins), but only
    when that NEW path exists: a file left out of the local copy (e.g. a video) is still read where it was, so the
    inputs a pair sees never change. Dicts and lists are walked; other strings (Drive IDs, names) are left alone."""
    if isinstance(obj, dict):
        return {k: remap_paths(v, maps) for k, v in obj.items()}
    if isinstance(obj, list):
        return [remap_paths(v, maps) for v in obj]
    if isinstance(obj, str):
        for old, new in maps:
            if obj == old or obj.startswith(old + "/"):
                cand = new + obj[len(old):]
                return cand if Path(cand).exists() else obj
    return obj


def parse_path_maps(items):
    maps = []
    for item in items or []:
        old, sep, new = item.partition("=")
        old, new = old.rstrip("/"), new.rstrip("/")
        if not (sep and old and new):
            raise SystemExit(f"--path-map {item!r}: use OLD=NEW")
        if not Path(new).is_dir():
            raise SystemExit(f"--path-map {item!r}: {new} is not a folder")
        maps.append((old, new))
    return maps


# Every worker of one --out reads and then writes <out>/run_meta.json at start-up. A plain write_text truncates first, so
# on a slow network volume another worker could read an empty file and die (JSONDecodeError, RunPod 2026-12-08).
def read_run_meta(path, tries=20, wait=0.5):
    """run_meta.json as a dict; an empty / half-written file (a writer without write_run_meta) is read again."""
    for i in range(tries):
        try:
            return json.loads(Path(path).read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            if i == tries - 1:
                raise SystemExit(f"{path} is not valid JSON after {tries} reads: delete it (workers rewrite it) "
                                 "and rerun")
            time.sleep(wait)


def write_run_meta(path, meta, worker):
    """Write meta atomically (per-worker temp file + os.replace): readers see the old or the new file, never a
    truncated one. Unchanged content is not rewritten (all workers of one run write the same meta)."""
    import os
    path, text = Path(path), json.dumps(meta, indent=1)
    try:
        if path.read_text(encoding="utf-8") == text:
            return
    except OSError:
        pass
    tmp = path.with_name(f"{path.name}.w{worker}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def save_rows(rows, out_csv):
    """results_w<k>.csv through a temp file + os.replace. A worker killed while writing (pod stopped, pipeline
    stopped) leaves the previous complete CSV, never a cut one: a cut CSV would lose that worker's rows on resume, or
    keep a pair as done with some of its method rows missing."""
    import os
    out_csv = Path(out_csv)
    tmp = out_csv.with_name(out_csv.name + ".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out_csv)


def score_masks(mask, masked_only=False, unmasked_only=False):
    """[(tag, identity mask)] of the scorings of one pair: masked when a mask is given (primary) unless
    --unmasked-only, then unmasked unless --masked-only. Fusion runs once per pair; each entry is one evaluator run
    and one row per method."""
    return (([("masked", mask)] if mask is not None and not unmasked_only else [])
            + ([] if masked_only else [("unmasked", None)]))


def mask_mode(masked_only=False, unmasked_only=False):
    """'masked' / 'unmasked' / 'both': which scorings a run writes (run_meta.json / pipeline.json keys)."""
    return "masked" if masked_only else "unmasked" if unmasked_only else "both"


MASK_MODE_TEXT = {"masked": "scored masked only", "unmasked": "scored unmasked only",
                  "both": "scored masked and unmasked"}


def check_mask_mode(prev_meta, masked_only, out_dir, unmasked_only=False):
    """Refuse to resume a folder scored with another --masked-only / --unmasked-only choice: some pairs would have
    rows of a scoring that others lack. Folders from before the options scored both (keys absent = False)."""
    prev = mask_mode(bool(prev_meta.get("masked_only", False)), bool(prev_meta.get("unmasked_only", False)))
    now = mask_mode(bool(masked_only), bool(unmasked_only))
    if prev != now:
        flag = {"masked": "has --masked-only", "unmasked": "has --unmasked-only", "both": "scores masked and unmasked"}
        raise SystemExit(f"{out_dir} holds results {MASK_MODE_TEXT[prev]}, this run {flag[now]}: resuming would "
                         "give rows of one scoring for only some pairs. Use the same choice, --fresh, or another --out.")


def build_units(brute_cfg, splits=None, persons=None, segments=None):
    units = []
    for seg in brute_cfg["segments"]:
        if segments and seg["name"] not in segments:
            continue
        gt_dir = _local_or(seg, "ground_truth_dir")
        cams = {c["id"]: c for c in seg["cameras"]}
        if splits:
            plan = [(name, person, ids) for name, person, ids in splits]
        else:
            seg_persons = persons or [seg.get("target_person", "aria01")]
            plan = [("all", p, sorted(cams)) for p in seg_persons]
        for split, person, ids in plan:
            missing = [c for c in ids if c not in cams]
            if missing:
                raise ValueError(f"split {split}: cameras {missing} not in segment {seg['name']}")
            for a, b in itertools.permutations(ids, 2):
                units.append({"segment": seg["name"], "sequence": sequence_name(gt_dir),
                              "split": split, "person": person,
                              "gt_dir": gt_dir, "A": cams[a], "B": cams[b]})
    if segments and not units:
        raise ValueError(f"no units: segments {segments} not in the brute config")
    return units


def sequence_name(gt_dir):
    """input/043_Grappling2/processed_data/poses3d -> 043_Grappling2 (segments may be per person)."""
    parts = Path(gt_dir).parts
    return parts[parts.index("processed_data") - 1] if "processed_data" in parts[1:] else Path(gt_dir).name


def unit_key(u):
    return (u["segment"], u["split"], u["person"], u["A"]["id"], u["B"]["id"])


# ----------------------------------------------------------------------------- GVHMR input
GVHMR_OUT_ROOT = ROOT / "output_gvhmr" / "method_comparison"  # never mixed with WHAM's output/


def detect_input_model(units):
    """'gvhmr' or 'wham', from the first camera's pkl (a GVHMR config also declares keypoints_2d)."""
    from compat import is_gvhmr_payload, load_joblib_compat

    camera = units[0]["A"]
    pkl = _local_or(camera, "pkl")
    if not (pkl and Path(str(pkl)).is_file()):
        return "gvhmr" if camera.get("keypoints_2d") else "wham"
    raw = load_joblib_compat(pkl)
    entries = [raw, *(raw.values() if isinstance(raw, dict) else [])]
    return "gvhmr" if any(is_gvhmr_payload(e) for e in entries) else "wham"


def resolve_out_dir(out, input_model, units, ext):
    if input_model != "gvhmr":
        if not out:
            raise SystemExit("--out is required")
        return Path(out)
    if not out:
        sequences = sorted({u["sequence"] for u in units})
        if len(sequences) != 1:
            raise SystemExit(f"--out is required for several sequences: {sequences}")
        return GVHMR_OUT_ROOT / (sequences[0] + ("_ext" if ext else ""))
    resolved = Path(out).resolve()
    if resolved == ROOT / "output" or ROOT / "output" in resolved.parents:
        raise SystemExit(f"GVHMR results must not go under output/ (WHAM results): use "
                         f"--out output_gvhmr/method_comparison/<name>, or omit --out")
    return Path(out)


def check_gvhmr_inputs(units, ext, allow_gvhmr_k=False):
    """Stop before any fusion when an input is missing in a way that would NOT fail the pair
    (AOTR silently drops to its 3D surrogate; EXT=1 silently skips a missing scale.npy), or
    when the K shipped with GVHMR is not the size-based estimate (it may be real calibration,
    which fusion must not use)."""
    from compat import load_joblib_compat, parse_person_mapping, resolve_person_payload
    from evaluation_pipeline.extrinsics import find_colmap_workplace
    from preprocess_pipeline.calib import resolve_intrinsics

    cameras = {}
    for u in units:
        for side in ("A", "B"):
            cameras.setdefault((u["segment"], u[side]["id"]), (u, u[side]))
    problems, checked_k = [], set()
    for (segment, cam_id), (u, entry) in cameras.items():
        where = f"{segment}/{cam_id}"
        pkl = _local_or(entry, "pkl")
        if not (pkl and Path(str(pkl)).is_file()):
            problems.append(f"{where}: pkl is not on this machine")
            continue
        pkl = Path(str(pkl))
        mapping = parse_person_mapping(pkl)
        has_mapping_file = (pkl.parent / f"{pkl.stem}_person_mapping.txt").is_file() or any(
            pkl.parent.glob("*person_mapping.txt")
        )
        if not mapping and not has_mapping_file:
            problems.append(f"{where}: no person mapping next to {pkl.name}")
        for pid in (entry.get("keypoints_2d") or {}):
            if pid in mapping and not (pkl.parent / f"keypoints_2d_{pid}.npz").is_file():
                problems.append(f"{where}: keypoints_2d_{pid}.npz missing next to the pkl")
        if str(pkl) not in checked_k:
            checked_k.add(str(pkl))
            person = resolve_person_payload(load_joblib_compat(pkl), pkl_path=pkl, target_person=u["person"])
            K = (person or {}).get("intrinsics")
            video = _local_video(entry)
            estimate, source = resolve_intrinsics(video, pkl, entry.get("image_size"))
            if K is not None and source != "calib.txt" and not allow_gvhmr_k \
                    and not np.allclose(np.asarray(K, float), np.asarray(estimate, float), rtol=0, atol=1.0):
                problems.append(f"{where}: GVHMR K (f={K[0][0]:.1f}, c=({K[0][2]:.1f},{K[1][2]:.1f})) differs from "
                                f"the size-based estimate (f={estimate[0][0]:.1f}); it may be real calibration "
                                "(--allow-gvhmr-k only if you know it is not)")
        if ext and not entry.get("extrinsic"):
            try:
                wp = find_colmap_workplace(u["gt_dir"], str(pkl))
                if not (wp / "scale.npy").is_file():
                    problems.append(f"{where}: EXT=1 but {wp / 'scale.npy'} is missing")
            except FileNotFoundError:
                problems.append(f"{where}: EXT=1 but no colmap/workplace/images.txt was found")
    if problems:
        shown = "\n  ".join(problems[:15]) + (f"\n  ... {len(problems) - 15} more" if len(problems) > 15 else "")
        raise SystemExit(f"GVHMR inputs are not ready ({len(problems)} problem(s)):\n  {shown}\n"
                         "Prepare them with: python -m preprocessing_data.label_persons <config.yml> "
                         "--persons 2 --data-dir inputs/drive_gvhmr")


# ----------------------------------------------------------------------------- scoring
def _numeric(d):
    d = d[pd.to_numeric(d.Frame, errors="coerce").notna()].copy()
    d["Frame"] = d.Frame.astype(int)
    return d


def score_eval_dir(eval_dir):
    """Means over the evaluator's per-frame rows: {metric: (mono, fused)} plus frame count."""
    e = Path(eval_dir)
    out = {}
    for met, key in (("PA-MPJPE", "pa"), ("MPJPE", "mpjpe")):
        d = _numeric(pd.read_csv(e / f"{met}_cam1.csv", na_values="N/A"))
        out[key] = (d.posed_priority1_mm.mean(), d.fused_priority1_mm.mean())
        out["frames"] = len(d)
        # Per-joint means over the same frames (neck = report-only mid-shoulder point).
        for j in REPORT_JOINTS:
            if f"posed_{j}_mm" in d and f"fused_{j}_mm" in d:
                out[f"{key}_{j}"] = (d[f"posed_{j}_mm"].mean(), d[f"fused_{j}_mm"].mean())
    cov = e / "coverage.json"   # frame accounting written by the evaluator (report-only)
    if cov.exists():
        c = json.loads(cov.read_text(encoding="utf-8"))
        for k in COVERAGE_COLS:
            out[k] = c.get(k)
    for fname, col, key in (("MBLE_cam1.csv", "Frame_MBLE_mm", "mble"),
                            ("Accel_cam1.csv", "Frame_Accel_Error_mm_frame2", "accel")):
        d = _numeric(pd.read_csv(e / fname))
        per = {m: d[d.Module == m].groupby("Frame")[col].first().mean() for m in ("posed", "fused")}
        out[key] = (per["posed"], per["fused"])
    return out


# ----------------------------------------------------------------------------- MUC (precomputed)
def muc_method_cfg(base, pred_dir, u, sa=None):
    """fusion.muc for one unit: its pair file + the model tag stored in it (protocol identity).
    sa: the unit's SlaveAssignment under association.method=track_assoc; the file must be made from these tracks."""
    from muc_baseline.shared import npz_meta, pair_npz
    path = pair_npz(pred_dir, u["sequence"], u["person"], u["A"]["id"], u["B"]["id"],
                    "oracle" if sa is None else "track_assoc")
    meta = npz_meta(path) or {}
    cfg = {**base, "model": meta.get("model"), "revision": meta.get("revision"), "pred_path": str(path),
           "expect_person": u["person"], "expect_master": u["A"]["id"], "expect_slave": u["B"]["id"]}
    if sa is not None:
        cfg["expect_slave_tracks"] = "+".join(sorted(sa.slave_tracks))
    return cfg


def check_muc_predictions(a, methods, units, association="oracle"):
    """Stop before any fusion when the MUC stage has not produced this worker's pair files. Pairs the MUC
    stage skipped on purpose (person absent from a camera: job.json 'skipped_pairs') still run and fail at
    pose export like every other method."""
    from muc_baseline.shared import job_json, pair_npz
    if not a.muc_pred:
        raise SystemExit("method muc needs --muc-pred <folder of MUC pair files> (made by the MUC stage: "
                         "run_muc_compare.py or muc_baseline/infer.py)")
    skipped, jobs = set(), {}
    for seq in sorted({u["sequence"] for u in units}):
        jp = job_json(a.muc_pred, seq, association)
        if jp.is_file():
            jobs[seq] = json.loads(jp.read_text(encoding="utf-8"))
            skipped |= {(seq, s["person"], s["master"], s["slave"]) for s in jobs[seq].get("skipped_pairs", [])}
    missing = [u for u in units
               if not pair_npz(a.muc_pred, u["sequence"], u["person"], u["A"]["id"], u["B"]["id"],
                               association).is_file()
               and (u["sequence"], u["person"], u["A"]["id"], u["B"]["id"]) not in skipped]
    if missing:
        ex = ", ".join(f"{u['sequence']}/{u['person']}/{u['A']['id']}_{u['B']['id']}" for u in missing[:5])
        raise SystemExit(f"--muc-pred {a.muc_pred}: {len(missing)} of {len(units)} pairs have no MUC file for "
                         f"association.method={association} "
                         f"(e.g. {ex}). Run the MUC stage first (run_muc_compare.py).")
    return jobs


# ----------------------------------------------------------------------------- run
def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def config_fingerprint(base_cfg):
    """Fingerprint of the whole pipeline config. association.method=oracle (the default) is left out, so results made
    before the key existed resume."""
    import hashlib
    from track_association import association_cfg
    oracle = association_cfg(base_cfg)["method"] == "oracle"
    sha_cfg = {k: v for k, v in base_cfg.items() if k != "association"} if oracle else base_cfg
    return hashlib.sha1(json.dumps(sha_cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


def cmd_run(a):
    a.masked_only = bool(getattr(a, "masked_only", False))
    a.unmasked_only = bool(getattr(a, "unmasked_only", False))
    if a.masked_only and a.unmasked_only:
        raise SystemExit("--masked-only and --unmasked-only exclude each other (default: both scorings)")
    if a.masked_only and not a.mask:
        raise SystemExit("--masked-only needs --mask: without a mask there is no masked scoring")
    import sys
    sys.path.insert(0, str(ROOT))
    from config_loader import load_config, absolutize_config_paths
    from pipeline import check_cameras_synchronized
    from preprocess_pipeline.executor import run_preprocess
    from pose_pipeline.executor import run_pose_export
    from fusion_pipeline.executor import SEQUENCE_FUSION_METHODS, run_fusion
    from fusion_pipeline.aotr_benchmark import evaluation_protocol, verify_aotr_execution
    from evaluation_pipeline.executor import run_evaluation

    brute = yaml.safe_load(Path(a.brute).read_text(encoding="utf-8"))
    path_maps = parse_path_maps(a.path_map)
    if path_maps:
        brute = remap_paths(brute, path_maps)
    splits = [parse_split(s) for s in a.split] if a.split else None
    units = build_units(brute, splits, a.persons, a.segments)
    methods = [(spec, *parse_method(spec)) for spec in a.methods]
    mine = units[a.worker::a.n_workers]
    from evaluation_pipeline.extrinsics import ext_enabled
    ext = ext_enabled()
    input_model = detect_input_model(units)
    out_dir = resolve_out_dir(a.out, input_model, units, ext)
    if input_model == "gvhmr":
        check_gvhmr_inputs(units, ext, a.allow_gvhmr_k)
        print(f"[compare w{a.worker}] GVHMR input, EXT={int(ext)}, results in {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"results_w{a.worker}.csv"
    if a.fresh and out_csv.exists():  # start over, but never delete: move the old CSV aside
        backup = out_dir / "old" / f"results_w{a.worker}.{time.strftime('%Y%m%d-%H%M%S')}.csv"
        backup.parent.mkdir(parents=True, exist_ok=True)
        out_csv.rename(backup)
        print(f"[compare w{a.worker}] --fresh: old results moved to {backup}")
    rows = pd.read_csv(out_csv).to_dict("records") if out_csv.exists() else []
    if a.redo_masters:  # e.g. after fixing one camera's extrinsic: recompute only its master pairs
        n0 = len(rows)
        rows = [r for r in rows if r["master"] not in set(a.redo_masters)]
        print(f"[compare w{a.worker}] --redo-masters {a.redo_masters}: {n0 - len(rows)} rows dropped")
    done = {(r["segment"], r["split"], r["person"], r["master"], r["slave"]) for r in rows
            if str(r.get("status", "")).startswith(("ok", "skip"))}
    rows = [r for r in rows if (r["segment"], r["split"], r["person"], r["master"], r["slave"]) in done]
    base_cfg = load_config(Path(a.config))
    from track_association import association_cfg
    assoc = association_cfg(base_cfg)
    # Resuming with different parameters would silently mix two parameter sets in one table (this happened once), so it
    # is refused unless --fresh / new --out.
    config_sha = config_fingerprint(base_cfg)
    missing = [p for p in (a.mask or []) if not Path(p).is_file()]
    if missing:  # fail before hours of fusion: --mask takes several values and swallows stray words
        raise SystemExit(f"--mask file(s) not found: {missing}. Note --mask takes several values, so a "
                         "word after it (e.g. 'summarize') is read as a mask path.")
    mask = {"path": a.mask, "margin_mm": a.mask_margin} if a.mask else None
    commit = _git_commit()
    meta_path = out_dir / "run_meta.json"
    if rows and any(m[1] == "muc" for m in methods):
        from muc_baseline.shared import stale_results
        stale = stale_results(out_dir)
        if stale:
            raise SystemExit(stale + " (or pass --fresh)")
    if rows and meta_path.exists():
        prev = read_run_meta(meta_path)
        prev_ext = bool(prev.get("ext", False))
        if prev_ext != ext:
            raise SystemExit(f"{out_dir} holds results with EXT={int(prev_ext)}, this run has EXT={int(ext)}: "
                             "use another --out so the two scorings are not mixed")
        prev_sha = prev.get("config_sha")
        if prev_sha is None:
            print(f"[compare w{a.worker}] WARNING: {out_dir} predates config fingerprints; resuming cannot "
                  f"check that {a.config} is unchanged. Use --fresh to rerun everything with the current config.")
        elif prev_sha != config_sha:
            raise SystemExit(f"{out_dir} was run with a different {a.config} (config_sha {prev_sha} != {config_sha}). "
                             "Resuming would mix two parameter sets in one table: pass --fresh to rerun all "
                             "pairs (old CSVs are moved to <out>/old/), or use another --out.")
        check_mask_mode(prev, a.masked_only, out_dir, a.unmasked_only)
    muc_job = check_muc_predictions(a, methods, mine, assoc["method"]) if any(m[1] == "muc" for m in methods) else None
    kineo = {spec: overrides for spec, base, overrides in methods if base == "kineo"}
    if kineo:
        import kineo_baseline
        if assoc["method"] != "track_assoc":
            raise SystemExit(kineo_baseline.NEEDS_TRACK_ASSOC)
        # Resuming skips finished units whatever --methods is: kineo would silently be missing from the results.
        have = {(r["segment"], r["split"], r["person"], r["master"], r["slave"], r.get("method")) for r in rows
                if str(r["status"]).startswith("ok")}
        lacking = {k[:-1] for k in have if any((*k[:-1], spec) not in have for spec in kineo)}
        if lacking:
            raise SystemExit(f"{out_dir} already holds {len(lacking)} finished unit(s) without {sorted(kineo)}, and "
                             "finished units are not run again: pass --fresh to rerun every method (the old CSV is "
                             "moved to <out>/old/), or use another --out.")
        base_kineo = base_cfg["fusion"].get("kineo") or {}
        kineo_baseline.prepare_predictions(
            a.kineo_pred, a.kineo_repo, [u for u in mine if unit_key(u) not in done],
            [kineo_baseline.settings_of({**base_kineo, **o}) for o in kineo.values()],
            assoc["store_dir"], lambda entry: _local_or(entry, "pkl"), may_fail=a.kineo_may_fail)
    meta = {"commit": commit, "ext": ext, "input_model": input_model, "config": a.config, "config_sha": config_sha,
            "brute": a.brute, "mask": a.mask,
            "mask_margin_mm": a.mask_margin, "masked_only": a.masked_only, "unmasked_only": a.unmasked_only,
            "splits": a.split, "methods": a.methods,
            "use_pair_modes": a.use_pair_modes, "units_total": len(units)}
    if assoc["method"] != "oracle":
        meta["association"] = assoc
    if path_maps or a.runs_root:   # where inputs / scratch were read from: never changes the numbers
        meta["path_map"], meta["runs_root"] = [f"{o}={n}" for o, n in path_maps], a.runs_root
    if muc_job is not None:
        from muc_baseline.shared import PAIR_REVISION
        meta["muc_pred"], meta["muc_revision"] = str(a.muc_pred), PAIR_REVISION
    if kineo:
        meta["kineo_pred"] = str(a.kineo_pred)
    write_run_meta(meta_path, meta, a.worker)
    print(f"[compare w{a.worker}] {len(mine)} of {len(units)} units, methods={a.methods}, commit={commit}"
          + (f", association={assoc['method']}" if assoc["method"] != "oracle" else ""))

    import contextlib
    from compat import person_mapping_override
    from track_association import assign_slave, unit_fields
    assoc_cache, assoc_counts = {}, {"units": 0, "unmatched_tracks": 0, "no_slave_track": 0}
    for u in mine:
        if unit_key(u) in done:
            continue
        t0 = time.time()
        A, B = u["A"], u["B"]
        work = (Path(a.runs_root) if a.runs_root else out_dir / "runs") / "_".join(unit_key(u))
        cfg = copy.deepcopy(base_cfg)
        cfg["inputs"].update({"cam1_pkl": _local_or(A, "pkl"), "camera1_video": _local_video(A),
                              "cam2_pkl": _local_or(B, "pkl"), "camera2_video": _local_video(B),
                              "ground_truth_dir": u["gt_dir"], "target_person": u["person"]})
        cfg["inputs"].pop("person_heights", None)
        if input_model == "gvhmr":  # frame size of the K estimate (no video is needed)
            for cam, entry in (("camera1", A), ("camera2", B)):
                cfg["inputs"].pop(f"{cam}_image_size", None)
                if entry.get("image_size"):
                    cfg["inputs"][f"{cam}_image_size"] = entry["image_size"]
        for cam, entry in (("camera1", A), ("camera2", B)):  # YAML extrinsic (used only under EXT=1)
            cfg["inputs"].pop(f"{cam}_extrinsic", None)
            if entry.get("extrinsic"):
                cfg["inputs"][f"{cam}_extrinsic"] = entry["extrinsic"]
        cfg["runtime"].update({"clean_output": True, "stage": "visualization"})
        cfg["visualization"]["enabled"] = False
        if a.use_pair_modes:  # reproduce brute_force_runner (hand-picked Hugging pairs)
            from brute_force_runner import _resolve_pair_mode
            cfg["fusion"]["pair_mode"] = _resolve_pair_mode(cfg["fusion"]["master_protection"], A["id"], B["id"])
        else:
            cfg["fusion"]["master_protection"]["pair_modes"] = {}
            cfg["fusion"]["pair_mode"] = "aggressive"
        for k in ("preprocess_output_dir", "pose_output_dir"):
            cfg["paths"][k] = str(work / k)
        cfg = absolutize_config_paths(cfg, ROOT)
        rec_base = {"segment": u["segment"], "sequence": u["sequence"], "split": u["split"], "person": u["person"],
                    "master": A["id"], "slave": B["id"], "commit": commit, "config_sha": config_sha, "ext": ext}
        # association.method=track_assoc: the Slave's tracks of the person are track-assoc's matches of the
        # Master's tracks (its mapping file is not read). Outside the try: a stale association file
        # (StaleAssociationError, GVHMR run again) stops the run instead of becoming an error row.
        sa = None
        if assoc["method"] == "track_assoc":
            sa = assign_slave(cfg["inputs"]["cam1_pkl"], A["id"], cfg["inputs"]["cam2_pkl"], B["id"], u["person"],
                              assoc["store_dir"], cache=assoc_cache)
            rec_base.update(unit_fields(sa))
            assoc_counts["units"] += 1
            assoc_counts["unmatched_tracks"] += len(sa.unmatched)
            assoc_counts["no_slave_track"] += bool(sa.master_tracks) and not sa.slave_tracks
        new_rows, lost, failure = [], [], ""
        unit_ctx = contextlib.ExitStack()
        if sa is not None:
            unit_ctx.enter_context(person_mapping_override({cfg["inputs"]["cam2_pkl"]: sa.mapping}))
        try:
            synced, reason = check_cameras_synchronized(cfg)
            if not synced:
                rows.append({**rec_base, "status": f"skip: {reason}"})
                save_rows(rows, out_csv)
                continue
            run_preprocess(cfg, extract_frames=False)
            run_pose_export(cfg)
            # ponytail: reuse loaded pose/fused JSONs across methods & masks within this pair (zero cross-pair state)
            pair_json_cache = {}
            for method, base_method, overrides in methods:
                vc = copy.deepcopy(cfg)
                vc["fusion"]["method"] = base_method
                if overrides:
                    vc["fusion"].setdefault(base_method, {}).update(overrides)
                if base_method == "muc":
                    vc["fusion"]["muc"] = muc_method_cfg(vc["fusion"].get("muc", {}), a.muc_pred, u, sa)
                if base_method == "kineo":
                    vc["fusion"]["kineo"] = kineo_baseline.method_cfg(
                        vc["fusion"].get("kineo"), a.kineo_pred, u, cfg["inputs"]["cam1_pkl"],
                        cfg["inputs"]["cam2_pkl"], sa)
                method_dir = work / re.sub(r"[^A-Za-z0-9_.-]+", "_", method)
                vc["paths"]["fused_output_dir"] = str(method_dir / "fused")
                try:
                    run_fusion(vc, in_memory_fused=pair_json_cache if base_method in SEQUENCE_FUSION_METHODS else None)
                    verify_aotr_execution(vc)
                    tags = score_masks(mask, a.masked_only, a.unmasked_only)
                except Exception as exc:
                    if not (a.kineo_may_fail and base_method == "kineo"):
                        raise
                    lost.append({**rec_base, "method": method, "status": f"error: {type(exc).__name__}: {exc}"[:300]})
                    tags = []
                for tag, m in tags:
                    ec = copy.deepcopy(vc)
                    ec["evaluation"]["identity_mask"] = copy.deepcopy(m)
                    if sa is not None and m:   # Slave side masked on the matched track, not on its mapping
                        ec["evaluation"]["identity_mask"]["camera2_tracks"] = list(sa.slave_tracks)
                    ec["evaluation"]["cameras"] = ["camera1"]
                    ec["paths"]["evaluation_output_dir"] = str(method_dir / f"eval_{tag}")
                    run_evaluation(ec, json_cache=pair_json_cache)
                    s = score_eval_dir(ec["paths"]["evaluation_output_dir"])
                    rec = {**rec_base, "method": method, "mask": tag, "frames": s["frames"],
                           "protocol": evaluation_protocol(vc)}
                    for k in COVERAGE_COLS:
                        if k in s:
                            rec[k] = s[k]
                    for k in METRICS:
                        rec[f"{k}_mono"], rec[k] = s[k]
                    for k in ("pa", "mpjpe"):
                        for j in REPORT_JOINTS:
                            if f"{k}_{j}" in s:
                                rec[f"{k}_mono_{j}"], rec[f"{k}_{j}"] = s[f"{k}_{j}"]
                    new_rows.append(rec)
                    if a.keep_per_frame:
                        keep = out_dir / "per_frame" / f"{'_'.join(unit_key(u))}_{method_dir.name}_{tag}"
                        keep.mkdir(parents=True, exist_ok=True)
                        for f in Path(ec["paths"]["evaluation_output_dir"]).glob("*_cam1.csv"):
                            shutil.copy(f, keep / f.name)
                shutil.rmtree(method_dir, ignore_errors=True)
                md_prefix = str(method_dir) + os.sep
                for ck in [k for k in pair_json_cache if k.startswith(md_prefix)]:
                    del pair_json_cache[ck]
            secs = round(time.time() - t0, 1)
            for r in new_rows:
                r.update({"status": "ok", "seconds": secs})
            rows.extend(new_rows + lost)
        except Exception as exc:  # record and continue with the next pair
            failure = f"error: {type(exc).__name__}: {exc}"[:300]
            rows.append({**rec_base, "status": failure})
            with (out_dir / "errors.log").open("a", encoding="utf-8") as f:
                f.write(f"{rec_base}\n{traceback.format_exc()}\n")
        finally:
            unit_ctx.close()
            shutil.rmtree(work, ignore_errors=True)
        save_rows(rows, out_csv)
        brief = " ".join(f"{r['method']} {r['pa']:.1f}" for r in new_rows if r["mask"] == new_rows[0]["mask"]) \
            if new_rows else rows[-1].get("status")
        mono = f"mono {new_rows[0]['pa_mono']:.1f} " if new_rows else ""
        if failure and new_rows:   # some methods were scored before the failure, but none of them is kept
            brief += f" -> UNIT NOT KEPT, {failure}"
        if lost and not failure:
            brief += " | " + "; ".join(f"{r['method']}: {r['status']}" for r in lost)
        print(f"[compare w{a.worker}] {u['split']} {u['person']} {A['id']}->{B['id']}: PA {mono}{brief} "
              f"({round(time.time() - t0, 1)}s)", flush=True)
    if assoc["method"] == "track_assoc":
        print(f"[compare w{a.worker}] track_assoc: {assoc_counts['units']} unit(s) run here, "
              f"{assoc_counts['unmatched_tracks']} Master track(s) of the person with no Slave match, "
              f"{assoc_counts['no_slave_track']} unit(s) whose Master has the person but the Slave got no track "
              "(handled as a person absent from the Slave)", flush=True)


# ----------------------------------------------------------------------------- summarize
def _bootstrap_ci(diff, n=10000, seed=0):
    diff = np.asarray(diff, float)
    if len(diff) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, len(diff), size=(n, len(diff)))].mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


def _wilcoxon_p(diff):
    from scipy.stats import wilcoxon
    diff = np.asarray(diff, float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 5 or np.allclose(diff, 0):
        return np.nan
    return float(wilcoxon(diff).pvalue)


def _macro_lines(g, methods, refs):
    """
    Sequence-level statistical analysis.

    Each sequence is one statistical observation:
      - Macro mean: equal weight for each sequence.
      - Bootstrap CI: resampling sequences.
      - Wilcoxon: paired test over sequence-level differences.
      - Holm: multiple-comparison correction across methods
              within each reference and primary metric (PA).
      - Wins: number of sequences improved.
    """
    metrics = list(METRICS)
    mono_cols = [f"{k}_mono" for k in metrics]

    per = (
        g.groupby(["sequence", "method"])[metrics + mono_cols]
         .mean()
    )

    # Only retain sequences available for every compared method.
    available = [
        set(per.xs(m, level="method").index)
        for m in methods
    ]
    common = sorted(set.intersection(*available))

    if len(common) == 0:
        return [
            "\nMacro analysis skipped: no common sequences across methods.\n"
        ]

    per = per.loc[
        per.index.get_level_values("sequence").isin(common)
    ]

    # Mono is identical across methods because all methods use
    # the same pose export. Use the first method's mono measurements.
    mono = per.xs(methods[0], level="method").loc[common]

    method_data = {
        m: per.xs(m, level="method").loc[common]
        for m in methods
    }

    out = [
        f"\n## Sequence-level analysis "
        f"(n={len(common)} sequences)\n",
        "Each sequence contributes equally, regardless of its "
        "number of frames or camera pairs.\n",
        "| Method | PA-MPJPE | MPJPE | MBLE | Accel |",
        "|---|---:|---:|---:|---:|",
    ]

    out.append(
        "| mono | "
        + " | ".join(f"{mono[k].mean():.2f}" for k in metrics)
        + " |"
    )

    for m in methods:
        pm = method_data[m]
        out.append(
            f"| {m} | "
            + " | ".join(f"{pm[k].mean():.2f}" for k in metrics)
            + " |"
        )

    out += [
        "\n### Paired sequence-level comparisons",
        "",
        "Difference = method - reference; negative is better.",
        "Bootstrap CI: 95%, resampling sequences (10,000 iterations).",
        "Wilcoxon: paired signed-rank test on sequence-level PA differences.",
        "Holm p: Holm-Bonferroni correction across methods "
        "within each reference comparison.",
        "",
        "| Method | vs | ΔPA [95% CI] | ΔMPJPE | ΔAccel "
        "| PA wins | p raw | p Holm |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for ref in refs + ["mono"]:

        if ref == "mono":
            reference = mono
            ref_suffix = "_mono"
        else:
            if ref not in method_data:
                continue
            reference = method_data[ref]
            ref_suffix = ""

        comparisons = []

        for m in methods:
            if m == ref:
                continue

            pm = method_data[m]

            differences = {}

            for k in ("pa", "mpjpe", "accel"):
                x = pm[k].to_numpy(dtype=float)
                y = reference[f"{k}{ref_suffix}"].to_numpy(dtype=float)

                valid = np.isfinite(x) & np.isfinite(y)
                differences[k] = x[valid] - y[valid]

            dpa = differences["pa"]

            if len(dpa) >= 2:
                lo, hi = _bootstrap_ci(dpa)
            else:
                lo, hi = np.nan, np.nan

            p = _wilcoxon_p(dpa)

            wins = int((dpa < 0).sum())
            n = len(dpa)

            comparisons.append({
                "method": m,
                "dpa": dpa,
                "dmpjpe": differences["mpjpe"],
                "daccel": differences["accel"],
                "lo": lo,
                "hi": hi,
                "wins": wins,
                "n": n,
                "p": p,
            })

        # Holm correction for PA-MPJPE comparisons against this reference.
        adjusted = _holm_adjust([c["p"] for c in comparisons])

        for c, p_holm in zip(comparisons, adjusted):

            if c["n"] > 0:
                pa_text = (
                    f"{c['dpa'].mean():+.2f} "
                    f"[{c['lo']:+.2f}, {c['hi']:+.2f}]"
                )
                win_text = f"{c['wins']}/{c['n']}"
            else:
                pa_text = "N/A"
                win_text = "0/0"

            def mean_text(values):
                return (
                    f"{values.mean():+.2f}"
                    if len(values) else "N/A"
                )

            p_text = (
                f"{c['p']:.4g}"
                if np.isfinite(c["p"]) else "N/A"
            )
            holm_text = (
                f"{p_holm:.4g}"
                if np.isfinite(p_holm) else "N/A"
            )

            out.append(
                f"| {c['method']} | {ref} | {pa_text} "
                f"| {mean_text(c['dmpjpe'])} "
                f"| {mean_text(c['daccel'])} "
                f"| {win_text} | {p_text} | {holm_text} |"
            )

    out += [
        "",
        "### Interpretation",
        "",
        "- Negative ΔPA indicates improvement over the reference.",
        "- A 95% CI excluding zero indicates evidence of a "
        "non-zero mean difference under the sequence-level bootstrap.",
        "- Holm-adjusted p < 0.05 indicates statistical significance "
        "after correcting for multiple method comparisons.",
        "- PA wins measures how many sequences improved, "
        "not how many camera pairs improved.",
        "- Results are conditional on the evaluated sequences; "
        "they do not establish generalization to unseen datasets.",
    ]

    return out

def summarize(df):
    """Markdown tables per (split, mask): one row per method incl. mono; paired comparisons."""
    lines = []
    ok = df[df.status.astype(str).str.startswith("ok")].copy()
    key = ["segment", "split", "person", "master", "slave"]
    for (split, tag), g in ok.groupby(["split", "mask"], sort=False):
        methods = list(dict.fromkeys(g.method))
        # Mono must be identical across methods for a run (same pose export, same frames).
        mono = g.groupby(key)[[f"{k}_mono" for k in METRICS] + ["frames"]].agg(["min", "max"])
        spread = max(float((mono[(f"{k}_mono", "max")] - mono[(f"{k}_mono", "min")]).abs().max()) for k in METRICS)
        wide = {m: g[g.method == m].set_index(key) for m in methods}
        common = sorted(set.intersection(*(set(w.index) for w in wide.values())))
        lines.append(f"\n### split={split}, {tag}  (runs={len(common)})\n")
        if spread > 0.05:
            lines.append(f"> WARNING: mono differs across methods by up to {spread:.2f} mm (frames not identical).\n")
        lines.append("| Method | PA-MPJPE | MPJPE | MBLE | Accel | PA wins vs mono |")
        lines.append("|---|---|---|---|---|---|")
        first = wide[methods[0]].loc[common]
        lines.append("| mono | " + " | ".join(f"{first[f'{k}_mono'].mean():.2f}" for k in METRICS) + " | — |")
        for m in methods:
            w = wide[m].loc[common]
            wins = int((w.pa < w.pa_mono).sum())
            lines.append(f"| {m} | " + " | ".join(f"{w[k].mean():.2f}" for k in METRICS)
                         + f" | {wins}/{len(common)} |")
        refs = [r for r in ("naive", "aotr") if r in methods]
        if refs:
            lines.append("\nPaired differences (method − reference; negative = better), "
                         "mean [bootstrap 95% CI], wins, Wilcoxon p:\n")
            lines.append("| Method | vs | ΔPA | ΔMPJPE | ΔAccel | PA wins | p(PA) |")
            lines.append("|---|---|---|---|---|---|---|")
            for ref in refs + ["mono"]:
                for m in methods:
                    if m == ref:
                        continue
                    w = wide[m].loc[common]
                    r = w if ref == "mono" else wide[ref].loc[common]
                    sfx = "_mono" if ref == "mono" else ""
                    cells = []
                    for k in ("pa", "mpjpe", "accel"):
                        d = (w[k] - r[f"{k}{sfx}"]).to_numpy()
                        lo, hi = _bootstrap_ci(d)
                        cells.append(f"{d.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]")
                    dpa = (w.pa - r[f"pa{sfx}"]).to_numpy()
                    p = _wilcoxon_p(dpa)
                    lines.append(f"| {m} | {ref} | " + " | ".join(cells)
                                 + f" | {int((dpa < 0).sum())}/{len(dpa)} | {p:.3g} |")
        if "sequence" in g.columns and g.sequence.nunique() > 1:
            lines.extend(_macro_lines(g, methods, refs))
    status = df.drop_duplicates(key).status.astype(str)
    lines.append(f"\nUnits: {int(status.str.startswith('ok').sum())} ok, "
                 f"{int(status.str.startswith('skip').sum())} skipped, "
                 f"{int(status.str.startswith('error').sum())} errors.")
    return "\n".join(lines)


def cmd_summarize(a):
    out_dir = Path(a.out)
    files = sorted(out_dir.glob("results_w*.csv"))
    if not files:
        raise SystemExit(f"no results_w*.csv in {out_dir}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    text = summarize(df)
    meta = out_dir / "run_meta.json"
    header = f"# Method comparison: {out_dir.name}\n"
    if meta.exists():
        header += "\n```json\n" + meta.read_text(encoding="utf-8") + "\n```\n"
    (out_dir / "summary.md").write_text(header + text + "\n", encoding="utf-8")
    print(header + text)


def _holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values. NaN values remain NaN."""
    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))

    if len(valid) == 0:
        return adjusted

    order = valid[np.argsort(p[valid])]
    m = len(order)
    running_max = 0.0

    for rank, idx in enumerate(order):
        candidate = (m - rank) * p[idx]
        running_max = max(running_max, candidate)
        adjusted[idx] = min(running_max, 1.0)

    return adjusted



def build_parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--brute", required=True, help="brute-force segment config (cameras, GT dir)")
    r.add_argument("--config", default="configs/pipeline.yml")
    r.add_argument("--out", help="required for WHAM; GVHMR default: output_gvhmr/method_comparison/<sequence>[_ext]")
    r.add_argument("--allow-gvhmr-k", action="store_true",
                   help="GVHMR: accept a K_fullimg that differs from the size-based estimate")
    r.add_argument("--split", action="append", help="NAME=PERSON:camA,camB,... (repeatable)")
    r.add_argument("--persons", nargs="+", help="persons when no --split (default: segment target_person)")
    r.add_argument("--segments", nargs="+", help="only these segment names from --brute")
    r.add_argument("--methods", nargs="+", default=["aotr", "partwise", "naive"])
    r.add_argument("--mask", nargs="+", help="identity-mask JSON(s); omit for unmasked only")
    r.add_argument("--mask-margin", type=float, default=10.0)
    scoring = r.add_mutually_exclusive_group()
    scoring.add_argument("--masked-only", action="store_true",
                         help="score only with the identity mask (no unmasked rows); needs --mask")
    scoring.add_argument("--unmasked-only", action="store_true",
                         help="score only without the identity mask (no masked rows); fusion still runs once per pair")
    r.add_argument("--use-pair-modes", action="store_true",
                   help="apply fusion.master_protection.pair_modes (hand-picked on Hugging); default off")
    r.add_argument("--keep-per-frame", action="store_true", help="keep per-frame evaluator CSVs")
    r.add_argument("--muc-pred", help="method muc: folder of precomputed MUC pair files "
                                     "(<dir>/<sequence>/<person>/<master>_<slave>.npz, muc_baseline/infer.py)")
    r.add_argument("--kineo-repo", metavar="DIR",
                   help="method kineo: kineo-BK checkout used to compute the missing pair files (needs pixi)")
    r.add_argument("--kineo-pred", metavar="DIR", default="output_kineo/predictions",
                   help="method kineo: folder of its pair files <sequence>_<master>_<slave>.npz (default: %(default)s)")
    r.add_argument("--kineo-may-fail", action="store_true",
                   help="where Kineo gives no result, keep the other methods of the unit (default: the whole unit is an "
                        "error, so every method covers the same units)")
    r.add_argument("--worker", type=int, default=0)
    r.add_argument("--n-workers", type=int, default=1)
    r.add_argument("--fresh", action="store_true",
                   help="rerun every pair: this worker's old results CSV is moved to <out>/old/ (not deleted)")
    r.add_argument("--redo-masters", nargs="+", metavar="CAM",
                   help="drop and recompute the pairs whose master is one of these cameras (e.g. cam15)")
    r.add_argument("--path-map", action="append", metavar="OLD=NEW",
                   help="read brute-config paths under OLD from NEW (local copy of the inputs); repeatable")
    r.add_argument("--runs-root", metavar="DIR",
                   help="per-pair scratch folders in DIR instead of <out>/runs (local disk)")
    s = sub.add_parser("summarize")
    s.add_argument("--out", required=True)
    return ap


def main():
    a = build_parser().parse_args()
    cmd_run(a) if a.cmd == "run" else cmd_summarize(a)


if __name__ == "__main__":
    main()
