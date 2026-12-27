"""Extra pose metrics (3DPCK, AUC, PCP, N-MPJPE) next to the repo's MPJPE / PA-MPJPE.

  python extra_metrics.py run [--ablation] [--sensitivity] [--disable-depth-flag] [--score]
                              [--drive-hook FILE [--drive-folder-id ID]] ARGS...
                    = run_method_comparison.py run ARGS..., plus every evaluation also writes ALIGNED_cam1.csv
                    (the scored joints after the repo's MPJPE alignment: hip-midpoint root + one rotation per
                    camera, mm). Use with --keep-per-frame so the file is kept per unit.
                    --ablation adds the convex_l2 ablation variants, --sensitivity the lambda x1/4, x4 ones;
                    --score runs score afterwards, --drive-hook also uploads its CSV folder (both imply --keep-per-frame).
  python extra_metrics.py score OUT_DIR [--drive-hook FILE [--drive-folder-id ID]] = metrics per (person, master, slave, mask, method) and
                    ALL (every person-frame of the pair pooled) from OUT_DIR/per_frame/*/ALIGNED_cam1.csv; plus one CSV
                    per method and camera pair, <method>_<sequence>_<master>_<slave>_<mask>.csv (mono = Master alone) in
                    OUT_DIR/metrics_<OUT_DIR name>/: one row per person and frame, last row ALL = mean of the rows.
  python extra_metrics.py upload OUT_DIR --drive-hook FILE = send that CSV folder to Google Drive (again).
  python extra_metrics.py sweep --segments FILE [--seq ...] --out DIR --drive-hook FILE [--drive-folder-id ID]
                    = run + score + upload for every camera pair of the sequences (pair_sweep.py), --n-workers at a time.
  Uploading deletes each CSV from this machine once it is on Drive (--keep-csv keeps them). run and sweep leave out the
  pairs already on Drive with the same settings and methods (--redo runs them again). Details: docs/extra_metrics.md

Columns of the per-pair CSVs: the metrics of the frame, then per joint "<metric>:<joint>" and per limb "PCP:<limb>".
PCP has no per-joint value: a limb is right only when both its end joints are.

Scored joints: the 12 body joints (shoulders, elbows, wrists, hips, knees, ankles). Nose, eyes and ears, which the
repo's evaluator also scores (evaluation.joint_set: coco17), are left out of every metric here, the PA-MPJPE alignment and
the N-MPJPE scale included, so MPJPE / PA-MPJPE differ from results_w*.csv (still 17 joints).

Definitions (same frames as the repo's MPJPE):
  3DPCK@150  % joints with error < 150 mm          AUC   mean 3DPCK over thresholds 0,5,...,150 mm
  PCP        % of the 8 limbs (upper arm, forearm, thigh, shin) whose two end joints are both within
             0.5 x GT limb length (strict PCP, per frame)
  N-MPJPE    MPJPE after the per-frame scale s = <P,T>/<P,P> (Rhodin et al. CVPR 2018)."""
import argparse, csv, re, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent
LIMBS = [("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
         ("right_elbow", "right_wrist"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
         ("right_hip", "right_knee"), ("right_knee", "right_ankle")]
LIMB_NAMES = ["left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm",
              "left_thigh", "left_shin", "right_thigh", "right_shin"]
COCO17 = ["nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder", "left_elbow",
          "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
          "right_ankle"]
BODY12 = COCO17[5:]   # the scored joints: no nose, eyes, ears
METRICS = ["MPJPE", "PA-MPJPE", "N-MPJPE", "3DPCK@150", "AUC", "PCP"]
JOINT_METRICS = METRICS[:-1]   # PCP is per limb
MONO = "GVHMR mono (master)"
# Ablation of convex_l2 as in the paper: the static SO(3) orientation, then run_gvhmr_pipeline.py's variants.
SO3_VARIANT = "convex_l2@static_orientation=false"


class NothingToRun(Exception):
    """Every unit asked for is already on Drive."""


def run(argv, hook=None):
    """run_method_comparison.py run ARGV, plus ALIGNED_cam1.csv per evaluation. hook: a DriveHook; the units recorded
    there as done are left out (NothingToRun when that is all of them)."""
    sys.path.insert(0, str(REPO))
    import evaluation_pipeline.executor as ev
    calls = []
    orig_fixed, orig_run = ev._compute_mpjpe_fixed_rotation, ev.run_evaluation

    def fixed(pred, truth, keys, R):
        out = orig_fixed(pred, truth, keys, R)
        pr, tr = ev._resolve_root_joint(pred), ev._resolve_root_joint(truth)
        calls.append((list(keys), {k: R @ (np.asarray(pred[k], float) - pr) * 1000 for k in keys},
                      {k: (np.asarray(truth[k], float) - tr) * 1000 for k in keys}, out[0]))
        return out

    def run_evaluation(config, json_cache=None):
        calls.clear()
        res = orig_run(config, json_cache=json_cache)
        out_dir = Path(config["paths"]["evaluation_output_dir"])
        rows = list(csv.reader(open(out_dir / "MPJPE_cam1.csv")))
        hdr, body = rows[0], [r for r in rows[1:] if r and r[0].isdigit()]
        mods = [h[:-len("_priority1_mm")] for h in hdr if h.endswith("_priority1_mm")]
        n = len(body)
        if n and calls:
            per_mod = len(calls) // len(mods)
            step = per_mod // n                      # 1 (priority1 only) or 2 (priority1 + priority2)
            assert per_mod * len(mods) == len(calls) and step * n == per_mod, (len(calls), len(mods), n)
            with open(out_dir / "ALIGNED_cam1.csv", "w", newline="") as f:
                w = csv.writer(f); w.writerow(["Frame", "module", "joint", "px", "py", "pz", "tx", "ty", "tz"])
                for mi, mod in enumerate(mods):
                    col = hdr.index(f"{mod}_priority1_mm")
                    for fi, row in enumerate(body):
                        keys, P, T, mean = calls[mi * per_mod + fi * step]
                        assert abs(mean - float(row[col])) < 0.006, (mod, row[0], mean, row[col])
                        for k in keys:
                            w.writerow([row[0], mod, k, *np.round(P[k], 4), *np.round(T[k], 4)])
        return res

    import run_method_comparison as rmc
    a, orig_units = rmc.build_parser().parse_args(["run"] + argv), rmc.build_units

    def units_left(*args):
        units = orig_units(*args)
        left, done = split_done(units, a, done_lines(units, hook))
        if done:
            pairs = sorted({f"{u['sequence']} {u['A']['id']}->{u['B']['id']}" for u in done})
            print(f"[extra_metrics] already on Drive, not run again (--redo runs them): {len(done)} of {len(units)} "
                  f"units: {', '.join(pairs[:6])}{' ...' if len(pairs) > 6 else ''}", flush=True)
        if units and not left:
            raise NothingToRun
        return left

    ev._compute_mpjpe_fixed_rotation, ev.run_evaluation = fixed, run_evaluation
    if hook:
        from pair_sweep import done_lines, split_done
        rmc.build_units = units_left
    try:
        rmc.cmd_run(a)
    finally:   # sweep calls run many times in one process
        ev._compute_mpjpe_fixed_rotation, ev.run_evaluation, rmc.build_units = orig_fixed, orig_run, orig_units


def add_methods(methods, ablation=False, sensitivity=False, depth_flag_off=False):
    """--methods plus the convex_l2 variants asked for; convex_l2 itself is added first if missing, as every variant is
    compared with it. With the depth flag off, the variant that only turns it off equals convex_l2 and is dropped."""
    from run_gvhmr_pipeline import ABLATION_METHODS, SENSITIVITY_METHODS, turns_depth_flag_off
    extra = ([SO3_VARIANT] + ABLATION_METHODS if ablation else []) + (SENSITIVITY_METHODS if sensitivity else [])
    out = list(methods)
    if extra and "convex_l2" not in out:
        out.append("convex_l2")
    for m in extra:
        if m not in out and not (depth_flag_off and turns_depth_flag_off(m)):
            out.append(m)
    return out


def check_finished_units(out_dir, methods):
    """run_method_comparison.py skips finished units whatever --methods is: a method added to an existing --out would
    silently be missing there."""
    import pandas as pd
    files = sorted(Path(out_dir).glob("results_w*.csv"))
    if not files:
        return
    res = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    ok = res[res.status.astype(str).str.startswith("ok")]
    if ok.empty:
        return
    keys = ["segment", "split", "person", "master", "slave"]
    lacking = {}
    for unit, g in ok.groupby(keys):
        miss = [m for m in methods if m not in set(g.method)]
        if miss:
            lacking[unit] = miss
    if lacking:
        miss = sorted({m for v in lacking.values() for m in v}, key=methods.index)
        raise SystemExit(f"{out_dir}: {len(lacking)} finished unit(s) lack {miss}. Finished units are not run again, so "
                         "these methods would be missing from the results. Use another --out (e.g. "
                         f"{out_dir}_abl), or --fresh to rerun every method there.")


def run_cli(argv):
    """extra_metrics.py run: own options, the rest goes to run_method_comparison.py run."""
    ap = argparse.ArgumentParser(prog="extra_metrics.py run", allow_abbrev=False, add_help=False)
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--disable-depth-flag", action="store_true",
                    help="fusion.convex_l2.depth_outlier_weight = 1.0 (AlignFuse of the paper), through a copy of --config "
                         "in OUT/pipeline_nodepth.yml")
    ap.add_argument("--score", action="store_true")
    ap.add_argument("--drive-hook")
    ap.add_argument("--drive-folder-id")
    ap.add_argument("--drive-name")
    ap.add_argument("--keep-csv", action="store_true")
    ap.add_argument("--redo", action="store_true", help="also run the pairs already on Drive")
    ap.add_argument("--methods", nargs="+")
    ap.add_argument("--config", default="configs/pipeline.yml")
    ap.add_argument("--out")
    ap.add_argument("--n-workers", type=int, default=1)
    a, rest = ap.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print(__doc__)
        return
    a.score = a.score or bool(a.drive_hook)
    if a.score and a.n_workers > 1:
        raise SystemExit("--score / --drive-hook need one worker: run every worker first, then "
                         "extra_metrics.py score OUT --drive-hook FILE")
    if a.score and not a.out:
        raise SystemExit("--score / --drive-hook need --out")
    if a.drive_folder_id and not a.drive_hook:
        raise SystemExit("--drive-folder-id needs --drive-hook")
    hook = None
    if a.drive_hook:   # a wrong hook file or folder must stop here, not after hours of fusion
        from drive_hook import DriveHook
        hook = DriveHook(a.drive_hook, a.drive_folder_id)
        print("[extra_metrics] CSVs will go to Drive: " + hook.check(), flush=True)
        if a.redo or not knows_done_pairs(hook):
            hook = None
    methods = a.methods
    if a.ablation or a.sensitivity:
        methods = add_methods(a.methods or [], a.ablation, a.sensitivity, a.disable_depth_flag)
        print("[extra_metrics] methods: " + " ".join(methods), flush=True)
    if a.disable_depth_flag:
        if not a.out:
            raise SystemExit("--disable-depth-flag needs --out")
        from run_gvhmr_pipeline import NODEPTH_CONFIG, config_without_depth_flag
        Path(a.out).mkdir(parents=True, exist_ok=True)
        dst, old = config_without_depth_flag(a.config, Path(a.out) / NODEPTH_CONFIG)
        print(f"[extra_metrics] depth_outlier_weight {old} -> 1.0 for convex_l2: {dst}", flush=True)
        a.config = str(dst)
    if a.score and "--keep-per-frame" not in rest:
        rest.append("--keep-per-frame")
    if methods and a.out and "--fresh" not in rest and "--redo-masters" not in rest:
        check_finished_units(a.out, methods)
    if methods:
        rest += ["--methods", *methods]
    if a.out:
        rest += ["--out", a.out]
    rest += ["--config", a.config, "--n-workers", str(a.n_workers)]
    try:
        run(rest, hook)
    except NothingToRun:
        print("[extra_metrics] nothing left to run")
        return
    if a.score:
        score(a.out, a.drive_hook, a.drive_folder_id, a.drive_name, a.keep_csv)


def knows_done_pairs(hook):
    """False (with a note) for a web app from before the done files: everything is run, as before."""
    from drive_hook import OldWebApp
    try:
        hook.done("ping")
    except OldWebApp as e:
        print(f"[extra_metrics] NOTE: {e} Until then no pair is skipped.", flush=True)
        return False
    return True


def frame_metrics(P, T, names):
    """Metrics of one frame (means over the scored joints / limbs), plus the per-joint and per-limb values.
    err <= 0.5 x limb length at both ends -> the limb is right (PCP 100, else 0)."""
    err = np.linalg.norm(P - T, axis=1)
    s = float((P * T).sum() / max((P * P).sum(), 1e-12))
    n_err = np.linalg.norm(s * P - T, axis=1)
    pck = 100.0 * (err < 150)
    auc = 100.0 * (err[:, None] < np.arange(0, 151, 5)[None, :]).mean(axis=1)
    idx = {n: i for i, n in enumerate(names)}
    limbs = {}
    for (a, b), limb in zip(LIMBS, LIMB_NAMES):
        if a in idx and b in idx:
            i, j = idx[a], idx[b]
            half = 0.5 * np.linalg.norm(T[i] - T[j])
            limbs[limb] = 100.0 * float(err[i] <= half and err[j] <= half)
    return {"mpjpe": err.mean(), "pck150": pck.mean(), "auc": auc.mean(),
            "pcp": np.mean(list(limbs.values())) if limbs else np.nan, "n_mpjpe": n_err.mean(),
            "joints": {n: {"MPJPE": err[i], "N-MPJPE": n_err[i], "3DPCK@150": pck[i], "AUC": auc[i]}
                       for n, i in idx.items()},
            "limbs": limbs}


def pa_per_joint(P, T, names):
    """Per-joint error (mm) after the repo's per-frame similarity (Procrustes) alignment."""
    from evaluation_pipeline.executor import _compute_pa_mpjpe
    try:
        _, err = _compute_pa_mpjpe(dict(zip(names, P / 1000)), dict(zip(names, T / 1000)), list(names))
    except ValueError:   # degenerate pose
        return {}
    return {n: err[n] for n in names if n in err}


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", name)


def csv_folder(out_dir):
    """OUT_DIR/metrics_<OUT_DIR name>: the per-pair CSVs, uploaded to Drive under the same folder name."""
    out_dir = Path(out_dir)
    return out_dir / f"metrics_{safe_name(out_dir.resolve().name)}"


def write_pair_csvs(full, folder):
    """One CSV per method and (sequence, master, slave, mask): a row per person and frame, then ALL = their mean."""
    joints = [j for j in COCO17 if f"MPJPE:{j}" in full]
    joints += sorted({c.split(":", 1)[1] for c in full if c.startswith("MPJPE:")} - set(joints))
    cols = ["sequence", "master", "slave", "mask", "method", "person", "slave_track", "frame", "frames", *METRICS]
    cols += [f"{m}:{j}" for m in JOINT_METRICS for j in joints]
    cols += [f"PCP:{limb}" for limb in LIMB_NAMES if f"PCP:{limb}" in full]
    values = [c for c in cols if c in METRICS or ":" in c]
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.csv"):   # written by an earlier score
        old.unlink()
    files = []
    for (seq, method, master, slave, mask), g in full.groupby(["sequence", "method", "master", "slave", "mask"],
                                                              sort=False):
        g = g.sort_values(["person", "frame"]).copy()
        g["frames"] = 1
        total = {"sequence": seq, "method": method, "master": master, "slave": slave, "mask": mask,
                 "person": "ALL", "slave_track": "", "frame": "ALL", "frames": len(g), **g[values].mean().to_dict()}
        g = g.reindex(columns=cols).reset_index(drop=True).astype(object)
        g.loc[len(g)] = [total.get(c, np.nan) for c in cols]
        g[values] = g[values].astype(float).round(4)
        name = "mono" if method == MONO else safe_name(method)
        path = folder / f"{name}_{safe_name(str(seq))}_{master}_{slave}_{mask}.csv"
        g.to_csv(path, index=False)
        files.append(path)
    return files


def send_csvs(out_dir, drive_hook, drive_folder_id=None, drive_name=None, keep_csv=False):
    from drive_hook import DriveHook, upload_dir
    folder = csv_folder(out_dir)
    if not folder.is_dir() or not any(folder.glob("*.csv")):
        raise SystemExit(f"{folder}: no CSV to upload. Write them first: extra_metrics.py score {out_dir}")
    hook = DriveHook(drive_hook, drive_folder_id)
    hook.check()
    where = upload_dir(hook, folder, drive_name or folder.name, keep=keep_csv)
    record_done(out_dir, hook, hook.folder(drive_name or folder.name)[0])
    return where


def record_done(out_dir, hook, folder_id=""):
    from drive_hook import OldWebApp
    from pair_sweep import mark_done
    try:
        mark_done(out_dir, hook, folder_id)
    except OldWebApp as e:
        print(f"NOTE: these pairs are not remembered on Drive: {e}")


def score(out_dir, drive_hook=None, drive_folder_id=None, drive_name=None, keep_csv=False):
    """Per person, then ALL = every (person, frame) of a camera pair pooled, as multi-person benchmarks do
    (Panoptic MPJPE/AP pool all matched people; Shelf/Campus PCP is per actor + average)."""
    import pandas as pd
    out_dir = Path(out_dir)
    tables = sorted(out_dir.glob("results_w*.csv"))
    if not tables:
        raise SystemExit(f"{out_dir}: no results_w*.csv, the run command stopped before its first evaluation. "
                         "Look at what it printed, then run it again.")
    res = pd.concat([pd.read_csv(f) for f in tables], ignore_index=True)
    res["sequence"] = res["sequence"].fillna(res["segment"]) if "sequence" in res else res["segment"]
    ok = res[res.status.astype(str).str.startswith("ok")]
    bad = res[~res.status.astype(str).str.startswith("ok")]
    for _, r in bad.iterrows():   # a failed unit has no row per method, whatever was scored before it failed
        print(f"NOT SCORED: {r.person} {r.master}->{r.slave}: {r.status}")
    if ok.empty:
        if drive_hook:   # a person without a track stays so: no need to try again
            from drive_hook import DriveHook
            record_done(out_dir, DriveHook(drive_hook, drive_folder_id))
        raise SystemExit(f"{out_dir}: every unit failed, there is nothing to score. Fix the error above and run the "
                         "same command again: failed units are run again.")
    rows, seen, pa_differs = [], set(), 0
    for d in sorted((out_dir / "per_frame").glob("*")):
        f = d / "ALIGNED_cam1.csv"
        if not f.is_file():
            continue
        r = next((r for _, r in ok.iterrows() if d.name.startswith(
            f"{r.segment}_{r.split}_{r.person}_{r.master}_{r.slave}_") and d.name.endswith(
                f"_{safe_name(r.method)}_{r['mask']}")), None)   # folder name of method@key=value
        if r is None:   # left by a failed unit, or by an earlier run with other methods
            continue
        a = pd.read_csv(f)
        pa = pd.read_csv(d / "PA-MPJPE_cam1.csv", na_values="N/A")
        pa = pa[pd.to_numeric(pa.Frame, errors="coerce").notna()]
        pa.index = pa.Frame.astype(int)
        for mod, g in a.groupby("module", sort=False):
            label = MONO if mod == "posed" else r.method
            for fr, h in g.groupby("Frame"):
                key = (r.sequence, r.person, r.master, r.slave, r["mask"], label, int(fr))
                if key in seen:   # mono is scored again with every method
                    continue
                seen.add(key)
                P, T = h[["px", "py", "pz"]].to_numpy(), h[["tx", "ty", "tz"]].to_numpy()
                names = h.joint.tolist()
                # Repo check on every joint the evaluator scored, face included
                repo_mpjpe, pa_all = np.linalg.norm(P - T, axis=1).mean(), pa_per_joint(P, T, names)
                pa_differs += bool(pa_all) and abs(np.mean(list(pa_all.values()))
                                                   - float(pa.loc[int(fr), f"{mod}_priority1_mm"])) > 0.01
                body = [i for i, n in enumerate(names) if n in BODY12]
                P, T, names = P[body], T[body], [names[i] for i in body]
                m, pa_j = frame_metrics(P, T, names), pa_per_joint(P, T, names)
                pa_frame = np.mean(list(pa_j.values())) if pa_j else np.nan
                rec = dict(zip(["sequence", "person", "master", "slave", "mask", "method", "frame"], key))
                rec.update({"slave_track": r.get("assoc_slave_tracks", ""), "repo_mpjpe": repo_mpjpe,
                            "MPJPE": m["mpjpe"], "PA-MPJPE": pa_frame,
                            "N-MPJPE": m["n_mpjpe"], "3DPCK@150": m["pck150"], "AUC": m["auc"], "PCP": m["pcp"]})
                for n, v in m["joints"].items():
                    rec.update({f"{k}:{n}": x for k, x in v.items()})
                    rec[f"PA-MPJPE:{n}"] = pa_j.get(n, np.nan)
                rec.update({f"PCP:{limb}": x for limb, x in m["limbs"].items()})
                rows.append(rec)
    if pa_differs:
        print(f"WARNING: PA-MPJPE over all 17 joints differs from the repo's on {pa_differs} frame(s)")
    full = pd.DataFrame(rows)
    fr = full[["sequence", "person", "master", "slave", "mask", "method", "slave_track", "frame", *METRICS]]
    fr.to_csv(out_dir / "extra_metrics_frames.csv", index=False)
    # Repo check: per-person mean MPJPE over every joint of the evaluator must equal results_w*.csv.
    ref = ok.drop_duplicates(["sequence", "person", "master", "slave", "mask", "method"])
    for _, r in ref.iterrows():
        sel = full[(full.sequence == r.sequence) & (full.person == r.person) & (full.master == r.master)
                   & (full.slave == r.slave) & (full["mask"] == r["mask"])]
        for lab, col in ((MONO, "mpjpe_mono"), (r.method, "mpjpe")):
            v = sel[sel.method == lab].repo_mpjpe.mean()
            if not (sel.method == lab).any() and pd.isna(r[col]):   # the mask left no frame of this person: nothing to compare
                print(f"NO FRAME: {r.person} {r.master}->{r.slave} {r['mask']} {lab}")
                continue
            assert abs(v - float(r[col])) < 0.006, ("recomputed MPJPE differs from the repo's", r.person, lab, v, r[col])
    # Coverage: frames with GT where both cameras have the person's track (misses of the matching count here).
    # GT length per person (a unit that failed, e.g. no Slave match, may have no gt_frames of its own).
    gt_len = res.groupby(["sequence", "person"]).gt_frames.max() if "gt_frames" in res else pd.Series(dtype=float)
    out = []
    for (seq, master, slave, mask, method), g in fr.groupby(["sequence", "master", "slave", "mask", "method"],
                                                            sort=False):
        persons = sorted(g.person.unique())
        pair = res[(res.sequence == seq) & (res.master == master) & (res.slave == slave)]
        all_persons = sorted(pair.person.unique())
        paired = pair[pair.status.astype(str).str.startswith("ok") & (pair["mask"] == "unmasked")]
        for who in persons + ["ALL"]:
            h = g if who == "ALL" else g[g.person == who]
            ps = all_persons if who == "ALL" else [who]
            n_gt = sum(float(gt_len.get((seq, p), np.nan)) for p in ps)
            n_paired = sum(float(paired[paired.person == p].frames.max() if p in persons else 0) for p in ps)
            rec = {"sequence": seq, "person": who, "master": master, "slave": slave, "mask": mask, "method": method,
                   "slave_track": "" if who == "ALL" else h.slave_track.iloc[0], "frames": len(h),
                   **{k: h[k].mean() for k in METRICS}, "coverage%": 100 * n_paired / n_gt if n_gt else np.nan}
            rec["3DPCK@150 (all GT)"] = rec["3DPCK@150"] * rec["coverage%"] / 100
            out.append(rec)
    t = pd.DataFrame(out)
    t["_all"] = t.person == "ALL"
    t = t.sort_values(["sequence", "mask", "master", "_all", "person", "method"]).drop(columns="_all")
    t.to_csv(out_dir / "extra_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    shown = t if t.sequence.nunique() > 1 else t.drop(columns="sequence")
    print(shown.round(2).to_string(index=False))
    print("Scored on the 12 body joints (no nose, eyes, ears).\n"
          "ALL = every (person, frame) pooled (frame-weighted). coverage% = GT frames where both cameras have the "
          "person's track (unmasked); 3DPCK (all GT) counts the uncovered GT frames as 0 (MuPoTS 'all' style).")
    folder = csv_folder(out_dir)
    files = write_pair_csvs(full, folder)
    print(f"CSV per method and camera pair: {len(files)} files in {folder}")
    if drive_hook:
        send_csvs(out_dir, drive_hook, drive_folder_id, drive_name, keep_csv)


def _score_args(argv, prog):
    ap = argparse.ArgumentParser(prog=f"extra_metrics.py {prog}")
    ap.add_argument("out")
    ap.add_argument("--drive-hook", required=prog == "upload",
                    help="url=/key= file of the wham_sheet web app; the CSV folder is uploaded, then deleted here")
    ap.add_argument("--drive-folder-id", metavar="ID", help="Drive folder (ID or link) to put the CSV folder in "
                                                            "(default: the web app's own output folder)")
    ap.add_argument("--drive-name", help="name of the CSV folder on Drive (default: metrics_<OUT name>)")
    ap.add_argument("--keep-csv", action="store_true", help="keep the uploaded CSVs on this machine")
    a = ap.parse_args(argv)
    if a.drive_folder_id and not a.drive_hook:
        ap.error("--drive-folder-id needs --drive-hook")
    return a.out, a.drive_hook, a.drive_folder_id, a.drive_name, a.keep_csv


def sweep_cli(argv):
    from pair_sweep import sweep
    sweep(argv)


if __name__ == "__main__":
    cmds = {"run": run_cli, "sweep": sweep_cli, "score": lambda v: score(*_score_args(v, "score")),
            "upload": lambda v: send_csvs(*_score_args(v, "upload"))}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        raise SystemExit(__doc__)
    cmds[sys.argv[1]](sys.argv[2:])
