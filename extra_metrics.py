"""Extra pose metrics (3DPCK, AUC, PCP, N-MPJPE) next to the repo's MPJPE / PA-MPJPE.

  python extra_metrics.py run ARGS...  = run_method_comparison.py run ARGS..., plus every evaluation also writes ALIGNED_cam1.csv
                    (the scored joints after the repo's MPJPE alignment: hip-midpoint root + one rotation per
                    camera, mm). Use with --keep-per-frame so the file is kept per unit.
  python extra_metrics.py score OUT_DIR = metrics per (person, master, slave, mask, method) and ALL (every
                    person-frame of the pair pooled) from OUT_DIR/per_frame/*/ALIGNED_cam1.csv

Definitions (scored coco17 joints, same frames as the repo's MPJPE):
  3DPCK@150  % joints with error < 150 mm          AUC   mean 3DPCK over thresholds 0,5,...,150 mm
  PCP        % of the 8 limbs (upper arm, forearm, thigh, shin) whose two end joints are both within
             0.5 x GT limb length (strict PCP, per frame)
  N-MPJPE    MPJPE after the per-frame scale s = <P,T>/<P,P> (Rhodin et al. CVPR 2018)."""
import csv, re, sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent
LIMBS = [("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
         ("right_elbow", "right_wrist"), ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
         ("right_hip", "right_knee"), ("right_knee", "right_ankle")]


def run(argv):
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

    ev._compute_mpjpe_fixed_rotation, ev.run_evaluation = fixed, run_evaluation
    import run_method_comparison as rmc
    sys.argv = ["run_method_comparison.py", "run"] + argv
    rmc.main()


def frame_metrics(P, T, names):
    err = np.linalg.norm(P - T, axis=1)
    s = float((P * T).sum() / max((P * P).sum(), 1e-12))
    idx = {n: i for i, n in enumerate(names)}
    limbs = [(idx[a], idx[b]) for a, b in LIMBS if a in idx and b in idx]
    pcp = [float(err[a] <= 0.5 * np.linalg.norm(T[a] - T[b]) and err[b] <= 0.5 * np.linalg.norm(T[a] - T[b]))
           for a, b in limbs]
    return {"mpjpe": err.mean(), "pck150": 100 * (err < 150).mean(),
            "auc": 100 * np.mean([(err < t).mean() for t in np.arange(0, 151, 5)]),
            "pcp": 100 * np.mean(pcp) if pcp else np.nan,
            "n_mpjpe": np.linalg.norm(s * P - T, axis=1).mean()}


def score(out_dir):
    """Per person, then ALL = every (person, frame) of a camera pair pooled, as multi-person benchmarks do
    (Panoptic MPJPE/AP pool all matched people; Shelf/Campus PCP is per actor + average)."""
    import pandas as pd
    out_dir = Path(out_dir)
    tables = sorted(out_dir.glob("results_w*.csv"))
    if not tables:
        raise SystemExit(f"{out_dir}: no results_w*.csv, the run command stopped before its first evaluation. "
                         "Look at what it printed, then run it again.")
    res = pd.concat([pd.read_csv(f) for f in tables], ignore_index=True)
    ok = res[res.status.astype(str).str.startswith("ok")]
    bad = res[~res.status.astype(str).str.startswith("ok")]
    for _, r in bad.iterrows():   # a failed unit has no row per method, whatever was scored before it failed
        print(f"NOT SCORED: {r.person} {r.master}->{r.slave}: {r.status}")
    if ok.empty:
        raise SystemExit(f"{out_dir}: every unit failed, there is nothing to score. Fix the error above and run the "
                         "same command again: failed units are run again.")
    rows = []
    for d in sorted((out_dir / "per_frame").glob("*")):
        f = d / "ALIGNED_cam1.csv"
        if not f.is_file():
            continue
        r = next((r for _, r in ok.iterrows() if d.name.startswith(
            f"{r.segment}_{r.split}_{r.person}_{r.master}_{r.slave}_") and d.name.endswith(
                f"_{re.sub(r'[^A-Za-z0-9_.-]+', '_', r.method)}_{r['mask']}")), None)   # folder name of method@key=value
        if r is None:   # left by a failed unit, or by an earlier run with other methods
            continue
        a = pd.read_csv(f)
        pa = pd.read_csv(d / "PA-MPJPE_cam1.csv", na_values="N/A")
        pa = pa[pd.to_numeric(pa.Frame, errors="coerce").notna()]
        pa.index = pa.Frame.astype(int)
        for mod, g in a.groupby("module", sort=False):
            label = "GVHMR mono (master)" if mod == "posed" else r.method
            for fr, h in g.groupby("Frame"):
                m = frame_metrics(h[["px", "py", "pz"]].to_numpy(), h[["tx", "ty", "tz"]].to_numpy(), h.joint.tolist())
                rows.append({"person": r.person, "master": r.master, "slave": r.slave, "mask": r["mask"],
                             "method": label, "slave_track": r.get("assoc_slave_tracks", ""), "frame": int(fr),
                             "MPJPE": m["mpjpe"], "PA-MPJPE": float(pa.loc[int(fr), f"{mod}_priority1_mm"]),
                             "N-MPJPE": m["n_mpjpe"], "3DPCK@150": m["pck150"], "AUC": m["auc"], "PCP": m["pcp"]})
    fr = pd.DataFrame(rows).drop_duplicates(["person", "master", "slave", "mask", "method", "frame"])
    fr.to_csv(out_dir / "extra_metrics_frames.csv", index=False)
    # Repo check: per-person mean MPJPE must equal results_w*.csv.
    ref = ok.drop_duplicates(["person", "master", "slave", "mask", "method"])
    for _, r in ref.iterrows():
        sel = fr[(fr.person == r.person) & (fr.master == r.master) & (fr.slave == r.slave) & (fr["mask"] == r["mask"])]
        for lab, col in (("GVHMR mono (master)", "mpjpe_mono"), (r.method, "mpjpe")):
            v = sel[sel.method == lab].MPJPE.mean()
            assert abs(v - float(r[col])) < 0.006, ("recomputed MPJPE differs from the repo's", r.person, lab, v, r[col])
    # Coverage: frames with GT where both cameras have the person's track (misses of the matching count here).
    # GT length per person (a unit that failed, e.g. no Slave match, may have no gt_frames of its own).
    gt_len = res.groupby("person").gt_frames.max() if "gt_frames" in res else pd.Series(dtype=float)
    metrics = ["MPJPE", "PA-MPJPE", "N-MPJPE", "3DPCK@150", "AUC", "PCP"]
    out = []
    for (master, slave, mask, method), g in fr.groupby(["master", "slave", "mask", "method"], sort=False):
        persons = sorted(g.person.unique())
        all_persons = sorted(res[(res.master == master) & (res.slave == slave)].person.unique())
        for who in persons + ["ALL"]:
            h = g if who == "ALL" else g[g.person == who]
            ps = all_persons if who == "ALL" else [who]
            n_gt = sum(float(gt_len.get(p, np.nan)) for p in ps)
            n_paired = sum(float(ok[(ok.person == p) & (ok.master == master) & (ok.slave == slave)
                                    & (ok["mask"] == "unmasked")].frames.max() if p in persons else 0) for p in ps)
            rec = {"person": who, "master": master, "slave": slave, "mask": mask, "method": method,
                   "slave_track": "" if who == "ALL" else h.slave_track.iloc[0], "frames": len(h),
                   **{k: h[k].mean() for k in metrics}, "coverage%": 100 * n_paired / n_gt if n_gt else np.nan}
            rec["3DPCK@150 (all GT)"] = rec["3DPCK@150"] * rec["coverage%"] / 100
            out.append(rec)
    t = pd.DataFrame(out)
    t["_all"] = t.person == "ALL"
    t = t.sort_values(["mask", "master", "_all", "person", "method"]).drop(columns="_all")
    t.to_csv(out_dir / "extra_metrics.csv", index=False)
    pd.set_option("display.width", 250)
    print(t.round(2).to_string(index=False))
    print("ALL = every (person, frame) pooled (frame-weighted). coverage% = GT frames where both cameras have the "
          "person's track (unmasked); 3DPCK (all GT) counts the uncovered GT frames as 0 (MuPoTS 'all' style).")

if __name__ == "__main__":
    {"run": run, "score": lambda a: score(a[0])}[sys.argv[1]](sys.argv[2:])
