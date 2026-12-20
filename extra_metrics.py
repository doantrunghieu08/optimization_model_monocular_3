"""Extra pose metrics (3DPCK, AUC, PCP, N-MPJPE) next to the repo's MPJPE / PA-MPJPE.

  python extra_metrics.py run ARGS...  = run_method_comparison.py run ARGS..., plus every evaluation also writes ALIGNED_cam1.csv
                    (the scored joints after the repo's MPJPE alignment: hip-midpoint root + one rotation per
                    camera, mm). Use with --keep-per-frame so the file is kept per unit.
  python extra_metrics.py score OUT_DIR = metrics per (person, master, slave, mask, module) from OUT_DIR/per_frame/*/ALIGNED_cam1.csv

Definitions (scored coco17 joints, same frames as the repo's MPJPE):
  3DPCK@150  % joints with error < 150 mm          AUC   mean 3DPCK over thresholds 0,5,...,150 mm
  PCP        % of the 8 limbs (upper arm, forearm, thigh, shin) whose two end joints are both within
             0.5 x GT limb length (strict PCP, per frame)
  N-MPJPE    MPJPE after the per-frame scale s = <P,T>/<P,P> (Rhodin et al. CVPR 2018)."""
import csv, sys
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
    import pandas as pd
    out_dir = Path(out_dir)
    res = pd.concat([pd.read_csv(f) for f in sorted(out_dir.glob("results_w*.csv"))], ignore_index=True)
    res = res[res.status.astype(str).str.startswith("ok")]
    recs = []
    for d in sorted((out_dir / "per_frame").glob("*")):
        f = d / "ALIGNED_cam1.csv"
        if not f.is_file():
            continue
        a = pd.read_csv(f)
        pa = pd.read_csv(d / "PA-MPJPE_cam1.csv", na_values="N/A")
        pa = pa[pd.to_numeric(pa.Frame, errors="coerce").notna()]
        r = next(r for _, r in res.iterrows() if d.name.startswith(
            f"{r.segment}_{r.split}_{r.person}_{r.master}_{r.slave}_") and d.name.endswith(f"_{r.method}_{r['mask']}"))
        for mod, g in a.groupby("module", sort=False):
            fm = [frame_metrics(h[["px", "py", "pz"]].to_numpy(), h[["tx", "ty", "tz"]].to_numpy(), h.joint.tolist())
                  for _, h in g.groupby("Frame")]
            m = {k: float(np.nanmean([x[k] for x in fm])) for k in fm[0]}
            label = "GVHMR mono (master)" if mod == "posed" else r.method
            recs.append({"person": r.person, "master": r.master, "slave": r.slave, "mask": r["mask"], "method": label,
                         "slave_track": r.get("assoc_slave_tracks", ""), "frames": len(fm),
                         "MPJPE": m["mpjpe"], "PA-MPJPE": float(pa[f"{mod}_priority1_mm"].mean()),
                         "N-MPJPE": m["n_mpjpe"], "3DPCK@150": m["pck150"], "AUC": m["auc"], "PCP": m["pcp"],
                         "MPJPE_repo": float(r["mpjpe_mono" if mod == "posed" else "mpjpe"])})
    t = pd.DataFrame(recs).drop_duplicates(["person", "master", "slave", "mask", "method"])
    assert (t.MPJPE - t.MPJPE_repo).abs().max() < 0.006, "recomputed MPJPE differs from the repo's"
    t = t.drop(columns="MPJPE_repo").sort_values(["mask", "person", "master", "method"])
    t.to_csv(out_dir / "extra_metrics.csv", index=False)
    pd.set_option("display.width", 220)
    print(t.round(2).to_string(index=False))


if __name__ == "__main__":
    {"run": run, "score": lambda a: score(a[0])}[sys.argv[1]](sys.argv[2:])
