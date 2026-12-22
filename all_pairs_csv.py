#!/usr/bin/env python3
"""Per-frame CSVs (12 body joints) of EVERY camera pair of one sequence, in the form colab_fusion_metrics.ipynb reads.

  python all_pairs_csv.py --seq 002_hugging --methods convex_l2 muc --muc-pred output_muc/predictions --masked-only \\
      --n-workers 8 --drive-hook ../WHAM_BK/wham_sheet_hook.txt --drive-name 002_hugging_muc

run_muc_compare.py / run_gvhmr_pipeline.py only write results_w*.csv (one row per pair, 17 joints); the notebook needs the
frames. This runs extra_metrics.py (run + score) on every camera pair, --n-workers at a time, then joins the CSVs of all
Slaves of a Master: <method>_<sequence>_<master>_all_<mask>.csv, last row ALL = mean of the rows above. So a sequence
gives cameras x methods files instead of thousands. MUC is read from its pair files: no GPU, no video.

convex_l2 is AlignFuse; its depth flag is off as in the paper (--keep-depth-flag keeps it). Scoring is EXT=0, as in
run_all_at_once.sh, unless EXT=1 is set. Other options go to run_method_comparison.py run. Finished pairs are kept in --out:
the same command goes on after a stop. The Drive folder must end in abl, kineo or muc for the notebook to see it.
"""
import argparse
import contextlib
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import extra_metrics as em
from pair_sweep import NO_RESULT, OWN_BY_SWEEP, THREAD_VARS, read_results, sequence_files, units_with_data

SEGMENTS = "configs/segments/harmony4d_full_test_segments.yml"
DONE = "done.json"


def settings(argv, files):
    """Fingerprint of a pair's run: its arguments, the content of the config and mask, the MUC file format."""
    from muc_baseline.shared import PAIR_REVISION
    h = hashlib.sha1(json.dumps([argv, PAIR_REVISION, os.environ.get("EXT", "0")]).encode())
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:12]


def is_done(job):
    try:
        return json.loads((Path(job["out"]) / DONE).read_text())["settings"] == job["settings"]
    except (OSError, ValueError, KeyError):
        return False


def run_pair(job):
    """One camera pair, both directions, every person. Never raises. -> units scored, without a track or frame, error."""
    out, t0, res = Path(job["out"]), time.time(), {"ok": 0, "none": 0, "error": ""}
    Path(job["logs"]).mkdir(parents=True, exist_ok=True)
    with open(Path(job["logs"]) / f"w{os.getpid()}.log", "a", encoding="utf-8", buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        print(f"\n==== {job['name']}")
        try:
            (out / DONE).unlink(missing_ok=True)
            em.run(job["argv"] + ["--out", str(out), "--fresh"])
            r = read_results(out)
            r["status"] = r.status.astype(str)
            for _, g in r.groupby(["person", "master", "slave"]):
                good = g.status.str.startswith("ok")
                if good.any() and not g.frames[good].fillna(0).any():   # the identity mask left no frame to score
                    res["none"] += 1
                elif good.any():
                    res["ok"] += 1
                elif any(t in s for s in g.status for t in NO_RESULT):
                    res["none"] += 1
                else:
                    res["error"] = g.status.iloc[0]
            if res["ok"]:
                em.score(out)
            for d in ("per_frame", "runs"):
                shutil.rmtree(out / d, ignore_errors=True)
            (out / "extra_metrics_frames.csv").unlink(missing_ok=True)
            if not res["error"]:
                (out / DONE).write_text(json.dumps({"settings": job["settings"], **res}))
        except (Exception, SystemExit) as e:
            traceback.print_exc()
            res["error"] = f"{type(e).__name__}: {e}"
    return {**res, "seconds": time.time() - t0}


def join_csvs(pair_dirs, folder):
    """The per-pair CSVs of pair_dirs as one CSV per (sequence, method, master, mask) in folder. -> files"""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    groups = {}
    for d in pair_dirs:
        for f in sorted(em.csv_folder(d).glob("*.csv")):
            t = pd.read_csv(f, dtype={"frame": str, "person": str, "slave_track": str})
            t = t[t.person != "ALL"]
            r = t.iloc[0]
            name = f"{'mono' if r.method == em.MONO else em.safe_name(r.method)}_{r.sequence}_{r.master}_all_{r['mask']}.csv"
            groups.setdefault(name, []).append(t)
    for name, parts in sorted(groups.items()):
        t = pd.concat(parts, ignore_index=True)
        values = [c for c in t if c in em.METRICS or ":" in c]
        total = {**{c: t[c].iloc[0] for c in ("sequence", "master", "mask", "method")}, "slave": "ALL", "person": "ALL",
                 "frame": "ALL", "frames": len(t), **t[values].mean().round(4).to_dict()}
        pd.concat([t, pd.DataFrame([total])], ignore_index=True)[list(t)].to_csv(folder / name, index=False)
    return sorted(folder.glob("*.csv"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
                                 allow_abbrev=False)
    ap.add_argument("--seq", required=True, help="one sequence, e.g. 002_hugging")
    ap.add_argument("--methods", nargs="+", default=["convex_l2", "muc"])
    ap.add_argument("--cams", nargs="+", metavar="CAM", help="only pairs between these cameras (default: all)")
    ap.add_argument("--segments", default=SEGMENTS)
    ap.add_argument("--configs-dir", default="configs", help="where <seq>.yml and identity_mask_<seq>.json are")
    ap.add_argument("--config", default="configs/pipeline.yml")
    ap.add_argument("--keep-depth-flag", action="store_true")
    ap.add_argument("--out", help="default: output_assoc/<drive name>_all")
    ap.add_argument("--n-workers", type=int, default=1, help="camera pairs run at the same time")
    ap.add_argument("--drive-hook", help="url=/key= file of the web app; without it the CSVs stay on this machine")
    ap.add_argument("--drive-folder-id", metavar="ID")
    ap.add_argument("--drive-name", help="Drive folder (default: <seq>_<last method>)")
    a, rest = ap.parse_known_args(argv)
    clash = [x for x in rest if x.split("=")[0] in OWN_BY_SWEEP]
    if clash:
        ap.error(f"{' '.join(clash)}: set by this script")
    name = a.drive_name or f"{a.seq}_{a.methods[-1].split('@')[0]}"
    out = Path(a.out or f"output_assoc/{name}_all")
    out.mkdir(parents=True, exist_ok=True)
    hook = None
    if a.drive_hook:   # a wrong hook must stop here, not after the scoring
        from drive_hook import DriveHook
        hook = DriveHook(a.drive_hook, a.drive_folder_id)
        print(f"CSVs will go to Drive: {hook.check()} / {name}", flush=True)
    if not a.keep_depth_flag:
        from run_gvhmr_pipeline import NODEPTH_CONFIG, config_without_depth_flag
        a.config = str(config_without_depth_flag(a.config, out / NODEPTH_CONFIG)[0])
    (seq, cfg, mask), = sequence_files(a.segments, [a.seq], a.configs_dir, "--unmasked-only" not in rest)
    pairs = {}
    for u in units_with_data(cfg):
        cams = tuple(sorted((u["A"]["id"], u["B"]["id"])))
        if not a.cams or set(cams) <= set(a.cams):
            pairs.setdefault(cams, []).append(u)
    jobs = []
    for (ca, cb), us in sorted(pairs.items()):
        v = ["--brute", str(cfg), "--config", a.config, *rest, "--segments", us[0]["segment"], "--keep-per-frame"]
        v += [x for p in sorted({u["person"] for u in us}) for x in ("--split", f"{p}={p}:{ca},{cb}")]
        v += (["--mask", str(mask)] if mask.is_file() else []) + ["--methods", *a.methods]
        jobs.append({"name": f"{seq}_{ca}_{cb}", "out": str(out / f"{ca}_{cb}"), "logs": str(out / "logs"), "argv": v,
                     "settings": settings(v, [cfg, a.config] + ([mask] if mask.is_file() else []))})
    todo = [j for j in jobs if not is_done(j)]
    who = " + ".join(sorted({u["person"] for us in pairs.values() for u in us}))
    print(f"{seq}: {len(jobs)} camera pairs (both directions, {who}), "
          f"{len(jobs) - len(todo)} done before, {len(todo)} to run; methods {' '.join(a.methods)}; logs in {out}/logs", flush=True)
    for v in THREAD_VARS:   # read when a worker imports numpy
        os.environ.setdefault(v, "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    t0, failed = time.time(), {}
    if todo:
        with ProcessPoolExecutor(a.n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_pair, j): j["name"] for j in todo}
            for i, f in enumerate(as_completed(futures), 1):
                r = f.result()
                if r["error"]:
                    failed[futures[f]] = r["error"]
                left = (time.time() - t0) / i * (len(todo) - i) / 60
                print(f"{i}/{len(todo)} {futures[f]}: {r['ok']} ok, {r['none']} without a track or frame"
                      + (f", FAILED: {r['error'][:200]}" if r["error"] else "") + f" (about {left:.0f} min left)", flush=True)
                if len(failed) == i == 5:
                    pool.shutdown(wait=True, cancel_futures=True)
                    sys.exit("The first 5 camera pairs all failed: fix the error above and run the same command again.")
    if failed:
        sys.exit(f"{len(failed)} camera pair(s) failed, nothing sent to Drive. Run the same command again: only these are "
                 f"run. {list(failed.items())[:3]}")
    n = {k: sum(json.loads((Path(j["out"]) / DONE).read_text())[k] for j in jobs) for k in ("ok", "none")}
    files = join_csvs([j["out"] for j in jobs], out / "csv")
    print(f"{n['ok']} units (person, master, slave) scored, {n['none']} without a track or frame -> {len(files)} CSVs, "
          f"{sum(f.stat().st_size for f in files) / 1e6:.0f} MB in {out}/csv", flush=True)
    rows = pd.concat([pd.read_csv(f).iloc[-1:] for f in files])
    w = rows[em.METRICS].mul(rows.frames, axis=0).groupby([rows["mask"], rows.method]).sum()
    print(w.div(rows.groupby(["mask", "method"]).frames.sum(), axis=0).round(2).to_string(), flush=True)
    if hook:
        from drive_hook import upload_dir
        upload_dir(hook, out / "csv", name, keep=True)


if __name__ == "__main__":
    main()
