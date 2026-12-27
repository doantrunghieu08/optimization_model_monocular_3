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

Kineo (--methods convex_l2 kineo --kineo-repo ../kineo-BK): where it gives no result, the other methods of the pair are
kept, the unit is counted as lost, and the next run tries that pair again.

Many sequences (run_all_at_once.sh): the per-frame CSVs are too large, so
  python all_pairs_csv.py --seq SEQ ... --summary --out DIR/SEQ     one row per unit and method: DIR/SEQ/units.csv
  python all_pairs_csv.py total DIR [--drive-hook FILE]             every sequence so far: DIR/tong_hop/

One Drive folder per camera pair, as run_all_at_once.sh makes for its chosen pairs (metrics_<seq>_<camA>_<camB>_<KIND>):
  python all_pairs_csv.py --seq SEQ --methods convex_l2 --ablation --sensitivity --folders abl --drive-hook FILE
Pairs already sent with the same settings are left out. An upload that fails (Drive quota) keeps the CSVs in
output_assoc/<seq>_<camA>_<camB>_<KIND>; the same command then only sends them. OUT/units.csv is written as with --summary.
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
UNITS = "units.csv"
UNIT = ["sequence", "mask", "person", "master", "slave"]


def settings(argv, files):
    """Fingerprint of a pair's run: its arguments, the content of the config and mask, the MUC file format."""
    from muc_baseline.shared import PAIR_REVISION
    h = hashlib.sha1(json.dumps([argv, PAIR_REVISION, os.environ.get("EXT", "0")]).encode())
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:12]


def is_done(job):
    try:
        d = json.loads((Path(job["out"]) / DONE).read_text())
        return d["settings"] == job["settings"] and not d.get("lost") and (not job.get("hook") or d.get("sent", False))
    except (OSError, ValueError, KeyError):
        return bool(job.get("hook")) and sent_before(job)


def sent_before(job):
    """--folders: the pair was run and sent by extra_metrics.py run (no done.json) with these methods and settings."""
    import run_method_comparison as rmc
    from muc_baseline.shared import PAIR_REVISION
    from pair_sweep import finished_units, meta_of_args, settings_key
    out = Path(job["out"])
    if (out / DONE).exists() or not (out / "extra_metrics.csv").is_file() or em.csv_folder(out).exists():
        return False   # its CSV folder is deleted once it is on Drive
    try:
        meta = json.loads((out / "run_meta.json").read_text(encoding="utf-8"))
        right = pd.read_csv(out / "extra_metrics_frames.csv")["3DPCK@150"] * len(em.BODY12) / 100
        if ((right - right.round()).abs() > 0.01).any():   # a share of 17 joints: scored before the face was left out
            return False
        groups, again = finished_units(out)
        a = rmc.build_parser().parse_args(["run", *job["argv"], "--out", str(out)])
        return (not again and sum(len(u) for _, _, u in groups) == job["units"]
                and all(set(job["methods"]) <= set(m) for _, m, _ in groups)
                and settings_key(meta) == settings_key(meta_of_args(a))
                and ("muc" not in job["methods"] or meta.get("muc_revision") == PAIR_REVISION))
    except (OSError, ValueError, KeyError):
        return False


def send(job):
    """The CSV folder of a scored pair -> Drive folder metrics_<seq>_<camA>_<camB>_<KIND>."""
    from drive_hook import HookError
    out = Path(job["out"])
    d = json.loads((out / DONE).read_text())
    for i in range(3):
        if not d["ok"] or not em.csv_folder(out).is_dir():   # the folder is deleted once all of it is on Drive
            break
        try:
            em.send_csvs(out, job["hook"], job["hook_folder"])
        except (OSError, RuntimeError) as e:   # what was sent is gone from here: trying again goes on
            if i == 2 or isinstance(e, HookError):   # the web app refused (quota, key)
                raise
            time.sleep(10 * (i + 1))
    (out / DONE).write_text(json.dumps({**d, "sent": True}))
    return {k: d[k] for k in ("ok", "none", "lost")}


def waits_for_drive(job):
    try:
        d = json.loads((Path(job["out"]) / DONE).read_text())
        return d["settings"] == job["settings"] and not d["lost"] and not d["sent"]
    except (OSError, ValueError, KeyError):
        return False


def run_pair(job):
    """One camera pair, both directions, every person. Never raises. -> units scored, without a track or frame, scored
    without Kineo (lost), error."""
    out, t0, res = Path(job["out"]), time.time(), {"ok": 0, "none": 0, "lost": 0, "error": ""}
    Path(job["logs"]).mkdir(parents=True, exist_ok=True)
    with open(Path(job["logs"]) / f"w{os.getpid()}.log", "a", encoding="utf-8", buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        print(f"\n==== {job['name']}")
        try:
            if job.get("hook") and waits_for_drive(job):   # scored before, only the upload failed
                return {**res, **send(job), "seconds": time.time() - t0}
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
                    res["lost"] += not good.all()   # rows of a method that failed alone: --kineo-may-fail
                elif any(t in s for s in g.status for t in NO_RESULT):
                    res["none"] += 1
                else:
                    res["error"] = g.status.iloc[0]
            if res["ok"]:
                em.score(out)
            for d in ("per_frame", "runs", *([em.csv_folder(out).name] if job["summary"] else [])):
                shutil.rmtree(out / d, ignore_errors=True)
            (out / "extra_metrics_frames.csv").unlink(missing_ok=True)
            if not res["error"]:
                (out / DONE).write_text(json.dumps({"settings": job["settings"], **res, "sent": False}))
                if job.get("hook"):
                    send(job)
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


def unit_rows(pair_dirs):
    """One row per unit and method of pair_dirs. A method that gave nothing has no numbers but its error."""
    rows = []
    for d in map(Path, pair_dirs):
        if (d / "extra_metrics.csv").is_file():
            t = pd.read_csv(d / "extra_metrics.csv")
            rows.append(t.loc[t.person != "ALL", [*UNIT, "method", "frames", *em.METRICS]])
            r = read_results(d)
            bad = r[r.status.astype(str).str.startswith("error") & r["method"].notna()]
            kept = rows[-1][UNIT].drop_duplicates()
            rows.append(bad[["sequence", "person", "master", "slave", "method"]].assign(error=bad.status).merge(
                kept, on=["sequence", "person", "master", "slave"]))
    rows = [r for r in rows if len(r)]
    return pd.concat(rows, ignore_index=True).reindex(columns=[*UNIT, "method", "frames", *em.METRICS, "error"]) \
        if rows else pd.DataFrame(columns=[*UNIT, "method", "frames", *em.METRICS, "error"])


def total_table(units):
    """Per sequence, then ALL: every method on the units that all of them scored, so on the same frames. Means are over
    frames, medians and shares over units (person, master, slave). lost: units left out because this method failed."""
    out = []
    for mask, g in units.groupby("mask"):
        for seq, s in [*g.groupby("sequence"), ("ALL", g)]:
            w = {m: t.set_index(UNIT) for m, t in s.groupby("method", sort=False)}
            good = {m: t.index[t.MPJPE.notna()] for m, t in w.items()}
            common = None
            for ix in good.values():
                common = ix if common is None else common.intersection(ix)
            mono = w[em.MONO].loc[common]
            for m in sorted(w, key=lambda m: (m != em.MONO, m)):
                t = w[m].loc[common]
                rec = {"mask": mask, "sequence": seq, "method": m, "units": len(t), "lost": len(w[m]) - len(good[m]),
                       "frames": t.frames.sum(), **{k: (t[k] * t.frames).sum() / max(t.frames.sum(), 1) for k in em.METRICS}}
                for k in ("MPJPE", "PA-MPJPE"):
                    worse = t[k] - mono[k]
                    rec.update({f"median {k}": t[k].median(), f"{k} worse than mono %": 100 * (worse > 0).mean(),
                                f"{k} >10 mm worse %": 100 * (worse > 10).mean()})
                out.append(rec)
    return pd.DataFrame(out)


def total(argv):
    ap = argparse.ArgumentParser(prog="all_pairs_csv.py total", allow_abbrev=False)
    ap.add_argument("dir", help="folder with one sub-folder per sequence, made with --summary")
    ap.add_argument("--drive-hook")
    ap.add_argument("--drive-folder-id", metavar="ID")
    a = ap.parse_args(argv)
    files = sorted(Path(a.dir).glob(f"*/{UNITS}"))
    files = [f for f in files if f.parent.name != "tong_hop"]
    units = pd.concat([pd.read_csv(f) for f in files], ignore_index=True) if files else pd.DataFrame()
    if units.empty:
        sys.exit(f"{a.dir}: no finished sequence yet")
    out = Path(a.dir) / "tong_hop"
    out.mkdir(exist_ok=True)
    units.to_csv(out / UNITS, index=False)
    t = total_table(units)
    t.round(4).to_csv(out / "tong_hop.csv", index=False)
    print(f"{units.sequence.nunique()} sequence(s), {units.drop_duplicates(['sequence', 'master', 'slave']).shape[0]} "
          f"ordered camera pairs; per sequence in {out}/tong_hop.csv")
    print(t[t.sequence == "ALL"].drop(columns="sequence").round(1).T.to_string(header=False), flush=True)
    if a.drive_hook:
        from drive_hook import DriveHook, upload_dir
        upload_dir(DriveHook(a.drive_hook, a.drive_folder_id), out, Path(a.dir).resolve().name, keep=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["total"]:
        return total(argv[1:])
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
    ap.add_argument("--summary", action="store_true", help="only OUT/units.csv, no per-frame CSV (see total above)")
    ap.add_argument("--folders", metavar="KIND", help="one Drive folder per camera pair, metrics_<seq>_<camA>_<camB>_KIND, "
                                                      "with aria01 and aria02 (needs --drive-hook)")
    ap.add_argument("--ablation", action="store_true", help="with --folders: as in extra_metrics.py run")
    ap.add_argument("--sensitivity", action="store_true", help="with --folders: as in extra_metrics.py run")
    ap.add_argument("--drive-hook", help="url=/key= file of the web app; without it the CSVs stay on this machine")
    ap.add_argument("--drive-folder-id", metavar="ID")
    ap.add_argument("--drive-name", help="Drive folder (default: <seq>_<last method>)")
    a, rest = ap.parse_known_args(argv)
    clash = [x for x in rest if x.split("=")[0] in OWN_BY_SWEEP]
    if clash:
        ap.error(f"{' '.join(clash)}: set by this script")
    if a.summary and a.drive_hook:
        ap.error("--summary: send the summary with: all_pairs_csv.py total DIR --drive-hook FILE")
    if a.folders and (a.summary or a.drive_name or not a.drive_hook):
        ap.error("--folders needs --drive-hook, without --summary or --drive-name")
    if (a.ablation or a.sensitivity) and not a.folders:
        ap.error("--ablation / --sensitivity need --folders")
    a.methods = em.add_methods(a.methods, a.ablation, a.sensitivity, not a.keep_depth_flag) if a.folders else a.methods
    if any(m.split("@")[0] == "kineo" for m in a.methods):
        rest.append("--kineo-may-fail")
    name = a.drive_name or f"{a.seq}_{a.folders or a.methods[-1].split('@')[0]}"
    out = Path(a.out or f"output_assoc/{name}_all")
    out.mkdir(parents=True, exist_ok=True)
    hook = None
    if a.drive_hook:   # a wrong hook must stop here, not after the scoring
        from drive_hook import DriveHook
        hook = DriveHook(a.drive_hook, a.drive_folder_id)
        print(f"CSVs will go to Drive: {hook.check()} / "
              + (f"metrics_{a.seq}_<camA>_<camB>_{a.folders}" if a.folders else name), flush=True)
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
        # --folders: both persons, also where the segments file lists one (002_hugging), as run_all_at_once.sh does
        persons = ["aria01", "aria02"] if a.folders else sorted({u["person"] for u in us})
        v += [x for p in persons for x in ("--split", f"{p}={p}:{ca},{cb}")]
        v += (["--mask", str(mask)] if mask.is_file() else []) + ["--methods", *a.methods]
        jobs.append({"name": f"{seq}_{ca}_{cb}", "out": str(out / f"{ca}_{cb}"), "logs": str(out / "logs"), "argv": v,
                     "summary": a.summary,
                     "settings": settings(v + ["--summary"] * a.summary, [cfg, a.config] + ([mask] if mask.is_file() else []))})
        if a.folders:
            jobs[-1].update(out=f"output_assoc/{seq}_{ca}_{cb}_{a.folders}", hook=a.drive_hook,
                            hook_folder=a.drive_folder_id, methods=a.methods, units=2 * len(persons))
    todo = [j for j in jobs if not is_done(j)]
    who = "aria01 + aria02" if a.folders else " + ".join(sorted({u["person"] for us in pairs.values() for u in us}))
    print(f"{seq}: {len(jobs)} camera pairs (both directions, {who}), "
          f"{len(jobs) - len(todo)} done before, {len(todo)} to run; methods {' '.join(a.methods)}; logs in {out}/logs", flush=True)
    for v in THREAD_VARS:   # read when a worker imports numpy
        os.environ.setdefault(v, "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    t0, failed, useless, unsent = time.time(), {}, 0, 0
    if todo:
        with ProcessPoolExecutor(a.n_workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_pair, j): j["name"] for j in todo}
            for i, f in enumerate(as_completed(futures), 1):
                r = f.result()
                if r["error"]:
                    failed[futures[f]] = r["error"]
                refused = r["error"].startswith("HookError")   # scored, but Drive takes no more today: go on scoring
                unsent += refused
                useless += bool(r["error"]) and not refused or 0 < r["ok"] == r["lost"]
                left = (time.time() - t0) / i * (len(todo) - i) / 60
                print(f"{i}/{len(todo)} {futures[f]}: {r['ok']} ok, {r['none']} without a track or frame"
                      + (f", {r['lost']} WITHOUT KINEO" if r["lost"] else "")
                      + (f", FAILED: {r['error'][:200]}" if r["error"] else "") + f" (about {left:.0f} min left)", flush=True)
                if useless == i == 5:
                    pool.shutdown(wait=True, cancel_futures=True)
                    sys.exit("The first 5 camera pairs all failed (Kineo's own messages: OUT/logs and output_kineo/predictions/"
                             "*.log): fix that and run the same command again.")
    if a.folders:   # for all_pairs_csv.py total, also when some pair is missing
        unit_rows([j["out"] for j in jobs]).to_csv(out / UNITS, index=False)
    if unsent and unsent == len(failed):
        sys.exit(f"{unsent} camera pair(s) are scored but the web app refused their CSVs: {list(failed.values())[0]} "
                 "Run the same command again later (daily quota: after a day): they are only sent.")
    if failed:
        sys.exit(f"{len(failed)} camera pair(s) failed" + ("" if a.folders else ", nothing sent to Drive") + ". Run the same "
                 f"command again: only these are run. {list(failed.items())[:3]}")
    if a.folders:
        lost = [Path(j["out"]).name for j in todo if json.loads((Path(j["out"]) / DONE).read_text())["lost"]]
        if lost:
            print(f"{len(lost)} pair(s) without some Kineo result, tried again by the same command: {', '.join(lost)}")
        print(f"{seq} {a.folders}: all {len(jobs)} camera pairs are on Drive", flush=True)
        return
    n = {k: sum(json.loads((Path(j["out"]) / DONE).read_text()).get(k, 0) for j in jobs) for k in ("ok", "none", "lost")}
    if n["lost"]:
        print(f"{n['lost']} of {n['ok']} units have no Kineo result; the same command tries them again", flush=True)
    if a.summary:
        units = unit_rows([j["out"] for j in jobs])
        units.to_csv(out / UNITS, index=False)
        print(f"{n['ok']} units (person, master, slave) scored, {n['none']} without a track or frame -> {out / UNITS}",
              flush=True)
        if len(units):
            print(total_table(units).query("sequence == 'ALL'").drop(columns="sequence").round(1).T.to_string(
                header=False), flush=True)
        return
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
