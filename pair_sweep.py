"""Camera pairs already run, remembered on Google Drive, and the sweep over every pair of many sequences.

The destination folder on Drive holds one text file per sequence, _done_<sequence>.jsonl (the "done file"). After the
results of a pair are on Drive, one line is added: the units (person, master, slave), the methods, and a fingerprint of
the settings. `extra_metrics.py run --drive-hook` and `extra_metrics.py sweep` read it first and leave out the units
that are there with the same settings and every method asked for, whichever machine ran them.

A unit whose person has no track in one of the two cameras gives no numbers and never will: it is recorded too ("none").
Any other failure (disk full, missing file, ...) is not recorded, so it is run again. Guide: docs/extra_metrics.md
"""
import argparse
import contextlib
import hashlib
import itertools
import json
import multiprocessing
import os
import shutil
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import yaml

from drive_hook import DriveHook, OldWebApp, upload_dir
from extra_metrics import BODY12

REPO = Path(__file__).resolve().parent
# Failures that depend only on the data of the pair: running it again gives the same answer.
NO_RESULT = ("Cannot read person payload", "frames fell back to Master")
SETTINGS = ("config_sha", "ext", "mask_margin_mm", "masked_only", "unmasked_only", "use_pair_modes")
MAX_FAILURES = 5   # pairs failing in a row (disk full, Drive unreachable, ...): stop instead of failing them all
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")


# ----------------------------------------------------------------------------- done file
def settings_key(meta):
    """Fingerprint of what changes the numbers of a unit, from run_meta.json (or run_meta of the run to come). The scored
    joints are part of it: CSVs from before the face joints were left out (17 joints) do not count as done."""
    keep = {**{k: meta.get(k) for k in SETTINGS}, "mask": bool(meta.get("mask")), "joints": BODY12}
    return hashlib.sha1(json.dumps(keep, sort_keys=True).encode()).hexdigest()[:12]


def meta_of_args(a):
    """The run_meta.json fields used by settings_key for a run about to start (a = parsed run arguments)."""
    from config_loader import load_config
    from evaluation_pipeline.extrinsics import ext_enabled
    from run_method_comparison import config_fingerprint
    path = Path(a.config)
    return {"config_sha": config_fingerprint(load_config(path)), "ext": ext_enabled(), "mask": a.mask,
            "mask_margin_mm": a.mask_margin, "masked_only": bool(a.masked_only),
            "unmasked_only": bool(a.unmasked_only), "use_pair_modes": a.use_pair_modes}


def mask_digest(paths, sequence, margin):
    """Fingerprint of the frames the identity masks leave out in this sequence ("" without a mask). Only used to warn:
    a mask made on another machine may differ by rounding."""
    out = []

    def walk(node, where):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, (*where, k))
        elif node is not None and node > margin:
            out.append(where)

    for p in paths or []:
        data = json.loads(Path(p).read_text(encoding="utf-8"))
        for part in ("margins", "track_margins"):
            walk({k: v for k, v in (data.get(part) or {}).items() if sequence in k}, (part,))
    return hashlib.sha1(json.dumps(sorted(out)).encode()).hexdigest()[:12] if paths else ""


def done_units(lines, settings, methods):
    """{(person, master, slave): mask digest} of the units recorded with these settings and at least these methods."""
    have = {}
    for ln in lines:
        if ln.get("settings") == settings:
            for person, master, slave, _ in ln["units"]:
                have.setdefault((person, master, slave), {}).update(dict.fromkeys(ln["methods"], ln.get("mask", "")))
    return {u: list(got.values())[-1] for u, got in have.items() if set(methods) <= set(got)}


def read_results(out_dir):
    tables = [pd.read_csv(f) for f in sorted(Path(out_dir).glob("results_w*.csv"))]
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def finished_units(out_dir):
    """[(sequence, methods, [[person, master, slave, "ok" | "none"], ...])] and the units to run again."""
    res = read_results(out_dir)
    meta = json.loads((Path(out_dir) / "run_meta.json").read_text(encoding="utf-8"))
    groups, again = {}, []
    if not res.empty:
        res["status"] = res.status.astype(str)
        for (seq, person, master, slave), g in res.groupby(["sequence", "person", "master", "slave"], sort=False):
            ok = g[g.status.str.startswith("ok")]
            if len(ok):
                key, state = (seq, tuple(sorted(set(ok.method)))), "ok"
            elif any(t in s for s in g.status for t in NO_RESULT):
                key, state = (seq, tuple(sorted(meta["methods"]))), "none"
            else:
                again.append((person, master, slave, g.status.iloc[0]))
                continue
            groups.setdefault(key, []).append([person, master, slave, state])
    return [(seq, methods, units) for (seq, methods), units in groups.items()], again


def mark_done(out_dir, hook, folder_id="", file=""):
    """Record the finished units of a run on Drive, after its files are there. The web app forgets the lines of a result
    folder that was deleted, so deleting it is enough to have its pairs run again. -> units to run again."""
    meta = json.loads((Path(out_dir) / "run_meta.json").read_text(encoding="utf-8"))
    groups, again = finished_units(out_dir)
    for seq, methods, units in groups:
        hook.done(seq, add={"settings": settings_key(meta), "methods": methods, "units": units,
                            "mask": mask_digest(meta.get("mask"), seq, meta.get("mask_margin_mm") or 0),
                            "folder": folder_id, "file": file, "commit": meta.get("commit"),
                            "time": time.strftime("%Y-%m-%d %H:%M")})
    return again


def done_lines(units, hook):
    """{sequence: lines of its done file}. Only the web app calls run in threads: the config loader is not thread-safe."""
    seqs = sorted({u["sequence"] for u in units})
    with ThreadPoolExecutor(8) as pool:
        return dict(zip(seqs, pool.map(hook.done, seqs)))


def split_done(units, a, lines, log=print):
    """(units left to run, units already on Drive). a: parsed run arguments, lines: done_lines(). A camera pair is left
    out only when every person asked for is done: its CSV holds all of them."""
    settings, by_seq = settings_key(meta_of_args(a)), {}
    for u in units:
        by_seq.setdefault(u["sequence"], []).append(u)
    left, done, stale = [], [], set()
    for seq, us in by_seq.items():
        have = done_units(lines[seq], settings, a.methods)
        now = mask_digest(a.mask, seq, a.mask_margin) if have else ""
        pairs = {}
        for u in us:
            pairs.setdefault((u["A"]["id"], u["B"]["id"]), []).append(u)
        for (master, slave), group in pairs.items():
            masks = [have.get((u["person"], master, slave)) for u in group]
            (left if None in masks else done).extend(group)
            if None not in masks and set(masks) != {now}:
                stale.add(seq)
    for seq in sorted(stale):
        log(f"WARNING: {seq}: pairs on Drive were scored with another identity mask than {a.mask}. If the mask was "
            "rebuilt on purpose, run them again with --redo.")
    return left, done


# ----------------------------------------------------------------------------- sweep
OWN_BY_SWEEP = ("--brute", "--split", "--persons", "--worker", "--fresh", "--redo-masters", "--keep-per-frame",
                "--mask", "--score", "--runs-root")


def sequence_files(segments_file, patterns, configs_dir, need_mask):
    """[(sequence, config, mask)] of the sequences of a segments file; stops when one is not prepared."""
    from preprocessing_data.segments import load_segments, select
    names, unknown = select(list(load_segments(segments_file)[0]), patterns)
    if unknown:
        raise SystemExit(f"--seq {unknown}: no such sequence in {segments_file}")
    out = [(n, Path(configs_dir) / f"{n}.yml", Path(configs_dir) / f"identity_mask_{n}.json") for n in names]
    lacking = [n for n, cfg, mask in out if not cfg.is_file() or (need_mask and not mask.is_file())]
    if lacking:
        raise SystemExit(f"{len(lacking)} sequence(s) have no config or identity mask in {configs_dir}/ yet. Prepare "
                         f"them first:\n  python run_gvhmr_pipeline.py --segments {segments_file} --seq "
                         f"{' '.join(lacking)} --no-run --no-ablations --no-sensitivity --no-report")
    return out


def units_with_data(cfg):
    """Every (person, master, slave) of a config whose GT and both camera files are on this machine."""
    from run_method_comparison import _local_or, build_units
    brute = yaml.safe_load(Path(cfg).read_text(encoding="utf-8"))
    for seg in brute["segments"]:
        gt = _local_or(seg, "ground_truth_dir")
        if not gt or not Path(gt).is_dir():
            raise SystemExit(f"{cfg}: no GT folder on this machine for {seg['name']}; run run_gvhmr_pipeline.py --no-run")
    units = build_units(brute)
    there = {}
    for u in units:
        for cam in (u["A"], u["B"]):
            there.setdefault(cam["id"], os.path.isfile(str(_local_or(cam, "pkl"))))
    gone = sorted(c for c, ok in there.items() if not ok)
    if gone:
        print(f"[sweep] {units[0]['sequence']}: no GVHMR file for {', '.join(gone)}: their pairs are left out")
    return [u for u in units if there[u["A"]["id"]] and there[u["B"]["id"]]]


def sweep_args(argv):
    ap = argparse.ArgumentParser(prog="extra_metrics.py sweep", allow_abbrev=False, epilog="Other options go to "
                                 "run_method_comparison.py run (--masked-only, --mask-margin, --kineo-repo, ...).")
    ap.add_argument("--segments", required=True, metavar="FILE", help="segments file with the sequences")
    ap.add_argument("--seq", nargs="+", help="only these sequences ('0*_grappling2' works); default: all of FILE")
    ap.add_argument("--configs-dir", default="configs", help="where <seq>.yml and identity_mask_<seq>.json are")
    ap.add_argument("--out", required=True, help="results on this machine: OUT/<sequence>/<camA>_<camB>/")
    ap.add_argument("--drive-hook", required=True)
    ap.add_argument("--drive-folder-id", metavar="ID", help="Drive folder with the results and the done files")
    ap.add_argument("--methods", nargs="+", default=["convex_l2"])
    ap.add_argument("--ablation", action="store_true")
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--disable-depth-flag", action="store_true")
    ap.add_argument("--config", default="configs/pipeline.yml")
    ap.add_argument("--n-workers", type=int, default=1, help="camera pairs run at the same time")
    ap.add_argument("--no-zip", action="store_true", help="send every CSV on its own instead of one zip per pair")
    ap.add_argument("--redo", action="store_true", help="run every pair, also those already on Drive")
    ap.add_argument("--dry-run", action="store_true", help="only count what is done and what is left")
    a, rest = ap.parse_known_args(argv)
    clash = [x for x in rest if x.split("=")[0] in OWN_BY_SWEEP]
    if clash:
        ap.error(f"{' '.join(clash)}: set by sweep itself")
    return a, rest


def sweep(argv):
    """Run, score and send every camera pair of the sequences that is not on Drive yet."""
    import extra_metrics as em
    from run_method_comparison import build_parser
    a, rest = sweep_args(argv)
    out = Path(a.out)
    hook = DriveHook(a.drive_hook, a.drive_folder_id)
    print("[sweep] results go to Drive: " + hook.check(), flush=True)
    methods = em.add_methods(a.methods, a.ablation, a.sensitivity, a.disable_depth_flag)
    if a.disable_depth_flag:
        from run_gvhmr_pipeline import NODEPTH_CONFIG, config_without_depth_flag
        out.mkdir(parents=True, exist_ok=True)
        a.config = str(config_without_depth_flag(a.config, out / NODEPTH_CONFIG)[0])
    print("[sweep] methods: " + " ".join(methods), flush=True)

    jobs, n_units, n_done, plan = [], 0, 0, []
    for seq, cfg, mask in sequence_files(a.segments, a.seq, a.configs_dir, "--unmasked-only" not in rest):
        argv_seq = ["run", "--brute", str(cfg), "--config", a.config, *rest]   # rest before --methods: it takes a list
        argv_seq += ["--mask", str(mask)] if mask.is_file() else []
        argv_seq += ["--methods", *methods]
        plan.append((argv_seq, build_parser().parse_args(argv_seq), units_with_data(cfg)))
    try:
        lines = done_lines([u for _, _, units in plan for u in units], hook)   # asked with --redo too: old web app
    except OldWebApp as e:
        raise SystemExit(str(e))
    parts = [(units, []) if a.redo else split_done(units, args, lines) for _, args, units in plan]
    for (argv_seq, _, units), (left, done) in zip(plan, parts):
        n_units, n_done = n_units + len(units), n_done + len(done)
        pairs = {}
        for u in left:   # both directions of a pair together: they read the same two files
            pairs.setdefault(tuple(sorted((u["A"]["id"], u["B"]["id"]))), []).append(u)
        if units:
            print(f"[sweep] {units[0]['sequence']}: {len(units)} units, {len(done)} already on Drive, {len(left)} left "
                  f"in {len(pairs)} camera pairs", flush=True)
        for (ca, cb), us in sorted(pairs.items()):
            seq, persons = us[0]["sequence"], sorted({u["person"] for u in us})
            jobs.append({"name": f"{seq}_{ca}_{cb}", "out": str(out / seq / f"{ca}_{cb}"), "methods": methods,
                         "argv": argv_seq[1:] + ["--segments", us[0]["segment"], "--keep-per-frame"] + [
                             x for p in persons for x in ("--split", f"{p}={p}:{ca},{cb}")],
                         "hook": a.drive_hook, "parent": a.drive_folder_id, "zip": not a.no_zip,
                         "folder": f"metrics_{em.safe_name(out.resolve().name)}_{seq}", "logs": str(out / "logs")})
    print(f"[sweep] {n_units} units (person, master, slave): {n_done} already on Drive, {n_units - n_done} to run in "
          f"{len(jobs)} camera pairs", flush=True)
    if a.dry_run or not jobs:
        return
    failed = run_jobs(jobs, a.n_workers, out)
    write_summary(out)
    if failed:
        raise SystemExit(f"[sweep] {len(failed)} camera pair(s) not finished: {', '.join(failed[:10])}"
                         f"{' ...' if len(failed) > 10 else ''}. Run the same command again: only these are run.")
    print("[sweep] every camera pair is on Drive", flush=True)


def run_jobs(jobs, n_workers, out):
    """Run the pairs in n_workers processes. -> names of the pairs that did not finish."""
    (out / "logs").mkdir(parents=True, exist_ok=True)
    print(f"[sweep] {n_workers} worker(s), log of each: {out}/logs/w<pid>.log", flush=True)
    for v in THREAD_VARS:   # read when a worker imports numpy
        os.environ.setdefault(v, "1")
    os.environ.setdefault("TQDM_DISABLE", "1")
    t0, failed, in_a_row = time.time(), [], 0
    pool = ProcessPoolExecutor(n_workers, mp_context=multiprocessing.get_context("spawn"), max_tasks_per_child=50)
    try:
        futures = {pool.submit(run_pair, j): j["name"] for j in jobs}
        for i, f in enumerate(as_completed(futures), 1):
            name, r = futures[f], f.result()
            in_a_row = in_a_row + 1 if r["error"] else 0
            if r["error"]:
                failed.append(name)
            hours = (time.time() - t0) / i * (len(jobs) - i) / 3600
            print(f"[sweep] {i}/{len(jobs)} {name}: "
                  + (f"FAILED, {r['error'][:300]}" if r["error"] else f"{r['ok']} ok, {r['none']} without a track")
                  + f" ({r['seconds']:.0f} s, about {hours:.1f} h left)", flush=True)
            if in_a_row >= MAX_FAILURES:
                raise SystemExit(f"[sweep] {in_a_row} camera pairs failed in a row, last: {r['error']}\nFix the cause and "
                                 "run the same command again: finished pairs are not run again.")
    except KeyboardInterrupt:
        raise SystemExit("[sweep] stopped. Run the same command again to go on: pairs on Drive are not run again.")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
    return failed


def run_pair(job):
    """One camera pair, both directions, every person, in a worker process. Never raises: the sweep goes on."""
    Path(job["logs"]).mkdir(parents=True, exist_ok=True)
    t0, res = time.time(), {"ok": 0, "none": 0, "error": ""}
    with open(Path(job["logs"]) / f"w{os.getpid()}.log", "a", encoding="utf-8", buffering=1) as log, \
            contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        print(f"\n==== {job['name']}")
        try:
            res.update(_run_pair(job))
        except (Exception, SystemExit) as e:
            traceback.print_exc()
            res["error"] = f"{type(e).__name__}: {e}"
    return {**res, "seconds": time.time() - t0}


def _run_pair(job):
    import extra_metrics as em
    out, argv = Path(job["out"]), list(job["argv"])
    hook = DriveHook(job["hook"], job["parent"])
    if (out / "results_w0.csv").is_file():   # stopped before its files were on Drive: go on from there if possible
        try:
            em.check_finished_units(out, job["methods"])
            fresh = not (out / "per_frame").is_dir()
        except SystemExit:
            fresh = True
        argv += ["--fresh"] if fresh else []
    em.run(argv + ["--out", str(out)])
    folder_id = file = ""
    if read_results(out).status.astype(str).str.startswith("ok").any():
        em.score(out)
        folder_id, _ = hook.folder(job["folder"])
        csvs = em.csv_folder(out)
        if job["zip"]:
            file = f"{job['name']}.zip"
            with zipfile.ZipFile(out / file, "w", zipfile.ZIP_DEFLATED) as z:
                for p in [*sorted(csvs.glob("*.csv")), out / "results_w0.csv", out / "extra_metrics.csv"]:
                    z.write(p, p.name)
            hook.upload(out / file, folder_id)
            (out / file).unlink()
        else:
            upload_dir(hook, csvs, job["folder"])
    again = mark_done(out, hook, folder_id, file)
    # On Drive and recorded: keep only the small tables here (a full sweep would fill the disk otherwise).
    for d in (em.csv_folder(out), out / "per_frame", out / "runs"):
        shutil.rmtree(d, ignore_errors=True)
    (out / "extra_metrics_frames.csv").unlink(missing_ok=True)
    states = [u[3] for _, _, units in finished_units(out)[0] for u in units]
    return {"ok": states.count("ok"), "none": states.count("none"),
            "error": "; ".join(f"{p} {m}->{s}: {why}" for p, m, s, why in again)}


def write_summary(out):
    """OUT/summary.csv: extra_metrics.csv of every pair run on this machine."""
    files = sorted(Path(out).glob("*/*/extra_metrics.csv"))
    if files:
        pd.concat([pd.read_csv(f) for f in files], ignore_index=True).to_csv(Path(out) / "summary.csv", index=False)
        print(f"[sweep] {out}/summary.csv: {len(files)} camera pairs run on this machine", flush=True)
