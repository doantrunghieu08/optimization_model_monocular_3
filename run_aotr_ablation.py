"""AOTR ablation on one Harmony4D sequence: every variant scored on the SAME pairs and frames.

Each ablation variant is a method label of run_method_comparison.py (`aotr@key=value`), so all
variants share one pose export per pair, one config_sha and one results table. report_c123.py
then prints the `### ABLATION` tables (variant - full AOTR, cluster-bootstrap CI) by itself.

Cameras: only cameras whose WHAM pkl AND tracking_results*.pth are on disk are used (and, under
EXT=1, that have an extrinsic in the YAML). A camera without tracking_results*.pth has no 2D, so
AOTR would silently switch to its 3D surrogate, which is a different method; such cameras are
listed in plan.json and skipped. By default 8 cameras, evenly spaced over the usable ids.

Typical use (repo root, venv311):
  venv311/bin/python run_aotr_ablation.py 003_mma5 --dry-run           # plan only: cameras, units, commands
  venv311/bin/python run_aotr_ablation.py 003_mma5 --smoke             # 1 pair, prints peak RAM per worker
  venv311/bin/python run_aotr_ablation.py 003_mma5 --n-workers 3       # Mac (<= 3 workers, 16 GB)
  venv311/bin/python run_aotr_ablation.py <seq> --n-workers 16         # RunPod
Then:
  venv311/bin/python output/method_comparison/analysis/scripts/ablation.py output/ablation/<seq> masked
  venv311/bin/python output/method_comparison/analysis/scripts/report_c123.py --seq <seq> output/ablation/<seq>

Resume: run the same command again (finished pairs are skipped). The number of workers is fixed
by the first run (plan.json); changing it would duplicate rows (see runpod/reshard_resume.py).
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_method_comparison import _local_or, build_units, parse_method  # noqa: E402

# (label, what is removed). Labels already in report_c123.ABLATION_NOTES are kept verbatim.
VARIANTS = [
    ("aotr", "AOTR đầy đủ (tham chiếu)"),
    ("aotr@fixed_alpha=0.5", "− tối ưu và kiểm tra giảm cost (α = 0.5 cố định)"),
    ("aotr@observed_prior_weight=0,unobserved_prior_weight=0", "− toàn bộ prior (chỉ còn reprojection)"),
    ("aotr@unobserved_prior_weight=0.0001", "− observability (prior đẳng hướng 1e-4)"),
    ("aotr@huber_delta_normalized=1000000", "− Huber (bình phương tối thiểu)"),
    ("aotr@alignment_median_max_m=1000,alignment_q75_max_m=1000", "− cổng sai số căn chỉnh thân"),
    ("aotr@max_cross_view_bone_angle_deg=null", "− cổng góc xương giữa 2 view"),
    ("aotr@min_bone_direction_cos=-1.0", "− lọc xương ngược hướng"),
    ("aotr@temporal_alignment_fallback=false", "− fallback căn chỉnh theo thời gian"),
    ("aotr@use_mesh_visibility=false", "− visibility ray casting trên mesh (vote 2D giữ nguyên)"),
    ("aotr@sequence_stability={enabled: false}", "− làm mượt chuỗi"),
    ("naive", "baseline: trung bình 50/50"),
    ("adaptive_naive", "baseline: trộn có trọng số, chung cổng/FK/làm mượt"),
]
SETS = {
    "full": [label for label, _ in VARIANTS],
    # C1 claims only: optimization, prior, observability, Huber, visibility, smoothing (+ naive).
    "core": ["aotr", "aotr@fixed_alpha=0.5", "aotr@observed_prior_weight=0,unobserved_prior_weight=0",
             "aotr@unobserved_prior_weight=0.0001", "aotr@huber_delta_normalized=1000000",
             "aotr@use_mesh_visibility=false", "aotr@sequence_stability={enabled: false}", "naive"],
    "gates": ["aotr", "aotr@alignment_median_max_m=1000,alignment_q75_max_m=1000",
              "aotr@max_cross_view_bone_angle_deg=null", "aotr@min_bone_direction_cos=-1.0",
              "aotr@temporal_alignment_fallback=false"],
}


def usable_cameras(brute, ext):
    """{cam_id: reason} for every camera of the first segment; reason None = usable."""
    status = {}
    for cam in brute["segments"][0]["cameras"]:
        pkl = _local_or(cam, "pkl")
        if not pkl or not Path(str(pkl)).is_file():
            status[cam["id"]] = "pkl không có trên đĩa"
        elif not sorted(Path(pkl).parent.glob("tracking_results*.pth")):
            status[cam["id"]] = "thiếu tracking_results*.pth (không có 2D -> AOTR chạy 3D surrogate)"
        elif ext and not cam.get("extrinsic"):
            status[cam["id"]] = "thiếu extrinsic trong YAML (EXT=1 cần để chấm MPJPE)"
        else:
            status[cam["id"]] = None
    return status


def spread(ids, n):
    """n ids evenly spaced over the sorted list (all of them when n <= 0 or n >= len)."""
    ids = sorted(ids)
    if n <= 0 or n >= len(ids):
        return ids
    return [ids[round(i * len(ids) / n)] for i in range(n)]


def peak_rss_mb():
    """Largest RSS of any finished child (ru_maxrss: bytes on macOS, KiB on Linux)."""
    r = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seq", help="sequence name, e.g. 003_mma5 (reads configs/<seq>.yml)")
    ap.add_argument("--brute", help="sequence YAML (default configs/<seq>.yml)")
    ap.add_argument("--config", default="configs/pipeline.yml")
    ap.add_argument("--out", help="default output/ablation/<seq>")
    ap.add_argument("--mask", help="identity mask JSON (default configs/identity_mask_<seq>.json if present)")
    ap.add_argument("--cams", nargs="+", help="explicit cameras (still checked for pkl/2D/extrinsic)")
    ap.add_argument("--n-cams", type=int, default=8, help="cameras kept, evenly spaced (0 = all usable)")
    ap.add_argument("--persons", nargs="+", default=["aria01", "aria02"])
    ap.add_argument("--set", choices=sorted(SETS), default="full", help="variant set (default full)")
    ap.add_argument("--n-workers", type=int, default=3, help="shards; fixed after the first run")
    ap.add_argument("--parallel", type=int, help="workers running at once (default = --n-workers)")
    ap.add_argument("--no-ext", action="store_true", help="score without real extrinsics (EXT=0)")
    ap.add_argument("--smoke", action="store_true", help="run 1 pair into <out>_smoke and print peak RAM")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    os.chdir(ROOT)
    ext = not a.no_ext
    brute_path = Path(a.brute or f"configs/{a.seq}.yml")
    brute = yaml.safe_load(brute_path.read_text(encoding="utf-8"))
    out = Path(a.out or f"output/ablation/{a.seq}")
    if a.smoke:
        out = out.with_name(out.name + "_smoke")
    labels = SETS[a.set]
    for label in labels:
        parse_method(label)  # fail now on a malformed label, not after hours of fusion

    status = usable_cameras(brute, ext)
    usable = [c for c, why in status.items() if why is None]
    if a.cams:
        bad = {c: status.get(c, "không có trong YAML") for c in a.cams if status.get(c, "x") is not None}
        if bad:
            raise SystemExit(f"camera không dùng được: {bad}")
        cams = sorted(a.cams)
    else:
        cams = spread(usable, a.n_cams)
    if len(cams) < 2:
        raise SystemExit(f"cần ít nhất 2 camera dùng được; trạng thái: {status}")

    # Filtered YAML: same segments, only the chosen cameras. A YAML with one segment per person
    # gets --segments (its own target_person); a single-segment YAML gets --persons.
    segs = brute["segments"]
    multi = len(segs) > 1
    if multi:
        segs = [s for s in segs if s.get("target_person", "aria01") in a.persons]
    filtered = {**brute, "segments": [{**s, "cameras": [c for c in s["cameras"] if c["id"] in cams]} for s in segs]}
    who = (["--segments", *[s["name"] for s in segs]] if multi else ["--persons", *a.persons])
    units = build_units(filtered, None, None if multi else a.persons, [s["name"] for s in segs] if multi else None)

    mask = a.mask or (f"configs/identity_mask_{a.seq}.json" if Path(f"configs/identity_mask_{a.seq}.json").is_file() else None)
    n_workers = len(units) if a.smoke else a.n_workers
    workers = [0] if a.smoke else list(range(n_workers))
    parallel = 1 if a.smoke else (a.parallel or n_workers)

    plan = {"seq": a.seq, "brute": str(brute_path), "config": a.config, "ext": ext, "mask": mask,
            "cameras": cams, "skipped_cameras": {c: why for c, why in status.items() if why},
            "unused_usable_cameras": [c for c in usable if c not in cams],
            "persons": [s.get("target_person") for s in segs] if multi else a.persons,
            "units": len(units), "n_workers": n_workers, "set": a.set,
            "variants": {label: dict(VARIANTS)[label] for label in labels}}
    plan_path = out / "plan.json"
    if plan_path.exists() and not a.dry_run:
        old = json.loads(plan_path.read_text(encoding="utf-8"))
        for key in ("cameras", "n_workers", "variants", "ext"):
            if old.get(key) != plan.get(key):
                raise SystemExit(f"{out} đã chạy với {key}={old.get(key)}, lần này {plan.get(key)}. "
                                 "Resume phải giữ nguyên; dùng --out khác (hoặc reshard_resume.py cho n_workers).")

    brute_out = out / f"{a.seq}_ablation.yml"
    base = [sys.executable, "run_method_comparison.py", "run", "--brute", str(brute_out),
            "--config", a.config, "--out", str(out), "--methods", *labels, *who,
            "--n-workers", str(n_workers)] + (["--mask", mask] if mask else [])

    print(f"[ablation] {a.seq}: {len(cams)} camera {cams}")
    for c, why in plan["skipped_cameras"].items():
        print(f"[ablation]   bỏ {c}: {why}")
    print(f"[ablation] {len(units)} cặp x {len(labels)} nhãn ({a.set}), EXT={int(ext)}, mask={mask or 'không (chỉ unmasked)'}")
    print(f"[ablation] {n_workers} shard, chạy song song {parallel}" + (" (smoke: chỉ shard 0 = 1 cặp)" if a.smoke else ""))
    if a.dry_run:
        print("[ablation] lệnh worker 0:\n  " + " ".join(repr(x) if " " in x or "{" in x else x for x in base + ["--worker", "0"]))
        print(json.dumps(plan, indent=1, ensure_ascii=False))
        return

    out.mkdir(parents=True, exist_ok=True)
    brute_out.write_text(yaml.safe_dump(filtered, sort_keys=False, allow_unicode=True), encoding="utf-8")
    plan_path.write_text(json.dumps(plan, indent=1, ensure_ascii=False), encoding="utf-8")
    env = {**os.environ, "EXT": "1" if ext else "0"}

    t0, running, codes = time.time(), {}, {}
    queue = list(workers)
    while queue or running:
        while queue and len(running) < parallel:
            k = queue.pop(0)
            log = open(out / f"w{k}.log", "a", encoding="utf-8")  # append: analyze_* parse every w*.log
            running[k] = (subprocess.Popen(base + ["--worker", str(k)], stdout=log, stderr=subprocess.STDOUT, env=env), log)
            print(f"[ablation] w{k} bắt đầu ({time.strftime('%H:%M:%S')})", flush=True)
            if queue:
                time.sleep(5)  # stagger: every worker rewrites run_meta.json at start-up
        for k, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                codes[k] = proc.returncode
                del running[k]
                print(f"[ablation] w{k} xong, mã {proc.returncode}, {round(time.time() - t0)} s", flush=True)
        time.sleep(2)

    failed = {k: c for k, c in codes.items() if c != 0}
    print(f"[ablation] xong sau {round(time.time() - t0)} s; RAM đỉnh của 1 worker ≈ {peak_rss_mb():.0f} MB"
          + (f"; worker lỗi {failed} (xem w*.log, errors.log)" if failed else ""))
    print(f"  {sys.executable} output/method_comparison/analysis/scripts/ablation.py {out} masked")
    print(f"  {sys.executable} output/method_comparison/analysis/scripts/report_c123.py --seq {a.seq} {out}")


if __name__ == "__main__":
    main()
