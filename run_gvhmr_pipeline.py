#!/usr/bin/env python3
"""Một lệnh cho cả quy trình GVHMR của một hay nhiều sequence: dữ liệu -> mask -> chạy song song -> báo cáo.

Với mỗi sequence (configs/<seq>.yml), lần lượt:
  1. tải dữ liệu + gán nhãn người (preprocessing_data.label_persons --persons aria01 aria02); bỏ qua nếu YAML
     đã có pkl_local trỏ tới tệp tồn tại (--relabel để chạy lại; tệp đã tải không tải lại)
  2. kiểm tra dữ liệu: mọi *_local tồn tại, report gán nhãn không lỗi, có GT, có COLMAP (images.txt, scale.npy)
     khi EXT=1; người vắng ở camera nào (các cặp đó sẽ báo "not in camera", bình thường)
  3. identity mask (build_identity_mask.py) -> configs/identity_mask_<seq>.json nếu chưa có (--remask: tạo lại)
  4. trỏ <out>/runs (thư mục tạm của từng cặp) sang ổ local (mặc định /root/runs/<seq> trên pod): nhanh hơn
     khoảng 3,5 lần so với ghi lên volume mạng
  5. chạy N worker run_method_comparison.py song song (EXT=1, mỗi worker 1 luồng, khởi động cách nhau 2 giây),
     in tiến độ + RAM; chạy lại đúng lệnh này thì tiếp tục từ chỗ dừng (cặp đã xong không chạy lại)
Sau mọi sequence: báo cáo (output/method_comparison/analysis/scripts/c123_all.py: summarize, đặc trưng C2,
report_c123, hình C1–C3, trang HTML) cho mọi sequence trong --root (--report-only-run: chỉ các sequence vừa chạy).

Chạy trên pod, từ gốc repo (nên trong tmux hoặc nohup vì chạy hàng giờ):
  venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2
  nohup venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2 005_grappling2 > logs_pipeline.out 2>&1 &
  venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2 --smoke      # chạy thử 1 cặp hợp lệ trước
  venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2 --dry-run    # chỉ in kế hoạch

Số worker mặc định = min(vCPU thật của pod, RAM × 0,8 / 3 GB). Kết quả: output_gvhmr/method_comparison/<seq>_convex_ext.
Thư mục kết quả ghi pipeline.json (số worker, phương pháp): chạy tiếp với số worker hoặc bộ phương pháp khác sẽ bị
từ chối, vì resume chia cặp theo số worker và đánh dấu xong theo cặp (không theo phương pháp).
Ctrl+C / kill: dừng mọi worker; chạy lại cùng lệnh để tiếp tục.
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
REPORT = ROOT / "output" / "method_comparison" / "analysis" / "scripts" / "c123_all.py"
DEFAULT_METHODS = ["naive", "adaptive_naive", "convex_l2", "convex_l2@static_orientation=false"]
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
CHILDREN = []   # worker đang chạy, để dừng khi pipeline bị dừng


def log(msg=""):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}" if msg else "", flush=True)


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)


def show(cmd):
    """Lệnh để in: đường dẫn trong repo viết tương đối (venv311/bin/python, output/...)."""
    return " ".join(rel(c) if os.path.isabs(str(c)) else str(c) for c in cmd)


# ----------------------------------------------------------------------------- tài nguyên
def cpu_limit():
    """vCPU pod thật sự được dùng (giới hạn cgroup); os.cpu_count() có thể là số lõi cả máy chủ."""
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()[:2]
        if q != "max":
            return max(1, int(int(q) / int(p)))
    except (OSError, ValueError):
        pass
    try:
        q = int(open("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read())
        p = int(open("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read())
        if q > 0:
            return max(1, q // p)
    except (OSError, ValueError):
        pass
    return os.cpu_count() or 1


def mem_limit_gb():
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = open(path).read().strip()
            if v != "max" and int(v) < 1 << 50:
                return int(v) / 1e9
        except (OSError, ValueError):
            pass
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemTotal:"):
                return int(ln.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    try:
        return int(subprocess.check_output(["sysctl", "-n", "hw.memsize"]).strip()) / 1e9
    except (OSError, subprocess.CalledProcessError, ValueError):
        return 16.0


def rss_gb(pids):
    """RAM đang dùng của các worker (Linux: /proc; nơi khác, vd macOS: ps)."""
    if not pids:
        return 0.0
    if not os.path.isdir("/proc/self"):
        try:
            outp = subprocess.check_output(["ps", "-o", "rss=", "-p", ",".join(map(str, pids))], text=True)
            return sum(int(x) for x in outp.split()) * 1024 / 1e9
        except (OSError, subprocess.CalledProcessError, ValueError):
            return 0.0
    tot = 0
    for pid in pids:
        try:
            for ln in open(f"/proc/{pid}/status"):
                if ln.startswith("VmRSS:"):
                    tot += int(ln.split()[1]) * 1024
        except OSError:
            pass
    return tot / 1e9


# ----------------------------------------------------------------------------- dữ liệu của sequence
def local_paths(cfg):
    """{khoá: [đường dẫn]} các <key>_local trong YAML (label_persons ghi vào)."""
    out = {}
    for ln in open(ROOT / cfg, encoding="utf-8"):
        m = re.match(r'\s*(?:-\s*)?(\w+_local):\s*"?([^"#]+?)"?\s*$', ln)
        if m:
            out.setdefault(m.group(1), []).append(m.group(2))
    return out


def has_local_data(cfg):
    pk = local_paths(cfg).get("pkl_local", [])
    return bool(pk) and all(os.path.isfile(p) for p in pk)


def data_root(cfg):
    """Thư mục dữ liệu của sequence (…/<seq>), suy từ ground_truth_dir_local (…/<seq>/processed_data/poses3d)."""
    gt = local_paths(cfg).get("ground_truth_dir_local", [])
    return Path(gt[0]).parents[1] if gt else None


def label_report(cfg):
    d = data_root(cfg)
    try:
        return json.load(open(d / "person_labels_report.json")) if d else {}
    except (OSError, ValueError):
        return {}


def absent_persons(cfg):
    """{(người, camera)} mà track không phủ frame nào (cặp chứa nó sẽ báo 'not in camera')."""
    out = set()
    for cam, e in (label_report(cfg).get("cameras") or {}).items():
        for person, n in (e.get("frames_covered") or {}).items():
            if not n:
                out.add((person, cam))
    return out


def check_data(cfg, ext):
    """(ok, [dòng báo cáo]): thiếu tệp / lỗi gán nhãn / thiếu GT / thiếu COLMAP thì không ok."""
    msgs, ok = [], True
    loc = local_paths(cfg)
    missing = [p for ps in loc.values() for p in ps if not os.path.exists(p)]
    if not loc.get("pkl_local"):
        return False, ["YAML chưa có pkl_local (label_persons chưa chạy hoặc lỗi)"]
    if missing:
        ok = False
        msgs.append(f"THIẾU {len(missing)} tệp/thư mục *_local, vd {missing[0]}")
    errs = [(cam, k, str(v)[:120]) for cam, e in (label_report(cfg).get("cameras") or {}).items()
            for k, v in e.items() if "error" in k]
    for cam, k, v in errs:
        msgs.append(f"lỗi gán nhãn {cam} {k}: {v}")
    ok &= not errs
    gt = [Path(p) for p in loc.get("ground_truth_dir_local", [])]
    n_gt = len(list(gt[0].glob("*.npy"))) if gt and gt[0].is_dir() else 0
    msgs.append(f"GT: {n_gt} frame")
    ok &= n_gt > 0
    d = data_root(cfg)
    colmap = d / "colmap" / "workplace" if d else None
    has_colmap = bool(colmap) and all((colmap / f).is_file() for f in ("images.txt", "scale.npy"))
    if ext:
        msgs.append("COLMAP (EXT=1): " + ("đủ images.txt, scale.npy" if has_colmap else f"THIẾU trong {colmap}"))
        ok &= has_colmap
    ab = sorted(absent_persons(cfg))
    if ab:
        msgs.append("người vắng (cặp chứa camera này sẽ báo 'not in camera'): "
                    + ", ".join(f"{p}@{c}" for p, c in ab))
    return ok, msgs


# ----------------------------------------------------------------------------- thư mục kết quả
def done_units(out):
    """{(person, master, slave): trạng thái} đã có trong results_w*.csv (ok thắng nếu lặp)."""
    st = {}
    for f in glob.glob(f"{out}/results_w*.csv"):
        try:
            for r in csv.DictReader(open(f)):
                k, s = (r["person"], r["master"], r["slave"]), str(r.get("status", ""))
                if k not in st or s.startswith("ok"):
                    st[k] = s
        except (OSError, KeyError, csv.Error):
            pass
    return st


def previous_workers(out):
    """Số worker của lần chạy trước: từ pipeline.json, nếu không có thì suy từ tên results_w*/w*.log."""
    try:
        return json.load(open(out / "pipeline.json"))["n_workers"]
    except (OSError, ValueError, KeyError):
        pass
    idx = [int(m.group(1)) for f in os.listdir(out) if (m := re.fullmatch(r"(?:results_)?w(\d+)\.(?:csv|log)", f))]
    return max(idx) + 1 if idx else None


def link_runs(out, runs_root, seq):
    """<out>/runs -> <runs_root>/<seq> (ổ local). Thư mục runs thật còn sót (worker bị giết giữa chừng) được đổi tên
    thành runs_old_<giờ>, không xoá."""
    if not runs_root:
        return "giữ runs/ trên volume"
    target = Path(runs_root) / seq
    target.mkdir(parents=True, exist_ok=True)
    link = out / "runs"
    if link.is_symlink():
        if Path(os.readlink(link)) == target:
            return f"runs -> {target} (đã có)"
        link.unlink()
    elif link.is_dir():
        if any(link.iterdir()):
            old = out / f"runs_old_{time.strftime('%Y%m%d-%H%M%S')}"
            link.rename(old)
            log(f"  runs/ cũ còn dữ liệu dở -> {old.name} (không xoá, có thể xoá tay)")
        else:
            link.rmdir()
    link.symlink_to(target, target_is_directory=True)
    return f"runs -> {target}"


# ----------------------------------------------------------------------------- chạy
def run_step(name, cmd, logfile, dry):
    log(f"  {name}: {show(cmd)}")
    if dry:
        return True
    t0 = time.time()
    with open(logfile, "a", encoding="utf-8") as f:
        f.write(f"\n=== {datetime.datetime.now():%F %T} $ {' '.join(str(c) for c in cmd)}\n")
        f.flush()
        rc = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                            env=dict(os.environ, PYTHONIOENCODING="utf-8")).returncode
    if rc:
        tail = [ln.rstrip() for ln in open(logfile, encoding="utf-8", errors="replace") if ln.strip()][-3:]
        log(f"  LỖI {name} (mã {rc}, {time.time() - t0:.0f} s), xem {rel(logfile)}:")
        for ln in tail:
            log(f"      {ln[:200]}")
        return False
    log(f"  xong {name} ({time.time() - t0:.0f} s)")
    return True


def worker_cmd(a, cfg, mask, out, k, n):
    return [PY, "run_method_comparison.py", "run", "--brute", cfg, "--methods", *a.methods, "--mask", mask,
            "--out", out, "--worker", str(k), "--n-workers", str(n)]


def worker_env(a):
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **{v: str(a.threads) for v in THREAD_VARS})
    if a.ext:
        env["EXT"] = "1"
    else:
        env.pop("EXT", None)
    return env


def stop_children(signum=None, _frame=None):
    alive = [p for p in CHILDREN if p.poll() is None]
    if alive:
        log(f"dừng {len(alive)} worker (chạy lại cùng lệnh để tiếp tục)")
        for p in alive:
            p.terminate()
        deadline = time.time() + 30
        for p in alive:
            try:
                p.wait(max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                p.kill()
    if signum is not None:
        sys.exit(130)


def run_workers(a, seq, cfg, mask, out, n, total):
    """Khởi động n worker (cách nhau a.stagger giây), in tiến độ mỗi a.poll giây; trả về số worker lỗi."""
    env = worker_env(a)
    procs = []
    for k in range(n):
        with open(out / f"w{k}.log", "a", encoding="utf-8") as f:
            p = subprocess.Popen([str(c) for c in worker_cmd(a, cfg, mask, out, k, n)], cwd=ROOT, env=env,
                                 stdout=f, stderr=subprocess.STDOUT)
        procs.append(p)
        CHILDREN.append(p)
        time.sleep(a.stagger)
    log(f"  {n} worker đang chạy (log: {rel(out)}/w<k>.log)")
    t0, last = time.time(), None
    while any(p.poll() is None for p in procs):
        time.sleep(1)
        if time.time() - (last or 0) >= a.poll:
            last = time.time()
            st = done_units(out)
            ok = sum(s.startswith("ok") for s in st.values())
            err = sum(s.startswith("error") for s in st.values())
            alive = [p.pid for p in procs if p.poll() is None]
            el = time.time() - t0
            eta = ""
            if st and len(st) < total and el > 120:
                eta = f", còn khoảng {(total - len(st)) * el / max(len(st) - a._start_done, 1) / 60:.0f} phút"
            log(f"  {seq}: {len(st)}/{total} cặp (ok {ok}, lỗi {err}) · {len(alive)}/{n} worker · "
                f"RAM {rss_gb(alive):.1f} GB{eta}")
    bad = [(k, p.returncode) for k, p in enumerate(procs) if p.returncode]
    for k, code in bad:
        tail = [ln.rstrip() for ln in open(out / f"w{k}.log", encoding="utf-8", errors="replace") if ln.strip()][-2:]
        log(f"  worker {k} thoát mã {code}: {tail[-1][:200] if tail else ''}")
    return len(bad)


def smoke_unit(cfg):
    """Chỉ số cặp đầu tiên mà cả master lẫn slave đều có track của người đó (theo report gán nhãn)."""
    sys.path.insert(0, str(ROOT))
    import yaml
    from run_method_comparison import build_units
    units = build_units(yaml.safe_load(open(ROOT / cfg, encoding="utf-8")))
    ab = absent_persons(cfg)
    for i, u in enumerate(units):
        if (u["person"], u["A"]["id"]) not in ab and (u["person"], u["B"]["id"]) not in ab:
            return i, len(units), u
    return None, len(units), None


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--seq", nargs="+", required=True, metavar="SEQ",
                    help="tên sequence = configs/<SEQ>.yml, hoặc đường dẫn tới một tệp .yml")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS)
    ap.add_argument("--main", default="convex_l2", help="phương pháp chính của báo cáo")
    ap.add_argument("--persons", nargs="+", default=["aria01", "aria02"])
    ap.add_argument("--data-dir", help="thư mục dữ liệu cho label_persons (mặc định inputs/drive)")
    ap.add_argument("--root", default="output_gvhmr/method_comparison", help="nơi đặt thư mục kết quả")
    ap.add_argument("--out-name", default="{seq}_convex_ext", help="tên thư mục kết quả")
    ap.add_argument("--workers", type=int, help="mặc định min(vCPU, RAM×0,8/--gb-per-worker)")
    ap.add_argument("--gb-per-worker", type=float, default=3.0, help="RAM mỗi worker (đo được 2–2,9 GB)")
    ap.add_argument("--threads", type=int, default=1, help="luồng mỗi worker (OMP/MKL/OPENBLAS)")
    ap.add_argument("--runs-dir", default="/root/runs" if os.access("/root", os.W_OK) else "",
                    help="ổ local cho thư mục tạm của từng cặp ('' = giữ trên volume)")
    ap.add_argument("--no-ext", dest="ext", action="store_false", help="chấm bằng EXT=0 (mặc định EXT=1)")
    ap.add_argument("--relabel", action="store_true", help="chạy lại label_persons dù đã có dữ liệu")
    ap.add_argument("--remask", action="store_true", help="tạo lại identity mask")
    ap.add_argument("--smoke", action="store_true", help="chỉ chạy 1 cặp hợp lệ vào <seq>_smoke rồi dừng")
    ap.add_argument("--no-run", action="store_true", help="chỉ chuẩn bị (dữ liệu, mask, liên kết runs)")
    ap.add_argument("--no-report", action="store_true", help="không làm báo cáo sau khi chạy")
    ap.add_argument("--report-only-run", action="store_true",
                    help="báo cáo chỉ các sequence vừa chạy (mặc định: mọi sequence trong --root)")
    ap.add_argument("--stagger", type=float, default=2.0, help="giây giữa hai lần khởi động worker")
    ap.add_argument("--poll", type=float, default=60.0, help="giây giữa hai dòng tiến độ")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in kế hoạch, không chạy gì")
    a = ap.parse_args()
    signal.signal(signal.SIGTERM, stop_children)
    signal.signal(signal.SIGINT, stop_children)

    cpus, mem = cpu_limit(), mem_limit_gb()
    n_auto = max(1, min(cpus, int(mem * 0.8 / a.gb_per_worker)))
    n = a.workers or n_auto
    root = (ROOT / a.root).resolve()
    log(f"pod: {cpus} vCPU, {mem:.0f} GB RAM -> {n} worker{'' if a.workers else ' (tự chọn)'}, {a.threads} luồng/worker; "
        f"EXT={int(a.ext)}; phương pháp: {' '.join(a.methods)}")
    if n > n_auto:
        log(f"CẢNH BÁO: {n} worker × {a.gb_per_worker:g} GB > 80% RAM: worker có thể bị hệ thống giết (hết RAM)")

    summary, ran = [], []
    for spec in a.seq:
        # tên sequence (configs/<seq>.yml) hoặc đường dẫn tới một YAML (mask đặt cạnh YAML đó)
        if spec.endswith((".yml", ".yaml")):
            seq, cfg = Path(spec).stem, str(Path(spec).resolve())
            mask = str(Path(cfg).with_name(f"identity_mask_{seq}.json"))
        else:
            seq, cfg, mask = spec, f"configs/{spec}.yml", f"configs/identity_mask_{spec}.json"
        log()
        log(f"======== {seq}")
        if not (ROOT / cfg).is_file():
            log(f"  KHÔNG có {cfg}: bỏ qua")
            summary.append((seq, "không có config"))
            continue
        out = root / (f"{seq}_smoke" if a.smoke else a.out_name.format(seq=seq))
        plogs = root / "logs_pipeline" / seq
        if not a.dry_run:
            plogs.mkdir(parents=True, exist_ok=True)

        # 1. dữ liệu + nhãn
        if has_local_data(cfg) and not a.relabel:
            log(f"1. dữ liệu: đã có (pkl_local tồn tại), bỏ qua label_persons")
        else:
            cmd = [PY, "-m", "preprocessing_data.label_persons", cfg, "--persons", *a.persons]
            if a.data_dir:
                cmd += ["--data-dir", a.data_dir]
            log("1. tải dữ liệu + gán nhãn")
            if not run_step("label_persons", cmd, plogs / "label.log", a.dry_run):
                summary.append((seq, "label_persons lỗi"))
                continue
        # 2. kiểm tra
        if not a.dry_run:
            ok, msgs = check_data(cfg, a.ext)
            log(f"2. kiểm tra dữ liệu: {'đủ' if ok else 'CHƯA ĐỦ'}")
            for m in msgs:
                log(f"   {m}")
            if not ok:
                log("   chạy lại với --relabel (chỉ tải phần còn thiếu) hoặc kiểm tra quyền chia sẻ trên Drive")
                summary.append((seq, "thiếu dữ liệu"))
                continue
        # 3. mask
        if (ROOT / mask).is_file() and not a.remask:
            log(f"3. identity mask: đã có {mask}")
        else:
            log("3. identity mask")
            if not run_step("build_identity_mask", [PY, "build_identity_mask.py", cfg, mask], plogs / "mask.log",
                            a.dry_run):
                summary.append((seq, "build_identity_mask lỗi"))
                continue
        # 4. thư mục kết quả + runs trên ổ local
        if a.dry_run:
            log(f"4. kết quả: {rel(out)}; runs -> {(Path(a.runs_dir) / seq) if a.runs_dir else 'volume'}")
        else:
            out.mkdir(parents=True, exist_ok=True)
            log(f"4. kết quả: {rel(out)}; {link_runs(out, a.runs_dir, seq + ('_smoke' if a.smoke else ''))}")

        # 5. chạy
        if a.smoke:
            if a.dry_run:
                log("5. chạy thử 1 cặp hợp lệ (cần dữ liệu đã gán nhãn để chọn cặp)")
                continue
            idx, total, u = smoke_unit(cfg)
            if idx is None:
                log("5. không tìm được cặp nào có cả hai camera cùng thấy người")
                summary.append((seq, "smoke: không có cặp hợp lệ"))
                continue
            log(f"5. chạy thử cặp {idx}/{total}: {u['person']} {u['A']['id']} -> {u['B']['id']}")
            with open(out / f"w{idx}.log", "a", encoding="utf-8") as f:
                p = subprocess.Popen([str(c) for c in worker_cmd(a, cfg, mask, out, idx, total)], cwd=ROOT,
                                     env=worker_env(a), stdout=f, stderr=subprocess.STDOUT)
                CHILDREN.append(p)
                p.wait()
            rows = list(csv.DictReader(open(out / f"results_w{idx}.csv"))) if (out / f"results_w{idx}.csv").is_file() else []
            oks = [r for r in rows if r.get("status") == "ok"]
            log(f"   {len(oks)}/{len(rows)} dòng ok (cần {2 * len(a.methods)} = {len(a.methods)} phương pháp × masked/unmasked)"
                + (f", {oks[0].get('seconds')} giây/cặp" if oks else ""))
            for r in rows:
                if r.get("status") != "ok":
                    log(f"   {r.get('method', '')}: {str(r.get('status'))[:200]}")
            summary.append((seq, f"smoke {len(oks)}/{2 * len(a.methods)} ok"))
            continue
        if a.no_run:
            summary.append((seq, "đã chuẩn bị"))
            continue
        if a.dry_run:
            log(f"5. {n} worker: {show(worker_cmd(a, cfg, mask, out, '<k>', n))}")
            ran.append((seq, out))
            continue
        prev = previous_workers(out)
        st = done_units(out)
        if st and prev and prev != n:
            log(f"5. DỪNG: {rel(out)} đã chạy với {prev} worker, lần này {n}. Resume chia cặp theo số worker nên đổi "
                f"sẽ chạy trùng: dùng --workers {prev}, hoặc chia lại bằng reshard_resume.py.")
            summary.append((seq, f"khác số worker ({prev} ≠ {n})"))
            continue
        meta = out / "pipeline.json"
        if st and meta.is_file():
            pm = json.load(open(meta))
            if pm.get("methods") != a.methods:
                log(f"5. DỪNG: {rel(out)} đã chạy với phương pháp {pm.get('methods')}; resume đánh dấu xong theo cặp nên "
                    "phương pháp mới sẽ không chạy cho cặp đã xong. Dùng --out-name khác.")
                summary.append((seq, "khác bộ phương pháp"))
                continue
        json.dump({"n_workers": n, "methods": a.methods, "ext": a.ext, "threads": a.threads,
                   "updated": datetime.datetime.now().isoformat(timespec="seconds")}, open(meta, "w"), indent=1)
        idx, total, _ = smoke_unit(cfg)
        a._start_done = len(st)
        log(f"5. chạy {n} worker: {total} cặp, đã có {len(st)} từ lần trước")
        t0 = time.time()
        bad = run_workers(a, seq, cfg, mask, out, n, total)
        st = done_units(out)
        ok = sum(s.startswith("ok") for s in st.values())
        log(f"   xong sau {(time.time() - t0) / 60:.0f} phút: {len(st)}/{total} cặp, ok {ok}"
            + (f", {bad} worker lỗi (chạy lại cùng lệnh để tiếp tục)" if bad else ""))
        summary.append((seq, f"{ok}/{total} cặp ok" + (f", {bad} worker lỗi" if bad else "")))
        ran.append((seq, out))

    # báo cáo: mặc định MỌI sequence trong --root (gộp cả các lần chạy trước), thư mục vừa chạy được chỉ định đúng
    if ran and not a.no_report and not a.smoke:
        log()
        log("======== báo cáo" + (" (chỉ các sequence vừa chạy)" if a.report_only_run else " (mọi sequence)"))
        cmd = [PY, str(REPORT), "--main", a.main, "--root", str(root)]
        for s, o in ran:
            cmd += ["--pin", s, str(o)]
        if a.report_only_run:
            cmd += ["--seq", *[s for s, _ in ran]]
        if a.dry_run:
            log(f"  {show(cmd)}")
        else:
            subprocess.run(cmd, cwd=ROOT)
    log()
    log("TÓM TẮT: " + "; ".join(f"{s}: {r}" for s, r in summary))


if __name__ == "__main__":
    main()
