#!/usr/bin/env python3
"""Một lệnh cho cả quy trình GVHMR của một hay nhiều sequence: dữ liệu -> mask -> chạy song song -> báo cáo.

Với mỗi sequence (configs/<seq>.yml), lần lượt:
  1. tải dữ liệu + gán nhãn người (preprocessing_data.label_persons --persons aria01 aria02); bỏ qua nếu đã đủ
     pkl, keypoints 2D, GT, COLMAP của mọi camera (--relabel để chạy lại; tệp đã tải không tải lại). Còn tệp nào
     chưa tải được vì lỗi tải (Drive hết lượt, chưa chia sẻ, mạng) thì chờ --download-wait (5 phút) rồi tải lại
     phần còn thiếu, cho đến khi đủ (--download-tries để giới hạn); trong lúc chờ thì chạy sequence khác
  2. kiểm tra dữ liệu: mọi *_local tồn tại, report gán nhãn không lỗi, có GT, có COLMAP (images.txt, scale.npy)
     khi EXT=1; người vắng ở camera nào (các cặp đó sẽ báo "not in camera", bình thường)
  3. identity mask (build_identity_mask.py) -> configs/identity_mask_<seq>.json nếu chưa có (--remask: tạo lại)
  4. trỏ <out>/runs (thư mục tạm của từng cặp) sang ổ local (mặc định /root/runs/<seq> trên pod): nhanh hơn
     khoảng 3,5 lần so với ghi lên volume mạng
  5. chạy N worker run_method_comparison.py song song (EXT=1, mỗi worker 1 luồng, khởi động cách nhau 2 giây),
     in tiến độ + RAM; chạy lại đúng lệnh này thì tiếp tục từ chỗ dừng (cặp đã xong không chạy lại)
Sau mỗi sequence vừa chạy: báo cáo (output/method_comparison/analysis/scripts/c123_all.py: summarize, đặc trưng C2,
report_c123, hình C1–C3, trang HTML) cho mọi sequence trong --root (--report-only-run: chỉ các sequence vừa chạy).

Chạy trên pod, từ gốc repo (nên trong tmux hoặc nohup vì chạy hàng giờ):
  venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2
  venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2 --smoke      # chạy thử 1 cặp hợp lệ trước
  venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2 --dry-run    # chỉ in kế hoạch
Từ tệp segments gộp nhiều sequence (configs/harmony4d_segments.yml, xuất từ sheet GVHMR_All, nằm trong git
để hai workspace đọc cùng một bản): tách thành configs/<seq>.yml
(config có sẵn thì dùng lại; config có sẵn KHÁC tệp segments thì vẫn chạy bằng config có sẵn và in cảnh báo,
--segments-replace mới ghi đè), thiếu tệp nào thì tải:
  venv311/bin/python run_gvhmr_pipeline.py --segments configs/harmony4d_segments.yml --seq '0*_grappling2' --dry-run
  nohup venv311/bin/python run_gvhmr_pipeline.py --segments configs/harmony4d_segments.yml --stop-pod > logs.out 2>&1 &
Chạy qua đêm nhiều sequence liên tiếp, xong thì tắt pod:
  nohup venv311/bin/python run_gvhmr_pipeline.py --seq 004_grappling2 005_grappling2 010_grappling2 \
      --stop-pod > logs_pipeline.out 2>&1 &
  nohup venv311/bin/python run_gvhmr_pipeline.py --seq '0*_grappling2' --stop-pod > logs_pipeline.out 2>&1 &
  tail -f logs_pipeline.out
Khi chạy nhiều sequence: sequence đã đủ cặp được bỏ qua; sequence chạy dở tự giữ số worker cũ; worker bị giết
(vd hết RAM) được chạy lại tối đa --retries lần; một sequence lỗi không làm dừng các sequence sau; báo cáo
được làm lại sau mỗi sequence vừa chạy (--report-at-end: chỉ một lần cuối).

Số worker mặc định = min(1,5 × vCPU được phép, RAM × 0,8 / 2 GB): worker hay phải chờ đọc dữ liệu trên volume
mạng nên chạy nhiều hơn số lõi một chút thì CPU mới bận. Kết quả: output_gvhmr/method_comparison/<seq>_convex_ext.
Sau phương pháp chính là giai đoạn ablation của convex_l2 (ABLATION_METHODS, mỗi biến thể bỏ một thành phần) vào
<seq>_abl_ext, rồi độ nhạy (SENSITIVITY_METHODS, từng λ ×¼ và ×4) vào <seq>_sens_ext; sequence đã xong phương pháp
chính chỉ chạy các giai đoạn sau. Gộp và báo cáo: run_c123.py. Sequence < 2 camera
(vd 003_mma3) không có cặp nên bị bỏ qua trước khi tải.
Thư mục kết quả ghi pipeline.json (số worker, phương pháp): resume với bộ phương pháp khác bị từ chối (đánh dấu
xong theo cặp, không theo phương pháp); --workers khác số cũ cũng bị từ chối (chia cặp theo số worker).
Ctrl+C / kill: dừng mọi worker; chạy lại cùng lệnh để tiếp tục.
"""
import argparse
import copy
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
# Bảng video cho MUC (cột action, cam, original_video) của các sequence train mà GVHMR đã chạy; --muc-videos thay thế.
DEFAULT_MUC_VIDEOS = "configs/harmony4D-train.xlsx"
# Ablation của convex_l2: mỗi biến thể bỏ đúng một thành phần (các khoá trong fusion.convex_l2, configs/pipeline.yml).
# Chạy SAU phương pháp chính, vào thư mục riêng --abl-out-name (resume độc lập; sequence đã chạy xong phương pháp chính
# chỉ phải chạy phần này); run_c123.py gộp hai thư mục (kiểm tra mono khớp) trước khi báo cáo.
ABLATION_METHODS = [
    "convex_l2@use_prior=false",            # − mọi prior tin cậy: aM = aS = 1
    "convex_l2@conf_2d_power=0",            # − trọng số confidence 2D (GVHMR/ViTPose)
    "convex_l2@occluded_joint_weight=1.0",  # − hạ trọng số khớp bị che (mesh)
    "convex_l2@depth_outlier_weight=1.0",   # − hạ trọng số frame nổ depth
    "convex_l2@lambda_accel=0",             # − làm mượt gia tốc D2 (hình dáng; kéo theo tắt làm mượt gốc)
    "convex_l2@smooth_root=false",          # − làm mượt quỹ đạo gốc (PA/MPJPE/MBLE giữ nguyên, chỉ đổi Accel)
    "convex_l2@fk_project=false",           # − chiếu FK theo chiều dài xương Master (đổi MBLE)
]
# Độ nhạy: hai λ chính của convex_l2 nhân/chia 4 quanh giá trị mặc định (lambda_accel 1.0, lambda_ori_accel 4.0 trong
# configs/pipeline.yml, chọn trên dev 003/013). Cùng với lambda_accel=0 của ablation và mặc định: 4 điểm / 3 điểm mỗi λ.
# Vào thư mục riêng --sens-out-name; report_all_methods.py vẽ bảng/hình độ nhạy riêng (không lẫn với ablation).
SENSITIVITY_METHODS = [
    "convex_l2@lambda_accel=0.25",
    "convex_l2@lambda_accel=4",
    "convex_l2@lambda_ori_accel=1",
    "convex_l2@lambda_ori_accel=16",
]
THREAD_VARS = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")
CHILDREN = []   # worker đang chạy, để dừng khi pipeline bị dừng


def log(msg=""):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}" if msg else "", flush=True)


def rel(p):
    p = Path(p).resolve()
    return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)


def rel_nofollow(p):
    """Như rel() nhưng không đi theo symlink (venv311/bin/python là symlink tới python hệ thống)."""
    p = Path(os.path.abspath(p))
    return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)


def dur(sec):
    """Khoảng thời gian dễ đọc: 45 giây, 5 phút, 1,5 giờ."""
    return f"{sec:.0f} giây" if sec < 90 else (f"{sec / 60:.0f} phút" if sec < 5400 else f"{sec / 3600:.1f} giờ")


def show(cmd):
    """Lệnh để in: đường dẫn trong repo viết tương đối (venv311/bin/python, output/...)."""
    return " ".join(rel_nofollow(c) if os.path.isabs(str(c)) else str(c) for c in cmd)


# ----------------------------------------------------------------------------- tài nguyên
def cpu_limit():
    """vCPU pod thật sự được dùng. Thứ tự: quota cgroup (cpu.max / cfs_quota), rồi tập CPU được phép chạy
    (sched_getaffinity: RunPod giới hạn bằng cpuset, cpu.max = 'max'), cuối cùng os.cpu_count() (số lõi cả
    máy chủ, vd 128, chỉ dùng khi không còn cách nào khác)."""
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
    if hasattr(os, "sched_getaffinity"):
        return max(1, len(os.sched_getaffinity(0)))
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


# Lỗi trông như lỗi TẢI (Drive hết lượt / chưa chia sẻ / mạng chập chờn): đáng thử lại sau vài phút.
DOWNLOAD_HINT = re.compile(r"retriev|download|quota|too many|many accesses|access|permission|http|connection|"
                           r"timed? ?out|temporar|reset by peer|ssl|remote|unavailable|incomplete|tải thiếu|"
                           r"\b(429|500|502|503)\b|EOF", re.I)


def n_cameras(cfg):
    """Số camera khác nhau của config (mọi segment); < 2 thì không có cặp Master/Slave nào."""
    return len(yaml_cameras(cfg)[1])


def run_stages(a, seq, root):
    """[(args của giai đoạn, thư mục kết quả, tên giai đoạn; None = chính)]. Phương pháp chính (--methods) vào
    --out-name, rồi từng giai đoạn phụ của a.extra (ablation, độ nhạy) vào thư mục riêng.
    --smoke: một thư mục <seq>_smoke chạy thử mọi phương pháp."""
    if a.smoke:
        sa = copy.copy(a)
        sa.methods = list(dict.fromkeys(a.methods + [m for _, ms, _ in a.extra for m in ms]))
        return [(sa, root / f"{seq}_smoke", None)]
    out = [(a, root / a.out_name.format(seq=seq), None)]
    for label, ms, name in a.extra:
        if ms:
            sa = copy.copy(a)   # nông: dl_attempts, muc_attempts... dùng chung với a
            sa.methods, sa.out_name = list(ms), name
            out.append((sa, root / name.format(seq=seq), label))
    return out


def yaml_cameras(cfg):
    """(YAML, {camera id: mục camera}) gộp mọi segment (segment aria02 dùng chung camera qua alias)."""
    import yaml
    c = yaml.safe_load(open(ROOT / cfg, encoding="utf-8")) or {}
    cams = {}
    for seg in c.get("segments") or []:
        for cam in seg.get("cameras") or []:
            cams.setdefault(str(cam.get("id")), cam)
    return c, cams


def missing_inputs(cfg, ext):
    """Những gì pipeline cần mà chưa có trên đĩa (rỗng = đủ): GT, pkl từng camera, keypoints_2d_<pid>.npz,
    tracking_result (khi không có keypoints_2d), COLMAP (EXT=1). Video không bắt buộc nên không xét."""
    c, cams = yaml_cameras(cfg)
    miss = []
    gt = next((s.get("ground_truth_dir_local") for s in c.get("segments") or [] if s.get("ground_truth_dir_local")),
              None)
    if not gt or not Path(gt).is_dir() or not any(Path(gt).glob("*.npy")):
        miss.append("GT")
    for cid, cam in sorted(cams.items()):
        pkl = cam.get("pkl_local") or (cam.get("pkl") if os.path.isfile(str(cam.get("pkl"))) else None)
        if not pkl or not os.path.isfile(pkl):
            miss.append(f"{cid}/pkl")
            continue
        kp = cam.get("keypoints_2d") or {}
        for pid in kp:
            if not (Path(pkl).parent / f"keypoints_2d_{pid}.npz").is_file():
                miss.append(f"{cid}/keypoints_2d_{pid}")
        if cam.get("tracking_result") and not kp:
            t = cam.get("tracking_result_local") or (Path(pkl).parent / "tracking_results.pth")
            if not os.path.isfile(t):
                miss.append(f"{cid}/tracking_result")
    if ext and gt:
        colmap = Path(gt).parents[1] / "colmap" / "workplace"
        if not all((colmap / f).is_file() for f in ("images.txt", "scale.npy")):
            miss.append("COLMAP")
    return miss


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
            for k, v in e.items() if "error" in k and k != "video_error"]   # video không bắt buộc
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


def run_capture(name, cmd, logfile):
    """Như run_step nhưng trả về (thành công, đầu ra của riêng lần chạy này) để đọc các dòng ERROR."""
    log(f"  {name}: {show(cmd)}")
    t0 = time.time()
    r = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"), text=True, errors="replace")
    with open(logfile, "a", encoding="utf-8") as f:
        f.write(f"\n=== {datetime.datetime.now():%F %T} $ {' '.join(str(c) for c in cmd)}\n{r.stdout}")
    log(f"  {name}: {'xong' if r.returncode == 0 else f'mã {r.returncode}'} ({time.time() - t0:.0f} s)")
    return r.returncode == 0, r.stdout


def worker_cmd(a, cfg, mask, out, k, n):
    cmd = [PY, "run_method_comparison.py", "run", "--brute", cfg, "--methods", *a.methods, "--mask", mask,
           "--out", out, "--worker", str(k), "--n-workers", str(n)]
    return cmd + (["--muc-pred", str(a.muc_pred_dir)] if uses_muc(a) else [])


# ----------------------------------------------------------------------------- MUC (phương pháp tính sẵn trên GPU)
def uses_muc(a):
    return any(m.split("@")[0].strip().lower() == "muc" for m in a.methods)


def first_existing(*cands):
    return next((str(c) for c in cands if c and Path(c).exists()), None)


def muc_stage(a, seq, cfg, plogs, summary, only=None):
    """Bước 4b: tệp MUC cho mọi cặp (muc_baseline/jobs.py rồi muc_baseline/infer.py trong env muc, cần GPU).
    Trả về "ok", "wait" (tải video lỗi: thử lại sau --download-wait) hoặc "fail" (đã ghi lý do vào summary)."""
    sys.path.insert(0, str(ROOT))
    from muc_baseline.jobs import DownloadError, JobError, build_job
    d = data_root(cfg)
    data_dir = d.parent if d else Path(a.data_dir or "inputs/drive_gvhmr")
    infer = [a.muc_python, ROOT / "muc_baseline" / "infer.py", "--muc-root", a.muc_root, "--batch", str(a.muc_batch)]
    if a.muc_selftest:
        infer += ["--selftest", str(a.muc_selftest)]
    log("4b. MUC" + (f" (chỉ cặp {only[0]} {only[1]} -> {only[2]})" if only else "")
        + f": tệp dự đoán ở {rel(a.muc_pred_dir)}")
    if a.dry_run:
        log(f"  jobs: muc_baseline.jobs {cfg} -> {rel(a.muc_pred_dir)}/{seq}/job.json (video: "
            + (f"bảng {a.muc_videos}" if a.muc_videos else "YAML / --muc-video-dir") + ")")
        log(f"  suy luận: {show([*infer, '--job', f'{rel(a.muc_pred_dir)}/{seq}/job.json'])}")
        return "ok"
    attempt = a.muc_attempts.get(seq, 0) + 1
    a.muc_attempts[seq] = attempt
    try:
        status, msg, job = build_job(ROOT / cfg, a.muc_pred_dir, data_dir, a.muc_videos, a.muc_video_dir, a.muc_ckpt,
                                     only=only, log=log)
    except DownloadError as ex:
        log(f"  CHƯA tải được video (lần {attempt}): {str(ex)[:220]}")
        if a.download_tries and attempt >= a.download_tries:
            summary.append((seq, f"MUC: chưa tải được video sau {attempt} lần"))
            return "fail"
        return "wait"
    except JobError as ex:
        log(f"  KHÔNG chạy được MUC: {ex}")
        summary.append((seq, "MUC: thiếu video/dữ liệu"))
        return "fail"
    log(f"  {msg}")
    if status == "done":
        return "ok"
    if not (a.muc_python and Path(a.muc_python).is_file() and a.muc_root and Path(a.muc_root).is_dir()):
        log(f"  KHÔNG thấy env muc / MUC_BK (--muc-python {a.muc_python}, --muc-root {a.muc_root})")
        summary.append((seq, "MUC: thiếu env muc hoặc MUC_BK"))
        return "fail"
    if not run_step("muc_infer", [*infer, "--job", job], plogs / "muc.log", False):
        summary.append((seq, f"MUC: suy luận lỗi (xem {rel(plogs / 'muc.log')})"))
        return "fail"
    spec = json.load(open(job, encoding="utf-8"))
    if spec.get("downloaded_videos") and not a.muc_keep_videos:   # video 4K vài GB: xoá sau khi đã có view
        for v in spec["downloaded_videos"]:
            Path(v).unlink(missing_ok=True)
        log(f"  đã xoá {len(spec['downloaded_videos'])} video vừa tải (--muc-keep-videos để giữ)")
    status, msg, _ = build_job(ROOT / cfg, a.muc_pred_dir, data_dir, a.muc_videos, a.muc_video_dir, a.muc_ckpt,
                               only=only, download=False, log=log)
    if status != "done":
        log(f"  MUC chưa đủ sau khi chạy: {msg}")
        summary.append((seq, "MUC: thiếu tệp dự đoán sau khi chạy"))
        return "fail"
    return "ok"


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


def run_workers(a, seq, cfg, mask, out, n, total, ks, mem):
    """Khởi động các worker ks (trong tổng n, cách nhau a.stagger giây), in tiến độ mỗi a.poll giây.
    Trả về [chỉ số worker thoát lỗi] (vd bị hệ thống giết vì hết RAM: mã -9)."""
    env = worker_env(a)
    procs = {}
    start_done = len(done_units(out))
    for k in ks:
        with open(out / f"w{k}.log", "a", encoding="utf-8") as f:
            p = subprocess.Popen([str(c) for c in worker_cmd(a, cfg, mask, out, k, n)], cwd=ROOT, env=env,
                                 stdout=f, stderr=subprocess.STDOUT)
        procs[k] = p
        CHILDREN.append(p)
        time.sleep(a.stagger)
    log(f"  {len(ks)} worker đang chạy (log: {rel(out)}/w<k>.log)")
    t0, last = time.time(), None
    while any(p.poll() is None for p in procs.values()):
        time.sleep(1)
        if time.time() - (last or 0) >= a.poll:
            last = time.time()
            st = done_units(out)
            ok = sum(s.startswith("ok") for s in st.values())
            err = sum(s.startswith("error") for s in st.values())
            alive = [p.pid for p in procs.values() if p.poll() is None]
            el, ram = time.time() - t0, rss_gb(alive)
            eta = ""
            if st and len(st) < total and el > 120 and len(st) > start_done:
                eta = f", còn khoảng {(total - len(st)) * el / (len(st) - start_done) / 60:.0f} phút"
            warn = f"  CẢNH BÁO: RAM ≥ 90% của {mem:.0f} GB, worker có thể bị giết" if ram >= 0.9 * mem else ""
            log(f"  {seq}: {len(st)}/{total} cặp (ok {ok}, lỗi {err}) · {len(alive)}/{len(ks)} worker · "
                f"RAM {ram:.1f} GB{eta}{warn}")
    bad = [k for k, p in procs.items() if p.returncode]
    for k in bad:
        tail = [ln.rstrip() for ln in open(out / f"w{k}.log", encoding="utf-8", errors="replace") if ln.strip()][-1:]
        code = procs[k].returncode
        why = " (bị giết: thường do hết RAM)" if code in (-9, 137) else ""
        log(f"  worker {k} thoát mã {code}{why}: {tail[0][:200] if tail else ''}")
    return bad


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
def expand_specs(specs):
    """Mẫu tên -> danh sách: '0*_grappling2' (tìm configs/0*_grappling2.yml) hoặc 'configs/0*_grappling2.yml'.
    Bỏ trùng, giữ thứ tự; tệp identity_mask_* không bao giờ được coi là sequence."""
    out = []
    for s in specs:
        if any(ch in s for ch in "*?["):
            pat = s if (s.endswith((".yml", ".yaml")) or "/" in s) else f"configs/{s}.yml"
            hits = sorted(glob.glob(pat if os.path.isabs(pat) else str(ROOT / pat)))
            hits = [h for h in hits if not Path(h).name.startswith("identity_mask_")]
            log(f"mẫu {s}: {len(hits)} tệp" + (f" ({', '.join(Path(h).stem for h in hits)})" if hits else ""))
            out += hits
        else:
            out.append(s)
    return list(dict.fromkeys(out))


def config_data_sha(cfg):
    """Dấu vân tay dữ liệu của config (Drive ID, image_size...; không tính *_local, tên, người)."""
    import yaml
    from preprocessing_data.segments import data_sha
    try:
        return data_sha((yaml.safe_load((ROOT / cfg).read_text(encoding="utf-8")) or {}).get("segments") or [])
    except (OSError, ValueError, yaml.YAMLError):
        return None


def data_changed(out, cfg):
    """Lý do (chuỗi) khi <out> đã có kết quả tính từ bộ dữ liệu khác config hiện tại, ngược lại None."""
    try:
        with open(out / "pipeline.json", encoding="utf-8") as f:
            old = json.load(f).get("data_sha")
    except (OSError, ValueError):
        return None
    new = config_data_sha(cfg)
    if old and new and old != new and done_units(out):
        return (f"{rel(out)} có kết quả tính từ dữ liệu khác (Drive ID trong {cfg} đã đổi: data_sha {old} ≠ {new}); "
                "resume sẽ trộn hai bộ dữ liệu trong một bảng: dùng --out-name khác")
    return None


def stamp_old_data(out, old_sha):
    """Ghi data_sha của dữ liệu CŨ vào <out>/pipeline.json (thư mục chạy trước khi có data_sha), để lần chạy sau
    với config mới bị data_changed() chặn thay vì resume lẫn."""
    if not (old_sha and out.is_dir() and done_units(out)):
        return False
    meta = out / "pipeline.json"
    try:
        with open(meta, encoding="utf-8") as f:
            pm = json.load(f)
    except (OSError, ValueError):
        pm = {}
    if pm.get("data_sha"):
        return False
    pm["data_sha"] = old_sha
    with open(meta, "w", encoding="utf-8") as f:
        json.dump(pm, f, indent=1)
    return True


def segment_specs(a, root):
    """--segments: tách tệp gộp thành configs/<seq>.yml (preprocessing_data/segments.py) cho các sequence khớp --seq.
    -> (các đường dẫn config để chạy, [(seq, lý do)] bị bỏ). Config có sẵn mà khác tệp gộp thì được GIỮ và vẫn chạy
    (cảnh báo, ghi vào a.kept_cfgs), trừ khi --segments-replace: khi đó config được ghi đè và thư mục kết quả cũ được
    đánh dấu dữ liệu cũ (không resume lẫn)."""
    import yaml
    from preprocessing_data.segments import data_sha, load_segments, materialize, select
    groups, _ = load_segments(a.segments)
    names, _ = select(list(groups), a.seq)
    old_sha = {}
    for s in names:   # dấu vân tay dữ liệu cũ, trước khi có thể bị ghi đè
        p = ROOT / "configs" / f"{s}.yml"
        if p.is_file():
            old_sha[s] = data_sha((yaml.safe_load(p.read_text(encoding="utf-8")) or {}).get("segments") or [])
    res, unmatched = materialize(a.segments, a.seq, "configs", a.segments_replace, write=not a.dry_run)
    for s in names:
        a.seg_ncams[s] = len({str(c.get("id")) for g in groups[s] for c in g.get("cameras") or []})
    log(f"tệp segments {a.segments}: {len(groups)} sequence, chọn {len(res)}"
        + (f" theo {' '.join(a.seq)}" if a.seq else ""))
    specs, skipped = [], [(p, "mẫu không khớp sequence nào trong tệp segments") for p in unmatched]
    label = {"new": "config mới", "same": "dùng config có sẵn (cùng dữ liệu)",
             "replaced": "GHI ĐÈ config có sẵn (bản cũ .bak-<giờ>)",
             "differs": "CẢNH BÁO: config có sẵn KHÁC tệp segments: GIỮ config có sẵn và chạy bằng nó "
                        "(--segments-replace để ghi đè)"}
    for seq, cfg, st, d in res:
        log(f"  {seq}: {label[st]}" + (" (--dry-run: chưa ghi)" if a.dry_run and st in ("new", "replaced") else ""))
        for x in d[:6]:
            log(f"      {x}")
        if len(d) > 6:
            log(f"      ... và {len(d) - 6} khác biệt nữa (xem: venv311/bin/python -m preprocessing_data.segments "
                f"{a.segments} --seq {seq})")
        if st == "differs":
            a.kept_cfgs.append(seq)
        if st == "replaced":
            a.replaced_cfgs.add(seq)
            for o in (root / a.out_name.format(seq=seq), root / f"{seq}_smoke"):
                if not a.dry_run and stamp_old_data(o, old_sha.get(seq)):
                    log(f"      {rel(o)}: kết quả cũ được đánh dấu là của dữ liệu cũ (sẽ không resume)")
        if a.dry_run and not cfg.is_file():
            a.pending_cfgs.add(seq)
        specs.append(str(cfg))
    return specs, skipped


def resolve_spec(spec):
    """-> (seq, cfg, mask). Tên -> configs/<seq>.yml; đường dẫn .yml -> chính nó (tương đối nếu trong repo),
    mask đặt cạnh YAML (với configs/ thì trùng configs/identity_mask_<seq>.json)."""
    if spec.endswith((".yml", ".yaml")):
        p = Path(spec).resolve()
        seq = p.stem
        m = p.with_name(f"identity_mask_{seq}.json")
        if ROOT in p.parents:
            return seq, str(p.relative_to(ROOT)), str(m.relative_to(ROOT))
        return seq, str(p), str(m)
    return spec, f"configs/{spec}.yml", f"configs/identity_mask_{spec}.json"


def report(a, root, ran):
    """Báo cáo c123_all.py: mặc định mọi sequence trong --root, thư mục vừa chạy được chỉ định đúng (--pin).
    --report-mode muc: summary.md của từng thư mục vừa chạy + bảng MUC so với các phương pháp GVHMR
    (muc_baseline/report.py), vì c123_all cần đủ <main>, naive, adaptive_naive."""
    if a.report_mode == "muc":
        log()
        log("======== báo cáo MUC")
        cmds = [[PY, "run_method_comparison.py", "summarize", "--out", str(o)] for _, o in ran]
        cmds.append([PY, "-m", "muc_baseline.report", "--root", str(root), "--out-name", a.out_name,
                     "--ref-name", a.muc_ref_name, "--seq", *[s for s, _ in ran]])
        for cmd in cmds:
            log(f"  {show(cmd)}")
            if not a.dry_run:
                rc = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.DEVNULL if "summarize" in cmd
                                    else None).returncode
                if rc:
                    log(f"  lỗi (mã {rc})")
        return
    log()
    log("======== báo cáo" + (" (chỉ các sequence vừa chạy)" if a.report_only_run else " (mọi sequence)"))
    cmd = [PY, str(REPORT), "--main", a.main, "--root", str(root)]
    for s, o in ran:
        cmd += ["--pin", s, str(o)]
    if a.report_only_run:
        cmd += ["--seq", *[s for s, _ in ran]]
    if a.dry_run:
        log(f"  {show(cmd)}")
        return
    t0 = time.time()
    rc = subprocess.run(cmd, cwd=ROOT).returncode
    log(f"  báo cáo {'xong' if rc == 0 else f'có bước lỗi (mã {rc})'} sau {time.time() - t0:.0f} s")


def compare_all(a, seqs):
    """--report-mode muc (run_muc_compare.py), sau mọi sequence và trước --stop-pod: gộp kết quả MUC với kết quả
    GVHMR trong repo này (output_gvhmr: đề xuất, baseline, ablation, độ nhạy) bằng run_c123.py, ra bảng / hình /
    HTML ở output_all/method_comparison/analysis. Chỉ khi thư mục gốc (<seq>_convex_ext) có ở đây, tức workspace GPU
    gắn chung volume với workspace CPU; không thì in lệnh để chạy ở workspace CPU (run_c123.py --fetch)."""
    import run_c123
    ref = run_c123.DEFAULT_SOURCES[0]
    have = [s for s in seqs if glob.glob(str(ROOT / ref.format(seq=s) / "results_w*.csv"))]
    log()
    log("======== so với kết quả GVHMR: gộp + bảng / hình / HTML (run_c123.py)")
    missing = [s for s in seqs if s not in have]
    if missing:
        log(f"  chưa có {ref} cho {', '.join(missing)}: bỏ các sequence này")
    if not have:
        log("  không có kết quả GVHMR ở đây (workspace GPU riêng): ở workspace CPU chạy "
            + show([PY, "run_c123.py", "--fetch", f"s3://<volume GPU>/<repo>/{a.root}", a.root, "--seq", *seqs]))
        return
    cmd = [PY, "run_c123.py", "--main", a.main, "--seq", *have]
    for src in run_c123.DEFAULT_SOURCES[:-1] + [f"{a.root}/{a.out_name}"]:   # MUC: thư mục của chính lượt này
        cmd += ["--source", src]
    log(f"  {show(cmd)}")
    if a.dry_run:
        return
    t0 = time.time()
    try:
        rc = subprocess.run([str(c) for c in cmd], cwd=ROOT).returncode
    except OSError as ex:
        rc = f"{type(ex).__name__}: {ex}"
    out = "output_all/method_comparison/analysis"
    log(f"  so sánh {'xong' if rc == 0 else f'có bước lỗi ({rc})'} sau {time.time() - t0:.0f} s: "
        f"{out}/report_all_methods_{a.main}.html (+ report_{a.main}.html; hình: {out}/all_methods_{a.main}/figs)")


def stop_pod():
    pod = os.environ.get("RUNPOD_POD_ID")
    if not pod or not shutil.which("runpodctl"):
        log("--stop-pod: không có RUNPOD_POD_ID hoặc runpodctl, không tự tắt được: hãy Stop pod trên trang RunPod")
        return
    log(f"--stop-pod: tắt pod {pod} (dữ liệu trên network volume vẫn còn; ổ container mất, chỉ có runs/ tạm)")
    r = subprocess.run(["runpodctl", "stop", "pod", pod], capture_output=True, text=True)
    log(f"  {(r.stdout + r.stderr).strip()}")


def run_one(a, spec, root, n_auto, mem, ran, summary):
    """Toàn bộ quy trình cho một sequence. Trả về "ran" (vừa chạy), "done" (đã xong từ trước), "dry", "smoke",
    "prep" (--no-run) hoặc "fail" (đã ghi lý do vào summary)."""
    seq, cfg, mask = resolve_spec(spec)
    log()
    log(f"======== {seq}")
    pending = not (ROOT / cfg).is_file() and seq in a.pending_cfgs
    ncam = a.seg_ncams.get(seq) if pending else (n_cameras(cfg) if (ROOT / cfg).is_file() else None)
    if ncam is not None and ncam < 2:   # 0 cặp Master/Slave: không tải gì, không khởi động worker
        log(f"  chỉ có {ncam} camera: không có cặp Master/Slave nào, bỏ qua (không tải dữ liệu)")
        summary.append((seq, f"bỏ qua: chỉ {ncam} camera, không có cặp"))
        return "skip"
    stages = run_stages(a, seq, root)
    if pending:
        log(f"  (--dry-run) {cfg} sẽ được tạo từ tệp segments, rồi: tải dữ liệu + gán nhãn, kiểm tra, mask, chạy vào "
            + "; ".join(f"{rel(o)} ({len(sa.methods)} phương pháp)" for sa, o, _ in stages))
        return "dry"
    if not (ROOT / cfg).is_file():
        log(f"  KHÔNG có {cfg}: bỏ qua")
        summary.append((seq, "không có config"))
        return "fail"
    plogs = root / "logs_pipeline" / seq
    if not a.dry_run:
        plogs.mkdir(parents=True, exist_ok=True)
    for _, out, _ in stages:
        changed = data_changed(out, cfg)   # trước khi tải gì: kết quả cũ thuộc bộ dữ liệu khác thì không resume
        if changed:
            log(f"  DỪNG: {changed}")
            summary.append((seq, "dữ liệu của config khác lần chạy trước (dùng --out-name khác)"))
            return "fail"

    # 1. dữ liệu + nhãn. Thiếu tệp vì lỗi TẢI -> trả "wait": main() cho tải lại sau --download-wait giây
    #    (trong lúc chờ thì chạy sequence khác); label_persons tải lại chỉ phần còn thiếu.
    miss = missing_inputs(cfg, a.ext)
    attempt = a.dl_attempts.get(seq, 0)
    if not miss and not (a.relabel and attempt == 0):
        log("1. dữ liệu: đủ (pkl, 2D, GT" + (", COLMAP" if a.ext else "") + "), bỏ qua label_persons")
    else:
        attempt += 1
        a.dl_attempts[seq] = attempt
        cmd = [PY, "-m", "preprocessing_data.label_persons", cfg, "--persons", *a.persons]
        if a.data_dir:
            cmd += ["--data-dir", a.data_dir]
        log("1. tải dữ liệu + gán nhãn" + (f" (lần {attempt})" if attempt > 1 else "")
            + (f"; còn thiếu {len(miss)}: {', '.join(miss[:8])}{' …' if len(miss) > 8 else ''}" if miss else ""))
        if a.dry_run:
            log(f"  label_persons: {show(cmd)}")
        else:
            ok_run, text = run_capture("label_persons", cmd, plogs / "label.log")
            miss = missing_inputs(cfg, a.ext)
            errs = [ln.strip() for ln in text.splitlines() if " ERROR" in ln]
            if not errs and not ok_run:   # sập (traceback): dòng cuối là tên lỗi, vd ConnectionError: ...
                errs = [ln.strip() for ln in text.splitlines() if ln.strip()][-1:]
            if miss:
                log(f"   CHƯA ĐỦ sau lần {attempt}: thiếu {len(miss)} ({', '.join(miss[:8])}{' …' if len(miss) > 8 else ''})")
                for e in errs[:6]:
                    log(f"   {e[:220]}")
                # lỗi tải (hoặc không rõ: không có dòng ERROR) -> thử lại; lỗi khác (vd pkl hỏng) -> dừng sequence này
                if errs and not any(DOWNLOAD_HINT.search(e) for e in errs):
                    log("   lỗi không phải do tải: không thử lại, xem log " + rel(plogs / "label.log"))
                    summary.append((seq, "label_persons lỗi (không phải lỗi tải)"))
                    return "fail"
                if a.download_tries and attempt >= a.download_tries:
                    summary.append((seq, f"vẫn thiếu dữ liệu sau {attempt} lần tải"))
                    return "fail"
                return "wait"
            if not ok_run:
                log("   label_persons báo lỗi nhưng đã đủ mọi tệp pipeline cần (vd chỉ thiếu video, không bắt buộc): tiếp tục")
            if attempt > 1:
                log(f"   đã tải đủ sau {attempt} lần")
    # 2. kiểm tra
    if not a.dry_run:
        ok, msgs = check_data(cfg, a.ext)
        log(f"2. kiểm tra dữ liệu: {'đủ' if ok else 'CHƯA ĐỦ'}")
        for m in msgs:
            log(f"   {m}")
        if not ok:
            log("   chạy lại với --relabel (chỉ tải phần còn thiếu) hoặc kiểm tra quyền chia sẻ trên Drive")
            summary.append((seq, "thiếu dữ liệu"))
            return "fail"
    # 3. mask
    replaced = seq in a.replaced_cfgs   # config vừa được ghi đè từ tệp segments: mask cũ thuộc dữ liệu cũ
    if (ROOT / mask).is_file() and not (a.remask or replaced):
        log(f"3. identity mask: đã có {mask}")
    else:
        if replaced and (ROOT / mask).is_file() and not a.dry_run:
            bak = (ROOT / mask).with_name(f"{Path(mask).name}.bak-{time.strftime('%Y%m%d-%H%M%S')}")
            (ROOT / mask).rename(bak)
            log(f"3. config vừa đổi dữ liệu: mask cũ -> {bak.name}")
        log("3. identity mask")
        if not run_step("build_identity_mask", [PY, "build_identity_mask.py", cfg, mask], plogs / "mask.log",
                        a.dry_run):
            summary.append((seq, "build_identity_mask lỗi"))
            return "fail"
    statuses = []
    for sa, out, stage in stages:
        statuses.append(run_stage(sa, seq, cfg, mask, out, plogs, n_auto, mem, ran, summary, stage))
        if statuses[-1] == "wait":   # MUC chờ tải lại video: chạy lại cả sequence sau (giai đoạn xong được bỏ qua)
            return "wait"
    for st in ("fail", "ran", "smoke", "prep", "dry", "skip"):
        if st in statuses:
            return st
    return "done"


def run_stage(a, seq, cfg, mask, out, plogs, n_auto, mem, ran, summary, stage=None):
    """Bước 4–5 cho một bộ phương pháp (a.methods) vào thư mục out. stage = tên giai đoạn phụ (ablation, độ nhạy):
    không ghim vào báo cáo c123_all của pipeline; run_c123.py gộp nó với thư mục chính. None = giai đoạn chính."""
    main = stage is None
    tag = seq if main else f"{seq} [{stage}]"
    if not main:
        log(f"-- {stage}: {len(a.methods)} biến thể -> {rel(out)}")
    # 4. thư mục kết quả + runs trên ổ local
    if a.dry_run:
        log(f"4. kết quả: {rel(out)}; runs -> {(Path(a.runs_dir) / seq) if a.runs_dir else 'volume'}")
    else:
        out.mkdir(parents=True, exist_ok=True)
        log(f"4. kết quả: {rel(out)}; {link_runs(out, a.runs_dir, out.name if not main else seq + ('_smoke' if a.smoke else ''))}")

    # 5a. chạy thử 1 cặp
    if a.smoke:
        if a.dry_run:
            log("5. chạy thử 1 cặp hợp lệ (cần dữ liệu đã gán nhãn để chọn cặp)")
            return "dry"
        idx, total, u = smoke_unit(cfg)
        if idx is None:
            log("5. không tìm được cặp nào có cả hai camera cùng thấy người")
            summary.append((tag, "smoke: không có cặp hợp lệ"))
            return "fail"
        log(f"5. chạy thử cặp {idx}/{total}: {u['person']} {u['A']['id']} -> {u['B']['id']}")
        if uses_muc(a):
            st = muc_stage(a, seq, cfg, plogs, summary, only=(u["person"], u["A"]["id"], u["B"]["id"]))
            if st != "ok":
                return st
        with open(out / f"w{idx}.log", "a", encoding="utf-8") as f:
            p = subprocess.Popen([str(c) for c in worker_cmd(a, cfg, mask, out, idx, total)], cwd=ROOT,
                                 env=worker_env(a), stdout=f, stderr=subprocess.STDOUT)
            CHILDREN.append(p)
            p.wait()
        res = out / f"results_w{idx}.csv"
        rows = list(csv.DictReader(open(res))) if res.is_file() else []
        oks = [r for r in rows if r.get("status") == "ok"]
        log(f"   {len(oks)}/{len(rows)} dòng ok (cần {2 * len(a.methods)} = {len(a.methods)} phương pháp × "
            f"masked/unmasked)" + (f", {oks[0].get('seconds')} giây/cặp" if oks else ""))
        for r in rows:
            if r.get("status") != "ok":
                log(f"   {r.get('method', '')}: {str(r.get('status'))[:200]}")
        summary.append((tag, f"smoke {len(oks)}/{2 * len(a.methods)} ok"))
        return "smoke"
    if a.no_run:
        summary.append((tag, "đã chuẩn bị"))
        return "prep"

    # 5b. chạy song song
    _, total, _ = smoke_unit(cfg)
    if not total:
        log("5. không có cặp Master/Slave nào trong config: bỏ qua")
        summary.append((tag, "bỏ qua: không có cặp"))
        return "skip"
    st = done_units(out) if out.is_dir() else {}
    if total and len(st) >= total:
        ok = sum(s.startswith("ok") for s in st.values())
        log(f"5. đã xong từ trước: {len(st)}/{total} cặp (ok {ok}), không chạy lại")
        summary.append((tag, f"đã xong từ trước ({ok}/{total} ok)"))
        if main:
            ran.append((seq, out))
        return "done"
    prev = previous_workers(out) if out.is_dir() else None
    n = a.workers or n_auto
    if st and prev and prev != n:
        if a.workers:   # người dùng chỉ định rõ số khác: không tự đổi
            log(f"5. DỪNG: {rel(out)} đã chạy với {prev} worker, lần này --workers {n}. Resume chia cặp theo số "
                f"worker nên đổi sẽ chạy trùng: bỏ --workers (tự giữ {prev}), hoặc chia lại bằng reshard_resume.py.")
            summary.append((tag, f"khác số worker ({prev} ≠ {n})"))
            return "fail"
        log(f"5. giữ {prev} worker như lần chạy trước (resume chia cặp theo số worker)")
        n = prev
    meta = out / "pipeline.json"
    dsha = config_data_sha(cfg)
    if st and meta.is_file() and not a.dry_run:
        pm = json.load(open(meta))
        if pm.get("methods") != a.methods:
            log(f"5. DỪNG: {rel(out)} đã chạy với phương pháp {pm.get('methods')}; resume đánh dấu xong theo cặp nên "
                "phương pháp mới sẽ không chạy cho cặp đã xong. Dùng --out-name khác.")
            summary.append((tag, "khác bộ phương pháp"))
            return "fail"
    if uses_muc(a):
        mst = muc_stage(a, seq, cfg, plogs, summary)
        if mst != "ok":
            return mst
    if a.dry_run:
        log(f"5. {n} worker ({total} cặp, đã có {len(st)}): {show(worker_cmd(a, cfg, mask, out, '<k>', n))}")
        if main:
            ran.append((seq, out))
        return "dry"
    json.dump({"n_workers": n, "methods": a.methods, "ext": a.ext, "threads": a.threads, "data_sha": dsha,
               "config": cfg,
               "updated": datetime.datetime.now().isoformat(timespec="seconds")}, open(meta, "w"), indent=1)
    log(f"5. chạy {n} worker: {total} cặp, đã có {len(st)} từ lần trước")
    t0 = time.time()
    bad = run_workers(a, seq, cfg, mask, out, n, total, list(range(n)), mem)
    tries = 0
    while bad and tries < a.retries and len(done_units(out)) < total:
        tries += 1
        log(f"   chạy lại {len(bad)} worker lỗi (lần {tries}/{a.retries}): {bad}")
        bad = run_workers(a, seq, cfg, mask, out, n, total, bad, mem)
    st = done_units(out)
    ok = sum(s.startswith("ok") for s in st.values())
    log(f"   xong sau {(time.time() - t0) / 60:.0f} phút: {len(st)}/{total} cặp, ok {ok}"
        + (f"; vẫn còn {len(bad)} worker lỗi, chạy lại cùng lệnh để tiếp tục" if bad else ""))
    summary.append((tag, f"{ok}/{total} cặp ok, {(time.time() - t0) / 60:.0f} phút"
                    + (f", {len(bad)} worker lỗi" if bad else "")))
    if main:
        ran.append((seq, out))
    return "ran"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--seq", nargs="+", metavar="SEQ",
                    help="tên sequence (configs/<SEQ>.yml), đường dẫn .yml, hoặc mẫu như '0*_grappling2'; "
                         "chạy lần lượt theo thứ tự. Với --segments: mẫu tên sequence trong tệp đó (mặc định mọi "
                         "sequence của tệp)")
    ap.add_argument("--segments", metavar="YML",
                    help="tệp segments gộp nhiều sequence (vd harmony4d_segments.yml): tách thành configs/<seq>.yml "
                         "(preprocessing_data/segments.py) rồi chạy như thường; thiếu dữ liệu thì tự tải")
    ap.add_argument("--segments-replace", action="store_true",
                    help="config có sẵn KHÁC tệp segments: cất bản cũ (.bak-<giờ>) rồi ghi bản mới; mask được tạo "
                         "lại; kết quả cũ của sequence đó không được resume (dùng --out-name khác). Không có cờ "
                         "này thì config có sẵn được giữ và vẫn chạy (có cảnh báo)")
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                    help="phương pháp chính, vào --out-name (mặc định: " + " ".join(DEFAULT_METHODS) + ")")
    ap.add_argument("--abl-methods", nargs="+", metavar="M",
                    help="biến thể ablation, chạy sau phương pháp chính vào --abl-out-name. Mặc định: "
                         + " ".join(ABLATION_METHODS) + " khi --methods là mặc định; không có khi --methods khác "
                         "(vd run_muc_compare.py)")
    ap.add_argument("--abl-out-name", default="{seq}_abl_ext", help="thư mục kết quả của ablation")
    ap.add_argument("--no-ablations", action="store_true", help="không chạy giai đoạn ablation")
    ap.add_argument("--sens-methods", nargs="+", metavar="M",
                    help="biến thể khảo sát độ nhạy, chạy sau ablation vào --sens-out-name. Mặc định: "
                         + " ".join(SENSITIVITY_METHODS) + " khi --methods là mặc định")
    ap.add_argument("--sens-out-name", default="{seq}_sens_ext", help="thư mục kết quả của khảo sát độ nhạy")
    ap.add_argument("--no-sensitivity", action="store_true", help="không chạy giai đoạn độ nhạy")
    ap.add_argument("--main", default="convex_l2", help="phương pháp chính của báo cáo")
    ap.add_argument("--persons", nargs="+", default=["aria01", "aria02"])
    ap.add_argument("--data-dir", help="thư mục dữ liệu cho label_persons (mặc định inputs/drive)")
    ap.add_argument("--root", default="output_gvhmr/method_comparison", help="nơi đặt thư mục kết quả")
    ap.add_argument("--out-name", default="{seq}_convex_ext", help="tên thư mục kết quả")
    ap.add_argument("--workers", type=int,
                    help="mặc định min(--cpu-factor × vCPU, RAM×0,8/--gb-per-worker); sequence đã chạy dở thì "
                         "tự giữ số worker cũ")
    ap.add_argument("--cpu-factor", type=float, default=1.5,
                    help="worker trên mỗi vCPU (> 1 vì worker hay chờ đọc dữ liệu từ volume mạng)")
    ap.add_argument("--gb-per-worker", type=float, default=2.0, help="RAM ước tính mỗi worker (đo được 1–3 GB)")
    ap.add_argument("--threads", type=int, default=1, help="luồng mỗi worker (OMP/MKL/OPENBLAS)")
    ap.add_argument("--runs-dir", default="/root/runs" if os.access("/root", os.W_OK) else "",
                    help="ổ local cho thư mục tạm của từng cặp ('' = giữ trên volume)")
    ap.add_argument("--no-ext", dest="ext", action="store_false", help="chấm bằng EXT=0 (mặc định EXT=1)")
    ap.add_argument("--relabel", action="store_true", help="chạy lại label_persons dù đã có dữ liệu")
    ap.add_argument("--remask", action="store_true", help="tạo lại identity mask")
    ap.add_argument("--retries", type=int, default=2, help="số lần tự chạy lại worker bị lỗi/bị giết")
    ap.add_argument("--download-wait", type=float, default=300.0,
                    help="giây chờ trước khi tải lại khi còn tệp chưa tải được (mặc định 5 phút)")
    ap.add_argument("--download-tries", type=int, default=0,
                    help="tối đa bấy nhiêu lần chạy label_persons cho một sequence (0 = thử đến khi đủ)")
    ap.add_argument("--smoke", action="store_true", help="chỉ chạy 1 cặp hợp lệ vào <seq>_smoke rồi dừng")
    ap.add_argument("--no-run", action="store_true", help="chỉ chuẩn bị (dữ liệu, mask, liên kết runs)")
    ap.add_argument("--no-report", action="store_true", help="không làm báo cáo")
    ap.add_argument("--report-at-end", action="store_true",
                    help="chỉ báo cáo một lần cuối (mặc định: sau mỗi sequence, để luôn có báo cáo mới nhất)")
    ap.add_argument("--report-only-run", action="store_true",
                    help="báo cáo chỉ các sequence vừa chạy (mặc định: mọi sequence trong --root)")
    ap.add_argument("--stop-pod", action="store_true", help="xong hết thì tắt pod RunPod (runpodctl) cho đỡ tiền")
    ap.add_argument("--stagger", type=float, default=2.0, help="giây giữa hai lần khởi động worker")
    ap.add_argument("--poll", type=float, default=60.0, help="giây giữa hai dòng tiến độ")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in kế hoạch, không chạy gì")
    g = ap.add_argument_group("MUC (khi --methods có muc; xem run_muc_compare.py)")
    g.add_argument("--muc-root", help="thư mục MUC_BK (mặc định $MUC_ROOT, ../MUC_BK, /workspace/MUC_BK)")
    g.add_argument("--muc-python", help="python của env muc (mặc định $MUC_PYTHON, "
                                        "../miniconda3/envs/muc/bin/python, /workspace/miniconda3/envs/muc/bin/python)")
    g.add_argument("--muc-ckpt", default="rich", choices=["rich", "human36m"], help="checkpoint MUC")
    g.add_argument("--muc-videos", help="bảng video (.xlsx/.csv: cột action, cam, original_video); mặc định "
                                        f"{DEFAULT_MUC_VIDEOS} (video GVHMR đã chạy của 30 sequence train)")
    g.add_argument("--muc-video-dir", nargs="+", default=[], help="thư mục có sẵn video <seq>*cam<NN>*.mp4")
    g.add_argument("--muc-pred-dir", default="output_gvhmr/muc_predictions", help="nơi ghi tệp dự đoán MUC")
    g.add_argument("--muc-batch", type=int, default=32, help="số ảnh cắt mỗi lượt encoder trên GPU")
    g.add_argument("--muc-selftest", type=int, default=0, metavar="N",
                   help="so cách chạy tách view với Fusion_Net gốc trên N frame (cần trimesh)")
    g.add_argument("--muc-keep-videos", action="store_true", help="giữ video đã tải sau khi chạy MUC")
    g.add_argument("--no-compare", action="store_true",
                   help="--report-mode muc: không tự gộp với kết quả GVHMR + làm HTML/hình (run_c123.py) lúc xong")
    g.add_argument("--muc-ref-name", default="{seq}_convex_ext",
                   help="thư mục kết quả GVHMR để so trong báo cáo MUC (cùng --root)")
    ap.add_argument("--report-mode", choices=["c123", "muc"], default="c123",
                    help="c123: c123_all.py (cần <main>, naive, adaptive_naive); muc: summary.md + bảng MUC")
    a = ap.parse_args(argv)
    if not (a.seq or a.segments):
        ap.error("cần --seq hoặc --segments")
    a.replaced_cfgs, a.pending_cfgs, a.kept_cfgs, a.seg_ncams = set(), set(), [], {}
    # giai đoạn phụ: mặc định chỉ khi --methods là mặc định (vd run_muc_compare.py --methods muc thì không)
    default = a.methods == DEFAULT_METHODS
    for attr, off, preset in (("abl_methods", a.no_ablations, ABLATION_METHODS),
                              ("sens_methods", a.no_sensitivity, SENSITIVITY_METHODS)):
        given = getattr(a, attr)
        if off:
            ms = []
        elif given is None:
            ms = list(preset) if default else []
        else:
            ms = given
        setattr(a, attr, [m for m in ms if m not in a.methods])
    a.sens_methods = [m for m in a.sens_methods if m not in a.abl_methods]
    a.extra = [("ablation", a.abl_methods, a.abl_out_name), ("độ nhạy", a.sens_methods, a.sens_out_name)]
    names = [a.out_name] + [n for _, ms, n in a.extra if ms]
    if len({n.format(seq="x") for n in names}) < len(names):
        ap.error("--out-name, --abl-out-name, --sens-out-name phải khác nhau")
    a.muc_attempts = {}
    a.muc_pred_dir = (ROOT / a.muc_pred_dir).resolve()
    a.muc_root = a.muc_root or first_existing(os.environ.get("MUC_ROOT"), ROOT.parent / "MUC_BK", "/workspace/MUC_BK")
    a.muc_python = a.muc_python or first_existing(os.environ.get("MUC_PYTHON"),
                                                  ROOT.parent / "miniconda3/envs/muc/bin/python",
                                                  "/workspace/miniconda3/envs/muc/bin/python")
    signal.signal(signal.SIGTERM, stop_children)
    signal.signal(signal.SIGINT, stop_children)

    cpus, mem = cpu_limit(), mem_limit_gb()
    n_auto = max(1, min(int(round(a.cpu_factor * cpus)), int(mem * 0.8 / a.gb_per_worker)))
    root = (ROOT / a.root).resolve()
    skipped = []
    if a.segments:
        if not Path(a.segments).expanduser().is_file():
            sys.exit(f"--segments {a.segments}: không có tệp này")
        a.segments = str(Path(a.segments).expanduser().resolve())
        specs, skipped = segment_specs(a, root)
    else:
        specs = expand_specs(a.seq)
    log(f"pod: {cpus} vCPU, {mem:.0f} GB RAM -> "
        + (f"{a.workers} worker" if a.workers else f"{n_auto} worker (tự chọn)")
        + f", {a.threads} luồng/worker; EXT={int(a.ext)}; phương pháp: {' '.join(a.methods)}")
    for label, ms, name in a.extra:
        if ms:
            log(f"{label} ({len(ms)}, chạy sau phương pháp chính, vào {name}): " + " ".join(ms))
    log(f"{len(specs)} sequence, chạy lần lượt: {', '.join(resolve_spec(s)[0] for s in specs)}")
    if uses_muc(a):
        if not a.muc_videos and (ROOT / DEFAULT_MUC_VIDEOS).is_file():
            a.muc_videos = str(ROOT / DEFAULT_MUC_VIDEOS)
        if a.muc_videos:
            a.muc_videos = str(Path(a.muc_videos).expanduser().resolve())
            if not Path(a.muc_videos).is_file():
                sys.exit(f"--muc-videos {a.muc_videos}: không có tệp này")
        log(f"MUC: MUC_BK {a.muc_root or 'KHÔNG THẤY'}, python {a.muc_python or 'KHÔNG THẤY'}, checkpoint {a.muc_ckpt}; "
            f"dự đoán ở {rel(a.muc_pred_dir)}; video: " + (rel(a.muc_videos) if a.muc_videos else "YAML / --muc-video-dir"))
        if not (a.muc_root and a.muc_python):
            log("CẢNH BÁO: không thấy MUC_BK / env muc (--muc-root, --muc-python): chỉ chạy được các sequence đã có "
                "đủ tệp dự đoán MUC")
    if a.workers and a.workers * a.gb_per_worker > 0.8 * mem:
        log(f"CẢNH BÁO: {a.workers} worker × {a.gb_per_worker:g} GB > 80% RAM: worker có thể bị hệ thống giết (hết RAM)")

    summary, ran, statuses = list(skipped), [], ["fail"] * len(skipped)
    a.dl_attempts = {}   # số lần đã chạy label_persons của từng sequence
    queue, waiting = list(specs), {}   # waiting: sequence chờ tải lại -> thời điểm được thử lại
    t_all = time.time()
    while queue or waiting:
        if queue:
            spec = queue.pop(0)
        else:   # hết việc khác: chờ tới lượt tải lại sớm nhất
            spec = min(waiting, key=waiting.get)
            pause = waiting.pop(spec) - time.time()
            if pause > 0:
                log()
                log(f"chờ {dur(pause)} rồi tải lại {resolve_spec(spec)[0]} "
                    f"(lần {a.dl_attempts.get(resolve_spec(spec)[0], 0) + 1})")
                time.sleep(pause)
        t0 = time.time()
        try:
            status = run_one(a, spec, root, n_auto, mem, ran, summary)
        except SystemExit:
            raise
        except Exception as ex:   # một sequence hỏng không được làm dừng cả lượt chạy qua đêm
            import traceback
            log(f"  LỖI không lường trước ở {spec}: {type(ex).__name__}: {ex}")
            traceback.print_exc()
            stop_children()
            summary.append((resolve_spec(spec)[0], f"lỗi {type(ex).__name__}"))
            status = "fail"
        if status == "wait":   # chưa tải đủ: thử lại sau --download-wait, không chặn các sequence khác
            waiting[spec] = time.time() + a.download_wait
            log(f"  tải lại sau {dur(a.download_wait)}"
                + (f"; trong lúc chờ chạy {len(queue)} sequence còn lại" if queue else ""))
            continue
        statuses.append(status)
        log(f"  ({resolve_spec(spec)[0]}: {(time.time() - t0) / 60:.0f} phút)")
        # báo cáo ngay sau mỗi sequence vừa chạy: sáng ra luôn có báo cáo mới nhất dù sequence sau bị lỗi
        if status == "ran" and not (a.no_report or a.report_at_end):
            report(a, root, ran)

    # báo cáo cuối: khi chọn --report-at-end, khi chỉ xem kế hoạch, hoặc khi chưa có lần báo cáo nào ở trên
    if ran and not (a.no_report or a.smoke) and (a.report_at_end or a.dry_run or "ran" not in statuses):
        report(a, root, ran)
    if a.report_mode == "muc" and not (a.no_compare or a.no_report or a.smoke):
        compare_all(a, list(dict.fromkeys(resolve_spec(x)[0] for x in specs)))
    log()
    log(f"TÓM TẮT sau {(time.time() - t_all) / 3600:.1f} giờ:")
    for s_, r in summary:
        log(f"  {s_}: {r}")
    extra = [(label, name) for label, ms, name in a.extra if ms]
    if extra and not a.smoke:
        log(f"  {', '.join(f'{l} ở {n}' for l, n in extra)} (báo cáo trên chỉ gồm {a.out_name}); bảng/hình gộp mọi "
            "phương pháp: " + show([PY, "run_c123.py", "--source", f"{a.root}/{a.out_name}"]
                                   + [x for _, n in extra for x in ("--source", f"{a.root}/{n}")]
                                   + (["--seq", *[s for s, _ in ran]] if ran else [])))
    if a.kept_cfgs:
        log(f"  CẢNH BÁO: chạy bằng config có sẵn, khác tệp segments {a.segments}: {', '.join(a.kept_cfgs)} "
            "(--segments-replace để dùng tệp segments)")
    if a.stop_pod and not a.dry_run:
        stop_pod()
    if "fail" in statuses:   # mã thoát 1 khi có sequence lỗi, để nối lệnh bằng && cho đúng
        sys.exit(1)


if __name__ == "__main__":
    main()
