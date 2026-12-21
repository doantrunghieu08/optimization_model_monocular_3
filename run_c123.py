#!/usr/bin/env python3
"""Một lệnh: gom kết quả của mọi workspace vào một chỗ rồi làm mọi bảng / hình cho đề xuất, ablation, baseline và MUC.

Workspace CPU chạy đề xuất + ablation (run_gvhmr_pipeline.py -> output_gvhmr/method_comparison/<seq>_convex_ext),
workspace GPU chạy MUC (run_muc_compare.py -> output_muc/method_comparison/<seq>_muc_ext). Lệnh này:
  0. --fetch NGUỒN ĐÍCH (lặp được): kéo kết quả từ workspace khác về ĐÍCH, chỉ các tệp nhỏ (results_w*.csv,
     run_meta.json, pipeline.json, summary.md; bỏ runs/, old/, tệp dự đoán). NGUỒN: s3://<volume id>/<đường dẫn trong
     volume> (aws s3 sync, S3 API của RunPod), host:/đường/dẫn (rsync qua SSH) hoặc thư mục trên máy này.
  1. gom: mỗi sequence -> <out>/<seq>_all_ext. Nguồn đầu (--source thứ nhất) là gốc, chép nguyên. Nguồn sau: chỉ giữ
     hàng ok của cặp (person, master, slave, mask) có ở gốc với CÙNG mono (PA, MPJPE, MBLE, Accel lệch < --tol mm) và
     cùng số frame, tức cùng pose export, cùng frame, cùng mask; phương pháp đã có ở nguồn trước thì bỏ. Khác EXT hay
     khác loại đầu vào thì bỏ cả nguồn. Mọi hàng bị loại được kê trong <out>/<seq>_all_ext/merge.md.
  2. report_all_methods.py: mọi phương pháp (mono, baseline, MUC, ablation, đề xuất) trên các cặp chung: bảng
     (md/csv/tex), hình (png/pdf), <out>/analysis/report_all_methods_<main>.html (đầu trang: tóm tắt đề xuất so với
     MUC và baseline)
  3. c123_all.py trên <out>: C1–C3 của <main> so với naive, adaptive_naive, ablation (MUC không bị coi là ablation),
     <out>/analysis/report_<main>.html

  venv311/bin/python run_c123.py                                   # output_gvhmr + output_muc -> output_all
  venv311/bin/python run_c123.py --seq '0*_grappling2' --dry-run
  venv311/bin/python run_c123.py \\
      --fetch s3://<volume GPU>/optimization_model_monocular_3/output_muc/method_comparison output_muc/method_comparison \\
      --aws-profile runpod --s3-region EUR-IS-1 --s3-endpoint https://s3api-eur-is-1.runpod.io
  venv311/bin/python run_c123.py --source 'output_gvhmr/method_comparison/{seq}_convex_ext' \\
      --source 'output_gvhmr/method_comparison/{seq}_abl2_ext' --source 'output_muc/method_comparison/{seq}_muc_ext'
Ablation mới chạy vào thư mục khác (run_gvhmr_pipeline.py --methods convex_l2 'convex_l2@k=v' --out-name
'{seq}_abl2_ext') thì thêm một --source như ví dụ cuối.

--disable-depth-flag: gộp lượt run_gvhmr_pipeline.py --disable-depth-flag (convex_l2 không có cờ nổ depth, các thư mục
output_gvhmr/method_comparison_nodepth/<seq>_convex_nodepth_ext, _abl_nodepth_ext, _sens_nodepth_ext) với MUC như cũ
(MUC không dùng cờ này), ra output_all/method_comparison_nodepth (không đè output_all/method_comparison của lượt
có cờ):
  venv311/bin/python run_c123.py --disable-depth-flag --seq '0*_grappling2'
"""
import argparse
import csv
import datetime
import fnmatch
import glob
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
SCRIPTS = ROOT / "output" / "method_comparison" / "analysis" / "scripts"
DEFAULT_SOURCES = ["output_gvhmr/method_comparison/{seq}_convex_ext", "output_gvhmr/method_comparison/{seq}_abl_ext",
                   "output_gvhmr/method_comparison/{seq}_sens_ext", "output_muc/method_comparison/{seq}_muc_ext"]
# --disable-depth-flag: thư mục GVHMR mang nhãn _nodepth (run_gvhmr_pipeline.nodepth_name), MUC giữ nguyên
NODEPTH_SOURCES = [s.replace("output_gvhmr/method_comparison/", "output_gvhmr/method_comparison_nodepth/")[:-len("_ext")]
                   + "_nodepth_ext" for s in DEFAULT_SOURCES[:-1]] + DEFAULT_SOURCES[-1:]
DEFAULT_OUT, NODEPTH_OUT = "output_all/method_comparison", "output_all/method_comparison_nodepth"
KEEP = ("results_w*.csv", "run_meta.json", "pipeline.json", "summary.md")
MONO = ("pa", "mpjpe", "mble", "accel")
OWN = "merge.json"   # thư mục gom do lệnh này tạo: chỉ xoá các tệp ghi trong merge.json


def log(msg=""):
    print(f"[{datetime.datetime.now():%H:%M:%S}] {msg}" if msg else "", flush=True)


def rel(p):
    """Tương đối với gốc repo khi nằm trong repo; không đi theo symlink (venv311/bin/python)."""
    p = Path(os.path.abspath(p))
    return str(p.relative_to(ROOT)) if ROOT in p.parents else str(p)


def absolute(p):
    p = Path(p).expanduser()
    return p if p.is_absolute() else ROOT / p


# ----------------------------------------------------------------------------- 0. kéo kết quả về
def fetch_cmd(src, dst, a):
    """Lệnh kéo kết quả (list) hoặc None với thư mục trên máy này."""
    if src.startswith("s3://"):
        cmd = ["aws", "s3", "sync", src.rstrip("/"), str(dst), "--exclude", "*"]
        for k in KEEP:
            cmd += ["--include", f"*{k}"]
        cmd += ["--exclude", "*/runs/*", "--exclude", "*/old/*"]
        for flag, v in (("--profile", a.aws_profile), ("--region", a.s3_region), ("--endpoint-url", a.s3_endpoint)):
            if v:
                cmd += [flag, v]
        return cmd
    if re.match(r"^[^/]+:", src):   # host:/path -> rsync qua SSH (luật đầu tiên khớp thắng)
        cmd = ["rsync", "-a", "--prune-empty-dirs", "--exclude", "runs/", "--exclude", "old/", "--include", "*/"]
        for k in KEEP:
            cmd += ["--include", k]
        return cmd + ["--exclude", "*", src.rstrip("/") + "/", str(dst) + "/"]
    return None


def copy_results(src, dst):
    n = 0
    for f in Path(src).rglob("*"):
        r = f.relative_to(src)
        if f.is_file() and not ({"runs", "old"} & set(r.parts)) and any(fnmatch.fnmatch(f.name, k) for k in KEEP):
            t = Path(dst) / r
            if not t.exists() or t.stat().st_mtime < f.stat().st_mtime or t.stat().st_size != f.stat().st_size:
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, t)
                n += 1
    return n


def fetch(a):
    ok = True
    for src, dst in a.fetch:
        dst = absolute(dst)
        cmd = fetch_cmd(src, dst, a)
        if cmd is None:
            if not Path(src).expanduser().is_dir():
                log(f"0. --fetch {src}: không có thư mục này")
                ok = False
                continue
            log(f"0. chép kết quả {src} -> {rel(dst)}" + (" (--dry-run)" if a.dry_run else ""))
            if not a.dry_run:
                log(f"   {copy_results(Path(src).expanduser(), dst)} tệp mới / đổi")
            continue
        log(f"0. kéo kết quả: {' '.join(cmd)}")
        if a.dry_run:
            continue
        if not shutil.which(cmd[0]):
            log(f"   KHÔNG có lệnh {cmd[0]} trên máy này. Kéo bằng máy có {cmd[0]} (vd máy local đã cấu hình "
                f"profile runpod) rồi chép lên, hoặc cài: {'pip install --user awscli' if cmd[0] == 'aws' else cmd[0]}")
            ok = False
            continue
        dst.mkdir(parents=True, exist_ok=True)
        if subprocess.run(cmd).returncode:
            log("   LỖI khi kéo (kiểm tra khoá S3 / profile / endpoint / region của datacenter chứa volume)")
            ok = False
    return ok


# ----------------------------------------------------------------------------- 1. gom
def template_seqs(tpl):
    """Các sequence có thư mục theo mẫu tpl ('…/{seq}_muc_ext'); bỏ thư mục smoke. Mẫu không có {seq} (một thư mục
    cố định dùng cho mọi sequence) -> []."""
    if "{seq}" not in tpl:
        return []
    t = str(absolute(tpl))
    rx = re.compile("^" + re.escape(t).replace(re.escape("{seq}"), "(.+)") + "$")
    out = []
    for d in sorted(glob.glob(t.replace("{seq}", "*"))):
        m = rx.match(d)
        if m and Path(d).is_dir() and "smoke" not in m.group(1) and glob.glob(f"{d}/results_w*.csv"):
            out.append(m.group(1))
    return out


def read_rows(d):
    """[(tên tệp, các cột, các hàng)] của results_w*.csv."""
    out = []
    for f in sorted(Path(d).glob("results_w*.csv")):
        with open(f, newline="", encoding="utf-8") as fh:
            r = csv.DictReader(fh)
            out.append((f.name, list(r.fieldnames or []), list(r)))
    return out


def meta_of(d):
    try:
        return json.load(open(Path(d) / "run_meta.json", encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def unit(r):
    return r.get("person"), r.get("master"), r.get("slave"), r.get("mask")


def mono_ref(rows):
    """{(person, master, slave, mask): (frames, {chỉ số: mono})} từ các hàng ok của nguồn gốc."""
    ref = {}
    for _, _, rs in rows:
        for r in rs:
            if str(r.get("status", "")).startswith("ok") and r.get("method"):
                ref.setdefault(unit(r), (fnum(r.get("frames")), {k: fnum(r.get(f"{k}_mono")) for k in MONO}))
    return ref


def check_row(r, ref, tol):
    """None nếu hàng khớp gốc, ngược lại lý do."""
    k = unit(r)
    if k not in ref:
        return "cặp không có (ok) ở nguồn gốc"
    frames, mono = ref[k]
    if fnum(r.get("frames")) != frames:
        return "khác số frame"
    gap = max(abs(fnum(r.get(f"{m}_mono")) - v) for m, v in mono.items())
    if not gap <= tol:   # cũng bắt NaN
        return "khác mono"
    return None


def clean_merged(d):
    """Xoá các tệp lần gom trước ghi (theo merge.json). Thư mục có dữ liệu mà không do lệnh này tạo: không động vào."""
    own = d / OWN
    if own.is_file():
        for f in json.load(open(own, encoding="utf-8")).get("files", []) + [OWN]:
            (d / f).unlink(missing_ok=True)
        return True
    return not d.exists() or not any(d.iterdir())


def dangling(d):
    """Thư mục là symlink sang volume --backup của run_gvhmr_pipeline mà volume đó chưa gắn vào máy này."""
    d = Path(d)
    if d.is_symlink() and not d.exists():
        return f" (symlink tới {os.readlink(d)} nhưng không thấy: volume --backup chưa gắn vào máy này?)"
    return ""


def merge_seq(seq, sources, out_dir, tol, dry):
    """Gom một sequence. -> (thư mục gom, [dòng báo cáo]) hoặc (None, [lý do])."""
    dirs = [absolute(s.format(seq=seq)) for s in sources]
    if not (dirs[0].is_dir() and glob.glob(f"{dirs[0]}/results_w*.csv")):
        return None, [f"không có nguồn gốc {rel(dirs[0])}{dangling(dirs[0])}"]
    base_rows = read_rows(dirs[0])
    ref = mono_ref(base_rows)
    base_meta = meta_of(dirs[0])
    methods = list(base_meta.get("methods") or dict.fromkeys(r.get("method") for _, _, rs in base_rows for r in rs
                                                             if r.get("method")))
    seen = {(unit(r), r.get("method")) for _, _, rs in base_rows for r in rs if r.get("method")}
    report = [f"# Gom {seq}", "", f"- gốc: `{rel(dirs[0])}` ({sum(len(rs) for _, _, rs in base_rows)} hàng, "
              f"phương pháp {', '.join(methods)}, config_sha {base_meta.get('config_sha')}, "
              f"commit {base_meta.get('commit')})"]
    extra, merged_from = [], [{"dir": rel(dirs[0]), "rows": sum(len(rs) for _, _, rs in base_rows), "base": True}]
    for i, d in enumerate(dirs[1:], start=1):
        if not (d.is_dir() and glob.glob(f"{d}/results_w*.csv")):
            report.append(f"- `{rel(d)}`: chưa có kết quả{dangling(d)}")
            continue
        m = meta_of(d)
        why = [f"{k} {m.get(k)} ≠ {base_meta.get(k)}" for k in ("ext", "input_model")
               if k in m and k in base_meta and m.get(k) != base_meta.get(k)]
        if why:
            report.append(f"- `{rel(d)}`: BỎ cả nguồn ({'; '.join(why)})")
            continue
        from muc_baseline.shared import stale_results
        stale = stale_results(rel(d))
        if stale:
            report.append(f"- CẢNH BÁO `{rel(d)}`: MPJPE của MUC là của bản cũ. {stale}")
            print(f"[{seq}] CẢNH BÁO: MPJPE của MUC là của bản cũ. {stale}", flush=True)
        kept, drop = [], {}
        cols = []
        for _, c, rs in read_rows(d):
            cols += [x for x in c if x not in cols]
            for r in rs:
                if not str(r.get("status", "")).startswith("ok") or not r.get("method"):
                    continue
                if (unit(r), r["method"]) in seen:
                    drop["phương pháp đã có ở nguồn trước"] = drop.get("phương pháp đã có ở nguồn trước", 0) + 1
                    continue
                bad = check_row(r, ref, tol)
                if bad:
                    drop[bad] = drop.get(bad, 0) + 1
                    continue
                kept.append(r)
        for r in kept:
            seen.add((unit(r), r["method"]))
        new_methods = list(dict.fromkeys(r["method"] for r in kept))
        methods += [x for x in new_methods if x not in methods]
        sha = m.get("config_sha")
        warn = f"; CẢNH BÁO config_sha {sha} ≠ {base_meta.get('config_sha')}" if sha != base_meta.get("config_sha") else ""
        report.append(f"- `{rel(d)}`: giữ {len(kept)} hàng ({', '.join(new_methods) or 'không phương pháp mới'})"
                      + (f", bỏ {sum(drop.values())}: " + "; ".join(f"{n} × {k}" for k, n in drop.items()) if drop else "")
                      + warn)
        if kept:
            extra.append((f"results_w_src{i}.csv", cols, kept))
        merged_from.append({"dir": rel(d), "rows": len(kept), "dropped": drop, "methods": new_methods,
                            "config_sha": sha, "commit": m.get("commit")})
    out = out_dir / f"{seq}_all_ext"
    if dry:
        return out, report
    if not clean_merged(out):
        return None, [f"{rel(out)} đã có dữ liệu không do run_c123.py tạo (không có {OWN}): không ghi đè"]
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for name, _, _ in base_rows:   # gốc: chép nguyên từng byte
        shutil.copy2(dirs[0] / name, out / name)
        files.append(name)
    for name, cols, rs in extra:
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(rs)
        files.append(name)
    meta = dict(base_meta, methods=methods, merged_from=merged_from,
                merged_at=datetime.datetime.now().isoformat(timespec="seconds"))
    json.dump(meta, open(out / "run_meta.json", "w", encoding="utf-8"), indent=1)
    (out / "merge.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    files += ["run_meta.json", "merge.md", "summary.md"]
    json.dump({"files": files, "sources": merged_from}, open(out / OWN, "w", encoding="utf-8"), indent=1)
    return out, report


def copy_feats(seq, sources, out_dir):
    """Đặc trưng C2 (prefusion_features_<seq>.csv) đã tính ở thư mục analysis của nguồn gốc: chép sang (C2 không
    phải tính lại, kể cả trên máy không có dữ liệu)."""
    src = absolute(sources[0].format(seq=seq)).parent / "analysis" / f"prefusion_features_{seq}.csv"
    dst = out_dir / "analysis" / f"prefusion_features_{seq}.csv"
    if src.is_file() and (not dst.is_file() or dst.stat().st_mtime < src.stat().st_mtime):
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def run(name, cmd, dry, quiet=False):
    log(f"  {name}: {' '.join(rel(c) if os.path.isabs(str(c)) else str(c) for c in cmd)}")
    if dry:
        return True
    rc_ = subprocess.run([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.DEVNULL if quiet else None,
                         env=dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")).returncode
    if rc_:
        log(f"  {name}: lỗi (mã {rc_})")
    return rc_ == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--seq", nargs="+", metavar="SEQ", help="mẫu tên sequence (mặc định: mọi sequence có nguồn gốc)")
    ap.add_argument("--source", action="append", metavar="TEMPLATE",
                    help="thư mục kết quả theo mẫu có {seq}; nguồn đầu là gốc (mặc định: "
                         + ", ".join(DEFAULT_SOURCES) + ")")
    ap.add_argument("--out", help=f"nơi gom (mỗi sequence: <seq>_all_ext; mặc định {DEFAULT_OUT}, "
                                  f"với --disable-depth-flag: {NODEPTH_OUT})")
    ap.add_argument("--disable-depth-flag", action="store_true",
                    help="nguồn mặc định là lượt convex_l2 không có cờ nổ depth: " + ", ".join(NODEPTH_SOURCES))
    ap.add_argument("--main", default="convex_l2", help="phương pháp đề xuất")
    ap.add_argument("--tol", type=float, default=1e-3,
                    help="mm: lệch mono tối đa giữa hai nguồn (khác máy ~1e-5 mm do dấu phẩy động)")
    ap.add_argument("--fetch", nargs=2, action="append", default=[], metavar=("NGUỒN", "ĐÍCH"),
                    help="kéo kết quả về trước khi gom (s3://volume/path, host:/path hoặc thư mục)")
    ap.add_argument("--aws-profile", help="profile aws cho s3:// (vd runpod)")
    ap.add_argument("--s3-region", help="vd EUR-IS-1 (datacenter của volume)")
    ap.add_argument("--s3-endpoint", help="vd https://s3api-eur-is-1.runpod.io")
    ap.add_argument("--skip-c123", action="store_true", help="không chạy c123_all.py")
    ap.add_argument("--skip-figs", action="store_true", help="không vẽ hình")
    ap.add_argument("--no-embed", action="store_true", help="HTML trỏ tới PNG thay vì nhúng")
    ap.add_argument("--dry-run", action="store_true", help="chỉ in kế hoạch")
    a = ap.parse_args(argv)
    sources = a.source or (NODEPTH_SOURCES if a.disable_depth_flag else DEFAULT_SOURCES)
    a.out = a.out or (NODEPTH_OUT if a.disable_depth_flag else DEFAULT_OUT)
    out_dir = absolute(a.out)
    if out_dir.resolve() in [absolute(s.format(seq="x")).parent.resolve() for s in sources]:
        sys.exit(f"--out {a.out} trùng thư mục của một nguồn: chọn nơi gom riêng")

    if "{seq}" not in sources[0]:
        sys.exit(f"nguồn gốc {sources[0]} phải chứa {{seq}} (vd output_gvhmr/method_comparison/{{seq}}_convex_ext)")
    ok = fetch(a) if a.fetch else True
    seqs = template_seqs(sources[0])
    if a.seq:
        seqs = [s for s in seqs if any(fnmatch.fnmatchcase(s, p) for p in a.seq)]
    for s in sources[1:]:
        orphan = [x for x in template_seqs(s) if x not in seqs and (not a.seq or any(fnmatch.fnmatchcase(x, p)
                                                                                       for p in a.seq))]
        if orphan:
            log(f"chỉ có ở {s} (thiếu nguồn gốc, bỏ qua): {', '.join(orphan)}")
    if not seqs:
        sys.exit(f"không có sequence nào có kết quả ở {sources[0]}")
    log(f"1. gom {len(seqs)} sequence vào {rel(out_dir)}" + (" (--dry-run)" if a.dry_run else ""))
    merged = {}
    for seq in seqs:
        d, rep = merge_seq(seq, sources, out_dir, a.tol, a.dry_run)
        for ln in rep[2:] if d else rep:
            log(f"   {seq}: {ln.lstrip('- ')}")
        if d:
            merged[seq] = d
            if not a.dry_run:
                copy_feats(seq, sources, out_dir)
    if not merged:
        sys.exit("không gom được sequence nào")

    log("2. mọi phương pháp (đề xuất, ablation, baseline, MUC)")
    cmd = [PY, SCRIPTS / "report_all_methods.py", "--main", a.main, "--out", out_dir / "analysis"]
    for s, d in merged.items():
        cmd += ["--seq", s, d]
    ok &= run("report_all_methods", cmd + (["--no-figs"] if a.skip_figs else [])
              + (["--no-embed"] if a.no_embed else []), a.dry_run)

    if a.skip_c123:
        for s, d in merged.items():
            run(f"summarize {s}", [PY, "run_method_comparison.py", "summarize", "--out", d], a.dry_run, quiet=True)
    else:
        log("3. C1–C3 (c123_all.py)")
        cmd = [PY, SCRIPTS / "c123_all.py", "--main", a.main, "--root", out_dir, "--seq", *merged]
        for s, d in merged.items():
            cmd += ["--pin", s, d]
        ok &= run("c123_all", cmd + (["--skip-figs"] if a.skip_figs else []) + (["--no-embed"] if a.no_embed else []),
                  a.dry_run)
    log()
    log(f"xong{'' if ok else ' (có bước lỗi)'}: {rel(out_dir / 'analysis' / f'report_all_methods_{a.main}.html')}"
        + ("" if a.skip_c123 else f", {rel(out_dir / 'analysis' / f'report_{a.main}.html')}"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
