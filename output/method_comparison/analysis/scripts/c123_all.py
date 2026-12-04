#!/usr/bin/env python3
"""Một lệnh cho cả báo cáo so sánh phương pháp (mặc định GVHMR, phương pháp chính convex_l2).

Lần lượt chạy, rồi gom kết quả vào một trang HTML (bảng + hình, nhúng sẵn, gửi đi được như một tệp):
  1. run_method_comparison.py summarize      -> <thư mục kết quả>/summary.md
  2. prefusion_feats_any.py (đặc trưng C2)   -> analysis/prefusion_features_<seq>.csv (chỉ tạo khi chưa có)
  3. report_c123.py, từng sequence và gộp     -> analysis/report_<main>_<seq>.txt, analysis/report_<main>_all.txt
  4. c123_best_figs.py (hình C1–C3, tự chọn)  -> analysis/c123_best_figs_<main>/
  5. trang tổng hợp                           -> analysis/report_<main>.html

Chạy từ gốc repo:
  venv311/bin/python output/method_comparison/analysis/scripts/c123_all.py                    # mọi sequence
  venv311/bin/python output/method_comparison/analysis/scripts/c123_all.py --seq 004_grappling2
Tuỳ chọn: --main <pp> (mặc định convex_l2), --root <thư mục kết quả> (mặc định output_gvhmr/method_comparison),
--wham (kết quả WHAM trong output/method_comparison), --refresh-feats (tạo lại đặc trưng), --skip-figs,
--no-embed (HTML trỏ tới tệp hình thay vì nhúng).
Một bước lỗi không dừng các bước sau; đầu ra từng bước ở analysis/logs_<main>/<bước>.log.
Sequence = thư mục kết quả (EXT=1, có đủ <main>, naive, adaptive_naive) mới nhất cho mỗi tệp cấu hình;
thư mục *smoke* bị bỏ qua.
"""
import argparse
import base64
import csv
import datetime
import glob
import html
import json
import os
import re
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))   # scripts -> analysis -> method_comparison -> output -> repo
sys.path.insert(0, HERE)
import report_c123 as rc  # noqa: E402


# ----------------------------------------------------------------------------- chạy từng bước
class Steps:
    def __init__(self, logdir):
        self.logdir, self.done = logdir, []
        os.makedirs(logdir, exist_ok=True)

    def run(self, name, cmd):
        """Chạy cmd từ gốc repo, ghi đầu ra vào <logdir>/<name>.log; trả về True nếu thành công."""
        log = os.path.join(self.logdir, f"{name}.log")
        t0 = time.time()
        with open(log, "w", encoding="utf-8") as f:
            f.write("$ " + " ".join(cmd) + "\n\n")
            f.flush()
            rc_ = subprocess.run(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")).returncode
        ok = rc_ == 0
        last = ""
        if not ok:
            lines = [ln.strip() for ln in open(log, encoding="utf-8", errors="replace") if ln.strip()]
            last = lines[-1][:200] if lines else ""
        self.done.append((name, ok, time.time() - t0, log, last))
        print(f"  [{'ok' if ok else 'LỖI'}] {name} ({time.time() - t0:.0f} s)"
              + ("" if ok else f": {last}\n         xem {rel(log)}"), flush=True)
        return ok


def rel(p):
    """Đường dẫn tương đối với gốc repo khi nằm trong repo, còn lại giữ nguyên tuyệt đối."""
    p = os.path.abspath(p)
    return os.path.relpath(p, ROOT) if p.startswith(ROOT + os.sep) else p


def has_rows(path):
    try:
        with open(path, encoding="utf-8") as f:
            return sum(1 for _ in f) > 1
    except OSError:
        return False


def has_local_data(cfg):
    """label_persons đã chạy trên máy này: YAML có pkl_local trỏ tới tệp tồn tại."""
    try:
        txt = open(os.path.join(ROOT, cfg), encoding="utf-8").read()
    except OSError:
        return False
    paths = [ln.split(":", 1)[1].strip().strip('"\'') for ln in txt.splitlines() if ln.strip().startswith("pkl_local:")]
    return bool(paths) and any(os.path.isfile(p) for p in paths)


def supports(script, flag):
    try:
        return flag in open(script, encoding="utf-8").read()
    except OSError:
        return False


# ----------------------------------------------------------------------------- dữ liệu cho trang HTML
def unit_status(d):
    """(units_total, ok, skip, lỗi, lỗi phổ biến nhất) theo đơn vị (person, master, slave)."""
    st = {}
    for f in glob.glob(f"{d}/results_w*.csv"):
        for r in csv.DictReader(open(f)):
            k = (r["person"], r["master"], r["slave"])
            s = str(r.get("status", ""))
            if k not in st or s.startswith("ok"):
                st[k] = s
    total = int(json.load(open(f"{d}/run_meta.json")).get("units_total") or 0)
    # rút gọn đường dẫn trong thông báo lỗi (giữ 2 phần cuối, vd …/cam09/x.pkl) để còn thấy camera nào
    short = lambda s: re.sub(r"(?:/[^\s/:,]+){3,}", lambda m: "…/" + "/".join(m.group(0).split("/")[-2:]), s)
    errs = [short(s) for s in st.values() if s.startswith("error")]
    top = max(set(errs), key=errs.count) if errs else ""
    top = f"{errs.count(top)} × {top[:140]}" if top else ""
    return (total, sum(s.startswith("ok") for s in st.values()), sum(s.startswith("skip") for s in st.values()),
            len(errs), top)


def abs_rows(seqs):
    """Sai số tuyệt đối (mm, masked) theo sequence + MACRO, cùng cách tính với bảng 'Theo sequence' của report."""
    rows, per = [], []
    for name, d in seqs.items():
        M = rc.load_dir(d, "masked", quiet=True)[0]
        if not M:
            continue
        excl = rc.mpjpe_outlier_masters(M)[0]
        vals = {}
        for met in ("pa", "mpjpe", "accel"):
            ks = [k for k in M if not (met == "mpjpe" and k[:2] in excl)]
            mono = float(np.mean([M[k][rc.MAIN][met + "_mono"] for k in ks]))
            vals[met] = [mono] + [float(np.mean([M[k][m][met + "_mono"] - M[k][m][met] for k in ks])) for m in rc.METHODS]
        rows.append((name, len(M), vals))
        per.append(vals)
    if len(per) > 1:
        rows.append(("MACRO", None, {met: [float(np.mean([p[met][i] for p in per])) for i in range(4)]
                                     for met in ("pa", "mpjpe", "accel")}))
    return rows


def read_csv(path):
    try:
        return list(csv.DictReader(open(path, encoding="utf-8")))
    except OSError:
        return []


def md_table(path):
    """Các bảng Markdown trong selection.md -> {tiêu đề ##: [hàng]}."""
    out, cur = {}, None
    try:
        lines = open(path, encoding="utf-8").read().splitlines()
    except OSError:
        return out
    for ln in lines:
        if ln.startswith("## "):
            cur = ln[3:].strip()
            out[cur] = []
        elif cur and ln.startswith("|") and not ln.startswith("|---"):
            out[cur].append([c.strip() for c in ln.strip("|").split("|")])
    return out


# ----------------------------------------------------------------------------- HTML
CSS = """
:root { --surface:#fcfcfb; --page:#f9f9f7; --ink:#0b0b0b; --ink2:#52514e; --muted:#898781; --grid:#e1e0d9;
        --axis:#c3c2b7; --main:#2a78d6; --naive:#eb6834; --adapt:#1baf7a; --good:#006300; --bad:#d03b3b; }
* { box-sizing: border-box; }
body { margin:0; background:var(--page); color:var(--ink); font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif; }
main { max-width:1180px; margin:0 auto; padding:24px 16px 64px; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:18px; margin:36px 0 8px; border-top:1px solid var(--grid); padding-top:20px; }
h3 { font-size:15px; margin:22px 0 6px; } p, li { color:var(--ink2); } .muted { color:var(--muted); font-size:12px; }
.card { background:var(--surface); border:1px solid rgba(11,11,11,.08); border-radius:10px; padding:14px 16px; margin:12px 0; overflow-x:auto; }
table { border-collapse:collapse; width:100%; font-variant-numeric:tabular-nums; font-size:13px; }
th, td { padding:5px 8px; border-bottom:1px solid var(--grid); text-align:right; white-space:nowrap; }
th:first-child, td:first-child { text-align:left; } th { color:var(--ink2); font-weight:600; }
td.wrap { white-space:normal; text-align:left; min-width:220px; }
.key { display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:5px; vertical-align:-1px; }
.best { font-weight:600; } .sig { color:var(--good); font-weight:600; } .neg { color:var(--bad); font-weight:600; }
figure { margin:10px 0 18px; } figure img { max-width:100%; height:auto; background:#fff; border-radius:6px; }
figcaption { color:var(--ink2); font-size:13px; margin-top:4px; }
.tag { font-size:11px; padding:1px 7px; border-radius:9px; background:#e6f0fb; color:#184f95; margin-left:6px; }
.err { color:var(--bad); } ul.steps { padding-left:18px; } code { font-size:12.5px; }
"""
KEY = {"naive": "--naive", "adaptive_naive": "--adapt"}


def esc(x):
    return html.escape(str(x))


def key(m):
    return f'<span class="key" style="background:var({KEY.get(m, "--main")})"></span>{esc(m)}'


def img(path, embed):
    if not os.path.isfile(path):
        return ""
    if embed:
        data = base64.b64encode(open(path, "rb").read()).decode()
        return f'<img alt="" src="data:image/png;base64,{data}">'
    return f'<img alt="" src="{esc(os.path.relpath(path, os.path.dirname(OUT_HTML)))}">'


def ci_cell(o, lo, hi, good_positive=True):
    o, lo, hi = float(o), float(lo), float(hi)
    cls = "sig" if (lo > 0 if good_positive else hi < 0) else ("neg" if (hi < 0 if good_positive else lo > 0) else "")
    return f'<td class="{cls}">{o:+.2f} <span class="muted">[{lo:+.2f}, {hi:+.2f}]</span></td>'


OUT_HTML = ""


def build_html(a, root, seqs, status, feats, figdir, reports, steps):
    global OUT_HTML
    OUT_HTML = os.path.join(root, "analysis", f"report_{a.main}.html")
    sel = md_table(os.path.join(figdir, "selection.md"))
    W = []
    W.append(f"<!doctype html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' "
             f"content='width=device-width,initial-scale=1'><title>Báo cáo {esc(a.main)}</title><style>{CSS}</style>"
             f"</head><body><main>")
    W.append(f"<h1>Báo cáo so sánh: {esc(a.main)} vs naive, adaptive naive</h1>")
    W.append(f"<p class='muted'>Tạo lúc {datetime.datetime.now():%Y-%m-%d %H:%M} · thư mục {esc(rel(root))} · "
             f"gain = mono − fused (&gt; 0 là tốt hơn mono) · khung hình đã lọc identity mask, trừ mục C3 · "
             f"CI95 bootstrap theo cụm (person, master).</p>")
    if os.path.isfile(os.path.join(root, "analysis", f"report_all_methods_{a.main}.html")):   # run_c123.py
        W.append(f"<p>So sánh mọi phương pháp (đề xuất, ablation, baseline, MUC): "
                 f"<a href='report_all_methods_{esc(a.main)}.html'>report_all_methods_{esc(a.main)}.html</a></p>")

    # --- sequence
    W.append("<h2>Sequence</h2><div class='card'><table><tr><th>sequence</th><th>cặp ok / tổng</th><th>bỏ qua</th>"
             "<th>lỗi</th><th>đặc trưng C2</th><th class='wrap'>lỗi phổ biến nhất</th></tr>")
    for n in seqs:
        t, ok, sk, er, top = status[n]
        part = "" if not t or ok + sk + er >= t else '<span class="tag">đang chạy</span>'
        W.append(f"<tr><td>{esc(n)}{part}</td><td>{ok} / {t}</td><td>{sk}</td><td>{er}</td>"
                 f"<td>{'có' if n in feats else '—'}</td><td class='wrap muted'>{esc(top)}</td></tr>")
    W.append("</table><p class='muted'>Lỗi 'Cannot read person payload' = người đó không có track ở camera đó "
             "(cặp bị bỏ, không phải lỗi chạy).</p></div>")

    # --- sai số tuyệt đối
    rows = abs_rows(seqs)
    if rows:
        heads = "".join(f"<th>{esc(x)}</th>" for x in ("mono", rc.MAIN, "naive", "adaptive"))
        W.append("<h2>Sai số tuyệt đối (mm, thấp hơn là tốt hơn)</h2>")
        for met, title in (("pa", "PA-MPJPE"), ("mpjpe", "MPJPE"), ("accel", "Accel")):
            W.append(f"<h3>{title}</h3><div class='card'><table><tr><th>sequence</th><th>cặp</th>{heads}</tr>")
            for name, n, vals in rows:
                v = vals[met]
                best = int(np.argmin(v[1:])) + 1
                cells = "".join(f"<td class='{'best' if i == best else ''}'>{x:.2f}</td>" for i, x in enumerate(v))
                W.append(f"<tr><td>{esc(name)}</td><td>{'' if n is None else n}</td>{cells}</tr>")
            W.append("</table></div>")
        W.append("<p class='muted'>In đậm: phương pháp dung hợp có sai số thấp nhất ở hàng đó. "
                 "MACRO = trung bình các sequence (mỗi sequence trọng số bằng nhau).</p>")

    # --- C1 / C2 / C3
    figs = {c: [] for c in ("C1", "C2", "C3")}
    for c, rows_ in sel.items():
        for r in rows_[1:]:
            figs.setdefault(c, []).append((r[0], r[-1] == "✔", r[4] if len(r) > 4 else "", r[5] if len(r) > 5 else ""))
    intro = {
        "C1": f"{rc.MAIN} tốt hơn và an toàn hơn hai baseline (ít cặp bị dung hợp làm xấu đi).",
        "C2": "Chọn slave trước khi dung hợp, không cần GT.",
        "C3": "Giao thức đánh giá: trung bình (MG) che mất rủi ro; identity mask đổi kết luận về rủi ro."}
    for c in ("C1", "C2", "C3"):
        W.append(f"<h2>{c}</h2><p>{esc(intro[c])}</p>")
        if c == "C1":
            fr = read_csv(os.path.join(figdir, "c1_forest.csv"))
            if fr:
                W.append(f"<div class='card'><table><tr><th>sequence</th><th>chỉ số</th><th>cặp</th>"
                         f"<th>ΔMG vs naive</th><th>ΔMG vs adaptive naive</th></tr>")
                for seq in dict.fromkeys(r["sequence"] for r in fr):
                    for met in ("pa", "mpjpe"):
                        rr = {r["baseline"]: r for r in fr if r["sequence"] == seq and r["metric"] == met}
                        if not rr:
                            continue
                        any_r = next(iter(rr.values()))
                        cells = "".join(ci_cell(rr[b]["dMG"], rr[b]["ci_lo"], rr[b]["ci_hi"]) if b in rr else "<td></td>"
                                        for b in ("naive", "adaptive_naive"))
                        W.append(f"<tr><td>{esc(seq)}</td><td>{'PA-MPJPE' if met == 'pa' else 'MPJPE'}</td>"
                                 f"<td>{any_r['pairs']}</td>{cells}</tr>")
                W.append(f"</table><p class='muted'>ΔMG = MG({esc(rc.MAIN)}) − MG(baseline), mm; xanh = {esc(rc.MAIN)} "
                         f"tốt hơn có ý nghĩa (CI không chứa 0), đỏ = kém hơn có ý nghĩa.</p></div>")
        if c == "C2":
            ru = read_csv(os.path.join(figdir, "c2_rules.csv"))
            if ru:
                rules = list(dict.fromkeys(r["rule"] for r in ru))
                W.append("<div class='card'><table><tr><th>luật chọn slave</th><th>chỉ số</th>"
                         + "".join(f"<th>{key(m)}</th>" for m in rc.METHODS) + "</tr>")
                for rule in rules:
                    for met in ("pa", "mpjpe"):
                        rr = {r["method"]: r for r in ru if r["rule"] == rule and r["metric"] == met}
                        cells = "".join(ci_cell(rr[m]["delta"], rr[m]["ci_lo"], rr[m]["ci_hi"]) if m in rr else "<td></td>"
                                        for m in rc.METHODS)
                        W.append(f"<tr><td>{esc(rule)}</td><td>{'PA-MPJPE' if met == 'pa' else 'MPJPE'}</td>{cells}</tr>")
                W.append("</table><p class='muted'>Δ = gain khi chọn slave theo luật − gain khi chọn ngẫu nhiên "
                         "(mm, mỗi master một phiếu, CI95 bootstrap theo master).</p></div>")
        for stem, chosen, number, why in sorted(figs.get(c, []), key=lambda f: not f[1]):
            path = os.path.join(figdir, f"{stem}.png")
            if os.path.isfile(path):
                W.append(f"<figure>{img(path, not a.no_embed)}<figcaption><b>{esc(stem)}</b>"
                         f"{'<span class=tag>được chọn</span>' if chosen else ''} — {esc(why)}. "
                         f"<span class='muted'>{esc(number)}</span></figcaption></figure>")

    # --- tệp và các bước
    W.append("<h2>Tệp kết quả và các bước</h2><div class='card'><ul class='steps'>")
    for name, ok, secs, log, last in steps:
        W.append(f"<li>{'✓' if ok else '<span class=err>✗</span>'} {esc(name)} ({secs:.0f} s)"
                 f"{'' if ok else ' — <span class=err>' + esc(last) + '</span>'} "
                 f"<span class='muted'>{esc(rel(log))}</span></li>")
    W.append("</ul><p class='muted'>Báo cáo chữ (C1/C2/C3 đầy đủ, theo khớp, ablation, masked vs unmasked, độ phủ): "
             + ", ".join(f"<code>{esc(rel(p))}</code>" for p in reports if os.path.isfile(p))
             + f". Hình SVG và số liệu CSV của từng hình: <code>{esc(rel(figdir))}/</code>.</p></div>")
    W.append("</main></body></html>")
    with open(OUT_HTML, "w", encoding="utf-8") as f:
        f.write("\n".join(W))
    return OUT_HTML


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seq", nargs="+", metavar="SEQ", help="chỉ các sequence này (mặc định: mọi sequence tìm thấy)")
    ap.add_argument("--main", default="convex_l2")
    ap.add_argument("--root", help="thư mục kết quả (mặc định output_gvhmr/method_comparison)")
    ap.add_argument("--wham", action="store_true", help="kết quả WHAM (output/method_comparison)")
    ap.add_argument("--refresh-feats", action="store_true", help="tạo lại đặc trưng C2 kể cả khi đã có")
    ap.add_argument("--skip-figs", action="store_true", help="không vẽ hình")
    ap.add_argument("--no-embed", action="store_true", help="HTML trỏ tới tệp PNG thay vì nhúng (tệp nhỏ hơn)")
    ap.add_argument("--pin", nargs=2, action="append", default=[], metavar=("SEQ", "DIR"),
                    help="dùng đúng thư mục DIR cho SEQ thay vì thư mục mới nhất tự tìm (run_gvhmr_pipeline.py dùng)")
    a = ap.parse_args()
    rc.set_main(a.main)
    model = "wham" if a.wham else "gvhmr"
    root = os.path.abspath(os.path.join(ROOT, a.root or (rc.WHAM_ROOT if a.wham else rc.GVHMR_ROOT)))
    ana = os.path.join(root, "analysis")
    os.makedirs(ana, exist_ok=True)
    smoke = [os.path.basename(d) for d in glob.glob(f"{root}/*smoke*")]
    found, _, _, notes = rc.discover(root, skip=smoke, input_model=model)
    for n in notes:
        print("[tìm]", n)
    for n, d in a.pin:   # thư mục chỉ định thắng thư mục mới nhất (có thể là một lần chạy dở khác tên)
        found[n] = os.path.abspath(os.path.join(ROOT, d))
        print(f"[pin] {n}: dùng {rel(found[n])}")
    if a.seq:
        miss = [s for s in a.seq if s not in found]
        if miss:
            sys.exit(f"không thấy thư mục kết quả cho {miss} trong {root} (có: {sorted(found)})")
        found = {s: found[s] for s in a.seq}
    if not found:
        sys.exit(f"không có thư mục kết quả nào trong {root} chạy đủ {'/'.join(rc.METHODS)}")
    seqs = dict(sorted(found.items()))
    print(f"{len(seqs)} sequence: {', '.join(seqs)}  (phương pháp chính {a.main}, {model})")
    py = sys.executable
    S = os.path.join(HERE, "{}")
    steps = Steps(os.path.join(ana, f"logs_{a.main}"))
    gv = ["--gvhmr"] if model == "gvhmr" else []
    nofigs = ["--no-figs"] if supports(S.format("report_c123.py"), "--no-figs") else []

    print("1. summarize")
    for n, d in seqs.items():
        steps.run(f"1_summarize_{n}", [py, "run_method_comparison.py", "summarize", "--out", d])

    print("2. đặc trưng C2")
    feats = {}
    for n, d in seqs.items():
        csv_ = os.path.join(ana, f"prefusion_features_{n}.csv")
        cfg = json.load(open(f"{d}/run_meta.json")).get("brute") or f"configs/{n}.yml"
        if has_rows(csv_) and not a.refresh_feats:
            print(f"  [có sẵn] {rel(csv_)}")
        elif not has_local_data(cfg):
            print(f"  [bỏ qua] {n}: {cfg} chưa có pkl_local trên máy này (chạy label_persons trước); C2 thiếu sequence này")
        elif not steps.run(f"2_features_{n}", [py, S.format("prefusion_feats_any.py"), csv_, cfg]):
            if os.path.isfile(csv_) and not has_rows(csv_):
                os.remove(csv_)   # tệp rỗng do lần chạy lỗi: xoá để lần sau tạo lại
            continue
        if has_rows(csv_):
            feats[n] = csv_

    print("3. report_c123")
    reports = []
    sargs = [x for n, d in seqs.items() for x in ("--seq", n, d)]
    fargs = [x for n, c in feats.items() for x in ("--feats", n, c)]
    for n, d in seqs.items():
        txt = os.path.join(ana, f"report_{a.main}_{n}.txt")
        f1 = ["--feats", n, feats[n]] if n in feats else []
        if steps.run(f"3_report_{n}", [py, S.format("report_c123.py"), *gv, *nofigs, "--main", a.main,
                                       "--seq", n, d, *f1, "--txt", txt]):
            reports.append(txt)
    if len(seqs) > 1:
        txt = os.path.join(ana, f"report_{a.main}_all.txt")
        if steps.run("3_report_all", [py, S.format("report_c123.py"), *gv, *nofigs, "--main", a.main,
                                      *sargs, *fargs, "--txt", txt]):
            reports.append(txt)

    figdir = os.path.join(ana, f"c123_best_figs_{a.main}" + ("" if not a.seq else "_" + "_".join(sorted(seqs))))
    if not a.skip_figs:
        print("4. hình C1–C3")
        steps.run("4_figures", [py, S.format("c123_best_figs.py"), "--main", a.main, *sargs, *fargs, "--out", figdir])

    print("5. trang tổng hợp")
    status = {n: unit_status(d) for n, d in seqs.items()}
    out = build_html(a, root, seqs, status, feats, figdir, reports, steps.done)
    bad = [s for s in steps.done if not s[1]]
    print(f"-> {rel(out)}  ({os.path.getsize(out) / 1e6:.1f} MB)"
          + (f"; {len(bad)} bước lỗi: {', '.join(s[0] for s in bad)}" if bad else "; mọi bước ok"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
