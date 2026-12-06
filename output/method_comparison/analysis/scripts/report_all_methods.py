#!/usr/bin/env python3
"""So sánh MỌI phương pháp trên cùng các cặp: mono, baseline (naive, adaptive_naive), baseline ngoài (MUC),
ablation (<main>@...), đề xuất (<main>). Bảng (md/csv/tex), hình (png/pdf), trang HTML. Có cả bảng/hình theo 13 khớp
(PA-MPJPE, MPJPE: joints_*, joints_var_*), đọc từ các cột theo khớp có sẵn trong results_w*.csv.

  venv311/bin/python output/method_comparison/analysis/scripts/report_all_methods.py --main convex_l2 \\
      --seq 013_grappling2 output_all/method_comparison/013_grappling2_all_ext [--seq ...] \\
      --out output_all/method_comparison/analysis
(run_c123.py gọi sẵn.) Đọc results_w*.csv bằng report_c123.load_dir: cùng cách chấm, gain = mono − fused.
Công bằng: bảng gộp và hình dùng các cặp có ĐỦ mọi phương pháp; so đối đầu (đề xuất vs từng phương pháp) dùng các
cặp có cả hai; bảng theo sequence dùng các cặp có đủ các phương pháp có mặt ở sequence đó. MPJPE bỏ các master ngoại
lai như report_c123 (mono MPJPE > 3 × trung vị của sequence). CI95: bootstrap theo cụm (sequence, person, master).
Ra: <out>/all_methods_<main>/{tables,figs}/ và <out>/report_all_methods_<main>.html; đầu trang là bảng tóm tắt
đề xuất so với MUC và baseline (summary_masked).
"""
import argparse
import base64
import collections
import datetime
import html
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, HERE)
import report_c123 as rc  # noqa: E402
import report_figs as rf  # noqa: E402  (đặt style matplotlib của các hình bài báo)
import matplotlib.pyplot as plt  # noqa: E402

METS = (("pa", "PA-MPJPE"), ("mpjpe", "MPJPE"), ("mble", "MBLE"), ("accel", "Accel"))
NAME = dict(METS)
FIG_METS = ("pa", "mpjpe", "accel")
ABL_METS = ("pa", "mpjpe", "mble", "accel")   # ablation: có thành phần chỉ tác động lên MBLE (FK) hoặc Accel (làm mượt gốc)
TAU = 1.0                      # mm: thắng/thua đối đầu khi chênh hơn 1 mm (như HR@1)
C_EXTERNAL = {"muc": "#CC79A7"}
C_ABL = ["#E69F00", "#56B4E9", "#000000"]     # Okabe-Ito còn lại; quá 3 ablation thì đổi hình marker
ROLE_RANK = {"baseline": 0, "baseline ngoài": 1, "khác": 2, "độ nhạy": 3, "ablation": 4, "đề xuất": 5}
MARKER = {"baseline": "s", "baseline ngoài": "D", "khác": "v", "độ nhạy": "<", "ablation": "^", "đề xuất": "o"}
SENS_METS = ("pa", "mpjpe", "accel")   # λ của convex_l2 không đổi MBLE (FK giữ chiều dài xương Master)
SENS_NAME = {"lambda_accel": "λ_accel (gia tốc D2 của khớp và gốc)", "lambda_ori_accel": "λ_ori (gia tốc hướng SO(3))"}
SENS_TEX = {"lambda_accel": r"$\lambda_{\mathrm{accel}}$", "lambda_ori_accel": r"$\lambda_{\mathrm{ori}}$"}
SENS_DEFAULT = {"lambda_accel": 1.0, "lambda_ori_accel": 4.0}   # dự phòng khi không đọc được configs/pipeline.yml
# Theo khớp: report_c123.load_dir đọc cột <met>_mono_<khớp>, <met>_<khớp> của results_w*.csv thành "<met>@<khớp>".
JOINT_METS = ("pa", "mpjpe")
JOINT_VI = {"neck": "cổ (giữa 2 vai)", "left_shoulder": "vai trái", "right_shoulder": "vai phải",
            "left_elbow": "khuỷu trái", "right_elbow": "khuỷu phải", "left_wrist": "cổ tay trái",
            "right_wrist": "cổ tay phải", "left_hip": "hông trái", "right_hip": "hông phải", "left_knee": "gối trái",
            "right_knee": "gối phải", "left_ankle": "cổ chân trái", "right_ankle": "cổ chân phải"}
JOINT_EN = {"neck": "Neck (mid-shoulder)", "left_shoulder": "L shoulder", "right_shoulder": "R shoulder",
            "left_elbow": "L elbow", "right_elbow": "R elbow", "left_wrist": "L wrist", "right_wrist": "R wrist",
            "left_hip": "L hip", "right_hip": "R hip", "left_knee": "L knee", "right_knee": "R knee",
            "left_ankle": "L ankle", "right_ankle": "R ankle"}


# ----------------------------------------------------------------------------- phương pháp
def role(m):
    if m == rc.MAIN:
        return "đề xuất"
    if m in rc.BASES:
        return "baseline"
    if rc.is_external(m):
        return "baseline ngoài"
    if rc.is_sensitivity(m):
        return "độ nhạy"
    return "ablation" if m.split("@")[0] == rc.MAIN.split("@")[0] else "khác"


def ordered(methods):
    """Baseline trước, rồi baseline ngoài, ablation, đề xuất cuối (như report_figs.order)."""
    return sorted(methods, key=lambda m: (ROLE_RANK[role(m)], list(rc.BASES).index(m) if m in rc.BASES else 0, m))


def pretty(m):
    base, _, ov = m.partition("@")
    if base.strip().lower() == "muc":
        return "MUC" + (f" [{ov}]" if ov else "")
    return rf.pretty(m)


def palette(methods):
    """Màu theo phương pháp (không theo thứ hạng): đề xuất đỏ cam, baseline như report_figs, MUC tím hồng."""
    out, k = {}, 0
    for m in methods:
        if m == rc.MAIN:
            out[m] = rf.C_MAIN
        elif m in rf.C_BASE:
            out[m] = rf.C_BASE[m]
        elif m.split("@")[0].lower() in C_EXTERNAL:
            out[m] = C_EXTERNAL[m.split("@")[0].lower()]
        else:
            out[m] = C_ABL[k % len(C_ABL)]
            k += 1
    return out


# ----------------------------------------------------------------------------- dữ liệu
def load_all(seqs, mask):
    """{seq: (data, excl)}; data = {(person, master, slave): {method: {metric: gain, metric_mono: mono}}}."""
    out = {}
    for n, d in seqs.items():
        data, _ = rc.load_dir(d, mask, quiet=True)
        if data:
            out[n] = (data, rc.mpjpe_outlier_masters(data)[0])
    return out


def methods_in(L, n=None):
    found = {m for s, (M, _) in L.items() if n in (None, s) for v in M.values() for m in v}
    return ordered(found)


def matrix(L, methods, met, only=None):
    """(keys [(seq, person, master, slave)], mono (n,), fused (n, len(methods))) trên các cặp có đủ methods.
    met có thể là chỉ số theo khớp "pa@<khớp>" / "mpjpe@<khớp>": chỉ lấy cặp có số liệu khớp đó ở mọi phương pháp."""
    keys, mono, fused = [], [], []
    for n, (M, excl) in L.items():
        if only and n not in only:
            continue
        for k, v in M.items():
            if not all(m in v and met in v[m] for m in methods) or (met.split("@")[0] == "mpjpe" and k[:2] in excl):
                continue
            keys.append((n,) + k)
            mono.append(v[rc.MAIN][met + "_mono"])
            fused.append([v[m][met + "_mono"] - v[m][met] for m in methods])
    return keys, np.asarray(mono, float), np.asarray(fused, float).reshape(len(keys), len(methods))


def clusters(keys, X):
    by = collections.defaultdict(list)
    for k, row in zip(keys, X):
        by[k[:3]].append(row)
    return [np.asarray(v, float) for v in by.values()]


def boot_mean(keys, X, B):
    """(mean, lo, hi) theo cột, bootstrap theo cụm (sequence, person, master)."""
    if len(keys) < 2:
        m = X.mean(0) if len(keys) else np.full(X.shape[1], np.nan)
        return m, m, m
    return rc.cluster_bootstrap(clusters(keys, X), lambda r: r.mean(0), B=B)


# ----------------------------------------------------------------------------- bảng
def f2(x):
    return "—" if x is None or not np.isfinite(x) else f"{x:.2f}"


def ci(o, lo, hi, signed=True):
    s = "+" if signed else ""
    return f"{o:{s}.2f} [{lo:{s}.2f}, {hi:{s}.2f}]"


class Tables:
    """Ghi mỗi bảng ra .csv + .tex (report_figs.write_table) + .md, và giữ lại để vẽ HTML."""

    def __init__(self, tabdir):
        self.dir, self.items = tabdir, []

    def add(self, stem, title, header, rows, best=None, note=""):
        rf.write_table(self.dir, stem, header, rows, bold=best, caption=title)
        md = [f"## {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
        with open(os.path.join(self.dir, stem + ".md"), "w", encoding="utf-8") as f:
            f.write("\n".join(md + ([f"\n{note}"] if note else [])) + "\n")
        self.items.append((stem, title, header, rows, best or set(), note))


def abs_tables(T, L, methods, mask):
    """Sai số tuyệt đối (mm) theo sequence + GỘP (mọi phương pháp, cặp chung) + MACRO."""
    full = [n for n in L if set(methods) <= set(methods_in(L, n))]
    for met, mname in METS:
        rows, best, per = [], set(), []
        for n in L:
            ms = [m for m in methods if m in methods_in(L, n)]
            keys, mono, F = matrix(L, ms, met, only={n})
            vals = {m: (float(F[:, i].mean()) if len(keys) else np.nan) for i, m in enumerate(ms)}
            row = [n, len(keys), f2(mono.mean() if len(keys) else np.nan)] + [f2(vals.get(m)) for m in methods]
            if len(keys) and vals:
                b = min(vals, key=vals.get)
                best.add((len(rows), 3 + methods.index(b)))
            rows.append(row)
            if n in full and len(keys):
                per.append([float(mono.mean())] + [vals[m] for m in methods])
        keys, mono, F = matrix(L, methods, met, only=set(full))
        if len(keys):
            v = F.mean(0)
            best.add((len(rows), 3 + int(np.argmin(v))))
            rows.append(["GỘP (theo cặp)", len(keys), f2(mono.mean())] + [f2(x) for x in v])
        if len(per) > 1:
            v = np.mean(per, 0)
            best.add((len(rows), 3 + int(np.argmin(v[1:]))))
            rows.append([f"MACRO ({len(per)} seq)", "", f2(v[0])] + [f2(x) for x in v[1:]])
        T.add(f"abs_{met}_{mask}", f"{mname} (mm, {mask}): sai số tuyệt đối, thấp hơn là tốt hơn",
              ["sequence", "cặp", "mono"] + [pretty(m) for m in methods], rows, best,
              "Theo sequence: các cặp có đủ các phương pháp có mặt ở sequence đó. GỘP và MACRO: chỉ các sequence có "
              "đủ mọi phương pháp, cặp có đủ mọi phương pháp. In đậm: phương pháp dung hợp tốt nhất của hàng."
              + (" MPJPE bỏ master ngoại lai như report_c123." if met == "mpjpe" else ""))


def safety_tables(T, L, methods, mask, B):
    """Gộp (cặp chung): MG [CI], WG10, HR@0, HR@1, HBR so với mono, và sai số tuyệt đối [CI]."""
    out = {}
    for met in FIG_METS:
        keys, mono, F = matrix(L, methods, met)
        if not len(keys):
            continue
        G = mono[:, None] - F
        mg, mlo, mhi = boot_mean(keys, G, B)
        ab, alo, ahi = boot_mean(keys, F, B)
        rows = []
        for i, m in enumerate(methods):
            s = rc.metrics(G[:, i])
            rows.append([pretty(m), role(m), ci(ab[i], alo[i], ahi[i], False), ci(mg[i], mlo[i], mhi[i]),
                         f"{s['WG10']:+.2f}", f"{s['HR0']:.1f}", f"{s['HR1']:.1f}", rc.fmt_hbr(s["HBR"], 0).strip()])
        T.add(f"safety_{met}_{mask}", f"{NAME[met]} ({mask}, {len(keys)} cặp chung, "
              f"{len({k[0] for k in keys})} sequence): so với mono",
              ["phương pháp", "vai trò", "sai số [CI95]", "MG [CI95]", "WG10", "HR@0 %", "HR@1 %", "HBR"], rows,
              note=f"mono = {mono.mean():.2f} mm. MG = trung bình (mono − fused), dương là tốt; WG10 = trung bình 10% "
                   "cặp tệ nhất; HR@0 / HR@1 = % cặp xấu đi so với mono (> 0 / > 1 mm); HBR = hại/lợi. "
                   "CI95 bootstrap theo cụm (sequence, person, master).")
        out[met] = (keys, mono, F, (ab, alo, ahi))
    return out


def h2h(L, other, met, B, only=None):
    """Đối đầu đề xuất vs other trên các cặp có cả hai: Δ = fused(other) − fused(đề xuất) (dương = đề xuất tốt
    hơn) -> (n, mean, lo, hi, % thắng > 1 mm, % thua > 1 mm)."""
    keys, _, F = matrix(L, [rc.MAIN, other], met, only)
    if not len(keys):
        return None
    d = F[:, 1] - F[:, 0]
    o, lo, hi = boot_mean(keys, d[:, None], B)
    return len(keys), float(o[0]), float(lo[0]), float(hi[0]), 100 * float((d > TAU).mean()), 100 * float((d < -TAU).mean())


def h2h_tables(T, L, methods, mask, B):
    others = [m for m in methods if m != rc.MAIN]
    res = {met: {o: h2h(L, o, met, B) for o in others} for met in FIG_METS}
    rows = []
    for o in others:
        for met in FIG_METS:
            r = res[met][o]
            if r:
                rows.append([pretty(o), role(o), NAME[met], r[0], ci(r[1], r[2], r[3]), f"{r[4]:.1f}", f"{r[5]:.1f}"])
    T.add(f"h2h_{mask}", f"{pretty(rc.MAIN)} đối đầu từng phương pháp ({mask}, gộp mọi sequence)",
          ["so với", "vai trò", "chỉ số", "cặp", "Δ (mm) [CI95]", f"{pretty(rc.MAIN)} thắng %", "thua %"], rows,
          note=f"Δ = sai số của phương pháp kia − sai số của {pretty(rc.MAIN)}, trên các cặp có cả hai; dương = "
               f"{pretty(rc.MAIN)} tốt hơn. Thắng / thua: chênh hơn {TAU:g} mm.")
    rows, best = [], set()
    for n in list(L) + ["GỘP"]:
        only = None if n == "GỘP" else {n}
        row = [n]
        for j, o in enumerate(others, start=1):
            r = h2h(L, o, "pa", B, only)
            row.append("—" if r is None else ci(r[1], r[2], r[3]))
            if r and r[2] > 0:
                best.add((len(rows), j))
        rows.append(row)
    T.add(f"h2h_seq_pa_{mask}", f"PA-MPJPE: Δ của từng phương pháp so với {pretty(rc.MAIN)} theo sequence ({mask})",
          ["sequence"] + [pretty(o) for o in others], rows, best,
          note=f"Δ (mm) [CI95] = PA của phương pháp ở cột − PA của {pretty(rc.MAIN)}; dương = {pretty(rc.MAIN)} tốt "
               "hơn; in đậm: CI không chứa 0 (tốt hơn có ý nghĩa).")
    return res


def summary_table(T, L, methods, res, mask):
    """Tóm tắt đầu trang HTML: đề xuất so với từng baseline ngoài (MUC trước) và baseline, gộp mọi sequence: giá trị
    tuyệt đối mono / phương pháp / đề xuất (PA, MPJPE, Accel trung bình; Accel trung vị), Δ có CI95, % thắng / thua.
    Cũng ghi ra summary_<mask>.{md,csv,tex}. -> mục bảng (không nằm trong T.items, HTML đặt riêng ở đầu) hoặc None."""
    others = sorted((m for m in methods if role(m) in ("baseline ngoài", "baseline")),
                    key=lambda m: (role(m) != "baseline ngoài", ordered(methods).index(m)))
    main = pretty(rc.MAIN)

    def trio(o, met, stat=np.mean):
        keys, mono, F = matrix(L, [rc.MAIN, o], met)   # MPJPE: bỏ master ngoại lai (như mọi bảng MPJPE)
        return "—" if not len(keys) else " / ".join(f2(float(stat(x))) for x in (mono, F[:, 1], F[:, 0]))

    rows, best = [], set()
    for o in others:
        keys, _, _ = matrix(L, [rc.MAIN, o], "pa")
        if not len(keys):
            continue
        row = [pretty(o), role(o), len(keys), trio(o, "pa"), trio(o, "mpjpe"), trio(o, "accel"),
               trio(o, "accel", np.median)]
        for met in FIG_METS:
            r = res[met].get(o)
            if r and excludes_zero(r):
                best.add((len(rows), len(row)))
            row.append("—" if r is None else ci(r[1], r[2], r[3]))
        r = res["pa"].get(o)
        row.append("—" if r is None else f"{r[4]:.0f} / {r[5]:.0f}")
        rows.append(row)
    if not rows:
        return None
    trio_h = f"mono / phương pháp / {main}"
    T.add(f"summary_{mask}", f"{main} so với baseline ngoài và baseline ({mask}, gộp {len(L)} sequence)",
          ["so với", "vai trò", "cặp", f"PA: {trio_h}", f"MPJPE: {trio_h}", f"Accel: {trio_h}",
           f"Accel trung vị: {trio_h}", "ΔPA [CI95]", "ΔMPJPE [CI95]", "ΔAccel [CI95]", f"{main} thắng / thua % (PA)"],
          rows, best,
          note=f"Giá trị tuyệt đối (mm; Accel mm/frame²): trung bình (hoặc trung vị) trên các cặp có cả hai phương pháp; "
               f"MPJPE bỏ master ngoại lai nên có thể ít cặp hơn cột 'cặp'. Accel trung vị: trung vị theo cặp của Accel "
               f"trung bình mỗi cặp, ít bị vài cặp có Accel rất lớn kéo lên hơn trung bình. Δ = sai số của phương pháp − sai số của {main} trên các cặp có cả hai; "
               f"dương = {main} tốt hơn; in đậm: CI95 (bootstrap theo cụm sequence, person, master) không chứa 0. "
               f"Thắng / thua: chênh PA hơn {TAU:g} mm.")
    return T.items.pop()


def excludes_zero(r, eps=1e-6):
    """CI95 của kết quả h2h không chứa 0 (bỏ qua nhiễu số thực: biến thể không đổi chỉ số cho Δ ≈ ±1e-13)."""
    return r[2] > eps or r[3] < -eps


def ablation_tables(T, L, methods, mask, B):
    """Mỗi biến thể ablation (<main>@...) so với đề xuất đầy đủ trên các cặp có cả hai, đủ 4 chỉ số.
    -> {chỉ số: {biến thể: kết quả h2h}} ({} khi không có ablation)."""
    abl = [m for m in methods if role(m) == "ablation"]
    if not abl:
        return {}
    res = {met: {v: h2h(L, v, met, B) for v in abl} for met in ABL_METS}
    rows, best = [], set()
    for i, v in enumerate(abl):
        row = [pretty(v), rc.ABLATION_NOTES.get(v, "")]
        for j, met in enumerate(ABL_METS, start=2):
            r = res[met][v]
            row.append("—" if r is None else ci(r[1], r[2], r[3]))
            if r and excludes_zero(r):
                best.add((i, j))
        row.append(max((res[m][v][0] for m in ABL_METS if res[m][v]), default=0))
        rows.append(row)
    T.add(f"ablation_{mask}", f"Ablation: bỏ từng thành phần của {pretty(rc.MAIN)} ({mask}, gộp mọi sequence)",
          ["biến thể", "thành phần bị bỏ", *[f"Δ {NAME[m]} [CI95]" for m in ABL_METS], "cặp"], rows, best,
          note=f"Δ = sai số của biến thể − sai số của {pretty(rc.MAIN)} đầy đủ (mm; Accel mm/frame²), trên các cặp "
               "có cả hai; dương = thành phần bị bỏ có ích, âm = bỏ đi lại tốt hơn; in đậm: CI95 bootstrap cụm không "
               "chứa 0. MBLE/Accel cho thấy các thành phần chỉ tác động lên chúng (chiếu FK, làm mượt gốc).")
    return res


def sens_defaults():
    """Giá trị mặc định của các λ (điểm của chính đề xuất trên đường độ nhạy): configs/pipeline.yml, fusion.<main>."""
    d = dict(SENS_DEFAULT)
    try:
        import yaml
        with open(os.path.join(ROOT, "configs", "pipeline.yml"), encoding="utf-8") as f:
            sec = ((yaml.safe_load(f) or {}).get("fusion") or {}).get(rc.MAIN.split("@")[0]) or {}
        d.update({k: float(sec[k]) for k in d if k in sec})
    except (OSError, ValueError, TypeError, AttributeError, ImportError):
        pass
    return d


def sensitivity_tables(T, L, methods, mask, B):
    """Mỗi λ một đường: các điểm <main>@λ=v (kể cả λ=0 của ablation) + chính đề xuất ở giá trị mặc định, trên các cặp
    có đủ mọi điểm của λ đó. -> {λ: [(giá trị, phương pháp, {chỉ số: (n, sai số tb, Δ, lo, hi)})]} ({} khi không có)."""
    pts = collections.defaultdict(list)
    for m in methods:
        p = rc.sens_point(m)
        if p:
            pts[p[0]].append((p[1], m))
    if not any(v > 0 for ps in pts.values() for v, _ in ps):
        return {}
    dflt = sens_defaults()
    out, rows, best = {}, [], set()
    for key in [k for k in rc.SENSITIVITY_KEYS if k in pts]:
        curve = sorted(pts[key] + [(dflt[key], rc.MAIN)])
        ms = [m for _, m in curve]
        res = {}
        for met in SENS_METS:
            keys, _, F = matrix(L, ms, met)
            if not len(keys):
                continue
            D = F - F[:, [ms.index(rc.MAIN)]]
            o, lo, hi = boot_mean(keys, D, B)
            res[met] = [(len(keys), float(F[:, i].mean()), float(o[i]), float(lo[i]), float(hi[i]))
                        for i in range(len(ms))]
        if not res:
            continue
        out[key] = [(v, m, {met: res[met][i] for met in res}) for i, (v, m) in enumerate(curve)]
        for v, m, r in out[key]:
            row = [SENS_NAME.get(key, key), f"{v:g}" + (" (mặc định)" if m == rc.MAIN else ""), f"×{v / dflt[key]:g}"]
            for met in SENS_METS:
                x = r.get(met)
                if x is None:
                    row += ["—", "—"]
                    continue
                row += [f2(x[1]), "0" if m == rc.MAIN else ci(x[2], x[3], x[4])]
                if m != rc.MAIN and (x[3] > 1e-6 or x[4] < -1e-6):
                    best.add((len(rows), len(row) - 1))
            row.append(next(iter(r.values()))[0])
            rows.append(row)
    if not rows:
        return {}
    T.add(f"sensitivity_{mask}", f"Độ nhạy theo λ của {pretty(rc.MAIN)} ({mask}, gộp mọi sequence)",
          ["tham số", "giá trị", "× mặc định"] + [x for met in SENS_METS for x in (f"{NAME[met]}", f"Δ {NAME[met]} [CI95]")]
          + ["cặp"], rows, best,
          note=f"Mỗi λ đổi riêng, các tham số khác giữ mặc định; mỗi λ trên các cặp có đủ mọi điểm của nó. Δ = sai số ở "
               f"giá trị đó − sai số ở giá trị mặc định (mm; Accel mm/frame²), dương = kém hơn mặc định; in đậm: CI95 "
               "bootstrap cụm không chứa 0. λ = 0 là ablation (tắt hẳn số hạng; λ_accel = 0 tắt luôn làm mượt gốc).")
    return out


def has_joints(L):
    return any(f"pa@{j}" in r for M, _ in L.values() for v in M.values() for r in v.values() for j in rc.JOINTS)


def boot_pairs(keys, d, B, seed=0):
    """(mean, lo, hi) của d theo cặp, bootstrap theo cụm (sequence, person, master): cùng phép lấy mẫu lại như
    boot_mean nhưng tính bằng tổng theo cụm (nhanh, cho bảng 13 khớp × nhiều biến thể)."""
    if len(keys) < 2:
        o = float(d.mean()) if len(keys) else np.nan
        return o, o, o
    ids = {}
    cid = np.array([ids.setdefault(k[:3], len(ids)) for k in keys])
    S, N = np.bincount(cid, weights=d), np.bincount(cid).astype(float)
    W = np.random.default_rng(seed).multinomial(len(S), np.full(len(S), 1.0 / len(S)), size=B)
    lo, hi = np.percentile((W @ S) / (W @ N), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def short(v):
    """Nhãn ngắn của biến thể <main>@...: tên thành phần bị bỏ (ablation) hoặc λ=giá trị (độ nhạy)."""
    ov = v.partition("@")[2]
    return rf.ABL_NAME.get(ov) or ov.replace("lambda_ori_accel", "λ_ori").replace("lambda_accel", "λ_accel")


def joint_tables(T, L, methods, mask, B):
    """PA-MPJPE / MPJPE theo 13 khớp, gộp mọi sequence.
    (a) joints_<met>_<mask>: sai số tuyệt đối của mono và các phương pháp so sánh (baseline, MUC, đề xuất) trên các cặp
        chung có số liệu khớp đó;
    (b) joints_var_<met>_<mask>: Δ = biến thể − đề xuất (ablation, độ nhạy) theo khớp, trên các cặp có đề xuất và mọi
        biến thể; in đậm khi CI95 không chứa 0.
    -> {"abs": {met: [(khớp, n, mono, {pp: sai số})]}, "var": {met: (biến thể, [(khớp, n, đề xuất, [(Δ, lo, hi)])])}}."""
    out = {"abs": {}, "var": {}}
    if not has_joints(L):
        return out
    cmp = [m for m in methods if role(m) not in ("ablation", "độ nhạy")]
    var = [m for m in methods if role(m) == "ablation"] + [m for m in methods if role(m) == "độ nhạy"]
    for met in JOINT_METS:
        rows, best, res = [], set(), []
        for j in rc.JOINTS:
            keys, mono, F = matrix(L, cmp, f"{met}@{j}")
            if not len(keys):
                continue
            v = F.mean(0)
            best.add((len(rows), 3 + int(np.argmin(v))))
            rows.append([JOINT_VI.get(j, j), len(keys), f2(mono.mean())] + [f2(x) for x in v])
            res.append((j, len(keys), float(mono.mean()), dict(zip(cmp, map(float, v)))))
        if not rows:
            continue
        out["abs"][met] = res
        T.add(f"joints_{met}_{mask}", f"{NAME[met]} theo khớp (mm, {mask}, gộp mọi sequence, cặp chung)",
              ["khớp", "cặp", "mono"] + [pretty(m) for m in cmp], rows, best,
              "Trung bình theo cặp của sai số từng khớp (cùng frame với sai số chung). Sai số chung ở bảng abs_ là "
              "trung bình trên nhóm khớp ưu tiên (priority1) của bộ chấm nên không bằng trung bình cộng các khớp ở "
              "đây; cổ = trung điểm hai vai, chỉ để báo cáo. In đậm: phương pháp dung hợp tốt nhất của hàng."
              + (" MPJPE bỏ master ngoại lai như report_c123." if met == "mpjpe" else ""))
        if not var:
            continue
        rows, best, res = [], set(), []
        for j in rc.JOINTS:
            ms = [rc.MAIN] + var
            keys, _, F = matrix(L, ms, f"{met}@{j}")
            if not len(keys):
                continue
            cells = [boot_pairs(keys, F[:, i] - F[:, 0], B) for i in range(1, len(ms))]
            row = [JOINT_VI.get(j, j), len(keys), f2(F[:, 0].mean())]
            for c in cells:
                if excludes_zero((None,) + c) and abs(c[0]) >= 0.005:
                    best.add((len(rows), len(row)))
                row.append("0.00" if abs(c[0]) < 0.005 else f"{c[0]:+.2f}")
            rows.append(row)
            res.append((j, len(keys), float(F[:, 0].mean()), cells))
        if rows:
            out["var"][met] = (var, res)
            T.add(f"joints_var_{met}_{mask}", f"{NAME[met]} theo khớp: biến thể − {pretty(rc.MAIN)} ({mask}, gộp mọi "
                  "sequence)", ["khớp", "cặp", f"{pretty(rc.MAIN)} (mm)"] + [short(v) for v in var], rows, best,
                  f"Δ (mm) = sai số khớp của biến thể − của {pretty(rc.MAIN)} đầy đủ, trên các cặp có {pretty(rc.MAIN)} "
                  "và mọi biến thể; dương = biến thể kém hơn (thành phần bị bỏ có ích ở khớp đó). In đậm: CI95 bootstrap "
                  "theo cụm (sequence, person, master) không chứa 0 và |Δ| ≥ 0,005 mm. Cột λ_… là độ nhạy (λ đổi "
                  "riêng, còn lại mặc định).")
    return out


def coverage_table(T, L, methods, mask):
    rows = []
    for n, (M, _) in L.items():
        common = sum(all(m in v for m in methods) for v in M.values())
        rows.append([n, len(M)] + [sum(m in v for v in M.values()) for m in methods] + [common])
    T.add(f"coverage_{mask}", f"Số cặp có kết quả ({mask})",
          ["sequence", "cặp (đề xuất + 2 baseline)"] + [pretty(m) for m in methods] + ["đủ mọi phương pháp"], rows,
          note="Cặp thiếu ở một phương pháp (vd MUC không có video của camera đó) chỉ bị bỏ khỏi so sánh có phương "
               "pháp đó.")


# ----------------------------------------------------------------------------- hình
def save(fig, figdir, stem, caption, captions):
    os.makedirs(figdir, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(figdir, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.03,
                    dpi=200 if ext == "png" else None)
    plt.close(fig)
    captions.append((stem, caption))


def fig_absolute(figdir, saf, methods, col, captions):
    mets = [m for m in FIG_METS if m in saf]
    if not mets:
        return
    labels = ["Monocular"] + [pretty(m) for m in methods]
    fig, axes = plt.subplots(1, len(mets), figsize=(2.35 * len(mets) + 1.1, 0.24 * len(labels) + 0.75), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(labels))[::-1]
    for ax, met in zip(axes, mets):
        keys, mono, F, (ab, alo, ahi) = saf[met]
        mo, mlo, mhi = boot_mean(keys, mono[:, None], 1000)
        ax.axvline(mo[0], color=rf.C_MONO, lw=0.6, ls="--", zorder=1)
        ax.errorbar(mo[0], y[0], xerr=[[mo[0] - mlo[0]], [mhi[0] - mo[0]]], fmt="o", mfc="white", mec=rf.C_MONO,
                    ecolor=rf.C_MONO, ms=4.5, lw=0.8, capsize=0, zorder=3)
        for i, m in enumerate(methods):
            ax.errorbar(ab[i], y[i + 1], xerr=[[ab[i] - alo[i]], [ahi[i] - ab[i]]], fmt=MARKER[role(m)], color=col[m],
                        ms=4.5, lw=0.8, capsize=0, zorder=3)
        vals = np.r_[mo[0], ab]
        lo_, hi_ = float(np.min(np.r_[mlo, alo])), float(np.max(np.r_[mhi, ahi]))
        pad = 0.18 * (hi_ - lo_ or 1)
        ax.set_xlim(lo_ - 0.05 * (hi_ - lo_ or 1), hi_ + pad)
        for yy, v in zip(y, vals):
            ax.text(hi_ + 0.03 * (hi_ - lo_ or 1), yy, f"{v:.1f}", va="center", fontsize=6.5, color=rf.INK)
        ax.set_xlabel(f"{rf.MET_NAME[met]} (mm)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels)
    n = len(saf[mets[0]][0])
    fig.suptitle(f"Absolute error on {n} common pairs (lower is better), 95% cluster-bootstrap CI", fontsize=8, y=1.0)
    save(fig, figdir, "abs_pooled", f"Mean error of every method on the {n} pairs all methods share; dashed: "
         "monocular input.", captions)


def fig_per_sequence(figdir, L, methods, col, captions):
    seqs = list(L)
    rows = []
    for n in seqs:
        ms = [m for m in methods if m in methods_in(L, n)]
        keys, mono, F = matrix(L, ms, "pa", only={n})
        if len(keys):
            rows.append((n, float(mono.mean()), {m: float(F[:, i].mean()) for i, m in enumerate(ms)}))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(5.6, 0.3 * len(rows) + 1.0))
    y = np.arange(len(rows))[::-1]
    off = np.linspace(-0.22, 0.22, len(methods)) if len(methods) > 1 else [0.0]
    for yy, (n, mo, v) in zip(y, rows):
        ax.plot([mo], [yy], marker="|", color=rf.C_MONO, ms=9, mew=1.2, zorder=2)
    for j, m in enumerate(methods):
        pts = [(v[m], yy + off[j]) for yy, (_, _, v) in zip(y, rows) if m in v]
        if pts:
            ax.plot(*zip(*pts), ls="none", marker=MARKER[role(m)], color=col[m], ms=4, label=pretty(m), zorder=3)
    ax.plot([], [], ls="none", marker="|", color=rf.C_MONO, ms=9, mew=1.2, label="Monocular")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlabel("PA-MPJPE (mm)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=min(4, len(methods) + 1), handletextpad=0.3,
              columnspacing=1.0)
    save(fig, figdir, "per_sequence_pa", "PA-MPJPE per sequence (pairs with every method present in that "
         "sequence); bar: monocular input.", captions)


def fig_ecdf(figdir, saf, methods, col, captions):
    if "pa" not in saf:
        return
    keys, mono, F, _ = saf["pa"]
    G = mono[:, None] - F
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    lo, hi = rf.axis_clip([G[:, i] for i in range(G.shape[1])])
    for i, m in enumerate(methods):
        g = np.sort(G[:, i])
        ax.step(g, np.arange(1, len(g) + 1) / len(g), where="post", color=col[m], lw=1.1 + 0.5 * (m == rc.MAIN),
                label=f"{pretty(m)} ({100 * (g < -TAU).mean():.0f}% worse)")
    ax.axvline(0, color=rf.INK, lw=0.6)
    ax.set_xlim(lo, hi)
    ax.set_ylim(0, 1)
    ax.set_xlabel("PA-MPJPE gain over monocular (mm, > 0 better)")
    ax.set_ylabel("Fraction of pairs")
    ax.legend(loc="upper left", fontsize=6.5)
    save(fig, figdir, "ecdf_gain_pa", f"Distribution of the PA-MPJPE gain over the monocular input on {len(keys)} "
         f"common pairs; legend: share of pairs made worse by more than {TAU:g} mm.", captions)


def fig_h2h(figdir, res, methods, col, captions):
    others = [m for m in methods if m != rc.MAIN]
    mets = [m for m in FIG_METS if any(res[m].get(o) for o in others)]
    if not others or not mets:
        return
    fig, axes = plt.subplots(1, len(mets), figsize=(2.3 * len(mets) + 1.2, 0.3 * len(others) + 0.9), sharey=True)
    axes = np.atleast_1d(axes)
    y = np.arange(len(others))[::-1]
    for ax, met in zip(axes, mets):
        for yy, o in zip(y, others):
            r = res[met].get(o)
            if r:
                ax.errorbar(r[1], yy, xerr=[[r[1] - r[2]], [r[3] - r[1]]], fmt=MARKER[role(o)], color=col[o], ms=4.5,
                            lw=0.9, capsize=0)
        ax.axvline(0, color=rf.INK, lw=0.6)
        ax.set_xlabel(f"Δ {rf.MET_NAME[met]} (mm)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([pretty(o) for o in others])
    fig.suptitle(f"{pretty(rc.MAIN)} vs each method: error(other) − error({pretty(rc.MAIN)}); right of 0 = "
                 f"{pretty(rc.MAIN)} better", fontsize=8, y=1.0)
    save(fig, figdir, "h2h_forest", f"Head-to-head difference with 95% cluster-bootstrap CI, on the pairs both "
         f"methods share.", captions)


def fig_ablation(figdir, res, captions):
    """Forest 2×2 (PA, MPJPE, MBLE, Accel): Δ = sai số(biến thể) − sai số(đề xuất đầy đủ). Danh tính theo nhãn trục y
    (không theo màu); chấm đặc = CI95 không chứa 0."""
    abl = list(res[ABL_METS[0]]) if res else []
    if not abl:
        return
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 2 * (0.45 + 0.28 * len(abl)) + 1.0), sharey=True)
    axes = axes.ravel()
    y = np.arange(len(abl))[::-1]
    for i, (ax, met) in enumerate(zip(axes, ABL_METS)):
        for yy, v in zip(y, abl):
            r = res[met].get(v)
            if r:
                sig = excludes_zero(r)
                ax.errorbar(r[1], yy, xerr=[[r[1] - r[2]], [r[3] - r[1]]], fmt="o", color=rf.INK, ms=4.5, lw=0.9,
                            capsize=0, mfc=rf.INK if sig else "white", zorder=3)
        ax.axvline(0, color=rf.C_MONO, lw=0.6)
        ax.set_title(f"({'abcd'[i]}) {rf.MET_NAME[met]}", loc="left", fontsize=8)
        ax.set_xlabel(f"Δ error ({'mm/frame$^2$' if met == 'accel' else 'mm'})")
        ax.grid(axis="y", visible=False)
    for ax in axes[::2]:
        ax.set_yticks(y)
        ax.set_yticklabels([pretty(v) for v in abl])
    fig.suptitle(f"Removing one component of {pretty(rc.MAIN)}: error(variant) − error(full); right of 0 = the "
                 "component helps", fontsize=8, y=1.0)
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    save(fig, figdir, "ablation_forest", f"Ablation of {pretty(rc.MAIN)} on the pairs each variant shares with the "
         "full method, 95% cluster-bootstrap CI; filled: the CI excludes 0. MBLE and Accel show the parts that act only "
         "on bone lengths (FK projection) or on the root trajectory.", captions)


def fig_sensitivity(figdir, sens, captions):
    """Lưới (λ × chỉ số): Δ sai số so với giá trị mặc định theo từng giá trị λ (trục x theo thứ tự giá trị, cách đều,
    vì các bước là bội số); điểm mặc định màu đề xuất; chấm đặc = CI95 không chứa 0."""
    keys_ = [k for k in rc.SENSITIVITY_KEYS if k in sens]
    if not keys_:
        return
    fig, axes = plt.subplots(len(keys_), len(SENS_METS), figsize=(7.2, 1.9 * len(keys_) + 0.6), squeeze=False)
    tag = iter("abcdefghij")
    for r, key in enumerate(keys_):
        curve = sens[key]
        x = np.arange(len(curve))
        for c, met in enumerate(SENS_METS):
            ax = axes[r, c]
            pts = [(i, d[met]) for i, (_, _, d) in enumerate(curve) if met in d]
            if pts:
                ax.plot([i for i, _ in pts], [p[2] for _, p in pts], color=rf.MUTED, lw=0.8, zorder=2)
            for i, (v, m, d) in enumerate(curve):
                if met not in d:
                    continue
                n_, _, o, lo, hi = d[met]
                if m == rc.MAIN:
                    ax.plot(i, 0, "o", color=rf.C_MAIN, ms=5.5, zorder=4)
                    continue
                sig = lo > 1e-6 or hi < -1e-6
                ax.errorbar(i, o, yerr=[[o - lo], [hi - o]], fmt="o", color=rf.INK, ms=4.5, lw=0.9, capsize=0,
                            mfc=rf.INK if sig else "white", zorder=3)
            ax.axhline(0, color=rf.C_MONO, lw=0.6, zorder=1)
            ax.set_xticks(x)
            ax.set_xticklabels([f"{v:g}" + ("\n(default)" if m == rc.MAIN else "") for v, m, _ in curve], fontsize=7)
            ax.set_xlabel(SENS_TEX.get(key, key))
            ax.set_title(f"({next(tag)}) {rf.MET_NAME[met]}", loc="left", fontsize=8)
            ax.grid(axis="x", visible=False)
            ax.set_ylabel("Δ error (mm/frame$^2$)" if met == "accel" else "Δ error (mm)", fontsize=7)
    fig.suptitle(f"Sensitivity of {pretty(rc.MAIN)} to its weights: error(value) − error(default); above 0 = worse",
                 fontsize=8, y=1.0)
    fig.tight_layout(h_pad=1.2, w_pad=1.0)
    save(fig, figdir, "sensitivity_lambda", f"Each weight of {pretty(rc.MAIN)} varied alone around its default (orange), "
         "others fixed; pairs that have every value of that weight; 95% cluster-bootstrap CI, filled: the CI excludes "
         "0. A value of 0 switches the term off (the ablation).", captions)


def fig_joints(figdir, jt, col, captions):
    """PA-MPJPE và MPJPE theo khớp (2 cột): mỗi phương pháp so sánh một marker, mono là vạch xám."""
    mets = [m for m in JOINT_METS if m in jt["abs"]]
    if not mets:
        return
    methods = list(jt["abs"][mets[0]][0][3])
    nj = max(len(jt["abs"][m]) for m in mets)
    fig, axes = plt.subplots(1, len(mets), figsize=(7.2, 0.26 * nj + 1.1), sharey=True)
    axes = np.atleast_1d(axes)
    off = np.linspace(-0.2, 0.2, len(methods)) if len(methods) > 1 else [0.0]
    for ax, met in zip(axes, mets):
        rows = jt["abs"][met]
        y = np.arange(len(rows))[::-1]
        ax.plot([r[2] for r in rows], y, ls="none", marker="|", color=rf.C_MONO, ms=9, mew=1.2, zorder=2,
                label="Monocular")
        for i, m in enumerate(methods):
            ax.plot([r[3][m] for r in rows], y + off[i], ls="none", marker=MARKER[role(m)], color=col.get(m, rf.INK),
                    ms=4, label=pretty(m), zorder=3)
        ax.set_yticks(y)
        ax.set_yticklabels([JOINT_EN.get(r[0], r[0]) for r in rows])
        ax.set_xlabel(f"{rf.MET_NAME[met]} (mm)")
        ax.grid(axis="y", visible=False)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=min(5, len(methods) + 1), handletextpad=0.3,
                   columnspacing=1.0)
    n = jt["abs"][mets[0]][0][1]
    save(fig, figdir, "joints_abs", f"Per-joint error, pooled over sequences on the pairs every compared method shares "
         f"(about {n} pairs); bar: monocular input. Neck is the mid-shoulder point, reported only.", captions)


def fig_joint_variants(figdir, jt, captions):
    """Bản đồ nhiệt Δ theo khớp × biến thể (ablation, độ nhạy), mỗi chỉ số một hàng; thang phân kỳ quanh 0 (xanh =
    biến thể tốt hơn, đỏ = kém hơn); số trong ô là Δ (mm), * = CI95 không chứa 0."""
    mets = [m for m in JOINT_METS if m in jt["var"]]
    if not mets:
        return
    var = jt["var"][mets[0]][0]
    nj = max(len(jt["var"][m][1]) for m in mets)
    fig, axes = plt.subplots(len(mets), 1, figsize=(max(5.0, 0.62 * len(var) + 2.2), len(mets) * (0.24 * nj + 0.7) + 1.0),
                             squeeze=False)
    for k, (ax, met) in enumerate(zip(axes[:, 0], mets)):
        rows = jt["var"][met][1]
        D = np.array([[c[0] for c in r[3]] for r in rows])
        S = np.array([[excludes_zero((None,) + c) for c in r[3]] for r in rows])
        lim = float(np.nanmax(np.abs(D))) or 1.0
        im = ax.imshow(D, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for (i, j), d in np.ndenumerate(D):   # |Δ| < 0,05 mm: ghi "0", bỏ dấu * (khác biệt nhỏ hơn độ chính xác in ra)
            ax.text(j, i, "0" if abs(d) < 0.05 else f"{d:+.1f}" + ("*" if S[i, j] else ""), ha="center", va="center",
                    fontsize=5.5, color="white" if abs(d) > 0.6 * lim else rf.INK)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([JOINT_EN.get(r[0], r[0]) for r in rows], fontsize=6.5)
        ax.set_xticks(range(len(var)))
        ax.set_xticklabels([short(v) for v in var] if k == len(mets) - 1 else [], rotation=35, ha="right", fontsize=6.5)
        ax.set_title(f"({'ab'[k]}) {rf.MET_NAME[met]}: error(variant) − error({pretty(rc.MAIN)})", loc="left", fontsize=8)
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01).set_label("Δ (mm), > 0 = variant worse", fontsize=6.5)
    fig.tight_layout(h_pad=1.0)
    save(fig, figdir, "joints_variants", f"Per-joint change when one component of {pretty(rc.MAIN)} is removed "
         "(ablation) or one weight is changed (λ columns), on the pairs that have the full method and every variant; "
         "* = 95% cluster-bootstrap CI excludes 0; |Δ| < 0.05 mm is shown as 0.", captions)


def fig_scatter(figdir, L, ext, col, captions):
    keys, _, F = matrix(L, [rc.MAIN, ext], "pa")
    if len(keys) < 3:
        return
    a, b = F[:, 1], F[:, 0]
    lim = np.percentile(np.r_[a, b], [0.5, 99.5])
    fig, ax = plt.subplots(figsize=(3.0, 3.0))
    ax.scatter(a, b, s=5, color=col[rc.MAIN], alpha=0.35, linewidths=0)
    ax.plot(lim, lim, color=rf.INK, lw=0.6)
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect("equal")
    ax.set_xlabel(f"{pretty(ext)} PA-MPJPE (mm)")
    ax.set_ylabel(f"{pretty(rc.MAIN)} PA-MPJPE (mm)")
    win = 100 * float((b < a - TAU).mean())
    lose = 100 * float((b > a + TAU).mean())
    ax.text(0.03, 0.97, f"{len(keys)} pairs\n{pretty(rc.MAIN)} better: {win:.0f}%\nworse: {lose:.0f}%",
            transform=ax.transAxes, va="top", fontsize=6.5, color=rf.INK)
    stem = "scatter_" + "".join(c if c.isalnum() else "_" for c in ext)
    save(fig, figdir, stem, f"Per-pair PA-MPJPE, {pretty(rc.MAIN)} vs {pretty(ext)}; below the diagonal = "
         f"{pretty(rc.MAIN)} better (margin {TAU:g} mm).", captions)


# ----------------------------------------------------------------------------- HTML
def html_table(header, rows, best):
    out = ["<table><tr>" + "".join(f"<th>{html.escape(str(h))}</th>" for h in header) + "</tr>"]
    for i, r in enumerate(rows):
        out.append("<tr>" + "".join(f"<td class='{'best' if (i, j) in best else ''}'>{html.escape(str(c))}</td>"
                                    for j, c in enumerate(r)) + "</tr>")
    return "".join(out) + "</table>"


def write_html(path, a, seqs, tables, figdir, captions, methods, col, head=None):
    from c123_all import CSS
    W = [f"<!doctype html><html lang='vi'><head><meta charset='utf-8'><meta name='viewport' "
         f"content='width=device-width,initial-scale=1'><title>Mọi phương pháp ({html.escape(rc.MAIN)})</title>"
         f"<style>{CSS}</style></head><body><main>",
         f"<h1>So sánh mọi phương pháp: đề xuất, ablation, baseline, MUC</h1>",
         f"<p class='muted'>Tạo lúc {datetime.datetime.now():%Y-%m-%d %H:%M} · {len(seqs)} sequence · đề xuất "
         f"{html.escape(rc.MAIN)} · đơn vị mm · masked = đã lọc identity mask (chính) · "
         f"<a href='report_{html.escape(rc.MAIN)}.html'>báo cáo C1–C3</a></p>",
         "<div class='card'><table><tr><th>phương pháp</th><th>vai trò</th></tr>"
         + "".join(f"<tr><td><span class='key' style='background:{col[m]}'></span>{html.escape(pretty(m))} "
                   f"<span class='muted'>{html.escape(m)}</span></td><td>{html.escape(role(m))}</td></tr>"
                   for m in methods) + "</table></div>"]
    if head:   # tóm tắt: đề xuất so với MUC và baseline, trước mọi bảng / hình
        stem, title, header, rows, best, note = head
        W.append(f"<h2>Tóm tắt</h2><h3>{html.escape(title)}</h3><div class='card'>{html_table(header, rows, best)}"
                 f"<p class='muted'>{html.escape(note)} Tệp: {html.escape(stem)}.csv / .tex / .md</p></div>")
    cap = dict(captions)
    figs = [s for s, _ in captions]
    for stem, title, header, rows, best, note in tables:
        if stem.startswith("abs_") and stem.endswith("_masked") and figs:   # hình trước các bảng tuyệt đối
            W.append("<h2>Hình (masked)</h2>")
            for s in figs:
                p = os.path.join(figdir, s + ".png")
                if os.path.isfile(p):
                    src = ("data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()) if not a.no_embed \
                        else os.path.relpath(p, os.path.dirname(path))
                    W.append(f"<figure><img alt='{html.escape(s)}' src='{src}'><figcaption><b>{html.escape(s)}</b> — "
                             f"{html.escape(cap[s])} (PDF: {html.escape(s)}.pdf)</figcaption></figure>")
            figs = []
            W.append("<h2>Bảng sai số tuyệt đối (masked)</h2>")
        if stem.startswith("coverage_"):
            W.append(f"<h2>{'Unmasked' if stem.endswith('unmasked') else 'Masked (chính)'}</h2>")
        W.append(f"<h3>{html.escape(title)}</h3><div class='card'>{html_table(header, rows, best)}"
                 f"<p class='muted'>{html.escape(note)} Tệp: {html.escape(stem)}.csv / .tex / .md</p></div>")
    W.append("</main></body></html>")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(W))


# ----------------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--seq", nargs=2, action="append", required=True, metavar=("NAME", "DIR"))
    ap.add_argument("--main", default="convex_l2")
    ap.add_argument("--methods", nargs="+", help="chỉ các phương pháp này (mặc định: mọi phương pháp có kết quả)")
    ap.add_argument("--out", help="thư mục analysis (mặc định <thư mục cha của DIR đầu>/analysis)")
    ap.add_argument("--B", type=int, default=2000, help="số lần bootstrap")
    ap.add_argument("--no-figs", action="store_true")
    ap.add_argument("--no-embed", action="store_true", help="HTML trỏ tới PNG thay vì nhúng")
    a = ap.parse_args(argv)
    rc.set_main(a.main)
    seqs = {n: os.path.join(ROOT, d) if not os.path.isabs(d) else d for n, d in a.seq}
    out = a.out or os.path.join(os.path.dirname(next(iter(seqs.values()))), "analysis")
    out = out if os.path.isabs(out) else os.path.join(ROOT, out)
    base = os.path.join(out, f"all_methods_{a.main}")
    tabdir, figdir = os.path.join(base, "tables"), os.path.join(base, "figs")
    T, captions, col, shown, head = Tables(tabdir), [], {}, None, None
    for mask in ("masked", "unmasked"):
        L = load_all(seqs, mask)
        if not L:
            print(f"[{mask}] không có cặp nào đủ {'/'.join(rc.METHODS)}")
            continue
        methods = methods_in(L)
        if a.methods:
            methods = [m for m in methods if m in a.methods or m == rc.MAIN]
        col = col or palette(methods)
        print(f"[{mask}] {len(L)} sequence, phương pháp: " + ", ".join(f"{m} ({role(m)})" for m in methods))
        coverage_table(T, L, methods, mask)
        abs_tables(T, L, methods, mask)
        saf = safety_tables(T, L, methods, mask, a.B)
        res = h2h_tables(T, L, methods, mask, a.B)
        abl = ablation_tables(T, L, methods, mask, a.B)
        sens = sensitivity_tables(T, L, methods, mask, a.B)
        jt = joint_tables(T, L, methods, mask, a.B)
        if mask == "masked":
            head = summary_table(T, L, methods, res, mask)
        if mask == "masked" and not a.no_figs:
            fig_absolute(figdir, saf, methods, col, captions)
            # hình có chú giải màu: chỉ đề xuất + baseline (ablation có hình riêng fig7 của c123, nhãn theo trục)
            nab = [m for m in methods if role(m) not in ("ablation", "độ nhạy")]
            fig_per_sequence(figdir, L, nab, col, captions)
            fig_ecdf(figdir, {k: (v[0], v[1], v[2][:, [methods.index(m) for m in nab]], v[3])
                              for k, v in saf.items()}, nab, col, captions)
            fig_h2h(figdir, res, nab, col, captions)
            fig_ablation(figdir, abl, captions)
            fig_sensitivity(figdir, sens, captions)
            fig_joints(figdir, jt, col, captions)
            fig_joint_variants(figdir, jt, captions)
            for ext in [m for m in methods if role(m) == "baseline ngoài"]:
                fig_scatter(figdir, L, ext, col, captions)
        shown = shown or methods
    if not T.items:
        return 1
    rank = lambda stem: 2.5 if stem.startswith("h2h_seq") else next(
        i for i, p in enumerate(("coverage", "safety", "h2h", "ablation", "sensitivity", "abs", "")) if stem.startswith(p))
    met_i = lambda stem: next((i for i, (m, _) in enumerate(METS) if f"_{m}_" in stem), -1)
    order_ = sorted(T.items, key=lambda t: (t[0].endswith("unmasked"), rank(t[0]), met_i(t[0]), t[0]))
    rf.write_captions(figdir, captions)
    path = os.path.join(out, f"report_all_methods_{a.main}.html")
    write_html(path, a, seqs, order_, figdir, captions, shown, col, head)
    show = lambda p: os.path.relpath(p, ROOT) if p.startswith(ROOT + os.sep) else p
    print(f"-> {show(path)}  (bảng: {show(tabdir)}, hình: {show(figdir)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
