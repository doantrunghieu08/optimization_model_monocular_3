"""Sinh bảng cho bao_cao_thuc_nghiem.tex từ analysis/all_methods_convex_l2/tables/*.md.

Chạy (từ thư mục report_vi):
    /usr/bin/python3 -I tools/gen_bao_cao.py ../analysis/all_methods_convex_l2/tables tools/template.tex bao_cao_thuc_nghiem.tex
Bảng 1: safety_{pa,mpjpe,accel}_masked.md + h2h_masked.md.  Bảng 2 (hai bảng con cạnh nhau): ablation_masked.md | sensitivity_masked.md, cột WG10/HR@1 từ safety_mpjpe_masked.md.
"""
import os
import re
import sys

TAB, TPL, OUT = sys.argv[1], sys.argv[2], sys.argv[3]


def md(name):
    rows = []
    for line in open(os.path.join(TAB, name + ".md"), encoding="utf-8"):
        if line.startswith("|") and not line.startswith("|---"):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    text = open(os.path.join(TAB, name + ".md"), encoding="utf-8").read()
    return rows[0], rows[1:], text


def row(body, key, col=0, match=None):
    match = match or {}
    for r in body:
        if r[col] == key and all(r[i] == v for i, v in match.items()):
            return r
    raise KeyError((key, match))


def num(s):
    s = s.strip()
    neg, pos = s.startswith("-"), s.startswith("+")
    core = s.lstrip("+-").replace(".", ",")
    if core.replace(",", "").strip("0") == "":
        return "0"
    return ("$-$" if neg else ("+" if pos else "")) + core


CI = re.compile(r"\s*([+-]?[\d.]+)\s*\[([+-]?[\d.]+),\s*([+-]?[\d.]+)\]")


def ci_parts(s):
    v, lo, hi = CI.match(s).groups()
    return v, lo, hi


def ci_cell(s):
    """Δ ở dòng trên, KTC ở dòng dưới (bảng lồng, như mẫu định dạng một cột)."""
    v, lo, hi = ci_parts(s)
    return ("\\begin{tabular}[c]{@{}c@{}}" + num(v) + "\\\\\\ci{" + num(lo.lstrip("+")) + "; "
            + num(hi.lstrip("+")) + "}\\end{tabular}")


def sig_cell(s):
    """Giá trị, in đậm khi KTC không chứa 0."""
    v, lo, hi = ci_parts(s)
    val = num(v)
    if val == "0":
        return "0"
    if float(lo) > 0 or float(hi) < 0:
        return "\\textbf{" + val + "}"
    return val


def err_only(s):
    return s.split("[")[0].strip()


def mono(text):
    return re.search(r"mono = ([\d.]+) mm", text).group(1)


# ---------------- Bảng 1 ----------------
_, spa, tpa = md("safety_pa_masked")
_, smp, tmp = md("safety_mpjpe_masked")
_, sac, tac = md("safety_accel_masked")
_, h2h, _ = md("h2h_masked")
M = [("Naive", "Trung bình"), ("Adaptive-Naive", "\\begin{tabular}[l]{@{}l@{}}Trung bình\\\\thích nghi\\end{tabular}"),
     ("MUC", "MUC"), ("Convex-L2", "\\method{}")]

cols = {}  # (block, field) -> {method: float} để in đậm giá trị tốt nhất
cells = {}
for key, _lab in M:
    a, b, c = row(spa, key), row(smp, key), row(sac, key)
    d = {}
    for blk, r, met in (("pa", a, "PA-MPJPE"), ("mp", b, "MPJPE")):
        d[(blk, "err")] = err_only(r[2])
        d[(blk, "wg")] = r[4]
        d[(blk, "hr1")] = r[6]
        d[(blk, "hbr")] = r[7]
        d[(blk, "delta")] = "--" if key == "Convex-L2" else ci_cell(row(h2h, key, 0, {2: met})[4])
    d[("ac", "err")] = err_only(c[2])
    cells[key] = d
best = {}
for fld, better in (("err", min), ("wg", max), ("hr1", min), ("hbr", min)):
    for blk in ("pa", "mp"):
        best[(blk, fld)] = better(float(cells[k][(blk, fld)]) for k, _ in M)
best[("ac", "err")] = min(float(cells[k][("ac", "err")]) for k, _ in M)


def fmt(key, blk, fld):
    v = cells[key][(blk, fld)]
    if fld == "delta":
        return v
    s = num(v)
    if (blk, fld) in best and float(v) == best[(blk, fld)]:
        s = "\\textbf{" + s + "}"
    return s


t1 = ["Mono & " + num(mono(tpa)) + " & -- & -- & -- & -- & " + num(mono(tmp)) + " & -- & -- & -- & -- & "
      + num(mono(tac)) + " \\\\", "\\midrule"]
for i, (key, lab) in enumerate(M):
    if key == "Convex-L2":
        t1.append("\\midrule")
    elif i > 0:
        t1.append("\\addlinespace[3pt]")
    parts = [lab]
    for blk in ("pa", "mp"):
        parts += [fmt(key, blk, f) for f in ("err", "delta", "wg", "hr1", "hbr")]
    parts.append(fmt(key, "ac", "err"))
    t1.append(" & ".join(parts) + " \\\\")
T1 = "\n".join(t1)

# ---------------- Bảng 2 ----------------
_, abl, _ = md("ablation_masked")
_, sens, _ = md("sensitivity_masked")
ABL = [
    ("Convex-L2 w/o reliability priors", "bỏ cả ba prior tin cậy"),
    ("Convex-L2 w/o 2D-confidence weights", "\\quad bỏ độ tin cậy 2D"),
    ("Convex-L2 w/o occlusion weights", "\\quad bỏ trọng số che khuất"),
    ("Convex-L2 w/o depth-outlier weights", "\\quad bỏ cờ độ sâu bất thường"),
    ("Convex-L2 w/o SO(3)", "bỏ hướng tĩnh $SO(3)$"),
    ("Convex-L2 w/o FK bone lengths", "bỏ chiếu FK"),
    ("Convex-L2 w/o temporal term", "bỏ số hạng gia tốc"),
    ("Convex-L2 w/o root smoothing", "bỏ làm mượt quỹ đạo gốc"),
]
SENS = [
    ("λ_accel", "0.25", "Convex-L2 [lambda_accel=0.25]", "$\\lambda_{\\mathrm{acc}} = 0{,}25$"),
    ("λ_accel", "4", "Convex-L2 [lambda_accel=4]", "$\\lambda_{\\mathrm{acc}} = 4$"),
    ("λ_ori", "1", "Convex-L2 [lambda_ori_accel=1]", "$\\lambda_{\\mathrm{ori}} = 1$"),
    ("λ_ori", "16", "Convex-L2 [lambda_ori_accel=16]", "$\\lambda_{\\mathrm{ori}} = 16$"),
]
full = row(smp, "Convex-L2")
t2a = ["\\method{} đầy đủ & -- & -- & -- & " + num(full[4]) + " & " + num(full[6]) + " \\\\", "\\midrule"]
for key, lab in ABL:
    r = row(abl, key)
    s = row(smp, key)
    t2a.append(" & ".join([lab, sig_cell(r[2]), sig_cell(r[3]), sig_cell(r[5]), num(s[4]), num(s[6])]) + " \\\\")
T2A = "\n".join(t2a)
t2s = ["mặc định & -- & -- & -- & " + num(full[4]) + " & " + num(full[6]) + " \\\\", "\\midrule"]
for par, val, key, lab in SENS:
    r = next(x for x in sens if x[0].startswith(par) and x[1] == val)
    s = row(smp, key)
    t2s.append(" & ".join([lab, sig_cell(r[4]), sig_cell(r[6]), sig_cell(r[8]), num(s[4]), num(s[6])]) + " \\\\")
T2S = "\n".join(t2s)

tpl = open(TPL, encoding="utf-8").read()
for k, v in (("%%T1%%", T1), ("%%T2A%%", T2A), ("%%T2S%%", T2S)):
    assert tpl.count(k) == 1, k
    tpl = tpl.replace(k, v)
open(OUT, "w", encoding="utf-8").write(tpl)
print("ok", OUT)
