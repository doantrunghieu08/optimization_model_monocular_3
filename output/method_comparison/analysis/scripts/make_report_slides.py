#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Đọc file báo cáo report_c123_all.txt (do report_c123.py sinh ra), phân tích số liệu
phần GỘP và xuất ra một bộ slide PowerPoint (.pptx) có bảng, biểu đồ và nhận xét
tự sinh bằng tiếng Việt.

Chạy trên máy:
    pip install python-pptx matplotlib
    python make_report_slides.py report_c123_all.txt -o bao_cao.pptx

Chạy trên Google Colab:
    !pip install -q python-pptx
    from google.colab import files
    up = files.upload()                      # chọn report_c123_all.txt
    !python make_report_slides.py report_c123_all.txt -o bao_cao.pptx
    files.download("bao_cao.pptx")

Tuỳ chọn:
    --name OATR     tên hiển thị cho phương pháp "aotr" trong file (mặc định OATR)
"""

import argparse
import io
import re
import sys
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt, Emu

# --------------------------------------------------------------------------------------
# Cấu hình hiển thị
# --------------------------------------------------------------------------------------
METHODS = ["aotr", "naive", "adaptive_naive"]
NAME = {"aotr": "OATR", "naive": "naive", "adaptive_naive": "adaptive_naive"}
COLOR = {"aotr": "#1F5FBF", "naive": "#D08A1A", "adaptive_naive": "#B8418A"}

INK = RGBColor(0x14, 0x21, 0x3D)       # chữ tiêu đề
BODY = RGBColor(0x3A, 0x45, 0x58)      # chữ thân
MUTED = RGBColor(0x5A, 0x64, 0x78)     # chú thích
ACCENT = RGBColor(0x1F, 0x5F, 0xBF)    # nhấn
RULE = RGBColor(0xDD, 0xE2, 0xEA)      # kẻ bảng
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Arial"

NUM = r"[+-]?(?:\d+(?:\.\d+)?|nan)"
SIG = r"(\*|\(-\)|\(\+\))?"


def f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def fmt_signed(x, nd=2):
    """+1.23 / −1.23 với dấu trừ chuẩn."""
    s = f"{x:+.{nd}f}"
    return s.replace("-", "−")


def fmt(x, nd=2):
    return f"{x:.{nd}f}".replace("-", "−")


# --------------------------------------------------------------------------------------
# Phân tích file báo cáo
# --------------------------------------------------------------------------------------
def section(text, start_pat, end_pat=r"^(### |================ )"):
    """Trả về đoạn văn bản từ dòng khớp start_pat tới trước dòng khớp end_pat kế tiếp."""
    m = re.search(start_pat, text, re.M)
    if not m:
        return ""
    rest = text[m.end():]
    e = re.search(end_pat, rest, re.M)
    return text[m.start(): m.end() + (e.start() if e else len(rest))]


def parse_c1(block):
    """Bảng C1: mỗi độ đo -> {n, mono, rows{method: {...}}, delta{baseline: {...}}, broken{...}}."""
    out = OrderedDict()
    cur = None
    for line in block.splitlines():
        m = re.match(rf"^\s+(PA|MPJPE|MBLE|ACCEL)\s+n=(\d+) cặp, mono ({NUM})", line)
        if m:
            cur = {"n": int(m.group(2)), "mono": f(m.group(3)), "rows": {}, "delta": {}, "broken": {}}
            out[m.group(1)] = cur
            continue
        if cur is None:
            continue
        m = re.match(rf"^\s+(aotr|naive|adaptive_naive)\s+({NUM})\s+({NUM})\s+({NUM})%\s+({NUM})%\s+(\S+)", line)
        if m:
            cur["rows"][m.group(1)] = {"MG": f(m.group(2)), "WG10": f(m.group(3)),
                                      "HR0": f(m.group(4)), "HR1": f(m.group(5)), "HBR": f(m.group(6))}
            continue
        m = re.match(rf"^\s+AOTR\s+\S\s+(naive|adaptive_naive)\s+"
                     rf"ΔMG ({NUM}) \[({NUM}),({NUM})\]{SIG}\s+"
                     rf"ΔWG10 ({NUM}) \[({NUM}),({NUM})\]{SIG}\s+"
                     rf"ΔHR@1 ({NUM}) \[({NUM}),({NUM})\]{SIG}", line)
        if m:
            g = m.groups()
            d = {}
            for i, key in enumerate(["MG", "WG10", "HR1"]):
                v, lo, hi, s = g[1 + 4 * i: 5 + 4 * i]
                d[key] = {"v": f(v), "lo": f(lo), "hi": f(hi), "sig": s or ""}
            cur["delta"][g[0]] = d
            continue
        m = re.match(r"^\s+cặp PA hỏng: chỉ AOTR (\d+), chỉ (naive|adaptive_naive) (\d+)", line)
        if m:
            cur["broken"][m.group(2)] = (int(m.group(1)), int(m.group(3)))
    return out


def parse_c2(block):
    res = {"header": None, "PA": {}, "MPJPE": {}, "spearman": {}, "jitter": []}
    m = re.search(r"### C2 — gộp \((\d+) sequence có đặc trưng\): (\d+) cặp có đặc trưng, (\d+) master", block)
    if m:
        res["header"] = {"nseq": int(m.group(1)), "pairs": int(m.group(2)), "masters": int(m.group(3))}
    cur = None
    crit_pat = rf"({NUM}) \(({NUM})%, hỏng (\d+)/(\d+)\)"
    for line in block.splitlines():
        m = re.match(r"^\s+(PA|MPJPE): chọn 1 slave", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(rf"^\s+(aotr|naive|adaptive_naive)\s+({NUM})\s+({NUM})\s+{crit_pat}\s+{crit_pat}\s+{crit_pat}", line)
        if m and cur:
            g = m.groups()
            row = {"random": f(g[1]), "oracle": f(g[2])}
            for i, key in enumerate(["jitter", "disagree", "conf2d"]):
                v, pct, bad, tot = g[3 + 4 * i: 7 + 4 * i]
                row[key] = {"v": f(v), "pct": f(pct), "bad": int(bad), "tot": int(tot)}
            res[cur][g[0]] = row
            continue
        m = re.match(rf"^\s+Spearman.*= ({NUM})", line)
        if m and cur:
            res["spearman"][cur] = f(m.group(1))
            continue
        m = re.match(rf"^\s+(r < 0\.8|0\.8 ≤ r < 1\.2|r ≥ 1\.2)\s+n=\s*(\d+)\s+"
                     rf"aotr hỏng\s+({NUM})% gain ({NUM})\s+"
                     rf"naive hỏng\s+({NUM})% gain ({NUM})\s+"
                     rf"adaptive_naive hỏng\s+({NUM})% gain ({NUM})", line)
        if m:
            g = m.groups()
            res["jitter"].append({"bin": g[0], "n": int(g[1]),
                                  "bad": {"aotr": f(g[2]), "naive": f(g[4]), "adaptive_naive": f(g[6])},
                                  "gain": {"aotr": f(g[3]), "naive": f(g[5]), "adaptive_naive": f(g[7])}})
    return res


def parse_c3a(block):
    res = {}
    for line in block.splitlines():
        m = re.match(r"^\s+(PA|MPJPE)\s+MG: (.*?) \| WG10: (.*?) \| HR1: (.*?) \| HBR: (.*?)(?:\s+<==.*)?$", line)
        if m:
            res[m.group(1)] = OrderedDict(zip(["MG", "WG10", "HR@1", "HBR"],
                                              [s.strip() for s in m.groups()[1:]]))
    return res


def parse_joints(block):
    res = {"PA": OrderedDict(), "MPJPE": OrderedDict()}
    cur = None
    for line in block.splitlines():
        m = re.match(r"^\s+(PA|MPJPE)\s*$", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(rf"^\s+([a-z_]+)\s+(\d+)\s+({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s+"
                     rf"({NUM})/\s*({NUM})/\s*({NUM})\s+({NUM}){SIG}\s+({NUM}){SIG}", line)
        if m and cur:
            g = m.groups()
            res[cur][g[0]] = {"n": int(g[1]), "mono": f(g[2]),
                              "gain": {"aotr": f(g[3]), "naive": f(g[4]), "adaptive_naive": f(g[5])},
                              "hr1": {"aotr": f(g[6]), "naive": f(g[7]), "adaptive_naive": f(g[8])},
                              "d_naive": f(g[9]), "s_naive": g[10] or "",
                              "d_adapt": f(g[11]), "s_adapt": g[12] or ""}
    return res


def parse_macro(block):
    res = {"PA": {}, "MPJPE": {}}
    cur = None
    for line in block.splitlines():
        m = re.match(r"^\s+(PA|MPJPE)\s*$", line)
        if m:
            cur = m.group(1)
            continue
        m = re.match(rf"^\s+(MG|WG10|HR1)\s+aotr\s+({NUM})\s+naive\s+({NUM})\s+adaptive_naive\s+({NUM})\s+\|"
                     r" AOTR tốt hơn naive ở (\d+)/(\d+) seq, adaptive_naive ở (\d+)/(\d+) seq", line)
        if m and cur:
            g = m.groups()
            res[cur][g[0]] = {"aotr": f(g[1]), "naive": f(g[2]), "adaptive_naive": f(g[3]),
                              "win_naive": int(g[4]), "win_adapt": int(g[6]), "total": int(g[5])}
    return res


def parse_macro_joint_nseq(block):
    m = re.search(r"^\s+neck\s+(\d+)\s", block, re.M)
    return int(m.group(1)) if m else None


def parse_report(text):
    R = {}
    # --- khối gộp ---
    m = re.search(r"^================ GỘP (\d+) sequence: (\d+) cặp", text, re.M)
    if not m:
        sys.exit("Không tìm thấy dòng '================ GỘP N sequence: M cặp' trong file.")
    R["nseq"], R["npairs"] = int(m.group(1)), int(m.group(2))
    pooled = text[m.start():]
    R["c1"] = parse_c1(section(pooled, r"^### C1 — gộp"))
    R["c2"] = parse_c2(section(pooled, r"^### C2 — gộp"))
    R["c3a"] = parse_c3a(section(pooled, r"^### C3a — gộp"))
    R["joints"] = parse_joints(section(pooled, r"^### C1-J — gộp"))
    R["macro"] = parse_macro(section(pooled, r"^### C1 MACRO"))
    R["joint_nseq"] = parse_macro_joint_nseq(section(pooled, r"^### C1-J MACRO"))

    # --- độ phủ theo sequence ---
    cov = OrderedDict()
    cov_block = section(text, r"^================ ĐỘ PHỦ", r"^(### |================ G)")
    for line in cov_block.splitlines():
        mm = re.match(r"^\s+(\S+)\s+(\d+)/\s*(\d+) cặp \((\d+)%\)\s*(.*)$", line)
        if mm:
            cov[mm.group(1)] = {"done": int(mm.group(2)), "total": int(mm.group(3)),
                                "note": mm.group(5).strip()}
    R["coverage"] = cov
    w = re.search(r"^\s+CẢNH BÁO: (.*)$", text, re.M)
    R["warning"] = w.group(1).strip() if w else None

    # --- số master theo sequence (từ khối C2 của từng sequence) ---
    masters = {}
    for mm in re.finditer(r"^### C2 — (\S+): (\d+) cặp có đặc trưng, (\d+) master", text, re.M):
        if mm.group(1) != "gộp":
            masters[mm.group(1)] = int(mm.group(3))
    R["masters"] = masters

    # --- sai số tuyệt đối theo sequence ---
    per = OrderedDict()
    abs_block = section(text, r"^### Theo sequence: sai số tuyệt đối", r"^(================ |### C)")
    for line in abs_block.splitlines():
        mm = re.match(rf"^\s+(\S+)\s+(\d+)?\s*\|\s*({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s*\|"
                      rf"\s*({NUM})\s+({NUM})\s+({NUM})\s+({NUM})\s*\|", line)
        if mm:
            g = mm.groups()
            per[g[0]] = {"PA": dict(zip(["mono"] + METHODS, map(f, g[2:6]))),
                         "MPJPE": dict(zip(["mono"] + METHODS, map(f, g[6:10])))}
    R["per_seq"] = per
    return R


# --------------------------------------------------------------------------------------
# Sinh nhận xét
# --------------------------------------------------------------------------------------
def is_sig(d):
    return d.get("sig") == "*"


def ci_text(d, nd=2):
    return f"CI {fmt_signed(d['lo'], nd)} đến {fmt_signed(d['hi'], nd)}"


def bullets_c1(R):
    c1 = R["c1"]
    pa, mp = c1["PA"], c1["MPJPE"]
    a = pa["rows"]["aotr"]
    dn, da = pa["delta"]["naive"], pa["delta"]["adaptive_naive"]
    pct = 100 * a["MG"] / pa["mono"]
    out = []
    s = (f"{NAME['aotr']} giảm {fmt(a['MG'])} mm (≈{pct:.0f}% so với mono), hơn naive "
         f"{fmt(dn['MG']['v'])} mm và hơn adaptive_naive {fmt(da['MG']['v'])} mm; ")
    if is_sig(dn["MG"]) and is_sig(da["MG"]):
        s += "CI95 đều không chứa 0."
    else:
        s += f"vs naive {ci_text(dn['MG'])}, vs adaptive_naive {ci_text(da['MG'])}."
    out.append(("PA:", s))

    w = {m: pa["rows"][m]["WG10"] for m in METHODS}
    if w["aotr"] > 0 and w["naive"] < 0 and w["adaptive_naive"] < 0:
        s = f"chỉ {NAME['aotr']} còn dương ({fmt_signed(w['aotr'])}); hai baseline làm tệ hơn mono."
    elif all(v > 0 for v in w.values()):
        s = (f"cả ba đều dương; {NAME['aotr']} {fmt_signed(w['aotr'])}, naive {fmt_signed(w['naive'])}, "
             f"adaptive_naive {fmt_signed(w['adaptive_naive'])}.")
    else:
        s = (f"{NAME['aotr']} {fmt_signed(w['aotr'])}, naive {fmt_signed(w['naive'])}, "
             f"adaptive_naive {fmt_signed(w['adaptive_naive'])}.")
    out.append(("Đuôi 10% xấu nhất (PA):", s))

    if pa["broken"]:
        bn = pa["broken"].get("naive", (0, 0))
        ba = pa["broken"].get("adaptive_naive", (0, 0))
        out.append(("Cặp chỉ một bên làm hỏng (PA):",
                    f"{NAME['aotr']} {bn[0]} cặp, naive {bn[1]} cặp; "
                    f"{NAME['aotr']} {ba[0]} cặp, adaptive_naive {ba[1]} cặp."))

    dmn = mp["delta"]["naive"]
    sig = [k for k in ["MG", "WG10", "HR1"] if is_sig(dmn[k])]
    nonsig = [k for k in ["MG", "WG10", "HR1"] if not is_sig(dmn[k])]
    lab = {"MG": "MG", "WG10": "WG10", "HR1": "HR@1"}
    s = ""
    if sig:
        names = [lab[k] for k in sig]
        joined = names[0] if len(names) == 1 else ", ".join(names[:-1]) + " và " + names[-1]
        s += f"so với naive, {joined} tốt hơn có ý nghĩa"
    if nonsig:
        s += ("; " if s else "so với naive, ") + "; ".join(
            f"{lab[k]} chưa có ý nghĩa ({ci_text(dmn[k], 1 if k == 'HR1' else 2)})" for k in nonsig)
    dma = mp["delta"]["adaptive_naive"]
    if all(is_sig(dma[k]) for k in ["MG", "WG10", "HR1"]):
        s += ". So với adaptive_naive, cả ba đều có ý nghĩa."
    out.append(("MPJPE:", s[0].upper() + s[1:] if s else ""))
    return out


def bullets_consist(R):
    mac = R["macro"]
    out = []
    if not mac["PA"]:
        return out
    t = mac["PA"]["MG"]["total"]
    out.append(("Theo từng sequence (macro):",
                f"MG của {NAME['aotr']} hơn naive ở {mac['PA']['MG']['win_naive']}/{t} và hơn adaptive_naive ở "
                f"{mac['PA']['MG']['win_adapt']}/{t} sequence trên PA; trên MPJPE là "
                f"{mac['MPJPE']['MG']['win_naive']}/{t} và {mac['MPJPE']['MG']['win_adapt']}/{t}."))
    out.append(("WG10:",
                f"PA thắng naive {mac['PA']['WG10']['win_naive']}/{t}, adaptive_naive {mac['PA']['WG10']['win_adapt']}/{t}; "
                f"MPJPE thắng naive {mac['MPJPE']['WG10']['win_naive']}/{t}, adaptive_naive {mac['MPJPE']['WG10']['win_adapt']}/{t}."))
    weak = []
    for met in ["PA", "MPJPE"]:
        for k in ["MG", "WG10", "HR1"]:
            r = mac[met][k]
            for base, key in [("naive", "win_naive"), ("adaptive_naive", "win_adapt")]:
                if r[key] < r["total"]:
                    weak.append((r[key], f"{k.replace('HR1', 'HR@1')} trên {met} hơn {base} ở {r[key]}/{r['total']}"))
    weak.sort()
    if weak:
        out.append(("Chỗ chưa chắc:", "; ".join(w for _, w in weak[:3]) + " sequence."))
    return out


def note_accel(R):
    ac = R["c1"].get("ACCEL")
    mb = R["c1"].get("MBLE")
    if not ac:
        return ""
    red = {m: 100 * ac["rows"][m]["MG"] / ac["mono"] for m in METHODS}
    neg = [NAME[m] for m in METHODS if ac["rows"][m]["WG10"] < 0]
    s = (f"Mono ACCEL {ac['mono']:.1f}: {NAME['aotr']} giảm {red['aotr']:.0f}%, naive {red['naive']:.0f}%, "
         f"adaptive_naive {red['adaptive_naive']:.0f}%.")
    if neg:
        s += f" WG10 âm ở: {', '.join(neg)}."
    if mb and all(abs(mb["rows"][m]["MG"]) < 1e-9 for m in METHODS):
        s += " MBLE bằng 0 cho cả ba, nên chỉ số này không phân biệt được phương pháp."
    return s


def bullets_c2(R):
    c2 = R["c2"]
    pa = c2["PA"]
    if not pa:
        return []
    out = []
    crit_name = {"jitter": "jitter slave thấp nhất", "disagree": "bất đồng mono", "conf2d": "conf 2D slave"}
    best = max(["jitter", "disagree", "conf2d"], key=lambda k: pa["aotr"][k]["pct"])
    jit = [pa[m]["jitter"]["pct"] for m in METHODS]
    bad = [pa[m]["jitter"]["bad"] for m in METHODS]
    tot = pa["aotr"]["jitter"]["tot"]
    out.append(("Jitter slave thấp nhất:",
                f"lấp {min(jit):.0f}–{max(jit):.0f}% khoảng cách tới oracle, hỏng {min(bad)}–{max(bad)}/{tot} master. "
                f"Spearman trong cùng master {fmt_signed(c2['spearman'].get('PA', float('nan')))}."))
    dis = pa["aotr"]["disagree"]
    dis_b = [pa[m]["disagree"]["pct"] for m in ["naive", "adaptive_naive"]]
    rng = (f"{fmt_signed(min(dis_b), 0)}%" if round(min(dis_b)) == round(max(dis_b))
           else f"{fmt_signed(min(dis_b), 0)} đến {fmt_signed(max(dis_b), 0)}%")
    out.append(("Bất đồng mono:",
                f"{NAME['aotr']} {fmt_signed(dis['pct'], 0)}% (hỏng {dis['bad']}/{dis['tot']} master), "
                f"baseline {rng}."))
    best_base = {m: max(pa[m][k]["v"] for k in ["jitter", "disagree", "conf2d"]) for m in ["naive", "adaptive_naive"]}
    r = pa["aotr"]["random"]
    if r > max(best_base.values()):
        s = (f"{NAME['aotr']} chọn slave ngẫu nhiên ({fmt_signed(r)}) vẫn hơn baseline dùng tiêu chí tốt nhất "
             f"({fmt_signed(best_base['naive'])}, {fmt_signed(best_base['adaptive_naive'])}).")
    else:
        s = (f"{NAME['aotr']} chọn ngẫu nhiên ({fmt_signed(r)}) chưa vượt baseline dùng tiêu chí tốt nhất "
             f"({fmt_signed(best_base['naive'])}, {fmt_signed(best_base['adaptive_naive'])}).")
    s += f" Tiêu chí tốt nhất cho {NAME['aotr']}: {crit_name[best]}."
    out.append(("Ngẫu nhiên vs tiêu chí:", s))
    return out


def bullets_jitter(R):
    J = R["c2"]["jitter"]
    if len(J) < 3:
        return []
    lo, hi = J[0], J[-1]
    out = []
    a_bad = [b["bad"]["aotr"] for b in J]
    ratio = lambda m: hi["bad"][m] / lo["bad"][m] if lo["bad"][m] > 0 else float("inf")
    rn, ra = ratio("naive"), ratio("adaptive_naive")
    rtxt = lambda r: "∞" if r == float("inf") else f"{r:.1f}"
    def change(m):
        a, b = lo["bad"][m], hi["bad"][m]
        verb = "tăng" if b > a else ("giảm" if b < a else "giữ nguyên")
        mult = f" ×{rtxt(ratio(m))}" if b > a else ""
        return f"{NAME[m]} {verb}{mult} ({fmt(a, 1)} → {fmt(b, 1)}%)"
    out.append((f"Từ {lo['bin']} sang {hi['bin']}:",
                f"tỉ lệ hỏng của {change('naive')}, {change('adaptive_naive')}. "
                f"{NAME['aotr']} nằm trong {fmt(min(a_bad), 1)}–{fmt(max(a_bad), 1)}%."))
    gaps = [b["gain"]["aotr"] - max(b["gain"]["naive"], b["gain"]["adaptive_naive"]) for b in J]
    gaps_all = [b["gain"]["aotr"] - min(b["gain"]["naive"], b["gain"]["adaptive_naive"]) for b in J]
    ga = [b["gain"]["aotr"] for b in J]
    trend = ("giảm dần" if all(x > y for x, y in zip(ga, ga[1:])) else
             "tăng dần" if all(x < y for x, y in zip(ga, ga[1:])) else "không đơn điệu")
    if min(gaps) > 0:
        tail = f"{NAME['aotr']} vẫn hơn baseline {fmt(min(gaps), 1)}–{fmt(max(gaps_all), 1)} mm ở mọi nhóm."
    else:
        lose = [b["bin"] for b, g in zip(J, gaps) if g <= 0]
        tail = f"{NAME['aotr']} không còn hơn baseline tốt nhất ở nhóm {', '.join(lose)}."
    out.append((f"Gain của {NAME['aotr']} {trend} theo r",
                f"({fmt_signed(lo['gain']['aotr'])} → {fmt_signed(hi['gain']['aotr'])} mm); {tail}"))
    if hi["bad"]["naive"] > lo["bad"]["naive"] and max(a_bad) < min(hi["bad"]["naive"], hi["bad"]["adaptive_naive"]):
        out.append(("Luật thực dụng:", f"ưu tiên slave có r < 0.8; khi buộc dùng slave nhiễu, {NAME['aotr']} an toàn hơn."))
    return out


JOINT_GROUPS = [("Vai", "shoulder"), ("Khuỷu tay", "elbow"), ("Cổ tay", "wrist"),
                ("Hông", "hip"), ("Gối", "knee"), ("Cổ chân", "ankle")]


def joint_avgs(R, met="PA"):
    J = R["joints"][met]
    rows = []
    for label, key in JOINT_GROUPS:
        L, Rr = J.get(f"left_{key}"), J.get(f"right_{key}")
        if not L or not Rr:
            continue
        rows.append({"label": label, "key": key,
                     "d_naive": (L["d_naive"] + Rr["d_naive"]) / 2,
                     "d_adapt": (L["d_adapt"] + Rr["d_adapt"]) / 2,
                     "gain": {m: (L["gain"][m] + Rr["gain"][m]) / 2 for m in METHODS},
                     "hr1": {m: (L["hr1"][m] + Rr["hr1"][m]) / 2 for m in METHODS},
                     "sig_lose": any(x["s_naive"] == "(-)" or x["s_adapt"] == "(-)" for x in (L, Rr))})
    return rows


def bullets_joints(R):
    rows = joint_avgs(R, "PA")
    if not rows:
        return []
    out = []
    best = sorted(rows, key=lambda r: -(r["d_naive"] + r["d_adapt"]))[:2]
    for r in best:
        out.append((f"{r['label']}:",
                    f"{NAME['aotr']} {fmt_signed(r['gain']['aotr'], 1)} mm, naive {fmt_signed(r['gain']['naive'], 1)}, "
                    f"adaptive_naive {fmt_signed(r['gain']['adaptive_naive'], 1)}; tỉ lệ hỏng {fmt(r['hr1']['aotr'], 1)}% so với "
                    f"{fmt(r['hr1']['naive'], 1)}% và {fmt(r['hr1']['adaptive_naive'], 1)}%."))
    lose = [r for r in rows if (r["d_naive"] < 0 or r["d_adapt"] < 0)]
    if lose:
        out.append(("Chỗ thua:", "; ".join(
            f"{r['label'].lower()} (Δ {fmt_signed(r['d_naive'], 1)} / {fmt_signed(r['d_adapt'], 1)} mm"
            f"{', có ý nghĩa' if r['sig_lose'] else ''})" for r in lose) + "."))
    n = next(iter(R["joints"]["PA"].values()))["n"]
    seqtxt = f"{R['joint_nseq']} sequence, " if R.get("joint_nseq") else ""
    out.append(("Lưu ý:", f"số theo khớp từ {seqtxt}n = {n} cặp."))
    return out


def ranking_text(R):
    c3 = R["c3a"]
    first = sum(1 for met in c3 for v in c3[met].values() if v.split(">")[0].strip() == "aotr")
    total = sum(len(c3[met]) for met in c3)
    s = f"{NAME['aotr']} đứng đầu ở {first}/{total} ô."
    for met in ["PA", "MPJPE"]:
        tab = c3.get(met, {})
        wins = {"naive": [], "adaptive_naive": []}
        for k, v in tab.items():
            base = [x.strip() for x in v.split(">") if x.strip() != "aotr"]
            if base and base[0] in wins:
                wins[base[0]].append(k)
        if wins["naive"] and wins["adaptive_naive"]:
            s += (f" Trên {met}, adaptive_naive đứng trên naive ở {', '.join(wins['adaptive_naive'])}, "
                  f"nhưng đứng dưới ở {', '.join(wins['naive'])}.")
            if ("MG" in wins["adaptive_naive"]) != ("WG10" in wins["adaptive_naive"]):
                s += " Vì MG và WG10 xếp khác nhau, không nên chỉ báo cáo MG."
    return s


# --------------------------------------------------------------------------------------
# Biểu đồ (matplotlib -> PNG trong bộ nhớ)
# --------------------------------------------------------------------------------------
def _style_axes(ax):
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#14213D")
    ax.tick_params(colors="#3A4558", labelsize=11, length=0)
    ax.grid(axis="y", color="#E6E9EF", linewidth=0.8)
    ax.set_axisbelow(True)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def chart_jitter(R):
    J = R["c2"]["jitter"]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    w = 0.26
    xs = range(len(J))
    for i, m in enumerate(METHODS):
        vals = [b["bad"][m] for b in J]
        bars = ax.bar([x + (i - 1) * w for x in xs], vals, w * 0.94, color=COLOR[m], label=NAME[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}%", ha="center", va="bottom",
                    fontsize=10, color="#14213D")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"{b['bin']}\n(n={b['n']})" for b in J])
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_title("Tỉ lệ cặp PA bị làm hỏng, theo r = jitter slave / jitter master",
                 loc="left", fontsize=12, color="#14213D", fontweight="bold")
    ax.legend(frameon=False, ncol=3, loc="upper left", fontsize=10)
    ax.set_ylim(0, max(max(b["bad"].values()) for b in J) * 1.3 + 0.5)
    _style_axes(ax)
    return _png(fig)


def chart_joints(R):
    rows = joint_avgs(R, "PA")
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    h = 0.38
    ys = list(range(len(rows)))[::-1]
    for off, key, lab, col in [(h / 2, "d_naive", f"{NAME['aotr']} − naive", COLOR["naive"]),
                               (-h / 2, "d_adapt", f"{NAME['aotr']} − adaptive_naive", COLOR["adaptive_naive"])]:
        vals = [r[key] for r in rows]
        bars = ax.barh([y + off for y in ys], vals, h * 0.92, color=col, label=lab)
        for b, v in zip(bars, vals):
            ax.text(v + (0.12 if v >= 0 else -0.12), b.get_y() + b.get_height() / 2, fmt_signed(v, 1),
                    va="center", ha="left" if v >= 0 else "right", fontsize=10, color="#14213D")
    ax.set_yticks(ys)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=11, color="#14213D")
    ax.axvline(0, color="#14213D", linewidth=1.2)
    ax.set_xlabel(f"Δ gain PA (mm), trung bình trái/phải · > 0: {NAME['aotr']} tốt hơn", color="#3A4558")
    ax.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    lo = min(min(r["d_naive"], r["d_adapt"]) for r in rows)
    hi = max(max(r["d_naive"], r["d_adapt"]) for r in rows)
    ax.set_xlim(min(lo, 0) - 1.2, hi + 1.5)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=0, colors="#3A4558")
    ax.grid(axis="x", color="#E6E9EF", linewidth=0.8)
    ax.set_axisbelow(True)
    return _png(fig)


def chart_per_seq(R):
    per = R["per_seq"]
    seqs = [s for s in per if s != "MACRO"]
    fig, ax = plt.subplots(figsize=(11.5, 4.2))
    w = 0.26
    for i, m in enumerate(METHODS):
        vals = [per[s]["PA"]["mono"] - per[s]["PA"][m] for s in seqs]
        bars = ax.bar([x + (i - 1) * w for x in range(len(seqs))], vals, w * 0.94, color=COLOR[m], label=NAME[m])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.1f}", ha="center", va="bottom",
                    fontsize=9, color="#14213D")
    ax.set_xticks(range(len(seqs)))
    ax.set_xticklabels([x.replace("_", "_\n", 1) for x in seqs], fontsize=10)
    ax.set_ylabel("Gain PA (mm) = mono − fused", color="#3A4558")
    top = max(per[s]["PA"]["mono"] - per[s]["PA"][m] for s in seqs for m in METHODS)
    ax.set_ylim(0, top * 1.15)
    ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=10)
    _style_axes(ax)
    return _png(fig)


# --------------------------------------------------------------------------------------
# Tiêu đề slide: chỉ khẳng định khi số liệu ủng hộ
# --------------------------------------------------------------------------------------
def title_c1(R):
    pa = R["c1"]["PA"]["delta"]
    ok = bool(pa) and all(is_sig(pa[b][k]) for b in pa for k in ["MG", "WG10"])
    return (f"C1 · {NAME['aotr']} tốt hơn ở cả trung bình lẫn phần đuôi" if ok
            else f"C1 · So sánh {NAME['aotr']} với hai baseline")


def title_c2(R):
    pa = R["c2"]["PA"]
    best_base = max(pa[m][k]["v"] for m in ["naive", "adaptive_naive"] for k in ["jitter", "disagree", "conf2d"])
    return (f"C2 · Chọn slave nào? {NAME['aotr']} ít phụ thuộc vào lựa chọn" if pa["aotr"]["random"] > best_base
            else "C2 · Chọn slave nào?")


def title_jitter(R):
    J = R["c2"]["jitter"]
    up = all(J[-1]["bad"][m] > J[0]["bad"][m] for m in ["naive", "adaptive_naive"])
    return ("Luật tỉ lệ jitter: slave càng nhiễu, baseline càng dễ hỏng" if up
            else "Luật tỉ lệ jitter: tỉ lệ hỏng theo r")


def title_rank(R):
    cells = [v for met in R["c3a"] for v in R["c3a"][met].values()]
    if cells and all(v.split(">")[0].strip() == "aotr" for v in cells):
        return f"{NAME['aotr']} vẫn là lựa chọn an toàn nhất (cho {R['npairs']} cặp)"
    return f"Thứ hạng theo từng chỉ số (cho {R['npairs']} cặp)"


# --------------------------------------------------------------------------------------
# Dựng slide
# --------------------------------------------------------------------------------------
class Deck:
    def __init__(self):
        self.prs = Presentation()
        self.prs.slide_width = Inches(13.333)
        self.prs.slide_height = Inches(7.5)
        self.blank = self.prs.slide_layouts[6]

    def new(self):
        s = self.prs.slides.add_slide(self.blank)
        bg = s.background.fill
        bg.solid()
        bg.fore_color.rgb = WHITE
        return s

    @staticmethod
    def _run(p, text, size, color=BODY, bold=False):
        r = p.add_run()
        r.text = text
        r.font.size = Pt(size)
        r.font.name = FONT
        r.font.bold = bold
        r.font.color.rgb = color
        return r

    def title(self, s, text, top=0.55):
        tb = s.shapes.add_textbox(Inches(0.8), Inches(top), Inches(11.7), Inches(0.8))
        tf = tb.text_frame
        tf.word_wrap = True
        self._run(tf.paragraphs[0], text, 28, INK, True)
        return tb

    def text(self, s, left, top, width, height, paragraphs, size=15, color=BODY):
        """paragraphs: list of str or (bold_lead, rest). Tất cả nằm trong MỘT ô chữ."""
        tb = s.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
        tf = tb.text_frame
        tf.word_wrap = True
        for i, item in enumerate(paragraphs):
            p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            p.space_after = Pt(9)
            if isinstance(item, tuple):
                self._run(p, "•  ", size, ACCENT, True)
                self._run(p, item[0] + " ", size, INK, True)
                self._run(p, item[1], size, color)
            else:
                self._run(p, item, size, color)
        return tb

    def table(self, s, data, left, top, width, col_w=None, size=13, bold_rows=(), group_rows=(),
              align_left_cols=(0,)):
        nr, nc = len(data), len(data[0])
        row_h = 0.42
        shp = s.shapes.add_table(nr, nc, Inches(left), Inches(top), Inches(width), Inches(row_h * nr))
        tbl = shp.table
        tbl.first_row = True
        if col_w:
            for i, w in enumerate(col_w):
                tbl.columns[i].width = Inches(w)
        for r in range(nr):
            tbl.rows[r].height = Inches(row_h)
            for c in range(nc):
                cell = tbl.cell(r, c)
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE
                cell.margin_left = cell.margin_right = Inches(0.08)
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                tf = cell.text_frame
                tf.word_wrap = True
                p = tf.paragraphs[0]
                p.alignment = PP_ALIGN.LEFT if c in align_left_cols else PP_ALIGN.RIGHT
                txt = str(data[r][c])
                if r == 0:
                    self._run(p, txt, size, INK, True)
                elif r in group_rows:
                    self._run(p, txt, size - 1, ACCENT, True)
                else:
                    self._run(p, txt, size, INK if r in bold_rows else BODY, r in bold_rows)
        # đường kẻ: viền dưới mảnh cho mỗi hàng
        self._rule_table(tbl)
        return shp

    @staticmethod
    def _rule_table(tbl):
        from pptx.oxml.ns import qn
        from lxml import etree
        for r, row in enumerate(tbl.rows):
            for cell in row.cells:
                tcPr = cell._tc.get_or_add_tcPr()
                for tag in ["a:lnL", "a:lnR", "a:lnT", "a:lnB"]:
                    for old in tcPr.findall(qn(tag)):
                        tcPr.remove(old)
                for tag, show, w, col in [("a:lnL", False, 0, None), ("a:lnR", False, 0, None),
                                          ("a:lnT", False, 0, None),
                                          ("a:lnB", True, 19050 if r == 0 else 9525,
                                           "14213D" if r == 0 else "DDE2EA")]:
                    ln = etree.SubElement(tcPr, qn(tag), w=str(w))
                    if show:
                        sf = etree.SubElement(ln, qn("a:solidFill"))
                        etree.SubElement(sf, qn("a:srgbClr"), val=col)
                    else:
                        etree.SubElement(ln, qn("a:noFill"))

    def picture(self, s, png, left, top, width=None, height=None):
        kw = {}
        if width:
            kw["width"] = Inches(width)
        if height:
            kw["height"] = Inches(height)
        return s.shapes.add_picture(png, Inches(left), Inches(top), **kw)

    def notes(self, s, text):
        s.notes_slide.notes_text_frame.text = text

    def save(self, path):
        self.prs.save(path)


def build(R, out_path):
    D = Deck()
    c1, c2 = R["c1"], R["c2"]

    # 1. Bìa
    s = D.new()
    tb = D.text(s, 0.8, 2.6, 11.7, 1.2, [f"Báo cáo kết quả gộp {R['nseq']} sequence"], 40, INK)
    tb.text_frame.paragraphs[0].runs[0].font.bold = True
    tb.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    tb2 = D.text(s, 0.8, 3.9, 11.7, 0.6,
                 [f"{NAME['aotr']} so với naive và adaptive_naive · {R['npairs']} cặp (master, slave)"], 20, BODY)
    tb2.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    note = "Gain = sai số mono − sai số sau fusion (mm), dương là tốt hơn mono. CI95 bootstrap theo cụm (person, master)."
    if R.get("warning"):
        note += "\n\nCẢNH BÁO từ báo cáo: " + R["warning"]
    D.notes(s, note)

    # 2. Bảng thống kê sequence
    if R["coverage"]:
        s = D.new()
        D.title(s, f"Dữ liệu: {len(R['coverage'])} sequence")
        rows = [["STT", "Sequence", "Số cặp đã xét / Tổng số cặp", "Tỷ lệ xử lý", "Số master được nhận diện"]]
        td = tt = tm = 0
        star = False
        for i, (seq, c) in enumerate(R["coverage"].items(), 1):
            pct = 100 * c["done"] / c["total"]
            ptxt = f"{pct:.0f}%"
            if round(pct) == 100 and c["done"] != c["total"]:
                ptxt, star = "100%*", True
            m = R["masters"].get(seq)
            rows.append([i, seq, f"{c['done']} / {c['total']}", ptxt, "?" if m is None else m])
            td += c["done"]; tt += c["total"]; tm += m or 0
        tot_pct = f"{100 * td / tt:.1f}%".replace(".", ",")
        any_missing = any(R["masters"].get(sq) is None for sq in R["coverage"])
        rows.append(["", "TỔNG", f"{td:,} / {tt:,}".replace(",", "."), tot_pct, "?" if any_missing else tm])
        D.table(s, rows, 0.8, 1.5, 11.7, [0.8, 3.2, 3.4, 1.9, 2.4], 14, bold_rows=(len(rows) - 1,),
                align_left_cols=(0, 1))
        foot = []
        if star:
            foot.append("* Làm tròn lên 100% nhưng còn thiếu cặp.")
        errs = [f"{seq}: {c['note']}" for seq, c in R["coverage"].items() if c["note"]]
        if errs:
            foot.append("Cặp thiếu do lỗi camera — " + "; ".join(errs) + ".")
        zero = [sq for sq in R["coverage"] if R["masters"].get(sq) == 0]
        if zero:
            foot.append(f"0 master = sequence không có đặc trưng, không dùng trong phân tích C2: {', '.join(zero)}.")
        if any(R["masters"].get(sq) is None for sq in R["coverage"]):
            foot.append("? = không tìm thấy khối C2 của sequence này trong file.")
        if foot:
            D.text(s, 0.8, 1.6 + 0.42 * len(rows) + 0.2, 11.7, 1.2, foot, 12, MUTED)

    # 3. C1
    s = D.new()
    D.title(s, title_c1(R))
    rows = [["Gain (mm)", "MG", "WG10", "HR@1"]]
    bold, groups = [], []
    for met in ["PA", "MPJPE"]:
        b = c1[met]
        groups.append(len(rows))
        rows.append([f"{'PA-MPJPE' if met == 'PA' else 'MPJPE'} · mono {b['mono']:.1f} mm", "", "", ""])
        for m in METHODS:
            r = b["rows"][m]
            if m == "aotr":
                bold.append(len(rows))
            rows.append([NAME[m], fmt_signed(r["MG"]), fmt_signed(r["WG10"]), f"{r['HR1']:.1f}%"])
    D.table(s, rows, 0.8, 1.55, 5.6, [2.9, 0.9, 0.9, 0.9], 13, bold_rows=bold, group_rows=groups)
    D.text(s, 6.8, 1.5, 5.8, 4.8, bullets_c1(R) +
           ["MG: gain trung bình · WG10: gain ở 10% cặp xấu nhất · HR@1: tỉ lệ cặp bị fusion làm tệ hơn mono quá 1 mm."],
           15)
    nt = []
    for met in ["PA", "MPJPE"]:
        for base in ["naive", "adaptive_naive"]:
            d = c1[met]["delta"].get(base)
            if d:
                nt.append(f"{met} vs {base}: " + ", ".join(
                    f"Δ{k} {fmt_signed(d[k]['v'])} [{fmt_signed(d[k]['lo'])}, {fmt_signed(d[k]['hi'])}]{d[k]['sig']}"
                    for k in ["MG", "WG10", "HR1"]))
    D.notes(s, "\n".join(nt))

    # 4. Độ ổn định + ACCEL
    s = D.new()
    D.title(s, "Kết quả có ổn định qua từng sequence không?")
    D.text(s, 0.8, 1.5, 5.9, 4.8, bullets_consist(R), 15)
    if "ACCEL" in c1:
        tb = D.text(s, 7.0, 1.45, 5.5, 0.5, ["Độ mượt (ACCEL) và chiều dài xương (MBLE)"], 16, INK)
        tb.text_frame.paragraphs[0].runs[0].font.bold = True
        rows = [["Gain ACCEL", "MG", "WG10"]] + [
            [NAME[m], fmt_signed(c1["ACCEL"]["rows"][m]["MG"]), fmt_signed(c1["ACCEL"]["rows"][m]["WG10"])]
            for m in METHODS]
        D.table(s, rows, 7.0, 2.05, 5.0, [2.4, 1.3, 1.3], 13)
        D.text(s, 7.0, 3.95, 5.5, 2.0, [note_accel(R)], 13, MUTED)

    # 5. Theo từng sequence (biểu đồ)
    if R["per_seq"]:
        s = D.new()
        D.title(s, "Gain PA theo từng sequence")
        D.picture(s, chart_per_seq(R), 0.8, 1.35, height=4.45)
        seqs = [x for x in R["per_seq"] if x != "MACRO"]
        best = sum(1 for x in seqs if min(METHODS, key=lambda m: R["per_seq"][x]["PA"][m]) == "aotr")
        margin = {x: min(R["per_seq"][x]["PA"]["naive"], R["per_seq"][x]["PA"]["adaptive_naive"])
                  - R["per_seq"][x]["PA"]["aotr"] for x in seqs}
        tight = min(margin, key=margin.get)
        mx = max(margin.values())
        widest = ", ".join(x for x in seqs if abs(margin[x] - mx) < 0.005)
        D.text(s, 0.8, 6.0, 11.7, 1.0, [
            (f"{NAME['aotr']} có sai số PA thấp nhất ở {best}/{len(seqs)} sequence." if best else
             f"{NAME['aotr']} không thấp nhất ở sequence nào.",
             f"Khoảng cách tới baseline tốt nhất nhỏ nhất ở {tight} ({fmt(margin[tight])} mm), "
             f"lớn nhất ở {widest} ({fmt(mx)} mm).")], 15)

    # 6. C2
    if c2["PA"]:
        s = D.new()
        D.title(s, title_c2(R))
        hdr = c2["header"] or {}
        rows = [[f"PA (mm), {hdr.get('masters', '?')} master", "ngẫu nhiên", "jitter slave thấp nhất",
                 "bất đồng mono", "conf 2D slave", "oracle"]]
        for m in METHODS:
            r = c2["PA"][m]
            rows.append([NAME[m], fmt_signed(r["random"]), fmt_signed(r["jitter"]["v"]),
                         fmt_signed(r["disagree"]["v"]), fmt_signed(r["conf2d"]["v"]), fmt_signed(r["oracle"])])
        D.table(s, rows, 0.8, 1.5, 11.7, [2.9, 1.6, 2.2, 1.8, 1.8, 1.4], 14, bold_rows=(1,))
        D.text(s, 0.8, 3.45, 11.7, 3.4, bullets_c2(R), 15)
        if hdr:
            D.notes(s, f"C2 dùng {hdr['nseq']} sequence có đặc trưng: {hdr['pairs']} cặp, {hdr['masters']} master. "
                       "Phần trăm = phần khoảng cách ngẫu nhiên → oracle được lấp.")

    # 7. Luật jitter
    if len(c2["jitter"]) >= 3:
        s = D.new()
        D.title(s, title_jitter(R))
        D.picture(s, chart_jitter(R), 0.6, 1.4, width=7.2)
        D.text(s, 8.1, 1.5, 4.6, 5.0, bullets_jitter(R), 15)
        D.notes(s, "Gain PA theo nhóm r: " + "; ".join(
            f"{b['bin']}: " + ", ".join(f"{NAME[m]} {fmt_signed(b['gain'][m])}" for m in METHODS)
            for b in c2["jitter"]))

    # 8. Theo khớp
    if R["joints"]["PA"]:
        s = D.new()
        D.title(s, "Theo khớp · chênh lệch gain PA giữa OATR và baseline".replace("OATR", NAME["aotr"]))
        D.picture(s, chart_joints(R), 0.6, 1.4, width=7.2)
        D.text(s, 8.1, 1.5, 4.6, 5.2, bullets_joints(R), 15)

    # 9. Thứ hạng
    if R["c3a"]:
        s = D.new()
        D.title(s, title_rank(R))
        rows = [["Thứ hạng (C3a)", "PA-MPJPE", "MPJPE"]]
        nm = lambda t: " > ".join(NAME.get(x.strip(), x.strip()) for x in t.split(">"))
        for k in ["MG", "WG10", "HR@1", "HBR"]:
            rows.append([k, nm(R["c3a"].get("PA", {}).get(k, "")), nm(R["c3a"].get("MPJPE", {}).get(k, ""))])
        D.table(s, rows, 0.8, 1.6, 11.7, [2.3, 4.7, 4.7], 15, align_left_cols=(0, 1, 2))
        D.text(s, 0.8, 4.0, 11.7, 1.5, [ranking_text(R)], 16)

    D.save(out_path)


def print_summary(R):
    pa = R["c1"]["PA"]
    print(f"Gộp {R['nseq']} sequence, {R['npairs']} cặp.")
    for k, v in bullets_c1(R):
        print(" -", k, v)
    if R.get("warning"):
        print("\nCẢNH BÁO:", R["warning"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("report", help="đường dẫn tới report_c123_all.txt")
    ap.add_argument("-o", "--out", default="bao_cao_ket_qua.pptx", help="file .pptx đầu ra")
    ap.add_argument("--name", default="OATR", help="tên hiển thị của phương pháp aotr")
    args = ap.parse_args()
    NAME["aotr"] = args.name

    with open(args.report, encoding="utf-8", errors="replace") as fh:
        text = fh.read()
    R = parse_report(text)
    missing = [k for k in ["PA", "MPJPE"] if k not in R["c1"]]
    if missing:
        sys.exit(f"Thiếu bảng C1 gộp cho: {missing}")
    build(R, args.out)
    print_summary(R)
    print(f"\nĐã ghi {args.out}")


if __name__ == "__main__":
    main()
