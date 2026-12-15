"""Bảng LaTeX độ nhạy theo λ (lambda_accel, lambda_ori_accel) của convex_l2 từ các thư mục <seq>_sens_ext.

Trên pod (chỉ đọc kết quả, không đụng lượt đang chạy; chỉ cần numpy):
  venv311/bin/python sens_table.py                        # -> sens_out/ và sens_out.zip (một tệp để tải về)
Máy khác chạy các sequence khác (thư mục kết quả có thể ở chỗ khác: --root, --suffix):
  python sens_table.py --seq '*' --out sens_may2          # mọi <seq>_sens_ext tìm thấy -> sens_may2.zip
Gộp các tệp zip thành một bảng (không cần server, không cần thư mục kết quả):
  python sens_table.py --from sens_out.zip sens_may2.zip --out sens_all
Một sequence có ở nhiều zip: lấy zip đứng trước. Các zip phải cùng cấu hình (config_sha, cờ depth), khác thì không ra bảng.
--ref <thư mục có <seq>_masked_ext0>: so PA từng cặp với lượt masked cũ, để biết máy kia có cùng dữ liệu và cùng
nhãn người không.

Trong zip: tab_sensitivity.tex (ô Δ, in đậm khi CI95 không chứa 0, cùng cột với bảng ablation của bài báo),
tab_sensitivity_ci.tex (cùng bảng, CI95 xếp dưới Δ), sensitivity.csv (số đầy đủ), sens_pairs.csv (sai số từng cặp, để
tính lại / phân tích thêm), sens_meta.json, check.txt (sequence nào đủ, thiếu, lấy mốc ở đâu).

Định nghĩa như report_all_methods.sensitivity_tables và hr_tau.py: Δ = sai số biến thể - sai số convex_l2 mặc định trên
cùng cặp (người, master, slave), chỉ cặp có đủ 5 điểm; CI95 bootstrap theo cụm (sequence, người, master); MPJPE bỏ master
ngoại lai (trung vị mono > 3 lần trung vị của sequence); WG10 = trung bình 10% cặp có lợi ích so với mono tệ nhất;
HR@10 = % cặp xấu hơn mono quá 10 mm.

Sequence chưa chạy xong bị bỏ ra (--allow-partial để vẫn lấy). <seq>_sens_ext của lượt cũ không có convex_l2 (pipeline
thấy "đã xong" nên không chạy lại): mốc lấy từ <seq>_convex_ext, với điều kiện cùng config_sha và cùng EXT."""
import argparse
import collections
import csv
import fnmatch
import glob
import io
import json
import os
import sys
import zipfile

import numpy as np

BASE = "convex_l2"
VARIANTS = [("convex_l2@lambda_accel=0.25", r"$\lambda = 0.25$"), ("convex_l2@lambda_accel=4", r"$\lambda = 4$"),
            ("convex_l2@lambda_ori_accel=1", r"$\lambda_o = 1$"), ("convex_l2@lambda_ori_accel=16", r"$\lambda_o = 16$")]
METHODS = [BASE] + [m for m, _ in VARIANTS]
METS = ("pa", "mpjpe", "accel")
MASKS = ("masked", "unmasked")
SEQS = ("001_mma5 002_sword3 003_mma5 003_sword3 004_mma5 004_sword3 005_mma5 005_sword3 006_sword3 009_ballroom2 "
        "009_sword2 010_ballroom2 010_sword2 011_mma5 013_mma5 016_mma4 033_grappling2 043_grappling2").split()
TEST39 = SEQS + ("001_sword3 002_hugging 002_mma5 007_ballroom2 008_ballroom2 009_mma5 016_mma5 025_grappling2 028_grappling2 "
                 "030_grappling2 031_grappling2 032_grappling2 034_grappling2 035_grappling2 036_grappling2 037_grappling2 "
                 "038_grappling2 039_grappling2 040_grappling2 041_grappling2 042_grappling2").split()
OUTLIER_FACTOR, HARM_MM = 3.0, 10.0
REF_MONO, REF_FUSED = 0.01, 0.5   # mm, PA từng cặp: mono phải trùng; convex_l2 cho lệch nhẹ (commit 03834143: tối đa 0.34)
PAIR_COLS = ["seq", "person", "master", "slave", "mask", "method"] + [x + s for x in METS for s in ("_mono", "")]


# ----------------------------------------------------------------------------- đọc
def num(x):
    return float(x) if x not in ("", None) else float("nan")


def read_dir(d):
    """-> ({(person, master, slave, mask, method): [pa_mono, pa, mpjpe_mono, ...]}, số cặp đã xử lý, run_meta)"""
    rows, units = {}, set()
    for f in sorted(glob.glob(os.path.join(d, "results_w*.csv"))):
        with open(f, encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if not r.get("status") or not r.get("slave"):
                    continue   # dòng đang ghi dở
                units.add((r["person"], r["master"], r["slave"]))
                if r["status"] == "ok" and r["method"] in METHODS:
                    rows.setdefault((r["person"], r["master"], r["slave"], r["mask"], r["method"]),
                                    [num(r[x + s]) for x in METS for s in ("_mono", "")])
    p = os.path.join(d, "run_meta.json")
    if not os.path.isfile(p):
        return rows, len(units), {}
    with open(p, encoding="utf-8") as fh:
        return rows, len(units), json.load(fh)


def expand(a):
    """--seq: tên sequence, hoặc mẫu như '*' / '*_grappling2' khớp với các thư mục <seq><suffix> đang có."""
    have = sorted(os.path.basename(d)[:-len(a.suffix)] for d in glob.glob(os.path.join(a.root, "*" + a.suffix)))
    out = []
    for p in a.seq or SEQS:
        out += fnmatch.filter(have, p) if "*" in p or "?" in p else [p]
    return list(dict.fromkeys(out))


def collect(a):
    """Đọc mọi sequence -> (pairs {(seq, person, master, slave, mask, method): [...]}, info {seq: {...}})"""
    pairs, info = {}, {}
    for s in expand(a):
        d = os.path.join(a.root, s + a.suffix)
        if not os.path.isdir(d):
            info[s] = {"used": False, "note": "chưa chạy (không có thư mục)"}
            continue
        rows, done, meta = read_dir(d)
        total = meta.get("units_total") or 0
        i = info[s] = {"used": False, "done": done, "total": total, "ext": meta.get("ext"), "base": "cùng lượt",
                       "commit": meta.get("commit"), "config_sha": meta.get("config_sha"),
                       "depth_flag": "nodepth" not in str(meta.get("config", "")) + d, "note": ""}
        if done < total and not a.allow_partial:
            i["note"] = f"chưa xong {done}/{total} cặp, bỏ ra"
            continue
        have = {k[4] for k in rows}
        if BASE not in have:
            d2 = os.path.join(a.root, s + a.base_suffix)
            rows2, _, meta2 = read_dir(d2) if os.path.isdir(d2) else ({}, 0, {})
            same = all(meta.get(k) == meta2.get(k) for k in ("config_sha", "ext"))
            if not same or BASE not in {k[4] for k in rows2}:
                i["note"] = f"thiếu mốc {BASE}" + ("" if same else f" ({s}{a.base_suffix} khác config_sha/EXT)")
                continue
            rows.update({k: v for k, v in rows2.items() if k[4] == BASE})
            i["base"] = s + a.base_suffix + ("" if meta.get("commit") == meta2.get("commit") else " (KHÁC COMMIT)")
            have.add(BASE)
        if set(METHODS) - have:
            i["note"] = "thiếu " + ", ".join(sorted(set(METHODS) - have))
            continue
        i["used"] = True
        pairs.update({(s,) + k: v for k, v in rows.items()})
    return pairs, info


# ----------------------------------------------------------------------------- tính
def matrix(pairs, mask, met):
    """(cụm [(seq, person, master)], mono (n,), F (n, 5)) trên các cặp có đủ 5 điểm, số hữu hạn."""
    j = 2 * METS.index(met)
    by = collections.OrderedDict()
    for (s, p, m, sl, mk, meth), v in pairs.items():
        if mk == mask:
            by.setdefault((s, p, m, sl), {})[meth] = v
    keys = [k for k, v in by.items() if len(v) == len(METHODS)
            and all(np.isfinite(v[m][j]) and np.isfinite(v[m][j + 1]) for m in METHODS)]
    mono = np.array([by[k][BASE][j] for k in keys], float)
    F = np.array([[by[k][m][j + 1] for m in METHODS] for k in keys], float).reshape(len(keys), len(METHODS))
    clus = [k[:3] for k in keys]
    if met == "mpjpe":   # master ngoại lai, như report_c123.mpjpe_outlier_masters
        per = collections.defaultdict(list)
        for c, x in zip(clus, mono):
            per[c].append(x)
        med, seqs = {c: np.median(x) for c, x in per.items()}, collections.defaultdict(list)
        for c, x in med.items():
            seqs[c[0]].append(x)
        ok = np.array([med[c] <= OUTLIER_FACTOR * np.median(seqs[c[0]]) for c in clus], bool)
        clus, mono, F = [c for c, o in zip(clus, ok) if o], mono[ok], F[ok]
    return clus, mono, F


def boot(clus, D, B):
    """Trung bình theo cột và CI95, bootstrap theo cụm (cùng thuật toán, cùng seed với report_c123.cluster_bootstrap)."""
    ids = {c: i for i, c in enumerate(collections.OrderedDict.fromkeys(clus))}
    ix = np.array([ids[c] for c in clus])
    S = np.zeros((len(ids), D.shape[1]))
    np.add.at(S, ix, D)
    n = np.bincount(ix, minlength=len(ids)).astype(float)
    rng = np.random.default_rng(0)
    draws = [rng.integers(0, len(ids), len(ids)) for _ in range(B)]
    bs = np.array([S[d].sum(0) / n[d].sum() for d in draws])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return D.mean(0), lo, hi


def compute(pairs, B):
    """-> {(mask, met): {"n", "abs" (5,), "d", "lo", "hi", "wg10", "hr10", "mono"}}"""
    out = {}
    for mask in MASKS:
        for met in METS:
            clus, mono, F = matrix(pairs, mask, met)
            if not len(clus):
                continue
            d, lo, hi = boot(clus, F - F[:, [0]], B)
            G = np.sort(mono[:, None] - F, axis=0)
            k = max(1, len(G) // 10)
            out[mask, met] = {"n": len(clus), "n_primary": len(set(clus)), "mono": float(mono.mean()), "abs": F.mean(0),
                              "d": d, "lo": lo, "hi": hi, "wg10": G[:k].mean(0), "hr10": 100 * (G < -HARM_MM).mean(0)}
    return out


# ----------------------------------------------------------------------------- ghi
def sgn(x, nd=2, plus=True):
    t = f"{abs(x):.{nd}f}"
    if float(t) == 0:
        return "0"
    return (("+" if plus else "") if x > 0 else "$-$") + t


def delta(r, i, ci):
    v, sig = sgn(r["d"][i]), r["lo"][i] > 1e-6 or r["hi"][i] < -1e-6
    v = rf"\textbf{{{v}}}" if sig and v != "0" else v
    if not ci:
        return v
    return (rf"\begin{{tabular}}[c]{{@{{}}c@{{}}}}{v}\\ \ci{{{sgn(r['lo'][i], plus=False)}; "
            rf"{sgn(r['hi'][i], plus=False)}}}\end{{tabular}}")


def tex(res, info, ci):
    pa, mp, ac, um = (res.get(k) for k in (("masked", "pa"), ("masked", "mpjpe"), ("masked", "accel"),
                                           ("unmasked", "mpjpe")))
    used = [s for s, i in info.items() if i["used"]]
    L = [f"% sens_table.py: {len(used)} sequence: {' '.join(used)}"]
    if any(info[s]["depth_flag"] for s in used):
        L.append("% CHÚ Ý: lượt chạy CÓ cờ depth (depth_outlier_weight=0.05), khác AlignFuse trong bài (không cờ).")
    L += [r"\providecommand{\ci}[1]{{\scriptsize[#1]}}", r"\providecommand{\method}{AlignFuse}",
          r"\begin{table}[ht]", r"\centering", r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
          rf"\caption{{Sensitivity to the two smoothness weights (default $\lambda$=1, $\lambda_o$=4; one weight changed at "
          rf"a time, by a factor of 4) on {len(used)} test sequences ({pa['n']:,} pairs; MPJPE {mp['n']:,}). $\Delta$ = "
          r"variant error minus default error on the same pairs (mm; Accel in mm/frame$^2$); bold: 95\% CI excludes "
          r"zero. WG10 (mm) and HR@10 (\%) of MPJPE are computed relative to mono.}",
          r"\label{tab:sens}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l ccc cc c}", r"\toprule",
          r"& \multicolumn{3}{c}{vs.\ default (masked)} & \multicolumn{2}{c}{MPJPE (masked)} & Unmasked \\",
          r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-7}",
          r"Setting & PA & MPJPE & Accel & WG10 & HR@10 & MPJPE \\", r"\midrule"]
    row = lambda i: f"{sgn(mp['wg10'][i], plus=False)} & {mp['hr10'][i]:.1f}"
    L += [rf"\method{{}} default (absolute values) & {pa['abs'][0]:.1f} & {mp['abs'][0]:.1f} & {ac['abs'][0]:.1f} & "
          rf"{row(0)} & {um['abs'][0]:.1f} \\" if um else
          rf"\method{{}} default (absolute values) & {pa['abs'][0]:.1f} & {mp['abs'][0]:.1f} & {ac['abs'][0]:.1f} & "
          rf"{row(0)} & -- \\", r"\midrule"]
    for i, (_, name) in enumerate(VARIANTS, 1):
        L.append(f"{name} & {delta(pa, i, ci)} & {delta(mp, i, ci)} & {delta(ac, i, ci)} & {row(i)} & "
                 f"{delta(um, i, ci) if um else '--'} \\\\")
        if ci and i < len(VARIANTS):
            L.append(r"\addlinespace")
    return "\n".join(L + [r"\bottomrule", r"\end{tabular}%", "}", r"\end{table}", ""])


def problems(info):
    """Lý do các sequence không gộp chung được ([] = gộp được)."""
    used, out = {s: i for s, i in info.items() if i["used"]}, []
    for key, name in (("depth_flag", "cờ depth"), ("config_sha", "configs/pipeline.yml (config_sha)")):
        by = collections.defaultdict(list)
        for s, i in used.items():
            by[i.get(key)].append(s)
        if len(by) > 1:
            out.append(f"khác {name}: " + " | ".join(f"{k}: {', '.join(v)}" for k, v in by.items()))
    return out


def compare_ref(pairs, info, ref, suffix):
    """So PA từng cặp (masked) với <ref>/<seq><suffix>: mono (cùng dữ liệu, cùng nhãn người ở camera chính) và convex_l2
    mặc định (cả camera phụ; chỉ khi có cờ depth như lượt đối chiếu). PA vì không phụ thuộc EXT."""
    L = [f"So PA từng cặp với {ref}:"]
    for s in dict.fromkeys(k[0] for k in pairs):
        old = {k[:3]: v for k, v in read_dir(os.path.join(ref, s + suffix))[0].items() if k[3:] == ("masked", BASE)}
        new = {k[1:4]: v for k, v in pairs.items() if k[0] == s and k[4:] == ("masked", BASE)}
        both = [k for k in new if k in old]
        tol = [(0, REF_MONO, "mono")] + ([(1, REF_FUSED, "convex_l2")] if info[s]["depth_flag"] else [])
        bad = [(len(x), name, x[0]) for j, t, name in tol
               for x in [[k for k in both if abs(new[k][j] - old[k][j]) > t]] if x]
        L.append(f"  {s:16s} " + ("không có trong lượt đối chiếu" if not both else f"{len(both)} cặp chung, " + (
            "khớp" if not bad else "LỆCH, khác dữ liệu hoặc khác nhãn người: " + "; ".join(
                f"{n} cặp ở {name} (vd {' '.join(k)})" for n, name, k in bad))))
    return L


def check(info, res):
    L = [f"{'sequence':16s} {'cặp xong':>10s} {'EXT':>4s} {'cờ depth':>8s}  kết luận"]
    for s, i in info.items():
        prog = f"{i['done']}/{i['total']}" if "done" in i else "-"
        ext = {True: "1", False: "0"}.get(i.get("ext"), "-")
        flag = {True: "có", False: "không"}.get(i.get("depth_flag"), "-")
        why = ("dùng" + ("" if i["base"] == "cùng lượt" else f"; mốc lấy từ {i['base']}")) if i["used"] else "BỎ: " + i["note"]
        why += f"  [{i['src']}]" if i.get("src") else ""
        L.append(f"{s:16s} {prog:>10s} {ext:>4s} {flag:>8s}  {why}")
    used = [i for i in info.values() if i["used"]]
    L.append(f"\nDùng {len(used)}/{len(info)} sequence.")
    if len(used) < len(info):
        L.append("BẢNG CHƯA ĐỦ SEQUENCE: chạy lại script này sau khi các sequence bị bỏ ở trên xong.")
    miss = [s for s in TEST39 if not info.get(s, {}).get("used")]
    if used and miss:
        L.append(f"So với 39 sequence test còn thiếu {len(miss)}: {' '.join(miss)}")
    L += [f"LỖI, không ra bảng: {p}" for p in problems(info)]
    if {i["depth_flag"] for i in used} == {True}:
        L.append("CHÚ Ý: lượt chạy có cờ depth (không có --disable-depth-flag), khác AlignFuse trong bài báo.")
    for (mask, met), r in res.items():
        L.append(f"{mask:8s} {met:5s}: {r['n']} cặp, {r['n_primary']} master, mono {r['mono']:.2f}, mặc định {r['abs'][0]:.2f}; Δ "
                 + "; ".join(f"{m.split('@')[1]} {r['d'][k]:+.2f} [{r['lo'][k]:+.2f}, {r['hi'][k]:+.2f}]"
                             for k, m in enumerate(METHODS) if k))
    return "\n".join(L) + "\n"


def write_all(out, pairs, info, res, extra=()):
    os.makedirs(out, exist_ok=True)
    for n in ("sensitivity.csv", "tab_sensitivity.tex", "tab_sensitivity_ci.tex"):   # không để lại bảng của lần trước
        if os.path.isfile(os.path.join(out, n)):
            os.remove(os.path.join(out, n))

    def put(name, text):
        with open(os.path.join(out, name), "w", encoding="utf-8", newline="") as f:
            f.write(text)

    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(PAIR_COLS)
    w.writerows(list(k) + ["" if x != x else f"{x:.6g}" for x in v] for k, v in pairs.items())
    put("sens_pairs.csv", buf.getvalue())
    put("sens_meta.json", json.dumps(info, ensure_ascii=False, indent=1))
    put("check.txt", check(info, res) + "".join(x + "\n" for x in extra))
    names = ["sens_pairs.csv", "sens_meta.json", "check.txt"]
    if {("masked", m) for m in METS} <= set(res):
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow("mask metric method pairs mono error delta ci_lo ci_hi WG10 HR@10".split())
        for (mask, met), r in res.items():
            for k, m in enumerate(METHODS):
                w.writerow([mask, met, m, r["n"]] + [f"{x:.4f}" for x in (
                    r["mono"], r["abs"][k], r["d"][k], r["lo"][k], r["hi"][k], r["wg10"][k], r["hr10"][k])])
        put("sensitivity.csv", buf.getvalue())
        put("tab_sensitivity.tex", tex(res, info, False))
        put("tab_sensitivity_ci.tex", tex(res, info, True))
        names += ["sensitivity.csv", "tab_sensitivity.tex", "tab_sensitivity_ci.tex"]
    z = out.rstrip("/") + ".zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for n in names:
            f.write(os.path.join(out, n), n)
    return z


def load_zip(p):
    with zipfile.ZipFile(p) as z:
        info = json.loads(z.read("sens_meta.json").decode("utf-8"))
        r = csv.reader(io.StringIO(z.read("sens_pairs.csv").decode("utf-8")))
        next(r)
        return {tuple(x[:6]): [num(v) for v in x[6:]] for x in r}, info


def merge_zips(paths, only=None):
    """Gộp nhiều zip: mỗi sequence lấy ở zip đầu tiên dùng được nó."""
    pairs, info = {}, {}
    for p in paths:
        pp, ii = load_zip(p)
        for s, i in ii.items():
            if only and not any(fnmatch.fnmatch(s, o) for o in only):
                continue
            i.setdefault("src", os.path.basename(p))
            if s in info and (info[s]["used"] or not i["used"]):
                if info[s]["used"] and i["used"]:
                    info[s]["src"] += f", có cả ở {i['src']}"
                continue
            info[s] = i
            pairs.update({k: v for k, v in pp.items() if k[0] == s})
    return pairs, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seq", nargs="+", help="tên hoặc mẫu ('*' = mọi thư mục tìm thấy); mặc định: 18 sequence của lượt "
                    "độ nhạy trên RunPod, với --from: mọi sequence trong zip")
    ap.add_argument("--root", default="output_gvhmr/method_comparison")
    ap.add_argument("--suffix", default="_sens_ext", help="thư mục độ nhạy = <root>/<seq><suffix>")
    ap.add_argument("--base-suffix", default="_convex_ext", help=f"nơi lấy mốc {BASE} khi thư mục độ nhạy không có")
    ap.add_argument("--allow-partial", action="store_true", help="lấy cả sequence chưa chạy xong")
    ap.add_argument("--from", dest="src", nargs="+", metavar="ZIP", help="gộp / tính lại từ các zip do script này tạo, "
                    "không đọc --root")
    ap.add_argument("--ref", metavar="DIR", help="so PA từng cặp với lượt cũ <DIR>/<seq><ref-suffix>")
    ap.add_argument("--ref-suffix", default="_masked_ext0")
    ap.add_argument("--out", default="sens_out")
    ap.add_argument("--B", type=int, default=2000, help="số lần bootstrap")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):   # cửa sổ lệnh Windows không in được tiếng Việt
        sys.stdout.reconfigure(errors="replace")
    pairs, info = merge_zips(a.src, a.seq) if a.src else collect(a)
    bad = problems(info)
    res = {} if bad else compute(pairs, a.B)
    extra = compare_ref(pairs, info, a.ref, a.ref_suffix) if a.ref else []
    z = write_all(a.out, pairs, info, res, extra)
    print(check(info, res) + "".join(x + "\n" for x in extra))
    if bad:
        sys.exit("Không ra bảng vì các sequence khác cấu hình (xem dòng LỖI).")
    if not any(i["used"] for i in info.values()):
        sys.exit("Không có sequence nào dùng được: chưa có bảng.")
    print(f"Bảng: {a.out}/tab_sensitivity.tex\nTệp cần tải về: {os.path.abspath(z)} ({os.path.getsize(z) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
