#!/usr/bin/env python3
"""Biểu đồ minh hoạ C1, C2, C3 và tự chọn biểu đồ thể hiện rõ nhất từng đóng góp.

Dùng đúng định nghĩa của report_c123.py (import trực tiếp): gain = mono − fused (> 0 là tốt hơn mono),
MG / WG10 / HR@1, CI95 bootstrap theo cụm (person, master), luật chọn slave c2_rules, loại master ngoại lai
khỏi MPJPE. Mọi hình dùng hàng masked; riêng hình C3 masked/unmasked dùng cả hai.

  C1  phương pháp chính (--main, mặc định convex_l2) tốt hơn và an toàn hơn naive / adaptive_naive:
        c1_gain_quantiles   đường phân vị gain theo cặp (cả phân bố, nhất là đuôi trái = cặp bị hại)
        c1_forest           ΔMG (chính − baseline) theo từng sequence + gộp, CI95
        c1_pair_heatmaps    gain PA theo cặp camera (master × slave), mỗi sequence × mỗi phương pháp
        c1_joints           Δ gain PA theo khớp (gộp), CI95
  C2  chọn slave trước khi dung hợp, không cần GT:
        c2_jitter_ratio     tỉ lệ cặp PA hỏng và gain theo vùng r = jitter_slave / jitter_master
        c2_rules            Δ (luật − chọn ngẫu nhiên) cho từng luật, CI95 theo master
  C3  giao thức đánh giá:
        c3_rank_flip        thứ hạng 3 phương pháp theo MG, WG10, HR@1 (đổi thứ hạng = MG che rủi ro)
        c3_mask_dumbbell    HR@1 khi chấm có / không có identity mask

Mỗi hình: <out>/<tên>.png + .svg (vector, cho bài báo) + .csv (bảng số liệu của chính hình đó).
Mỗi hình được chấm một điểm bằng chứng (0..1) từ chính số liệu nó vẽ; <out>/best/ chứa 2 hình điểm cao nhất
của mỗi đóng góp, <out>/selection.md ghi điểm và lý do. Hình, nhãn trong hình bằng tiếng Anh.

Chạy trên pod (tự dò thư mục kết quả, bỏ thư mục *_smoke*):
  venv311/bin/python output/method_comparison/analysis/scripts/c123_best_figs.py --gvhmr --main convex_l2
Chỉ định tay:
  ... c123_best_figs.py --main convex_l2 --seq 013_grappling2 output_gvhmr/method_comparison/013_grappling2_convex_ext \
      --feats 013_grappling2 output_gvhmr/method_comparison/analysis/prefusion_features_013_grappling2.csv \
      --out output_gvhmr/method_comparison/analysis/c123_best_figs
Sequence chưa chạy đủ (đơn vị < units_total) vẫn được vẽ, nhãn ghi "partial n/N".
"""
import argparse
import collections
import csv
import glob
import json
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import report_c123 as rc  # noqa: E402

# ----------------------------------------------------------------------------- giao diện
# Bảng màu tham chiếu (dataviz, nền sáng). 3 slot đầu đạt mọi cặp (CVD ΔE ≥ 9.2, mắt thường ≥ 24),
# nên dùng được cho scatter / small multiples. Slot 3 (aqua) < 3:1 trên nền: luôn có legend + nhãn + CSV.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, WASH = "#e1e0d9", "#c3c2b7", "#f0efec"
SLOT = ("#2a78d6", "#eb6834", "#1baf7a")          # pp chính, naive, adaptive_naive (cố định theo thực thể)
# Phân kỳ đỏ (hại) ↔ xám (0) ↔ lam (lợi); hai nhánh cùng số bước.
DIVERGING = LinearSegmentedColormap.from_list(
    "harm_gain", ["#a8302f", "#e34948", "#f4b8b6", WASH, "#9ec5f4", "#3987e5", "#184f95"])
NAME = {"naive": "naive", "adaptive_naive": "adaptive naive"}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
    "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.labelcolor": INK2,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "legend.frameon": False, "legend.fontsize": 8, "lines.linewidth": 2,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round", "svg.fonttype": "none",
})


def color(m):
    return SLOT[rc.METHODS.index(m)]


def label(m):
    return NAME.get(m, m)


def dot(ax, x, y, c, **kw):
    """Điểm ≥ 8px với vòng 2px màu nền (đọc được khi chồng lên đường/điểm khác)."""
    ax.plot(x, y, "o", ms=7, mfc=c, mec=SURFACE, mew=1.6, zorder=4, **kw)


def zero_line(ax, axis="y"):
    (ax.axhline if axis == "y" else ax.axvline)(0, color=AXIS, lw=1, zorder=1)


def top_legend(fig, ax, ncol=3):
    """Legend một hàng phía trên mọi ô (không đè dữ liệu)."""
    h, l_ = ax.get_legend_handles_labels()
    fig.legend(h, l_, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=ncol, handletextpad=0.4,
               columnspacing=1.6, borderaxespad=0.2)


def note(fig, text, inch=0.5):
    """Chú thích nhỏ dưới hình, cách mép dưới `inch` inch (dưới nhãn trục, không đè)."""
    fig.text(0, -inch / fig.get_size_inches()[1], text, fontsize=7, color=MUTED, ha="left", va="top")


def save(fig, out, name, rows, header):
    os.makedirs(out, exist_ok=True)
    fig.savefig(f"{out}/{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(f"{out}/{name}.svg", bbox_inches="tight")
    plt.close(fig)
    with open(f"{out}/{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    return f"{out}/{name}.png"


# ----------------------------------------------------------------------------- dữ liệu
def count_units(d):
    seen = set()
    for f in glob.glob(f"{d}/results_w*.csv"):
        for r in csv.DictReader(open(f)):
            seen.add((r["person"], r["master"], r["slave"]))
    return len(seen)


def load(seqs, feats):
    """{seq: {M, U, F, excl, label}} + gộp (khoá (seq/person, master, slave), cụm = (seq/person, master))."""
    S = {}
    for name, d in sorted(seqs.items()):
        M = rc.load_dir(d, "masked", quiet=True)[0]
        if not M:
            print(f"BỎ QUA {name}: không có cặp nào đủ {'/'.join(rc.METHODS)}")
            continue
        U = rc.load_dir(d, "unmasked", quiet=True)[0]
        total = int(json.load(open(f"{d}/run_meta.json")).get("units_total") or 0)
        n = count_units(d)
        F = rc.load_feats(feats[name]) if name in feats and os.path.isfile(feats[name]) else None
        S[name] = {"M": M, "U": U, "F": F, "excl": rc.mpjpe_outlier_masters(M)[0],
                   "label": name if not total or n >= total else f"{name} (partial {n}/{total})"}
    pk = lambda n, k: (f"{n}/{k[0]}", k[1], k[2])
    P = {"M": {pk(n, k): v for n in S for k, v in S[n]["M"].items()},
         "U": {pk(n, k): v for n in S for k, v in S[n]["U"].items()},
         "F": {pk(n, k): v for n in S if S[n]["F"] for k, v in S[n]["F"].items()},
         "excl": {(f"{n}/{c[0]}", c[1]) for n in S for c in S[n]["excl"]}}
    return S, P


def keys_for(data, excl, met):
    return [k for k in data if not (met == "mpjpe" and k[:2] in excl)]


def gains(data, keys, m, met):
    return np.array([data[k][m][met] for k in keys], float)


def boot_diff(data, keys, a, b, met, crit="MG", B=1000):
    """crit(a) − crit(b) trên cùng các cặp, CI95 bootstrap theo cụm (person, master)."""
    by = collections.defaultdict(list)
    for k in keys:
        by[k[:2]].append([data[k][a][met], data[k][b][met]])
    fn = lambda rows: [rc.metrics(rows[:, 0])[crit] - rc.metrics(rows[:, 1])[crit]]
    o, lo, hi = rc.cluster_bootstrap([np.array(v) for v in by.values()], fn, B=B)
    return float(o[0]), float(lo[0]), float(hi[0])


MET_TITLE = {"pa": "PA-MPJPE", "mpjpe": "MPJPE"}


# ----------------------------------------------------------------------------- C1
def c1_gain_quantiles(S, P, out):
    """Gain theo cặp, sắp tăng dần: trục x = phần trăm cặp. Vùng 10% bên trái = WG10 (các cặp tệ nhất)."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    rows, wins = [], 0
    for ax, met in zip(axes, ("pa", "mpjpe")):
        keys = keys_for(P["M"], P["excl"], met)
        allg = np.concatenate([gains(P["M"], keys, m, met) for m in rc.METHODS])
        lo, hi = np.percentile(allg, 0) - 1, np.percentile(allg, 97)
        ax.axvspan(0, 10, color=WASH, zorder=0)
        ax.text(10.8, hi - 0.03 * (hi - lo), "◀ worst 10% of pairs (WG10)", ha="left", va="top",
                fontsize=7, color=MUTED)
        zero_line(ax)
        for m in rc.METHODS:
            g = np.sort(gains(P["M"], keys, m, met))
            x = 100 * (np.arange(len(g)) + 0.5) / len(g)
            st = rc.metrics(g)
            ax.plot(x, g, color=color(m), zorder=3,
                    label=f"{label(m)}   MG {st['MG']:+.1f}  WG10 {st['WG10']:+.1f}  HR@1 {st['HR1']:.1f}%")
            rows.append([met, m, len(g), f"{st['MG']:.3f}", f"{st['WG10']:.3f}", f"{st['HR1']:.2f}",
                         *[f"{np.percentile(g, q):.3f}" for q in (1, 5, 10, 25, 50, 75, 90)]])
        for b in rc.BASES:
            o, l_, h_ = boot_diff(P["M"], keys, rc.MAIN, b, met, "WG10")
            wins += l_ > 0
        ax.set_ylim(lo, hi)
        ax.set_xlim(0, 100)
        ax.set_title(f"{MET_TITLE[met]} gain per camera pair ({len(keys)} pairs)")
        ax.set_xlabel("pairs, sorted by gain (%)")
        ax.set_ylabel("gain = mono − fused (mm), > 0 better")
        # góc dưới phải trống: sau 10–15% cặp đầu, mọi đường đều đã > 0
        ax.legend(loc="lower right", fontsize=7.5, handlelength=1.4)
    note(fig, "All sequences pooled, identity-masked frames. Legend: mean gain (MG), mean of the worst 10% "
         "(WG10), % pairs worse than mono by > 1 mm (HR@1). y-axis capped at the 97th percentile (full quantiles "
         "in the CSV).", inch=0.55)
    path = save(fig, out, "c1_gain_quantiles", rows,
                ["metric", "method", "n", "MG", "WG10", "HR1_pct", "p1", "p5", "p10", "p25", "p50", "p75", "p90"])
    return path, wins / 4, f"{rc.MAIN} có WG10 cao hơn có ý nghĩa ở {wins}/4 so sánh (PA, MPJPE × 2 baseline)"


def c1_forest(S, P, out):
    """ΔMG = MG(chính) − MG(baseline) theo sequence và gộp; mỗi baseline một màu, CI95 theo cụm."""
    names = list(S) + ["__pooled__"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * len(names) + 1.6), sharey=True)
    rows, sig, tot = [], 0, 0
    for ax, met in zip(axes, ("pa", "mpjpe")):
        zero_line(ax, "x")
        for i, n in enumerate(names):
            data, excl = (P["M"], P["excl"]) if n == "__pooled__" else (S[n]["M"], S[n]["excl"])
            keys = keys_for(data, excl, met)
            for j, b in enumerate(rc.BASES):
                o, lo, hi = boot_diff(data, keys, rc.MAIN, b, met)
                y = i + (j - 0.5) * 0.28
                ax.plot([lo, hi], [y, y], color=color(b), lw=2, zorder=3)
                dot(ax, o, y, color(b), label=f"vs {label(b)}" if i == 0 else None)
                rows.append([met, n.strip("_"), b, len(keys), f"{o:.3f}", f"{lo:.3f}", f"{hi:.3f}"])
                tot += 1
                sig += lo > 0
        ax.set_title(f"{MET_TITLE[met]}: ΔMG ({rc.MAIN} − baseline)")
        ax.set_xlabel("mm, > 0: main method gains more over mono")
        ax.grid(axis="y", visible=False)
        ax.axhline(len(names) - 1.5, color=GRID, lw=1, zorder=1)   # tách dòng gộp khỏi các sequence
    axes[0].set_yticks(range(len(names)))
    axes[0].set_yticklabels([S[n]["label"] if n in S else f"pooled ({len(P['M'])} pairs)" for n in names])
    axes[0].invert_yaxis()
    top_legend(fig, axes[0])
    note(fig, "Dots: mean difference in gain; bars: 95% CI, bootstrap over (person, master) clusters. "
         "Identity-masked frames.", inch=0.5)
    path = save(fig, out, "c1_forest", rows, ["metric", "sequence", "baseline", "pairs", "dMG", "ci_lo", "ci_hi"])
    return path, sig / tot, f"ΔMG > 0 có ý nghĩa ở {sig}/{tot} ô (sequence/gộp × baseline × PA/MPJPE)"


def c1_pair_heatmaps(S, P, out, met="pa"):
    """Gain theo cặp camera (hàng = master, cột = slave), trung bình 2 người; đỏ = cặp bị hại."""
    seqs = list(S)
    fig, axes = plt.subplots(len(seqs), 3, figsize=(10.2, 3.25 * len(seqs)), squeeze=False)
    allv = [v[m][met] for n in seqs for v in S[n]["M"].values() for m in rc.METHODS]
    lim = float(np.percentile(np.abs(allv), 98))
    norm = TwoSlopeNorm(vcenter=0, vmin=-lim, vmax=lim)
    rows, harm = [], {m: [] for m in rc.METHODS}
    for i, n in enumerate(seqs):
        M = S[n]["M"]
        cams = sorted({k[1] for k in M} | {k[2] for k in M})
        idx = {c: j for j, c in enumerate(cams)}
        for jx, m in enumerate(rc.METHODS):
            acc = collections.defaultdict(list)
            for k, v in M.items():
                acc[(k[1], k[2])].append(v[m][met])
                harm[m].append(v[m][met] < -rc.TAU)
            Z = np.full((len(cams), len(cams)), np.nan)
            for (a, b), vals in acc.items():
                Z[idx[a], idx[b]] = np.mean(vals)
                rows.append([n, m, a, b, len(vals), f"{np.mean(vals):.3f}"])
            ax = axes[i, jx]
            ax.grid(False)
            ax.set_facecolor(SURFACE)
            im = ax.imshow(np.ma.masked_invalid(Z), cmap=DIVERGING, norm=norm, interpolation="nearest")
            ticks = list(range(0, len(cams), 3))
            ax.set_xticks(ticks)
            ax.set_xticklabels([cams[t].replace("cam", "") for t in ticks], fontsize=6.5)
            ax.set_yticks(ticks)
            ax.set_yticklabels([cams[t].replace("cam", "") for t in ticks], fontsize=6.5)
            for s in ax.spines.values():
                s.set_visible(False)
            h = 100 * np.mean([M[k][m][met] < -rc.TAU for k in M])
            ax.set_title(f"{label(m)} — harmed {h:.1f}%", fontsize=8.5)
            if jx == 0:
                ax.set_ylabel(f"{S[n]['label']}\nmaster camera", fontsize=8)
            if i == len(seqs) - 1:
                ax.set_xlabel("slave camera", fontsize=8)
    cb = fig.colorbar(im, ax=axes, shrink=0.5, pad=0.02)
    cb.set_label(f"{MET_TITLE[met]} gain (mm): red = fusion worse than mono, blue = better", fontsize=7.5)
    cb.outline.set_visible(False)
    note(fig, f"Each cell: mean over the two persons of one (master, slave) pair; blank = pair not evaluated "
         f"(person absent from a camera). 'harmed' = pairs with gain < −{rc.TAU:g} mm. Colour scale capped at "
         f"±{lim:.0f} mm.", inch=0.1)
    path = save(fig, out, f"c1_pair_heatmaps_{met}", rows, ["sequence", "method", "master", "slave", "persons", "gain"])
    hm = {m: 100 * np.mean(v) for m, v in harm.items()}
    worst = max(hm[b] for b in rc.BASES)
    score = 0.0 if worst == 0 else max(0.0, 1 - hm[rc.MAIN] / worst)
    return path, score, (f"tỉ lệ cặp bị hại: {rc.MAIN} {hm[rc.MAIN]:.1f}%, "
                         + ", ".join(f"{b} {hm[b]:.1f}%" for b in rc.BASES) + "; thấy rõ cặp camera nào hỏng")


def c1_joints(S, P, out):
    """Δ gain PA theo khớp (chính − từng baseline), gộp, CI95."""
    data, keys = P["M"], list(P["M"])
    joints = [j for j in rc.JOINTS if all(f"pa@{j}" in data[k][m] for k in keys for m in rc.METHODS)]
    if not joints:
        return None, 0.0, "chưa có cột theo khớp"
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(joints) + 1.4))
    zero_line(ax, "x")
    rows, both = [], 0
    for i, j in enumerate(joints):
        sigs = []
        for t, b in enumerate(rc.BASES):
            by = collections.defaultdict(list)
            for k in keys:
                by[k[:2]].append([data[k][rc.MAIN][f"pa@{j}"] - data[k][b][f"pa@{j}"]])
            o, lo, hi = rc.cluster_bootstrap([np.array(v) for v in by.values()], lambda r: [r[:, 0].mean()], B=1000)
            y = i + (t - 0.5) * 0.3
            ax.plot([lo[0], hi[0]], [y, y], color=color(b), lw=2, zorder=3)
            dot(ax, o[0], y, color(b), label=f"vs {label(b)}" if i == 0 else None)
            rows.append([j, b, f"{o[0]:.3f}", f"{lo[0]:.3f}", f"{hi[0]:.3f}"])
            sigs.append(lo[0] > 0)
        both += all(sigs)
    ax.set_yticks(range(len(joints)))
    ax.set_yticklabels([j.replace("_", " ") for j in joints])
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_title(f"PA-MPJPE per joint: Δ gain ({rc.MAIN} − baseline)")
    ax.set_xlabel("mm, > 0: main method improves this joint more")
    top_legend(fig, ax)
    note(fig, "All sequences pooled, identity-masked frames. Bars: 95% CI, bootstrap over (person, master) "
         "clusters.", inch=0.5)
    path = save(fig, out, "c1_joints", rows, ["joint", "baseline", "dgain", "ci_lo", "ci_hi"])
    return path, both / len(joints), f"{both}/{len(joints)} khớp tốt hơn cả hai baseline có ý nghĩa"


# ----------------------------------------------------------------------------- C2
BINS = (("r < 0.8", lambda r: r < 0.8), ("0.8 ≤ r < 1.2", lambda r: 0.8 <= r < 1.2), ("r ≥ 1.2", lambda r: r >= 1.2))


def c2_jitter_ratio(S, P, out):
    """Theo vùng r: tỉ lệ cặp PA hỏng (trái) và gain PA trung bình (phải); mỗi phương pháp một màu."""
    F, data = P["F"], P["M"]
    keys = [k for k in data if k in F and np.isfinite(F[k]["slave_jitter"]) and F[k]["master_jitter"] > 0]
    if not keys:
        return None, 0.0, "chưa có tệp đặc trưng"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    rows, stats = [], {}
    off = {m: (i - 1) * 0.22 for i, m in enumerate(rc.METHODS)}
    for bi, (lab, cond) in enumerate(BINS):
        ks = [k for k in keys if cond(F[k]["slave_jitter"] / F[k]["master_jitter"])]
        for m in rc.METHODS:
            f = rc._boot_cluster_mean(ks, lambda k, m=m: float(data[k][m]["pa"] < 0))
            g = rc._boot_cluster_mean(ks, lambda k, m=m: data[k][m]["pa"])
            stats[(m, bi)] = f
            for ax, (o, lo, hi), sc in ((axes[0], f, 100), (axes[1], g, 1)):
                x = bi + off[m]
                ax.plot([x, x], [lo * sc, hi * sc], color=color(m), lw=2, zorder=3)
                dot(ax, x, o * sc, color(m), label=label(m) if bi == 0 and ax is axes[0] else None)
            rows.append([lab, m, len(ks), f"{100 * f[0]:.2f}", f"{100 * f[1]:.2f}", f"{100 * f[2]:.2f}",
                         f"{g[0]:.3f}", f"{g[1]:.3f}", f"{g[2]:.3f}"])
    nb = {lab: sum(1 for k in keys if cond(F[k]["slave_jitter"] / F[k]["master_jitter"])) for lab, cond in BINS}
    for ax, title, yl in ((axes[0], "Pairs harmed by fusion (PA gain < 0)", "% of pairs"),
                          (axes[1], "Mean PA-MPJPE gain", "mm, > 0 better")):
        ax.set_xticks(range(len(BINS)))
        ax.set_xticklabels([f"{lab}\n{nb[lab]} pairs" for lab, _ in BINS])
        ax.set_title(title)
        ax.set_ylabel(yl)
        ax.set_xlabel("r = slave jitter / master jitter (no GT)")
        ax.grid(axis="x", visible=False)
        zero_line(ax)
    top_legend(fig, axes[0])
    note(fig, "Dots: estimate; bars: 95% CI, bootstrap over (person, master) clusters. "
         f"Sequences with pre-fusion features: {', '.join(n for n in S if S[n]['F'])}.", inch=0.8)
    path = save(fig, out, "c2_jitter_ratio", rows,
                ["bin", "method", "pairs", "harmed_pct", "ci_lo", "ci_hi", "gain", "g_lo", "g_hi"])
    # Điểm: vùng r ≥ 1.2 có tỉ lệ hỏng tách khỏi hai vùng kia (CI không chồng) ở ít nhất một phương pháp;
    # đủ điểm khi tỉ lệ hỏng ở đó ≥ 10% (khác biệt có ý nghĩa thực tế), nửa điểm nếu chỉ tách mà nhỏ.
    sep = [m for m in rc.METHODS if stats[(m, 2)][1] > max(stats[(m, 0)][2], stats[(m, 1)][2])]
    big = [m for m in sep if stats[(m, 2)][0] >= 0.10]
    score = 1.0 if big else (0.5 if sep else 0.0)
    return path, score, (f"vùng r ≥ 1.2 tách rõ (CI không chồng) ở: {', '.join(sep) or 'không phương pháp nào'}"
                         + (f"; hỏng ≥ 10% ở {', '.join(big)}" if big else ""))


def c2_rules(S, P, out):
    """Δ = gain luật − gain chọn ngẫu nhiên, mỗi master một phiếu, CI95 bootstrap theo master."""
    F, data = P["F"], P["M"]
    keys = [k for k in data if k in F and np.isfinite(F[k]["slave_jitter"]) and F[k]["master_jitter"] > 0]
    if not keys:
        return None, 0.0, "chưa có tệp đặc trưng"
    groups = collections.defaultdict(list)
    for k in keys:
        groups[k[:2]].append(k)
    groups = [ks for ks in groups.values() if len(ks) > 3]
    rules = rc.c2_rules(F)
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.55 * len(rules) + 1.7), sharey=True)
    rows, main_sig = [], 0
    for ax, met in zip(axes, ("pa", "mpjpe")):
        zero_line(ax, "x")
        for i, (rn, f) in enumerate(rules.items()):
            for t, m in enumerate(rc.METHODS):
                d = []
                for ks in groups:
                    g = np.array([data[k][m][met] for k in ks])
                    d.append(g[rc._pick(ks, f)] - g.mean())
                o, lo, hi = rc._boot_mean(d)
                y = i + (t - 1) * 0.24
                ax.plot([lo, hi], [y, y], color=color(m), lw=2, zorder=3)
                dot(ax, o, y, color(m), label=label(m) if i == 0 else None)
                rows.append([met, rn, m, len(d), f"{o:.3f}", f"{lo:.3f}", f"{hi:.3f}"])
        best = max((r for r in rows if r[0] == met and r[2] == rc.MAIN), key=lambda r: float(r[5]))
        main_sig += float(best[5]) > 0
        ax.set_title(f"{MET_TITLE[met]}: rule − random slave")
        ax.set_xlabel("mm per master, > 0: rule beats a random slave")
        ax.grid(axis="y", visible=False)
    nice = {"-jitter slave": "lowest slave jitter", "ít bất đồng mono": "lowest mono disagreement",
            "bất đồng mono": "highest mono disagreement", "conf 2D slave": "highest slave 2D confidence"}
    axes[0].set_yticks(range(len(rules)))
    axes[0].set_yticklabels([nice.get(r, r) for r in rules])
    axes[0].invert_yaxis()
    top_legend(fig, axes[0])
    note(fig, f"One slave chosen per master without GT ({len(groups)} masters). Dots: mean; bars: 95% CI, "
         "bootstrap over masters.", inch=0.5)
    path = save(fig, out, "c2_rules", rows, ["metric", "rule", "method", "masters", "delta", "ci_lo", "ci_hi"])
    return path, main_sig / 2, f"luật tốt nhất cho {rc.MAIN} hơn chọn ngẫu nhiên có ý nghĩa ở {main_sig}/2 chỉ số"


# ----------------------------------------------------------------------------- C3
CRITS = (("MG", True), ("WG10", True), ("HR1", False))


def c3_rank_flip(S, P, out):
    """Thứ hạng (1 = tốt nhất) theo MG, WG10, HR@1: đường cắt nhau = trung bình che mất rủi ro."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    rows, flips, poss = [], 0, 0
    for ax, met in zip(axes, ("pa", "mpjpe")):
        keys = keys_for(P["M"], P["excl"], met)
        st = {m: rc.metrics(gains(P["M"], keys, m, met)) for m in rc.METHODS}
        rank = {}
        for ci, (c, hi_better) in enumerate(CRITS):
            order = sorted(rc.METHODS, key=lambda m: -st[m][c] if hi_better else st[m][c])
            for r, m in enumerate(order, 1):
                rank[(m, ci)] = r
                rows.append([met, c, m, r, f"{st[m][c]:.3f}"])
        for m in rc.METHODS:
            ys = [rank[(m, ci)] for ci in range(len(CRITS))]
            ax.plot(range(len(CRITS)), ys, color=color(m), zorder=3)
            for ci, y in enumerate(ys):
                dot(ax, ci, y, color(m), label=label(m) if ci == 0 and ax is axes[0] else None)
            ax.annotate(label(m), (len(CRITS) - 1, ys[-1]), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=8, color=INK2)
        for ci in (1, 2):
            poss += 1
            flips += any(rank[(m, 0)] != rank[(m, ci)] for m in rc.METHODS)
        ax.set_xticks(range(len(CRITS)))
        ax.set_xticklabels(["mean gain\n(MG)", "worst-10% gain\n(WG10)", "pairs harmed\n(HR@1)"])
        ax.set_xlim(-0.3, len(CRITS) - 0.3)
        ax.set_title(f"{MET_TITLE[met]}: rank by criterion")
        ax.grid(axis="x", visible=False)
    axes[0].set_yticks([1, 2, 3])
    axes[0].set_yticklabels(["1st", "2nd", "3rd"])
    axes[0].set_ylim(3.4, 0.6)
    axes[0].set_ylabel("rank (1 = best)")
    top_legend(fig, axes[0])
    note(fig, "All sequences pooled, identity-masked frames. Crossing lines: the mean-gain ranking "
         "does not hold for the risk criteria.", inch=0.65)
    path = save(fig, out, "c3_rank_flip", rows, ["metric", "criterion", "method", "rank", "value"])
    return path, flips / poss, f"thứ hạng theo MG khác WG10/HR@1 ở {flips}/{poss} trường hợp"


def c3_mask_dumbbell(S, P, out):
    """HR@1 (% cặp bị hại > 1 mm) khi chấm có identity mask (●) và không mask (○), trên cùng các cặp."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True)
    rows, changes = [], []
    for ax, met in zip(axes, ("pa", "mpjpe")):
        keys = [k for k in keys_for(P["M"], P["excl"], met) if k in P["U"]]
        for i, m in enumerate(rc.METHODS):
            a = rc.metrics(gains(P["M"], keys, m, met))["HR1"]
            b = rc.metrics(gains(P["U"], keys, m, met))["HR1"]
            ax.plot([a, b], [i, i], color=color(m), lw=2, zorder=2)
            ax.plot(a, i, "o", ms=7, mfc=color(m), mec=SURFACE, mew=1.6, zorder=4)
            ax.plot(b, i, "o", ms=7, mfc=SURFACE, mec=color(m), mew=2, zorder=4)
            ax.annotate(f"{a:.1f}% → {b:.1f}%", (max(a, b), i), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=INK2)
            rows.append([met, m, len(keys), f"{a:.2f}", f"{b:.2f}"])
            changes.append(b - a)
        ax.set_title(f"{MET_TITLE[met]}: pairs harmed (HR@1)")
        ax.set_xlabel("% of pairs with gain < −1 mm   (● masked, ○ unmasked)")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(range(len(rc.METHODS)))
    axes[0].set_yticklabels([label(m) for m in rc.METHODS])
    axes[0].invert_yaxis()
    for ax in axes:
        ax.set_xlim(left=0, right=ax.get_xlim()[1] * 1.35)
    note(fig, "Same pairs scored on identity-masked frames (frames where a track follows the wrong "
         "person removed, needs GT) and on all frames.", inch=0.5)
    path = save(fig, out, "c3_mask_dumbbell", rows, ["metric", "method", "pairs", "HR1_masked", "HR1_unmasked"])
    big = max(abs(c) for c in changes)
    return path, min(1.0, big / 10), f"HR@1 đổi tối đa {big:.1f} điểm % khi bỏ mask"


# ----------------------------------------------------------------------------- chọn hình
FIGS = {"C1": (c1_gain_quantiles, c1_forest, c1_pair_heatmaps, c1_joints),
        "C2": (c2_jitter_ratio, c2_rules),
        "C3": (c3_rank_flip, c3_mask_dumbbell)}
# Mức hình thể hiện TRỰC TIẾP khẳng định của đóng góp (đặt trước, theo thiết kế); điểm cuối = bằng chứng × mức này.
# C1 khẳng định "tốt hơn VÀ an toàn hơn": forest (độ lớn + độ vững theo sequence) và heatmap (cặp bị hại, biến
# thiên theo cặp camera) nói thẳng điều đó; đường phân vị nói về phân bố; theo khớp là hình phụ.
RELEVANCE = {"c1_forest": 1.0, "c1_pair_heatmaps_pa": 1.0, "c1_gain_quantiles": 0.9, "c1_joints": 0.6,
             "c2_jitter_ratio": 1.0, "c2_rules": 1.0, "c3_rank_flip": 1.0, "c3_mask_dumbbell": 1.0}
WHY = {
    "c1_gain_quantiles": "cả phân bố gain theo cặp; đuôi trái cho thấy trực tiếp cặp bị hại (an toàn)",
    "c1_forest": "độ lớn và độ vững của lợi thế theo từng sequence, có CI",
    "c1_pair_heatmaps_pa": "biến thiên theo cặp camera: cặp nào bị hại, ở sequence nào",
    "c1_joints": "lợi thế đến từ khớp nào",
    "c2_jitter_ratio": "chỉ báo không cần GT tách vùng rủi ro",
    "c2_rules": "luật chọn slave nào thật sự hơn chọn ngẫu nhiên",
    "c3_rank_flip": "MG xếp hạng khác các chỉ số rủi ro",
    "c3_mask_dumbbell": "chấm không mask làm thay đổi đánh giá rủi ro",
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--main", default="convex_l2", help="phương pháp chính (mặc định convex_l2)")
    ap.add_argument("--gvhmr", action="store_true", help="tự dò output_gvhmr/method_comparison")
    ap.add_argument("--auto", metavar="ROOT", help="tự dò mọi thư mục kết quả trong ROOT")
    ap.add_argument("--seq", nargs=2, action="append", default=[], metavar=("NAME", "DIR"))
    ap.add_argument("--feats", nargs=2, action="append", default=[], metavar=("NAME", "CSV"))
    ap.add_argument("--out", help="thư mục ra (mặc định <ROOT>/analysis/c123_best_figs_<main>)")
    ap.add_argument("--best", type=int, default=2, help="số hình chọn cho mỗi đóng góp")
    a = ap.parse_args()
    rc.set_main(a.main)
    root = a.auto or (rc.GVHMR_ROOT if a.gvhmr else None)
    seqs, feats = {}, {}
    if root:
        seqs, _, feats, notes = rc.discover(root, skip=[os.path.basename(d) for d in glob.glob(f"{root}/*smoke*")],
                                            input_model="gvhmr" if a.gvhmr else "wham")
        for n in notes:
            print("[auto]", n)
    seqs.update(dict(a.seq))
    feats.update(dict(a.feats))
    if not seqs:
        ap.error("cần --seq hoặc --gvhmr / --auto")
    out = a.out or f"{root or '.'}/analysis/c123_best_figs_{a.main}"
    S, P = load(seqs, feats)
    print(f"{len(S)} sequence: " + ", ".join(f"{S[n]['label']} ({len(S[n]['M'])} cặp)" for n in S))
    lines = [f"# Chọn hình minh hoạ C1, C2, C3 (phương pháp chính: {a.main})", "",
             "Bằng chứng 0..1 tính từ chính số liệu của hình (CI không chứa 0, tách biệt, đổi thứ hạng...); "
             "mức liên quan = hình nói thẳng khẳng định của đóng góp đến đâu (đặt trước, xem RELEVANCE); "
             f"điểm = bằng chứng × liên quan. Mỗi đóng góp chọn {a.best} hình điểm cao nhất.", "",
             "Sequence: " + ", ".join(f"{S[n]['label']} ({len(S[n]['M'])} cặp)" for n in S), ""]
    os.makedirs(f"{out}/best", exist_ok=True)
    for c, fns in FIGS.items():
        res = []
        for fn in fns:
            path, ev, reason = fn(S, P, out)
            if path:
                stem = os.path.splitext(os.path.basename(path))[0]
                rel = RELEVANCE.get(stem, 0.5)
                res.append((ev * rel, ev, rel, stem, reason))
                print(f"  {c} {stem:24s} bằng chứng {ev:.2f} × liên quan {rel:.1f}  {reason}")
        res.sort(key=lambda r: -r[0])
        lines += [f"## {c}", "", "| hình | điểm | bằng chứng | liên quan | số liệu | cho thấy | chọn |",
                  "|---|---|---|---|---|---|---|"]
        for i, (score, ev, rel, stem, reason) in enumerate(res):
            pick = i < a.best and score > 0
            if pick:
                for ext in ("png", "svg", "csv"):
                    shutil.copy(f"{out}/{stem}.{ext}", f"{out}/best/{c}_{stem}.{ext}")
            lines.append(f"| {stem} | {score:.2f} | {ev:.2f} | {rel:.1f} | {reason} | {WHY.get(stem, '')} "
                         f"| {'✔' if pick else ''} |")
        lines.append("")
    open(f"{out}/selection.md", "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print(f"-> {out}/ (PNG + SVG + CSV), hình chọn: {out}/best/, lý do: {out}/selection.md")


if __name__ == "__main__":
    main()
