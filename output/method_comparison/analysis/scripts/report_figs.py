"""Publication figures (SVG + PDF) and tables (LaTeX + CSV) for report_c123.py. All text is English.

report_c123.py calls build_scope() once per sequence and once for the pooled set, and
build_by_sequence() for the cross-sequence figure. `rc` is the report_c123 module: it supplies the
loaded data, the metric helpers (metrics, cluster_bootstrap, variants, ...) and the current MAIN method,
so figures always agree with the text report.

data = {(person, master, slave): {method: {metric: gain, metric_mono: value, "pa@joint": gain, ...}}}
gain = mono - fused (mm, > 0 is better). Bootstrap clusters are (person, master) as in the text report.
"""
import collections
import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

# ----------------------------------------------------------------------------- style
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8.5, "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E3E3E3", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42,   # embedded TrueType: accepted by IEEE / ACM / Springer checkers
    "svg.fonttype": "path",                  # glyph outlines: identical in every viewer
    "savefig.dpi": 300,
})

INK, MUTED = "#222222", "#6B6B6B"
# Okabe-Ito (colour-blind safe). One colour per entity: the main method is always vermillion.
C_MAIN, C_MONO = "#D55E00", "#8A8A8A"
C_BASE = {"naive": "#0072B2", "adaptive_naive": "#009E73"}
C_EXTRA = ["#CC79A7", "#E69F00", "#56B4E9", "#000000"]
PRETTY = {"aotr": "AOTR", "naive": "Naive", "adaptive_naive": "Adaptive-Naive", "convex_l2": "Convex-L2"}
JOINT_NAME = {"left_shoulder": "L. shoulder", "right_shoulder": "R. shoulder", "left_elbow": "L. elbow",
              "right_elbow": "R. elbow", "left_wrist": "L. wrist", "right_wrist": "R. wrist",
              "left_hip": "L. hip", "right_hip": "R. hip", "left_knee": "L. knee", "right_knee": "R. knee",
              "left_ankle": "L. ankle", "right_ankle": "R. ankle"}
# Biến thể ablation của convex_l2 (run_gvhmr_pipeline.ABLATION_METHODS): "<pp>@<khoá>" -> tên trên hình.
ABL_NAME = {"static_orientation=false": "w/o SO(3)", "use_prior=false": "w/o reliability priors",
            "conf_2d_power=0": "w/o 2D-confidence weights", "occluded_joint_weight=1.0": "w/o occlusion weights",
            "depth_outlier_weight=1.0": "w/o depth-outlier weights", "lambda_accel=0": "w/o temporal term",
            "smooth_root=false": "w/o root smoothing", "fk_project=false": "w/o FK bone lengths"}
MET_NAME = {"pa": "PA-MPJPE", "mpjpe": "MPJPE", "accel": "Accel.", "mble": "MBLE"}
B = 1000   # bootstrap resamples (the text report uses 2000 for its tables)


def pretty(m):
    if m in PRETTY:
        return PRETTY[m]
    base, _, ov = m.partition("@")
    name = PRETTY.get(base, base)
    if ov in ABL_NAME:
        return f"{name} {ABL_NAME[ov]}"
    return f"{name} [{ov}]" if ov else name


def color(rc, m, extras):
    if m == rc.MAIN:
        return C_MAIN
    if m in C_BASE:
        return C_BASE[m]
    return C_EXTRA[extras.index(m) % len(C_EXTRA)] if m in extras else C_EXTRA[-1]


def order(rc):
    """Plot order: baselines first, the main method last (bottom row / right-most bar)."""
    return list(rc.BASES) + [rc.MAIN]


def save(fig, outdir, stem, caption, captions):
    os.makedirs(outdir, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(os.path.join(outdir, f"{stem}.{ext}"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    captions.append((stem, caption))


def keep(rc, data, excl, met):
    return [k for k in data if not (met == "mpjpe" and k[:2] in excl)]


def gain(data, keys, met, m):
    return np.array([data[k][m][met] for k in keys], float)


def clusters_of(keys, rows):
    by = collections.defaultdict(list)
    for k, r in zip(keys, rows):
        by[k[:2]].append(r)
    return [np.array(v) for v in by.values()]


def axis_clip(vals, lo=1, hi=99, pad=0.08):
    v = np.concatenate([np.asarray(x, float) for x in vals])
    a, b = np.percentile(v, [lo, hi])
    a, b = min(a, 0), max(b, 0)
    w = (b - a) or 1.0
    return a - pad * w, b + pad * w


def panel_tag(ax, text):
    ax.text(0.0, 1.04, text, transform=ax.transAxes, fontsize=8.5, fontweight="bold", color=INK, va="bottom")


# ----------------------------------------------------------------------------- Fig 1: safety summary
def fig_safety(rc, outdir, title, data, excl, extras, captions):
    ms = order(rc)
    stats = {}
    for met in ("pa", "mpjpe"):
        keys = keep(rc, data, excl, met)
        if not keys:
            return
        rows = np.array([[data[k][m][met] for m in ms] for k in keys])
        def fn(r):
            out = []
            for i in range(len(ms)):
                d = rc.metrics(r[:, i])
                out += [d["MG"], d["WG10"], d["HR1"]]
            return out
        o, lo, hi = rc.cluster_bootstrap(clusters_of(keys, rows), fn, B=B)
        stats[met] = (o.reshape(len(ms), 3), lo.reshape(len(ms), 3), hi.reshape(len(ms), 3), len(keys))
    cols = [("Mean gain (mm) $\\uparrow$", 0, True), ("Worst-10% gain (mm) $\\uparrow$", 1, True),
            ("Harm rate HR@1 (%) $\\downarrow$", 2, False)]
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.0), sharey=True)
    y = np.arange(len(ms))[::-1]
    for r, met in enumerate(("pa", "mpjpe")):
        o, lo, hi, n = stats[met]
        for c, (ttl, j, zero) in enumerate(cols):
            ax = axes[r, c]
            for i, m in enumerate(ms):
                col = color(rc, m, extras)
                ax.plot([lo[i, j], hi[i, j]], [y[i]] * 2, color=col, lw=1.4, solid_capstyle="round", zorder=2)
                ax.plot(o[i, j], y[i], "o", ms=5.5 if m == rc.MAIN else 4.5, color=col, mec="white", mew=0.8, zorder=3)
            if zero:
                ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
            ax.set_yticks(y)
            ax.set_yticklabels([pretty(m) for m in ms])
            ax.set_ylim(-0.6, len(ms) - 0.4)
            ax.grid(axis="y", visible=False)
            if r == 0:
                ax.set_title(ttl, pad=4)
        axes[r, 0].set_ylabel(f"{MET_NAME[met]}\n($n$={n})", labelpad=6)
    fig.tight_layout(w_pad=1.0, h_pad=0.8)
    save(fig, outdir, "fig1_safety",
         f"{title}: gain over the monocular input (mean, worst 10%, and fraction of pairs made worse by more than 1 mm). "
         "Dots are point estimates; bars are 95% cluster-bootstrap CIs over (person, master) clusters.", captions)


# ----------------------------------------------------------------------------- Fig 2: ECDF of gain
def fig_ecdf(rc, outdir, title, data, excl, extras, captions):
    ms = order(rc)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.7))
    for ax, met in zip(axes, ("pa", "mpjpe")):
        keys = keep(rc, data, excl, met)
        if not keys:
            continue
        g = {m: np.sort(gain(data, keys, met, m)) for m in ms}
        for m in ms:
            y = np.arange(1, len(g[m]) + 1) / len(g[m])
            ax.step(g[m], y, where="post", color=color(rc, m, extras), lw=1.8 if m == rc.MAIN else 1.2,
                    label=pretty(m), zorder=3 if m == rc.MAIN else 2)
        x0, x1 = axis_clip(list(g.values()))
        ax.set_xlim(x0, x1)
        ax.axvspan(x0, 0, color="#F4DDD0", alpha=0.45, lw=0, zorder=0)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_xlabel(f"{MET_NAME[met]} gain over monocular (mm)")
        ax.set_ylim(0, 1)
        ax.text(x0 + 0.02 * (x1 - x0), 0.96, "worse than monocular", fontsize=6.8, color=MUTED, va="top")
    axes[0].set_ylabel("Fraction of pairs")
    axes[0].legend(loc="lower right")
    panel_tag(axes[0], "(a) PA-MPJPE")
    panel_tag(axes[1], "(b) MPJPE")
    fig.tight_layout(w_pad=1.5)
    save(fig, outdir, "fig2_gain_ecdf",
         f"{title}: empirical CDF of per-pair gain. The shaded region is the harmful side (fused worse than monocular); "
         "a curve that stays right of zero is safer.", captions)


# ----------------------------------------------------------------------------- Fig 3: paired scatter
def fig_paired(rc, outdir, title, data, excl, extras, captions):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 6.2))
    for r, met in enumerate(("pa", "mpjpe")):
        keys = keep(rc, data, excl, met)
        if not keys:
            continue
        gm = gain(data, keys, met, rc.MAIN)
        for c, b in enumerate(rc.BASES):
            ax = axes[r, c]
            gb = gain(data, keys, met, b)
            x0, x1 = axis_clip([gm, gb], 0.5, 99.5)
            lim = (x0, x1)
            ax.plot(lim, lim, color=MUTED, lw=0.8, zorder=1)
            ax.axhline(0, color="#BBBBBB", lw=0.6); ax.axvline(0, color="#BBBBBB", lw=0.6)
            ax.scatter(gb, gm, s=7, color=C_MAIN, alpha=0.35, lw=0, zorder=2, rasterized=True)
            ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal", adjustable="box")
            better = 100 * np.mean(gm > gb)
            out = int(((gb < x0) | (gb > x1) | (gm < x0) | (gm > x1)).sum())
            ax.text(0.03, 0.97, f"{pretty(rc.MAIN)} better: {better:.0f}% of {len(keys)} pairs"
                    + (f"\n({out} pairs outside view)" if out else ""),
                    transform=ax.transAxes, fontsize=6.8, va="top", color=INK)
            ax.set_xlabel(f"{pretty(b)} gain (mm)")
            ax.set_ylabel(f"{pretty(rc.MAIN)} gain (mm)")
            panel_tag(ax, f"({'abcd'[2 * r + c]}) {MET_NAME[met]}")
    fig.tight_layout(w_pad=1.2, h_pad=1.2)
    save(fig, outdir, "fig3_paired_scatter",
         f"{title}: per-pair gain of {pretty(rc.MAIN)} against each baseline on identical (person, master, slave) pairs. "
         f"Points above the diagonal are pairs where {pretty(rc.MAIN)} is better.", captions)


# ----------------------------------------------------------------------------- Fig 4: absolute errors
def fig_absolute(rc, outdir, title, data, excl, extras, captions):
    ms = order(rc)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))
    units = {"pa": "mm", "mpjpe": "mm", "accel": "mm/frame$^2$"}
    for ax, met in zip(axes, ("pa", "mpjpe", "accel")):
        keys = keep(rc, data, excl, met)
        if not keys:
            continue
        mono = np.mean([data[k][rc.MAIN][met + "_mono"] for k in keys])
        vals = [mono] + [mono - gain(data, keys, met, m).mean() for m in ms]
        names = ["Mono"] + [pretty(m) for m in ms]
        cols = [C_MONO] + [color(rc, m, extras) for m in ms]
        x = np.arange(len(vals))
        ax.bar(x, vals, width=0.62, color=cols, lw=0, zorder=2)
        for xi, v in zip(x, vals):
            ax.text(xi, v, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color=INK)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=28, ha="right", rotation_mode="anchor")
        ax.set_ylim(0, max(vals) * 1.14)
        ax.set_ylabel(units[met])
        ax.grid(axis="x", visible=False)
        panel_tag(ax, f"({'abc'[list(axes).index(ax)]}) {MET_NAME[met]} $\\downarrow$")
    fig.tight_layout(w_pad=1.0)
    save(fig, outdir, "fig4_absolute_error",
         f"{title}: mean absolute error of the monocular input and of each fusion method (lower is better).", captions)


# ----------------------------------------------------------------------------- Fig 5: per-joint heatmap
def fig_joints(rc, outdir, title, data, excl, extras, captions):
    ms = order(rc)
    joints = [j for j in rc.JOINTS if j != "neck"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5))
    drawn = 0
    for ax, met in zip(axes, rc.JMETRICS):
        keys = [k for k in keep(rc, data, excl, met) if all(f"{met}@{joints[0]}" in data[k][m] for m in ms)]
        if not keys:
            ax.axis("off")
            continue
        M = np.array([[np.mean([data[k][m][f"{met}@{j}"] for k in keys if f"{met}@{j}" in data[k][m]])
                       for m in ms] for j in joints])
        v = np.nanmax(np.abs(M)) or 1.0
        im = ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
        ax.set_xticks(range(len(ms))); ax.set_xticklabels([pretty(m) for m in ms])
        ax.set_yticks(range(len(joints))); ax.set_yticklabels([JOINT_NAME[j] for j in joints])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        for i in range(len(joints)):
            for j in range(len(ms)):
                ax.text(j, i, f"{M[i, j]:+.1f}", ha="center", va="center", fontsize=6.5,
                        color="white" if abs(M[i, j]) > 0.62 * v else INK)
        cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03)
        cb.ax.tick_params(labelsize=6.5, width=0.4); cb.outline.set_linewidth(0.4)
        cb.set_label("mean gain (mm), blue = better", fontsize=7)
        panel_tag(ax, f"({'ab'[drawn]}) {MET_NAME[met]}")
        drawn += 1
    if not drawn:
        plt.close(fig)
        return
    fig.tight_layout(w_pad=1.2)
    save(fig, outdir, "fig5_per_joint_gain",
         f"{title}: mean gain per joint (13-joint set without the derived neck). Blue cells are improvements over the "
         "monocular input, red cells are degradations.", captions)


# ----------------------------------------------------------------------------- Fig 6: masked vs unmasked
def fig_masking(rc, outdir, title, data, U, excl, extras, captions):
    if not U:
        return
    ms = order(rc)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    ok = False
    for ax, met in zip(axes, ("pa", "mpjpe")):
        keys = [k for k in keep(rc, data, excl, met) if k in U and all(m in U[k] for m in ms)]
        if not keys:
            continue
        ok = True
        x = np.arange(len(ms))
        for off, (src, hatch, lab) in zip((-0.19, 0.19), ((data, None, "masked"), (U, "////", "unmasked"))):
            v = [gain(src, keys, met, m).mean() for m in ms]
            ax.bar(x + off, v, width=0.34, color=[color(rc, m, extras) for m in ms], lw=0.3, edgecolor="white",
                   hatch=hatch, zorder=2)
        ax.axhline(0, color=MUTED, lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels([pretty(m) for m in ms])
        ax.set_ylabel("Mean gain (mm)")
        ax.grid(axis="x", visible=False)
        panel_tag(ax, f"({'ab'[list(axes).index(ax)]}) {MET_NAME[met]}")
    if not ok:
        plt.close(fig)
        return
    fig.tight_layout(w_pad=1.5, rect=(0, 0, 1, 0.9))
    fig.legend(handles=[Patch(facecolor="#BBBBBB", label="identity-masked frames removed"),
                        Patch(facecolor="#BBBBBB", hatch="////", edgecolor="white", label="all frames")],
               loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
    save(fig, outdir, "fig6_masked_vs_unmasked",
         f"{title}: mean gain with and without the identity mask. A conclusion is robust if the ordering of methods "
         "does not change between the two scorings.", captions)


# ----------------------------------------------------------------------------- Fig 7: ablation
def fig_ablation(rc, outdir, title, data, excl, extras, captions):
    labels = rc.variants(data)
    if not labels:
        return
    # PA/MPJPE (độ đúng) + MBLE/Accel: FK và làm mượt gốc chỉ tác động lên hai chỉ số sau.
    mets = ("pa", "mpjpe", "mble", "accel")
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 2 * (0.5 + 0.3 * len(labels)) + 1.1), sharey=True)
    axes = axes.ravel()
    y = np.arange(len(labels))[::-1]
    for ax, met in zip(axes, mets):
        for i, lab in enumerate(labels):
            keys = [k for k in keep(rc, data, excl, met) if lab in data[k]]
            if not keys:
                continue
            rows = np.array([[data[k][rc.MAIN][met], data[k][lab][met]] for k in keys])
            o, lo, hi = rc.cluster_bootstrap(clusters_of(keys, rows), lambda r: [r[:, 1].mean() - r[:, 0].mean()], B=B)
            col = color(rc, lab, extras)
            ax.plot([lo[0], hi[0]], [y[i]] * 2, color=col, lw=1.4, solid_capstyle="round")
            ax.plot(o[0], y[i], "o", ms=5, color=col, mec="white", mew=0.8, zorder=3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_ylim(-0.6, len(labels) - 0.4)
        ax.set_yticks(y); ax.set_yticklabels([pretty(l) for l in labels])
        ax.set_xlabel(f"$\\Delta$ mean gain vs. {pretty(rc.MAIN)} ({'mm/frame$^2$' if met == 'accel' else 'mm'})")
        ax.grid(axis="y", visible=False)
        panel_tag(ax, f"({'abcd'[list(axes).index(ax)]}) {MET_NAME[met]}")
    fig.tight_layout(w_pad=1.2, h_pad=1.0)
    save(fig, outdir, "fig7_ablation",
         f"{title}: variants against {pretty(rc.MAIN)} on identical pairs. Right of zero = the variant has a larger mean "
         "gain (removing that part helps); left = the removed part helps. Bars are 95% cluster-bootstrap CIs. MBLE and "
         "Accel show the parts that only act on bone lengths (FK) and root smoothing.", captions)


# ----------------------------------------------------------------------------- Fig 8: slave selection (C2)
def _c2_groups(rc, data, F):
    keys = [k for k in data if k in F and np.isfinite(F[k]["slave_jitter"]) and F[k]["master_jitter"] > 0]
    g = collections.defaultdict(list)
    for k in keys:
        g[k[:2]].append(k)
    return {c: ks for c, ks in g.items() if len(ks) > 3}


def fig_c2(rc, outdir, title, data, F, extras, captions):
    if not F:
        return
    groups = _c2_groups(rc, data, F)
    if not groups:
        return
    # the very same rules and tie/NaN handling as the text report's C2 table
    EN = {"-jitter slave": "Lowest slave jitter", "ít bất đồng mono": "Lowest mono disagreement",
          "bất đồng mono": "Highest mono disagreement", "conf 2D slave": "Highest slave 2D confidence"}
    rules = {EN.get(k, k): f for k, f in rc.c2_rules(F).items()}
    names = ["Random", "Oracle (GT)"] + list(rules)
    ms = order(rc)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    y = np.arange(len(names))[::-1]
    for ax, met in zip(axes, ("pa", "mpjpe")):
        for mi, m in enumerate(ms):
            rnd, orc, pick = [], [], collections.defaultdict(list)
            for ks in groups.values():
                g = np.array([data[k][m][met] for k in ks])
                rnd.append(g.mean()); orc.append(g.max())
                for rn, f in rules.items():
                    pick[rn].append(g[rc._pick(ks, f)])
            vals = [np.mean(rnd), np.mean(orc)] + [np.mean(pick[r]) for r in rules]
            ax.plot(vals, y + (mi - 1) * 0.16, "o", ms=4.6, color=color(rc, m, extras), mec="white", mew=0.7,
                    label=pretty(m), zorder=3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels(names)
        ax.set_xlabel("Gain of the chosen slave (mm), mean over masters")
        ax.grid(axis="y", visible=False)
        panel_tag(ax, f"({'ab'[list(axes).index(ax)]}) {MET_NAME[met]}")
    fig.tight_layout(w_pad=1.2, rect=(0, 0, 1, 0.9))
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=len(l), bbox_to_anchor=(0.5, 1.02))
    save(fig, outdir, "fig8_slave_selection",
         f"{title}: gain when one slave camera per master is chosen before fusion without ground truth, against random and "
         f"oracle (GT) choice, over {len(groups)} masters.", captions)


# ----------------------------------------------------------------------------- Fig 9: master x slave heatmap
def _cam_key(c):
    digits = "".join(ch for ch in c if ch.isdigit())
    return (int(digits) if digits else 0, c)


def fig_pair_heatmap(rc, outdir, title, data, extras, captions):
    people = sorted({k[0] for k in data})
    if len(people) > 4 or any("/" in p for p in people):
        return
    cams = sorted({k[1] for k in data} | {k[2] for k in data}, key=_cam_key)
    fig, axes = plt.subplots(1, len(people), figsize=(3.55 * len(people), 3.6), squeeze=False)
    allv = np.array([data[k][rc.MAIN]["pa"] for k in data])
    v = np.percentile(np.abs(allv), 98) or 1.0
    im = None
    for ax, p in zip(axes[0], people):
        M = np.full((len(cams), len(cams)), np.nan)
        for k in data:
            if k[0] == p:
                M[cams.index(k[1]), cams.index(k[2])] = data[k][rc.MAIN]["pa"]
        im = ax.imshow(M, cmap="RdBu", vmin=-v, vmax=v, aspect="equal")
        short = [c.replace("cam", "") for c in cams]
        ax.set_xticks(range(len(cams))); ax.set_xticklabels(short, fontsize=6)
        ax.set_yticks(range(len(cams))); ax.set_yticklabels(short, fontsize=6)
        ax.set_xlabel("Slave camera"); ax.set_ylabel("Master camera")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        panel_tag(ax, f"({'abcd'[list(axes[0]).index(ax)]}) {p}")
    cb = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.03, pad=0.02, shrink=0.8)
    cb.ax.tick_params(labelsize=6.5, width=0.4); cb.outline.set_linewidth(0.4)
    cb.set_label(f"{pretty(rc.MAIN)} PA-MPJPE gain (mm)", fontsize=7)
    save(fig, outdir, "fig9_master_slave_map",
         f"{title}: {pretty(rc.MAIN)} PA-MPJPE gain for every (master, slave) camera pair and person. Blue = fusion "
         "helps the master; grey = pair not evaluated.", captions)


# ----------------------------------------------------------------------------- Fig 10: frame coverage
def fig_coverage(rc, outdir, title, groups, captions):
    """groups = {label: [unit coverage dicts]} (units from report_c123.load_frame_cov)."""
    rows = []
    for lab, units in groups.items():
        if not units:
            continue
        st = rc._fcov_stats(units)
        if None in (st["eval_g"], st["mask_g"], st["miss_pair"]):
            continue
        rows.append((lab, st["eval_g"], st["mask_g"], st["miss_pair"]))
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(7.0, 0.9 + 0.34 * len(rows)))
    y = np.arange(len(rows))[::-1]
    parts = (("Scored", 1, "#009E73"), ("Removed by identity mask", 2, "#E69F00"),
             ("Missing a track (master or slave)", 3, "#BBBBBB"))
    left = np.zeros(len(rows))
    for name, i, col in parts:
        v = np.array([r[i] for r in rows])
        ax.barh(y, v, left=left, height=0.62, color=col, edgecolor="white", linewidth=1.2, label=name, zorder=2)
        for yi, l, w in zip(y, left, v):
            if w > 6:
                ax.text(l + w / 2, yi, f"{w:.0f}", ha="center", va="center", fontsize=6.8,
                        color="white" if col == "#009E73" else INK)
        left += v
    ax.set_yticks(y); ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100); ax.set_xlabel("Share of ground-truth frames (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22), columnspacing=1.2, handlelength=1.2)
    save(fig, outdir, "fig10_frame_coverage",
         f"{title}: what happens to each ground-truth frame (mean over evaluated pairs).", captions)


# ----------------------------------------------------------------------------- Fig 11: across sequences
def build_by_sequence(rc, outdir, done):
    """done = [(name, data, excl)]. Mean gain per sequence (flat mean over pairs) for every main method."""
    if len(done) < 2:
        return
    ms = order(rc)
    captions = []
    extras = []
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 0.9 + 0.33 * len(done)), sharey=True)
    y = np.arange(len(done))[::-1]
    for ax, met in zip(axes, ("pa", "mpjpe")):
        for mi, m in enumerate(ms):
            vals = []
            for name, data, excl in done:
                keys = keep(rc, data, excl, met)
                vals.append(gain(data, keys, met, m).mean() if keys else np.nan)
            ax.plot(vals, y + (mi - 1) * 0.17, "o", ms=4.6, color=color(rc, m, extras), mec="white", mew=0.7,
                    label=pretty(m), zorder=3)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(y); ax.set_yticklabels([d[0] for d in done])
        ax.set_xlabel("Mean gain over monocular (mm)")
        ax.grid(axis="y", visible=False)
        panel_tag(ax, f"({'ab'[list(axes).index(ax)]}) {MET_NAME[met]}")
    axes[0].legend(loc="best")
    fig.tight_layout(w_pad=1.2)
    save(fig, outdir, "fig11_by_sequence",
         "Mean gain per sequence (flat mean over evaluated pairs). Each sequence is shown separately so that sequences "
         "with many pairs do not dominate.", captions)
    write_captions(outdir, captions)


# ----------------------------------------------------------------------------- tables
def tex_escape(s):
    return str(s).replace("_", "\\_").replace("%", "\\%").replace("&", "\\&").replace("#", "\\#")


def write_table(tabdir, stem, header, rows, bold=None, caption=""):
    """rows: list of lists (first cell = label). bold: {(row, col)} cells to emphasise in LaTeX."""
    os.makedirs(tabdir, exist_ok=True)
    with open(os.path.join(tabdir, stem + ".csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    bold = bold or set()
    colspec = "l" + "r" * (len(header) - 1)
    lines = [f"% {caption}" if caption else "% generated by report_c123.py", f"\\begin{{tabular}}{{{colspec}}}",
             "\\toprule", " & ".join(tex_escape(h) for h in header) + " \\\\", "\\midrule"]
    for i, r in enumerate(rows):
        cells = [tex_escape(c) if j == 0 else (f"\\textbf{{{tex_escape(c)}}}" if (i, j) in bold else tex_escape(c))
                 for j, c in enumerate(r)]
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", ""]
    with open(os.path.join(tabdir, stem + ".tex"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def build_tables(rc, tabdir, title, data, excl):
    ms = order(rc)
    # T1: safety metrics versus the monocular input
    for met in ("pa", "mpjpe"):
        keys = keep(rc, data, excl, met)
        if not keys:
            continue
        rows, vals = [], []
        for m in ms:
            d = rc.metrics(gain(data, keys, met, m))
            vals.append(d)
            hbr = d["HBR"]
            rows.append([pretty(m), f"{d['MG']:+.2f}", f"{d['WG10']:+.2f}", f"{d['HR0']:.1f}", f"{d['HR1']:.1f}",
                         "n/a" if np.isnan(hbr) else ("inf" if np.isinf(hbr) else f"{hbr:.3f}")])
        bold = set()
        for col, key, high in ((1, "MG", True), (2, "WG10", True), (3, "HR0", False), (4, "HR1", False)):
            best = (max if high else min)(range(len(ms)), key=lambda i: vals[i][key])
            bold.add((best, col))
        write_table(tabdir, f"table_safety_{met}", ["Method", "MG (mm)", "WG10 (mm)", "HR@0 (%)", "HR@1 (%)", "HBR"],
                    rows, bold, f"{title}, {MET_NAME[met]} gain over monocular (n={len(keys)} pairs)")
    # T2: absolute errors
    rows, cols = [], {}
    names = ["Mono"] + [pretty(m) for m in ms]
    for met in ("pa", "mpjpe", "mble", "accel"):
        keys = keep(rc, data, excl, met)
        mono = np.mean([data[k][rc.MAIN][met + "_mono"] for k in keys]) if keys else np.nan
        cols[met] = [mono] + [mono - gain(data, keys, met, m).mean() if keys else np.nan for m in ms]
    bold = set()
    for j, met in enumerate(("pa", "mpjpe", "mble", "accel"), start=1):
        v = cols[met][1:]
        if not np.all(np.isnan(v)):
            bold.add((1 + int(np.nanargmin(v)), j))
    rows = [[n] + [f"{cols[m][i]:.2f}" for m in ("pa", "mpjpe", "mble", "accel")] for i, n in enumerate(names)]
    write_table(tabdir, "table_absolute_error", ["Method", "PA-MPJPE (mm)", "MPJPE (mm)", "MBLE (mm)", "Accel. (mm/f$^2$)"],
                rows, bold, f"{title}, mean absolute error")
    # T3: paired differences of the main method against each baseline, 95% cluster-bootstrap CI
    rows = []
    for met in ("pa", "mpjpe"):
        keys = keep(rc, data, excl, met)
        if not keys:
            continue
        for bi, b in enumerate(rc.BASES, start=1):
            r = np.array([[data[k][rc.MAIN][met], data[k][b][met]] for k in keys])
            def fn(x):
                a, c = rc.metrics(x[:, 0]), rc.metrics(x[:, 1])
                return [a["MG"] - c["MG"], a["WG10"] - c["WG10"], a["HR1"] - c["HR1"]]
            o, lo, hi = rc.cluster_bootstrap(clusters_of(keys, r), fn, B=B)
            rows.append([MET_NAME[met], pretty(b)] + [f"{o[i]:+.2f} [{lo[i]:+.2f}, {hi[i]:+.2f}]" for i in range(3)])
    if rows:
        write_table(tabdir, "table_paired_vs_baselines",
                    ["Metric", f"{pretty(rc.MAIN)} minus", "$\\Delta$MG (mm)", "$\\Delta$WG10 (mm)", "$\\Delta$HR@1 (pp)"],
                    rows, None, f"{title}: {pretty(rc.MAIN)} minus baseline, mean [95% cluster-bootstrap CI]")


# ----------------------------------------------------------------------------- driver
def write_captions(outdir, captions):
    if not captions:
        return
    path = os.path.join(outdir, "captions.txt")
    old = []
    if os.path.isfile(path):
        old = [l for l in open(path, encoding="utf-8").read().splitlines() if l and not any(l.startswith(c[0] + ":") for c in captions)]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(old + [f"{s}: {c}" for s, c in captions]) + "\n")


def build_scope(rc, outdir, title, data, excl, U=None, F=None, cov_groups=None, pair_map=False):
    """Everything for one scope (a sequence, or the pooled set) into <outdir>/figures and <outdir>/tables."""
    if not data:
        return
    figdir, tabdir = os.path.join(outdir, "figures"), os.path.join(outdir, "tables")
    captions, extras = [], rc.variants(data)
    steps = [lambda: fig_safety(rc, figdir, title, data, excl, extras, captions),
             lambda: fig_ecdf(rc, figdir, title, data, excl, extras, captions),
             lambda: fig_paired(rc, figdir, title, data, excl, extras, captions),
             lambda: fig_absolute(rc, figdir, title, data, excl, extras, captions),
             lambda: fig_joints(rc, figdir, title, data, excl, extras, captions),
             lambda: fig_masking(rc, figdir, title, data, U, excl, extras, captions),
             lambda: fig_ablation(rc, figdir, title, data, excl, extras, captions),
             lambda: fig_c2(rc, figdir, title, data, F, extras, captions),
             lambda: fig_pair_heatmap(rc, figdir, title, data, extras, captions) if pair_map else None,
             lambda: fig_coverage(rc, figdir, title, cov_groups, captions) if cov_groups else None,
             lambda: build_tables(rc, tabdir, title, data, excl)]
    for step in steps:
        try:
            step()
        except Exception as e:   # one broken figure must not lose the others
            print(f"  [figs] {title}: skipped one item: {type(e).__name__}: {e}")
    write_captions(figdir, captions)
    print(f"  [figs] {title}: {len(captions)} figures -> {figdir}")
