#!/usr/bin/env python3
"""Xem nhanh mot sequence DANG CHAY (khong dung toi pipeline): doc results_w*.csv cua bo chinh (<seq>_convex_ext),
ablation (<seq>_abl_ext) va do nhay (<seq>_sens_ext), so moi bien the voi convex_l2 cua bo chinh tren CUNG cac cap
da xong. In chu khong dau de hien dung ca trong tmux khong bat UTF-8.

  venv311/bin/python peek_progress.py 001_grappling2                  # PA, MPJPE, MBLE, Accel tong
  venv311/bin/python peek_progress.py 001_grappling2 --joints         # them PA-MPJPE / MPJPE theo 13 khop
  venv311/bin/python peek_progress.py 001_grappling2 --joints --mask unmasked --metric pa

Bang day du (CI, hinh) sau khi chay xong: run_c123.py (report_all_methods: joints_*, joints_var_*).
"""
import argparse
import csv
import glob
import json
import statistics as st

METS = ("pa", "mpjpe", "mble", "accel")
JOINTS = ("neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
JNAME = {"neck": "neck(mid-sh)", "left_shoulder": "L shoulder", "right_shoulder": "R shoulder",
         "left_elbow": "L elbow", "right_elbow": "R elbow", "left_wrist": "L wrist", "right_wrist": "R wrist",
         "left_hip": "L hip", "right_hip": "R hip", "left_knee": "L knee", "right_knee": "R knee",
         "left_ankle": "L ankle", "right_ankle": "R ankle"}
SHORT = {"use_prior=false": "prior", "conf_2d_power=0": "conf2d", "occluded_joint_weight=1.0": "occl",
         "depth_outlier_weight=1.0": "depth", "lambda_accel=0": "temp0", "smooth_root=false": "root",
         "fk_project=false": "fk", "static_orientation=false": "noSO3", "lambda_accel=0.25": "la.25",
         "lambda_accel=4": "la4", "lambda_ori_accel=1": "lo1", "lambda_ori_accel=16": "lo16",
         "naive": "naive", "adaptive_naive": "adapt", "convex_l2": "convex"}


def load(d, mask):
    """({(method, person, master, slave): row ok}, {cap da co dong nao}, units_total, so worker)."""
    ok, units = {}, set()
    files = glob.glob(f"{d}/results_w*.csv")
    for f in files:
        for r in csv.DictReader(open(f, encoding="utf-8")):
            u = (r["person"], r["master"], r["slave"])
            units.add(u)
            if r.get("status") == "ok" and r.get("mask") == mask:
                ok[(r["method"],) + u] = r
    try:
        total = json.load(open(f"{d}/run_meta.json"))["units_total"]
    except (OSError, ValueError, KeyError):
        total = None
    return ok, units, total, len(files)


def short(m):
    ov = m.partition("@")[2]
    return SHORT.get(ov or m, (ov or m)[:7])


def val(r, col):
    try:
        x = float(r[col])
    except (KeyError, TypeError, ValueError):
        return None
    return x if x == x else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return st.mean(xs) if xs else None


def cell(x, w=8, sign=False):
    if x is None:
        return f"{'-':>{w}s}"
    if sign:
        return f"{'0.00':>{w}s}" if abs(x) < 0.005 else f"{x:+{w}.2f}"
    return f"{x:{w}.2f}"


def progress(stage, units, total, rows, nw):
    secs = [float(r["seconds"]) for r in rows.values() if r.get("seconds")]
    eta = ""
    if secs and total and nw and len(units) < total:
        eta = f", con khoang {(total - len(units)) * st.mean(secs) / nw / 60:.0f} phut ({nw} worker)"
    print(f"\n== {stage}: {len(units)}/{total or '?'} cap da xong{eta}")


def overall(rows, ref, methods):
    print(f"{'phuong phap':34s} {'n':>4s} " + " ".join(f"{m.upper():>7s} {'d' + m:>8s}" for m in METS))
    allu = sorted({k[1:] for k in rows if k[1:] in ref})
    if allu:
        print(f"{'convex_l2 (bo chinh, cung cap)':34s} {len(allu):4d} "
              + " ".join(f"{cell(mean(val(ref[u], m) for u in allu), 7)} {'':>8s}" for m in METS))
        print(f"{'mono (cung cap)':34s} {len(allu):4d} "
              + " ".join(f"{cell(mean(val(ref[u], m + '_mono') for u in allu), 7)} {'':>8s}" for m in METS))
    for meth in methods:
        us = [k[1:] for k in rows if k[0] == meth and k[1:] in ref]
        if not us:
            continue
        cells = []
        for m in METS:
            v = mean(val(rows[(meth,) + u], m) for u in us)
            d = mean((lambda a, b: None if a is None or b is None else a - b)(val(rows[(meth,) + u], m), val(ref[u], m))
                     for u in us)
            cells.append(f"{cell(v, 7)} {cell(d, 8, True)}")
        print(f"{meth.replace('convex_l2@', ''):34s} {len(us):4d} " + " ".join(cells))


def joints_abs(rows, methods, met):
    """Bo chinh: sai so tuyet doi theo khop (mono + moi phuong phap) tren cac cap co du moi phuong phap."""
    us = sorted({k[1:] for k in rows if all((m,) + k[1:] in rows for m in methods)})
    print(f"\n   {met.upper()} theo khop (mm), {len(us)} cap co du {len(methods)} phuong phap")
    print(f"   {'khop':13s}{'mono':>8s}" + "".join(f"{short(m):>8s}" for m in methods))
    for j in JOINTS:
        mono = mean(val(rows[(methods[0],) + u], f"{met}_mono_{j}") for u in us)
        print(f"   {JNAME[j]:13s}{cell(mono)}" + "".join(cell(mean(val(rows[(m,) + u], f"{met}_{j}") for u in us))
                                                     for m in methods))


def joints_delta(rows, ref, methods, met):
    """Bien the: delta theo khop so voi convex_l2 cua bo chinh, tren cac cap co convex_l2 va moi bien the."""
    us = sorted({k[1:] for k in rows if k[1:] in ref and all((m,) + k[1:] in rows for m in methods)})
    print(f"\n   {met.upper()} theo khop: d = bien the - convex_l2 (mm, duong = te hon), {len(us)} cap")
    print(f"   {'khop':13s}{'convex':>8s}" + "".join(f"{short(m):>8s}" for m in methods))
    for j in JOINTS:
        c = f"{met}_{j}"
        line = f"   {JNAME[j]:13s}{cell(mean(val(ref[u], c) for u in us))}"
        for m in methods:
            line += cell(mean(None if val(rows[(m,) + u], c) is None or val(ref[u], c) is None
                              else val(rows[(m,) + u], c) - val(ref[u], c) for u in us), 8, True)
        print(line)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("seq")
    ap.add_argument("--mask", default="masked", choices=("masked", "unmasked"))
    ap.add_argument("--root", default="output_gvhmr/method_comparison")
    ap.add_argument("--main", default="convex_l2")
    ap.add_argument("--joints", action="store_true", help="them bang PA-MPJPE / MPJPE theo 13 khop")
    ap.add_argument("--metric", choices=("pa", "mpjpe", "both"), default="both", help="chi so theo khop (--joints)")
    a = ap.parse_args(argv)
    jm = ("pa", "mpjpe") if a.metric == "both" else (a.metric,)

    main_rows, main_units, main_total, _ = load(f"{a.root}/{a.seq}_convex_ext", a.mask)
    ref = {k[1:]: r for k, r in main_rows.items() if k[0] == a.main}
    print(f"{a.seq}  [{a.mask}]  {a.main} cua bo chinh: {len(ref)} cap ok / {main_total or '?'} cap")
    if a.joints and main_rows:
        ms = [m for m in ("naive", "adaptive_naive", a.main) if any(k[0] == m for k in main_rows)]
        ms += sorted({k[0] for k in main_rows} - set(ms))
        print("\n== bo chinh")
        for met in jm:
            joints_abs(main_rows, ms, met)
    for stage in ("abl", "sens"):
        d = f"{a.root}/{a.seq}_{stage}_ext"
        rows, units, total, nw = load(d, a.mask)
        if not units:
            print(f"\n== {stage}: chua bat dau")
            continue
        progress(stage, units, total, rows, nw)
        methods = sorted({k[0] for k in rows})
        overall(rows, ref, methods)
        if a.joints:
            for met in jm:
                joints_delta(rows, ref, methods, met)
    if a.joints:
        print("\nVen tat: " + ", ".join(f"{v}={k}" for k, v in SHORT.items() if v not in ("naive", "convex")))
    print("\nd = phuong phap - convex_l2 tren cung cap (duong = te hon). Mm; Accel mm/frame^2.")


if __name__ == "__main__":
    main()
