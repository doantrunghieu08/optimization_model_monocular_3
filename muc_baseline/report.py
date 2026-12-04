"""Bảng so sánh MUC với các phương pháp GVHMR đã chạy, trên CÙNG các cặp camera (cùng mono, frame, mask).

  venv311/bin/python -m muc_baseline.report --root output_gvhmr/method_comparison \\
      --out-name '{seq}_muc_ext' --ref-name '{seq}_convex_ext' [--seq 013_grappling2 ...]

Mỗi sequence: trung bình PA-MPJPE / MPJPE / MBLE / Accel (mm) trên các cặp có ở cả hai thư mục, số cặp
PA tốt hơn mono, và độ lệch mono giữa hai lần chạy (phải bằng 0: cùng pose export, cùng frame, cùng chấm).
Cuối cùng: gộp mọi sequence (trung bình theo cặp và trung bình của các trung bình sequence).
Ghi <root>/muc_report.md và <root>/muc_report.csv.
"""
import argparse
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS = (("pa", "PA-MPJPE"), ("mpjpe", "MPJPE"), ("mble", "MBLE"), ("accel", "Accel"))
KEY = ["person", "master", "slave"]


def load(folder):
    files = sorted(Path(folder).glob("results_w*.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    return df[df.status.astype(str).str.startswith("ok")]


def sequences(root, out_name):
    pat = re.compile("^" + re.escape(out_name).replace(re.escape("{seq}"), "(.+)") + "$")
    return sorted(m.group(1) for p in Path(root).iterdir() if p.is_dir() and (m := pat.match(p.name)))


def seq_rows(seq, muc, ref, mask):
    """[(method, {metric: mean}, wins, n)] on the common pairs, and the mono gap between the two runs."""
    m = muc[muc["mask"] == mask].drop_duplicates(KEY + ["method"])
    wide = {meth: g.set_index(KEY) for meth, g in m.groupby("method", sort=False)}
    gap = None
    if ref is not None and len(ref):
        r = ref[ref["mask"] == mask].drop_duplicates(KEY + ["method"])
        for meth, g in r.groupby("method", sort=False):
            wide.setdefault(meth, g.set_index(KEY))
    common = sorted(set.intersection(*(set(w.index) for w in wide.values()))) if wide else []
    if not common:
        return [], None, 0
    muc_w = wide[next(iter(m.method))].loc[common]
    if ref is not None and len(ref):
        ref_w = wide[next(meth for meth in wide if meth not in set(m.method))].loc[common] \
            if any(meth not in set(m.method) for meth in wide) else None
        if ref_w is not None:
            gap = max(float((muc_w[f"{k}_mono"] - ref_w[f"{k}_mono"]).abs().max()) for k, _ in METRICS)
            gap = (gap, int((muc_w["frames"] != ref_w["frames"]).sum()))
    rows = [("mono", {k: float(muc_w[f"{k}_mono"].mean()) for k, _ in METRICS}, None, len(common))]
    for meth, w in wide.items():
        w = w.loc[common]
        rows.append((meth, {k: float(w[k].mean()) for k, _ in METRICS}, int((w.pa < w.pa_mono).sum()), len(common)))
    return rows, gap, len(common)


def markdown_table(rows):
    lines = ["| Phương pháp | " + " | ".join(n for _, n in METRICS) + " | PA tốt hơn mono |",
             "|---|" + "---|" * (len(METRICS) + 1)]
    for meth, vals, wins, n in rows:
        lines.append(f"| {meth} | " + " | ".join(f"{vals[k]:.2f}" for k, _ in METRICS)
                     + f" | {'—' if wins is None else f'{wins}/{n}'} |")
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--root", default="output_gvhmr/method_comparison")
    ap.add_argument("--out-name", default="{seq}_muc_ext", help="thư mục kết quả MUC")
    ap.add_argument("--ref-name", default="{seq}_convex_ext", help="thư mục kết quả GVHMR để so ('' = không so)")
    ap.add_argument("--seq", nargs="+", help="mặc định: mọi sequence có thư mục MUC trong --root")
    a = ap.parse_args()
    root = Path(a.root) if Path(a.root).is_absolute() else ROOT / a.root
    seqs = a.seq or sequences(root, a.out_name)
    lines = ["# MUC so với các phương pháp GVHMR (cùng cặp, cùng mono)", "",
             f"MUC: `{a.out_name}`, so với: `{a.ref_name or '-'}` trong `{root}`. Đơn vị mm.", ""]
    long, per_seq = [], []
    for seq in seqs:
        muc = load(root / a.out_name.format(seq=seq))
        if muc is None or not len(muc):
            lines += [f"## {seq}", "", "chưa có kết quả MUC (ok)", ""]
            continue
        ref = load(root / a.ref_name.format(seq=seq)) if a.ref_name else None
        mask = "masked" if (muc["mask"] == "masked").any() else "unmasked"
        rows, gap, n = seq_rows(seq, muc, ref, mask)
        lines += [f"## {seq} ({mask}, {n} cặp chung)", ""]
        if not rows:
            lines += ["không có cặp chung", ""]
            continue
        lines += markdown_table(rows) + [""]
        if gap is not None:
            ok = gap[0] < 1e-3 and gap[1] == 0   # ~1e-5 mm giữa hai máy khác nhau là sai số dấu phẩy động
            lines += [f"Mono giữa hai lần chạy: lệch tối đa {gap[0]:.2e} mm, {gap[1]} cặp khác số frame"
                      + (" (khớp)." if ok else " — KHÁC: hai lần chạy không cùng frame/chấm, so sánh không hợp lệ."), ""]
        for meth, vals, wins, cnt in rows:
            long.append({"sequence": seq, "mask": mask, "method": meth, "pairs": cnt, "pa_wins": wins, **vals})
        per_seq.append(seq)
    if long:
        df = pd.DataFrame(long)
        df.to_csv(root / "muc_report.csv", index=False)
        if len(per_seq) > 1:
            macro = df.groupby("method", sort=False)[[k for k, _ in METRICS]].mean()
            pairs = df.groupby("method", sort=False)["pairs"].sum()
            micro = df.assign(**{k: df[k] * df.pairs for k, _ in METRICS}).groupby("method", sort=False)[
                [k for k, _ in METRICS]].sum().div(pairs, axis=0)
            for title, t in (("Gộp theo cặp (mỗi cặp một phiếu)", micro), ("Trung bình của các sequence", macro)):
                lines += [f"## {title}: {len(per_seq)} sequence, {int(pairs.iloc[0])} cặp", ""]
                lines += markdown_table([(meth, t.loc[meth].to_dict(), None, int(pairs[meth])) for meth in t.index])
                lines += [""]
    text = "\n".join(lines)
    (root / "muc_report.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\n-> {root / 'muc_report.md'}")


if __name__ == "__main__":
    main()
