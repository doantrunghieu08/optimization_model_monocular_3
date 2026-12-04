"""Bảng thực nghiệm cho 3 đóng góp (C1, C2, C3) từ các thư mục run_method_comparison.

  C1  AOTR an toàn hơn naive / adaptive_naive: MG, WG10, HR@0, HR@1, HBR cho PA/MPJPE/MBLE/ACCEL,
      và hiệu AOTR - baseline với CI95 bootstrap theo cụm (person, master).
  C2  Chọn slave TRƯỚC khi dung hợp, không cần GT: theo độ rung (jitter) 2D->3D của slave, độ bất đồng
      mono (nhiều nhất / ít nhất), confidence 2D; so với chọn ngẫu nhiên và oracle, Δ so với ngẫu nhiên có
      CI95 bootstrap theo master; luật tỉ lệ jitter slave/master với CI95 của tỉ lệ cặp hỏng.
  C3  Giao thức đánh giá: (a) chỉ số rủi ro đổi thứ hạng so với MG;
      (b) HOE = MPJPE(khung camera, extrinsic thật, EXT=1) - MPJPE(xoay khớp theo GT, EXT=0), cùng cặp.

Chỉ dùng hàng status=ok, mask=masked, method in (aotr, naive, adaptive_naive).
--main <pp> thay aotr bằng phương pháp chính khác (mặc định aotr), vd. --main convex_l2: mọi bảng so
<pp> với naive / adaptive_naive, và các nhãn khác (vd. convex_l2@static_orientation=false) vào ABLATION
so với <pp>. Nhãn "AOTR" trong bảng đổi theo; với --gvhmr, --txt mặc định là report_all_<pp>.txt.
Các master có MPJPE mono > 3 x trung vị của sequence bị loại khỏi MPJPE (dấu hiệu extrinsic sai),
PA vẫn giữ (PA căn Procrustes nên không phụ thuộc extrinsic).

Không cần đủ mọi cặp camera: một cặp (person, master, slave) được dùng khi có đủ 3 phương pháp
(status=ok); cặp thiếu/lỗi chỉ bị bỏ, và bảng "Độ phủ" cho biết thiếu bao nhiêu, thiếu ở camera nào.

Tổng hợp mọi sequence (tự dò output/method_comparison/*: run_meta.json ext=true -> EXT=1, ext=false
-> EXT=0 cho C3b, analysis/prefusion_features_<seq>.csv cho C2; nhiều thư mục EXT=1 cùng sequence
-> lấy thư mục mới nhất, in ra để kiểm tra; --seq/--noext/--feats ghi đè):
  venv311/bin/python output/method_comparison/analysis/scripts/report_c123.py --auto \
    --txt output/method_comparison/analysis/report_c123_all.txt
  (--only 001_mma5 003_mma5 ... để giới hạn; --skip-dir 001_mma5_ext ... để bỏ thư mục)

C1-J: MPJPE / PA-MPJPE theo 13 khớp (neck = trung điểm 2 vai, 2 vai, 2 khuỷu, 2 cổ tay, 2 hông,
2 gối, 2 cổ chân) cho từng sequence, GỘP và MACRO; cần results_w*.csv do runner bản mới ghi.

ĐỘ PHỦ FRAME: với mỗi cặp, % frame GT bị tracker bỏ sót (ở master, ở cặp), bị identity mask loại
và được chấm; theo người, sequence, GỘP, MACRO. Đủ cột khi chạy bằng runner bản mới (coverage.json);
dữ liệu cũ chỉ cho tỉ lệ mask/frame-cả-2-track (suy từ số frame hàng masked và unmasked).

MASKED vs UNMASKED: cùng cặp, chấm có/không lọc identity mask (frame track bám nhầm người);
MG/WG10/HR@1 từng pp, hiệu AOTR − baseline ở bản unmasked (CI95 cụm), theo sequence, GỘP, MACRO.

ABLATION: mọi nhãn phương pháp khác 3 pp chính trong results (vd. aotr@fixed_alpha=0.5,
naive@use_aotr_stability=false) được so với AOTR đầy đủ trên cùng cặp, theo sequence, GỘP và MACRO.

Phần GỘP: C1, C2, C3a, C3b trên mọi cặp (cụm bootstrap = (sequence, person, master)), bảng sai số
tuyệt đối, và trung bình MACRO (mỗi sequence trọng số bằng nhau) để sequence nhiều cặp không chi phối.

HÌNH VÀ BẢNG CHO BÀI BÁO (report_figs.py; toàn tiếng Anh, vector SVG + PDF, bảng LaTeX booktabs + CSV):
  --out-dir DIR gom MỌI tệp của report vào một thư mục:
    DIR/report.txt                      bản chữ (như trước)
    DIR/<sequence>/figures, tables      báo cáo riêng từng sequence (hành động)
    DIR/all/figures, tables             báo cáo chung mọi sequence (kèm fig11 so giữa các sequence)
    <...>/figures/captions.txt          chú thích đề xuất cho từng hình
  Với --gvhmr, mặc định DIR = <ROOT>/analysis/report_<main>; thêm --no-figs để chỉ in bảng chữ.
  Hình: fig1 an toàn (MG/WG10/HR@1 + CI95), fig2 ECDF gain, fig3 scatter từng cặp, fig4 sai số tuyệt đối,
  fig5 theo khớp, fig6 masked/unmasked, fig7 ablation, fig8 chọn slave (C2), fig9 bản đồ master-slave,
  fig10 độ phủ frame, fig11 theo sequence.

GVHMR (kết quả ở output_gvhmr/, không bao giờ trộn với WHAM; đầu vào đọc từ run_meta.input_model):
  venv311/bin/python output/method_comparison/analysis/scripts/report_c123.py --gvhmr
  -> output_gvhmr/method_comparison/analysis/report_all.txt

Ví dụ chỉ định tay:
  venv311/bin/python output/method_comparison/analysis/scripts/report_c123.py \
    --seq 001_mma5 output/method_comparison/001_mma5_ext \
    --seq 003_mma5 output/method_comparison/003_mma5_ext \
    --seq 025_grappling2 output/method_comparison/025_grappling2_ext \
    --noext 001_mma5 output/method_comparison/001_mma5 \
    --feats 001_mma5 output/method_comparison/analysis/prefusion_features_001_mma5.csv \
    --feats 003_mma5 output/method_comparison/analysis/prefusion_features_003_mma5.csv \
    --feats 025_grappling2 output/method_comparison/analysis/prefusion_features_025_grappling2.csv \
    --txt output/method_comparison/analysis/report_c123.txt
"""
import argparse, collections, csv, glob, json, os, sys
import numpy as np

BASES = ("naive", "adaptive_naive")
# Phương pháp chính (cột đầu của mọi bảng, mốc so của ABLATION); đổi bằng --main (set_main).
MAIN = "aotr"
METHODS = (MAIN,) + BASES
LBL = "AOTR"   # nhãn trong câu chữ của report
INPUT_LBL = "WHAM"   # mô hình đầu vào (mono), "GVHMR" khi --gvhmr
SHORT = {"convex_l2": "convex"}   # tên ngắn cho tiêu đề cột hẹp


def set_main(name):
    global MAIN, METHODS, LBL
    if name in BASES:
        raise SystemExit(f"--main {name}: phải khác hai baseline {BASES}")
    MAIN, METHODS = name, (name,) + BASES
    LBL = "AOTR" if name == "aotr" else name


def head(w):
    """Tên phương pháp chính cho tiêu đề cột rộng w ký tự, chừa ít nhất một dấu cách với cột trước."""
    name = MAIN if len(MAIN) < w else SHORT.get(MAIN, MAIN)
    return name[:w - 1]
METRICS = ("pa", "mpjpe", "mble", "accel")
TAU = 1.0
OUTLIER_FACTOR = 3.0
PERSON = {"a1": "aria01", "a2": "aria02"}
WHAM_ROOT, GVHMR_ROOT = "output/method_comparison", "output_gvhmr/method_comparison"
# Theo khớp (cột <met>_mono_<joint>, <met>_<joint> do run_method_comparison ghi; neck = trung điểm 2 vai).
JOINTS = ("neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
          "left_wrist", "right_wrist", "left_hip", "right_hip",
          "left_knee", "right_knee", "left_ankle", "right_ankle")
JMETRICS = ("pa", "mpjpe")


# ----------------------------------------------------------------------------- load
def load_dir(d, mask="masked", quiet=False):
    """{(person, master, slave): {method: {metric: gain, metric_mono: value}}} + info.
    mask: "masked" (chính, bỏ frame track bám nhầm người) hoặc "unmasked" (mọi frame cả 2 track phủ)."""
    data, tags = collections.defaultdict(dict), collections.defaultdict(set)
    status = collections.Counter()
    for f in sorted(glob.glob(f"{d}/results_w*.csv")):
        for r in csv.DictReader(open(f)):
            status[str(r.get("status", ""))[:150]] += 1
            # Mọi nhãn phương pháp được đọc: 3 pp chính + biến thể ablation (vd. aotr@fixed_alpha=0.5).
            if r.get("status") != "ok" or r.get("mask") != mask or not r.get("method"):
                continue
            k = (r["person"], r["master"], r["slave"])
            if r["method"] in data[k]:
                continue  # same pair from another split: keep the first
            rec = {}
            for m in METRICS:
                rec[m + "_mono"] = float(r[m + "_mono"])
                rec[m] = rec[m + "_mono"] - float(r[m])  # gain: > 0 = fusion better than mono
            for m in JMETRICS:  # theo khớp: chỉ có ở kết quả chạy bằng runner bản mới
                for j in JOINTS:
                    try:
                        mono, fused = float(r[f"{m}_mono_{j}"]), float(r[f"{m}_{j}"])
                    except (KeyError, TypeError, ValueError):
                        continue
                    if np.isfinite(mono) and np.isfinite(fused):
                        rec[f"{m}@{j}_mono"], rec[f"{m}@{j}"] = mono, mono - fused
            data[k][r["method"]] = rec
            tags[r["method"]].add(r.get("config_sha") or f"commit:{r.get('commit')}")
    data = {k: v for k, v in data.items() if all(m in v for m in METHODS)}
    bad = {s: n for s, n in status.items() if s != "ok" and not s.startswith("skip")}
    if bad and not quiet:
        print(f"  [{d}] hàng lỗi: " + "; ".join(f"{n} x {s}" for s, n in sorted(bad.items(), key=lambda x: -x[1])[:3]))
    return data, tags


def mpjpe_outlier_masters(data):
    per = collections.defaultdict(list)
    for k, v in data.items():
        per[k[:2]].append(v[MAIN]["mpjpe_mono"])
    med = {c: float(np.median(x)) for c, x in per.items()}
    seq_med = float(np.median(list(med.values())))
    return {c: m for c, m in med.items() if m > OUTLIER_FACTOR * seq_med}, seq_med


# ----------------------------------------------------------------------------- metrics
def metrics(g):
    g = np.asarray(g, float); n = len(g); k = max(1, n // 10)
    ben, harm = np.maximum(g, 0).sum(), np.maximum(-g, 0).sum()
    # HBR = harm/benefit. 0/0 (không lợi, không hại) -> nan (hiển thị N/A); x/0 với x>0 -> inf (chỉ có hại).
    hbr = harm / ben if ben > 0 else (np.inf if harm > 0 else np.nan)
    return {"MG": g.mean(), "WG10": np.sort(g)[:k].mean(), "HR0": 100 * (g < 0).mean(),
            "HR1": 100 * (g < -TAU).mean(), "HBR": hbr}


def fmt_hbr(v, w=8):
    """N/A cho 0/0 (không lợi, không hại); ∞ khi có hại mà lợi = 0; còn lại là số."""
    if np.isnan(v):
        return f"{'N/A':>{w}s}"
    if np.isinf(v):
        return f"{'∞':>{w}s}"
    return f"{v:{w}.3f}"


def cluster_bootstrap(clusters, fn, B=2000, seed=0):
    """clusters: list of arrays (rows = pairs). fn(rows) -> vector. Returns observed, lo, hi."""
    rng = np.random.default_rng(seed)
    obs = np.asarray(fn(np.concatenate(clusters)))
    bs = np.array([fn(np.concatenate([clusters[i] for i in rng.integers(0, len(clusters), len(clusters))]))
                   for _ in range(B)])
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return obs, lo, hi


def sig(lo, hi, better_positive=True):
    if better_positive:
        return "*" if lo > 0 else ("(-)" if hi < 0 else "")
    return "*" if hi < 0 else ("(+)" if lo > 0 else "")


def coverage(d, data):
    """(units_total, pairs đủ 3 pp, {camera: số unit lỗi}) — unit = (person, master, slave)."""
    try:
        total = int(json.load(open(f"{d}/run_meta.json")).get("units_total") or 0)
    except (OSError, ValueError):
        total = 0
    bad = collections.Counter()
    seen_bad = set()
    for f in sorted(glob.glob(f"{d}/results_w*.csv")):
        for r in csv.DictReader(open(f)):
            st = str(r.get("status", ""))
            k = (r["person"], r["master"], r["slave"])
            if st != "ok" and not st.startswith("skip") and k not in data and k not in seen_bad:
                seen_bad.add(k); bad[r["master"]] += 1; bad[r["slave"]] += 1
    return total, len(data), bad


# ----------------------------------------------------------------------------- độ phủ frame
FCOV = ("gt_frames", "master_track_frames", "slave_track_frames", "paired_frames", "mask_excluded", "evaluated")


def _num(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if np.isfinite(x) else None


def load_frame_cov(d, keys):
    """{(person, master, slave): {G, M, S, P, X, E}} cho các cặp trong keys (đủ 3 pp).

    Bản runner mới ghi cột coverage (từ coverage.json của evaluator): G = frame có GT của người đó,
    M/S = frame có GT mà track master/slave phủ, P = frame cả 2 track phủ và có GT, X = bị identity
    mask loại, E = được chấm. Dữ liệu cũ chỉ có 'frames' của hàng masked (E) và unmasked (= P),
    nên X = P - E còn G, M, S = None (N/A). Lấy hàng của pp chính (mọi pp chấm cùng tập frame)."""
    rows = {}
    for f in sorted(glob.glob(f"{d}/results_w*.csv")):
        for r in csv.DictReader(open(f)):
            if r.get("status") != "ok" or r.get("method") != MAIN:
                continue
            k = (r["person"], r["master"], r["slave"])
            if k in keys:
                rows.setdefault(k, {}).setdefault(r.get("mask"), r)
    cov = {}
    for k, by in rows.items():
        m, u = by.get("masked"), by.get("unmasked")
        if m is None:
            continue
        c = {"G": _num(m.get("gt_frames")), "M": _num(m.get("master_track_frames")),
             "S": _num(m.get("slave_track_frames")), "P": _num(m.get("paired_frames")),
             "X": _num(m.get("mask_excluded")), "E": _num(m.get("evaluated"))}
        if c["E"] is None:
            c["E"] = _num(m.get("frames"))
        if c["P"] is None and u is not None:
            c["P"] = _num(u.get("frames"))
        if c["X"] is None and c["P"] is not None and c["E"] is not None:
            c["X"] = c["P"] - c["E"]
        cov[k] = c
    return cov


def _fcov_stats(units):
    """Tổng frame trên các cặp (mỗi cặp = một (person, master, slave), như trọng số của các bảng sai số)."""
    def tot(key, sub=None):
        us = sub if sub is not None else units
        vals = [u[key] for u in us]
        return None if not vals or any(v is None for v in vals) else float(sum(vals))
    g = tot("G")
    st = {"n": len(units), "G": g, "P": tot("P"), "X": tot("X"), "E": tot("E"),
          "M": tot("M"), "S": tot("S")}
    pct = lambda a, b: None if a is None or not b else 100.0 * a / b
    st["miss_master"] = pct(None if g is None or st["M"] is None else g - st["M"], g)
    st["miss_pair"] = pct(None if g is None or st["P"] is None else g - st["P"], g)
    st["mask_g"] = pct(st["X"], g)
    st["eval_g"] = pct(st["E"], g)
    st["mask_p"] = pct(st["X"], st["P"])
    per = [100.0 * u["E"] / u["G"] for u in units if u["G"] and u["E"] is not None]
    st["eval_min"] = min(per) if per and len(per) == len(units) else None
    st["E_mean"] = st["E"] / len(units) if st["E"] is not None and units else None
    return st


def _fp(v, w=8):
    return f"{'N/A':>{w}s}" if v is None else f"{v:{w}.1f}"


FCOV_HEAD = (f"{'':22s}{'cặp':>5s}{'GT/cặp':>8s} |{'sót@M%':>8s}{'sót@cặp%':>9s}{'mask%':>8s}{'chấm%':>8s}"
             f"{'chấm min%':>10s} |{'mask/cặp2track%':>16s}{'frame chấm/cặp':>15s}")


def _fcov_row(label, st):
    g = None if st["G"] is None or not st["n"] else st["G"] / st["n"]
    return (f"  {label:20s}{st['n']:5d}{_fp(g)} |{_fp(st['miss_master'])}{_fp(st['miss_pair'], 9)}"
            f"{_fp(st['mask_g'])}{_fp(st['eval_g'])}{_fp(st['eval_min'], 10)} |{_fp(st['mask_p'], 16)}"
            f"{_fp(st['E_mean'], 15)}")


FCOV_NOTE = ("  (% của frame GT; sót@M = track master không có người, sót@cặp = master HOẶC slave không có,\n"
             "   mask = bị identity mask loại, chấm = được tính MPJPE/PA = 100 - sót@cặp - mask.\n"
             "   N/A = kết quả từ runner bản cũ, chưa có cột coverage: chỉ biết mask/cặp2track và số frame chấm.)")


def frame_cov_table(name, cov, out):
    """Độ phủ frame của một sequence, theo người và tổng."""
    out(f"\n### ĐỘ PHỦ FRAME — {name}")
    if not cov:
        out(f"  (không có hàng {MAIN} masked để đếm frame)")
        return
    out(FCOV_HEAD)
    by_p = collections.defaultdict(list)
    for k, c in cov.items():
        by_p[k[0]].append(c)
    for p in sorted(by_p):
        out(_fcov_row(p, _fcov_stats(by_p[p])))
    if len(by_p) > 1:
        out(_fcov_row("tất cả", _fcov_stats(list(cov.values()))))
    out(FCOV_NOTE)


def frame_cov_summary(covs, out):
    """covs: [(name, cov)]. Từng sequence, GỘP (tổng frame mọi cặp) và MACRO (TB các sequence)."""
    out("\n### ĐỘ PHỦ FRAME — theo sequence, GỘP và MACRO")
    out(FCOV_HEAD)
    per = []
    for name, cov in covs:
        if cov:
            st = _fcov_stats(list(cov.values()))
            per.append(st)
            out(_fcov_row(name, st))
    if len(per) > 1:
        out(_fcov_row("GỘP (tổng frame)", _fcov_stats([c for _, cov in covs for c in cov.values()])))
        mac = {}
        for key in ("miss_master", "miss_pair", "mask_g", "eval_g", "mask_p", "E_mean"):
            vals = [st[key] for st in per if st[key] is not None]
            mac[key] = float(np.mean(vals)) if vals else None
        n_full = sum(st["eval_g"] is not None for st in per)
        out(f"  {'MACRO (TB sequence)':20s}{'':5s}{'':8s} |{_fp(mac['miss_master'])}{_fp(mac['miss_pair'], 9)}"
            f"{_fp(mac['mask_g'])}{_fp(mac['eval_g'])}{'':10s} |{_fp(mac['mask_p'], 16)}{_fp(mac['E_mean'], 15)}"
            + (f"   (cột %GT: {n_full}/{len(per)} sequence có số liệu)" if n_full < len(per) else ""))
    out(FCOV_NOTE)


def run_input_model(d):
    """'gvhmr' / 'wham' from <dir>/run_meta.json (runs older than the key are WHAM)."""
    try:
        with open(f"{d}/run_meta.json") as f:
            return json.load(f).get("input_model") or "wham"
    except (OSError, ValueError):
        return None


def discover(root, only=None, skip=(), input_model="wham"):
    """-> ({seq: ext_dir}, {seq: noext_dir}, {seq: feats_csv}, notes)."""
    ext, noext, notes = collections.defaultdict(list), {}, []
    for meta in sorted(glob.glob(f"{root}/*/run_meta.json")):
        d = os.path.dirname(meta)
        if os.path.basename(d) in skip:
            continue
        try:
            m = json.load(open(meta))
        except ValueError:
            continue
        if not set(METHODS) <= set(m.get("methods") or []):
            continue  # needs the 3 main methods; extra labels (ablation variants) are fine
        seq = os.path.splitext(os.path.basename(str(m.get("brute") or d)))[0]
        if only and seq not in only:
            continue
        if (m.get("input_model") or "wham") != input_model:
            notes.append(f"BỎ QUA {os.path.basename(d)}: đầu vào {m.get('input_model') or 'wham'}, "
                         f"report này là {input_model}")
            continue
        if not glob.glob(f"{d}/results_w*.csv"):
            continue
        if m.get("ext") is True:
            ext[seq].append(d)
        elif m.get("ext") is False:
            noext.setdefault(seq, d)
    chosen = {}
    for seq, ds in ext.items():
        ds.sort(key=lambda d: os.path.getmtime(f"{d}/run_meta.json"))
        chosen[seq] = ds[-1]
        if len(ds) > 1:
            notes.append(f"{seq}: {len(ds)} thư mục EXT=1 {[os.path.basename(x) for x in ds]} -> dùng "
                         f"{os.path.basename(ds[-1])} (mới nhất; đổi bằng --seq hoặc --skip-dir)")
    feats = {s: f for s in chosen if os.path.isfile(f := f"{root}/analysis/prefusion_features_{s}.csv")}
    return chosen, {s: d for s, d in noext.items() if s in chosen}, feats, notes


def abs_table(title, datasets, out):
    """datasets: [(name, data, excl)]. Sai số tuyệt đối (mm) + MACRO."""
    out(f"\n### {title}: sai số tuyệt đối (mm), thấp hơn = tốt hơn")
    out(f"  {'sequence':18s}{'n':>5s} |" + "|".join(f"{m.upper():^36s}" for m in METRICS))
    out(f"  {'':18s}{'':5s} |" + "|".join("".join(f"{x:>9s}" for x in ("mono", head(9), "naive", "adapt"))
                                           for _ in METRICS))
    per = {}
    for name, data, excl in datasets:
        cells, row = [], {}
        for met in METRICS:
            ks = [k for k in data if not (met == "mpjpe" and k[:2] in excl)]
            mono = np.mean([data[k][MAIN][met + "_mono"] for k in ks])
            vals = [mono] + [np.mean([data[k][m][met + "_mono"] - data[k][m][met] for k in ks]) for m in METHODS]
            row[met] = vals
            cells.append("".join(f"{v:9.2f}" for v in vals))
        per[name] = row
        out(f"  {name:18s}{len(data):5d} |" + "|".join(cells))
    if len(per) > 1:
        out(f"  {'MACRO (TB sequence)':18s}{'':5s} |" + "|".join(
            "".join(f"{np.mean([per[n][met][i] for n in per]):9.2f}" for i in range(4)) for met in METRICS))


def macro_c1(datasets, out):
    """Mỗi sequence một phiếu: MG/WG10/HR1 của từng pp, trung bình không trọng số + số sequence AOTR thắng."""
    out("\n### C1 MACRO: mỗi sequence trọng số bằng nhau")
    for met in ("pa", "mpjpe"):
        res = {}
        for name, data, excl in datasets:
            ks = [k for k in data if not (met == "mpjpe" and k[:2] in excl)]
            res[name] = {m: metrics([data[k][m][met] for k in ks]) for m in METHODS}
        out(f"  {met.upper()}")
        for crit, hi_better in (("MG", True), ("WG10", True), ("HR1", False)):
            avg = {m: np.mean([res[n][m][crit] for n in res]) for m in METHODS}
            wins = {b: sum((res[n][MAIN][crit] > res[n][b][crit]) if hi_better else
                           (res[n][MAIN][crit] < res[n][b][crit]) for n in res) for b in BASES}
            out(f"    {crit:5s} " + "  ".join(f"{m} {avg[m]:+7.2f}" for m in METHODS) + f"   | {LBL} tốt hơn "
                + ", ".join(f"{b} ở {wins[b]}/{len(res)} seq" for b in BASES))


# ----------------------------------------------------------------------------- masked vs unmasked
MASK_METS = ("pa", "mpjpe")


def _mask_keys(M, U, excl, met):
    return [k for k in M if k in U and not (met == "mpjpe" and k[:2] in excl)]


def mask_table(name, M, U, excl, out, boot=True):
    """Cùng cặp (person, master, slave): kết quả chấm trên frame đã lọc identity mask (masked, chính)
    và trên mọi frame cả 2 track phủ (unmasked, gồm frame track bám nhầm người)."""
    out(f"\n### MASKED vs UNMASKED — {name}")
    if not U:
        out("  (không có hàng unmasked đủ 3 phương pháp)")
        return
    for met in MASK_METS:
        ks = _mask_keys(M, U, excl, met)
        if not ks:
            continue
        out(f"  {met.upper()} n={len(ks)} cặp có cả 2 bản; mono masked {np.mean([M[k][MAIN][met + '_mono'] for k in ks]):.2f}"
            f" | unmasked {np.mean([U[k][MAIN][met + '_mono'] for k in ks]):.2f} mm")
        out(f"    {'method':15s}{'MG m':>8s}{'MG u':>8s}{'WG10 m':>8s}{'WG10 u':>8s}{'HR@1 m':>8s}{'HR@1 u':>8s}")
        for m in METHODS:
            a, b = metrics([M[k][m][met] for k in ks]), metrics([U[k][m][met] for k in ks])
            out(f"    {m:15s}{a['MG']:+8.2f}{b['MG']:+8.2f}{a['WG10']:+8.2f}{b['WG10']:+8.2f}"
                f"{a['HR1']:7.1f}%{b['HR1']:7.1f}%")
        if not boot:
            continue
        by = collections.defaultdict(list)
        for k in ks:
            by[k[:2]].append([U[k][m][met] for m in METHODS])
        cl = [np.array(v) for v in by.values()]
        for bi, bname in enumerate(BASES, start=1):
            def delta(rows, bi=bi):
                x, y = metrics(rows[:, 0]), metrics(rows[:, bi])
                return [x["MG"] - y["MG"], x["WG10"] - y["WG10"], x["HR1"] - y["HR1"]]
            o, lo, hi = cluster_bootstrap(cl, delta, B=1000)
            dm = metrics([M[k][MAIN][met] for k in ks])["MG"] - metrics([M[k][bname][met] for k in ks])["MG"]
            out(f"    unmasked {LBL} − {bname:15s} ΔMG {o[0]:+.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]{sig(lo[0], hi[0]):3s}"
                f" ΔWG10 {o[1]:+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]{sig(lo[1], hi[1]):3s}"
                f" ΔHR@1 {o[2]:+.1f} [{lo[2]:+.1f},{hi[2]:+.1f}]{sig(lo[2], hi[2], False):3s}"
                f" (masked ΔMG {dm:+.2f})")
    out("    (m = masked, u = unmasked; gain > 0 = fusion tốt hơn mono; CI95 bootstrap theo cụm (person, master);"
        f" * = {LBL} tốt hơn có ý nghĩa; kết luận vững nếu dấu Δ giữ nguyên khi bỏ mask)")


def mask_macro(pairs, out):
    """pairs: [(name, M, U, excl)]. MACRO masked vs unmasked + số sequence AOTR thắng baseline ở bản unmasked."""
    pairs = [p for p in pairs if p[2]]
    if len(pairs) < 2:
        return
    out(f"\n### MASKED vs UNMASKED MACRO: {len(pairs)} sequence, mỗi sequence trọng số bằng nhau")
    for met in MASK_METS:
        res = {}
        for name, M, U, excl in pairs:
            ks = _mask_keys(M, U, excl, met)
            if ks:
                res[name] = {(m, v): metrics([D[k][m][met] for k in ks]) for m in METHODS for v, D in (("m", M), ("u", U))}
        if not res:
            continue
        out(f"  {met.upper()}")
        for crit, hi_better in (("MG", True), ("WG10", True), ("HR1", False)):
            avg = lambda m, v: np.mean([res[n][(m, v)][crit] for n in res])
            better = lambda x, y: x > y if hi_better else x < y
            wins = {(b, v): sum(better(res[n][(MAIN, v)][crit], res[n][(b, v)][crit]) for n in res)
                    for b in BASES for v in "mu"}
            f = (lambda x: f"{x:6.1f}%") if crit == "HR1" else (lambda x: f"{x:+7.2f}")
            out(f"    {crit:5s} " + "  ".join(f"{m} {f(avg(m, 'm'))}/{f(avg(m, 'u'))}" for m in METHODS)
                + f"   | {LBL} thắng (m/u) " + ", ".join(f"{b} {wins[(b, 'm')]}/{wins[(b, 'u')]} của {len(res)}" for b in BASES))
    out("    (mỗi ô: masked/unmasked)")


# ----------------------------------------------------------------------------- C1
def c1(name, data, excl, out):
    out(f"\n### C1 — {name}")
    for met in METRICS:
        keys = [k for k in data if not (met == "mpjpe" and k[:2] in excl)]
        mono = np.mean([data[k][MAIN][met + "_mono"] for k in keys])
        out(f"  {met.upper():6s} n={len(keys)} cặp, mono {mono:.2f}")
        out(f"    {'method':15s}{'MG':>8s}{'WG10':>8s}{'HR@0':>8s}{'HR@1':>8s}{'HBR':>8s}")
        for m in METHODS:
            d = metrics([data[k][m][met] for k in keys])
            out(f"    {m:15s}{d['MG']:+8.2f}{d['WG10']:+8.2f}{d['HR0']:7.1f}%{d['HR1']:7.1f}%{fmt_hbr(d['HBR'])}")
        if met not in ("pa", "mpjpe"):
            continue
        by = collections.defaultdict(list)
        for k in keys:
            by[k[:2]].append([data[k][m][met] for m in METHODS])
        cl = [np.array(v) for v in by.values()]
        for bi, b in enumerate(BASES, start=1):
            def delta(rows, bi=bi):
                a, c = metrics(rows[:, 0]), metrics(rows[:, bi])
                return [a["MG"] - c["MG"], a["WG10"] - c["WG10"], a["HR1"] - c["HR1"]]
            o, lo, hi = cluster_bootstrap(cl, delta)
            out(f"    {LBL} − {b:15s} ΔMG {o[0]:+.2f} [{lo[0]:+.2f},{hi[0]:+.2f}]{sig(lo[0], hi[0]):3s}"
                f" ΔWG10 {o[1]:+.2f} [{lo[1]:+.2f},{hi[1]:+.2f}]{sig(lo[1], hi[1]):3s}"
                f" ΔHR@1 {o[2]:+.1f} [{lo[2]:+.1f},{hi[2]:+.1f}]{sig(lo[2], hi[2], False)}")
        if met == "pa":
            for b in BASES:
                a_only = sum(data[k][MAIN]["pa"] < 0 <= data[k][b]["pa"] for k in keys)
                b_only = sum(data[k][b]["pa"] < 0 <= data[k][MAIN]["pa"] for k in keys)
                out(f"    cặp PA hỏng: chỉ {LBL} {a_only}, chỉ {b} {b_only}")
    out(f"    (* = có ý nghĩa, CI95 bootstrap theo cụm (person, master) không chứa 0, cùng chiều có lợi cho {LBL};"
        " (-)/(+) = có ý nghĩa nhưng ngược chiều)")


# ----------------------------------------------------------------------------- theo khớp
def _jkeys(data, excl, met, j):
    """Cặp có số liệu khớp j cho cả 3 pp (MPJPE: bỏ master ngoại lai như C1)."""
    return [k for k in data if not (met == "mpjpe" and k[:2] in excl)
            and all(f"{met}@{j}" in data[k][m] for m in METHODS)]


def joint_stats(data, excl, met, j):
    """{mono, n, <m>: gain MG, HR1_<m>} cho một khớp, hoặc None nếu không có số liệu."""
    keys = _jkeys(data, excl, met, j)
    if not keys:
        return None
    r = {"n": len(keys), "mono": float(np.mean([data[k][MAIN][f"{met}@{j}_mono"] for k in keys]))}
    for m in METHODS:
        g = np.array([data[k][m][f"{met}@{j}"] for k in keys])
        r[m], r["HR1_" + m] = float(g.mean()), float(100 * (g < -TAU).mean())
    return r


def joint_table(name, data, excl, out, boot=True):
    """MPJPE / PA theo từng khớp: mono (mm), gain MG của từng pp, HR@1, Δ AOTR−baseline (CI cụm)."""
    if not any(f"pa@{j}" in v[MAIN] for v in data.values() for j in JOINTS):
        out(f"\n### C1-J — {name}: CHƯA có số liệu theo khớp (kết quả chạy trước khi runner ghi cột "
            f"<met>_<joint>; chạy lại run_method_comparison bản mới)")
        return
    out(f"\n### C1-J — {name}: theo khớp (mono = sai số {INPUT_LBL} mm; gain = mono − fused, > 0 là tốt hơn; "
        f"neck = trung điểm 2 vai, không tính vào trung bình chính)")
    for met in JMETRICS:
        out(f"  {met.upper()}")
        out(f"    {'joint':15s}{'n':>5s}{'mono':>8s}{head(8):>8s}{'naive':>8s}{'adapt':>8s}"
            f"{'HR1 a/n/ad %':>17s}   {'Δ vs naive':>14s}  {'Δ vs adapt':>14s}")
        for j in JOINTS:
            st = joint_stats(data, excl, met, j)
            if st is None:
                out(f"    {j:15s}  (không có)"); continue
            line = (f"    {j:15s}{st['n']:5d}{st['mono']:8.1f}{st[MAIN]:+8.2f}{st['naive']:+8.2f}"
                    f"{st['adaptive_naive']:+8.2f}  {st['HR1_' + MAIN]:4.1f}/{st['HR1_naive']:4.1f}/{st['HR1_adaptive_naive']:4.1f}")
            if boot:
                by = collections.defaultdict(list)
                for k in _jkeys(data, excl, met, j):
                    by[k[:2]].append([data[k][m][f"{met}@{j}"] for m in METHODS])
                cl = [np.array(v) for v in by.values()]
                for bi in (1, 2):
                    o, lo, hi = cluster_bootstrap(cl, lambda rows, bi=bi: [rows[:, 0].mean() - rows[:, bi].mean()], B=1000)
                    line += f"   {o[0]:+6.2f}{sig(lo[0], hi[0]):3s}    "
            out(line)
    if boot:
        out(f"    (Δ = gain {LBL} − gain baseline, mm; * = CI95 bootstrap theo cụm (person, master) > 0, (-) = < 0)")


def joint_macro(datasets, out):
    """Theo khớp, mỗi sequence trọng số bằng nhau + số sequence AOTR có gain lớn hơn từng baseline."""
    res = {}
    for name, data, excl in datasets:
        for met in JMETRICS:
            for j in JOINTS:
                st = joint_stats(data, excl, met, j)
                if st is not None:
                    res.setdefault((met, j), {})[name] = st
    if not res:
        return
    out("\n### C1-J MACRO: theo khớp, mỗi sequence trọng số bằng nhau")
    for met in JMETRICS:
        out(f"  {met.upper()}")
        out(f"    {'joint':15s}{'seq':>4s}{'mono':>8s}{head(8):>8s}{'naive':>8s}{'adapt':>8s}   {LBL} thắng naive / adapt")
        for j in JOINTS:
            per = res.get((met, j))
            if not per:
                continue
            avg = {c: float(np.mean([v[c] for v in per.values()])) for c in ("mono",) + METHODS}
            wins = [sum(v[MAIN] > v[b] for v in per.values()) for b in BASES]
            out(f"    {j:15s}{len(per):4d}{avg['mono']:8.1f}{avg[MAIN]:+8.2f}{avg['naive']:+8.2f}"
                f"{avg['adaptive_naive']:+8.2f}   {wins[0]}/{len(per)} , {wins[1]}/{len(per)}")


# ----------------------------------------------------------------------------- ablation
ABLATION_NOTES = {
    "naive@use_aotr_stability=false": "naive thô (không làm mượt, không FK)",
    "adaptive_naive@use_aotr_stability=false": "adaptive không làm mượt",
    "adaptive_naive@torso_gate=false": "adaptive không RANSAC thân/ngưỡng",
    "adaptive_naive@torso_gate=false,use_aotr_stability=false,min_bone_direction_cos=-1.0":
        "adaptive thô (không ngưỡng, không lọc xương, không làm mượt; chỉ còn trộn hướng + FK)",
    "aotr@temporal_alignment_fallback=false": "− bước 1b (fallback căn chỉnh)",
    "aotr@max_cross_view_bone_angle_deg=null": "− bước 2 (ngưỡng góc 2 view)",
    "aotr@min_bone_direction_cos=-1.0": "− bước 3 (lọc xương ngược hướng)",
    "aotr@min_correspondences=999": "− bước 4 (bằng chứng 2D; luôn 3d_surrogate)",
    "aotr@unobserved_prior_weight=0.0001": "− prior observability (prior đẳng hướng)",
    "aotr@huber_delta_normalized=1000000": "− Huber (bình phương tối thiểu)",
    "aotr@fixed_alpha=0.5": "− bước 5 (không tối ưu, α=0.5, không kiểm tra cost)",
    "aotr@sequence_stability={enabled: false}": "− bước 7 (làm mượt chuỗi)",
    # convex_l2 (run_gvhmr_pipeline.ABLATION_METHODS): mỗi biến thể bỏ đúng một thành phần
    "convex_l2@static_orientation=false": "− hướng toàn cục SO(3) tách rời (R_cam tĩnh)",
    "convex_l2@use_prior=false": "− mọi prior tin cậy (aM = aS = 1)",
    "convex_l2@conf_2d_power=0": "− trọng số confidence 2D",
    "convex_l2@occluded_joint_weight=1.0": "− hạ trọng số khớp bị che (mesh)",
    "convex_l2@depth_outlier_weight=1.0": "− hạ trọng số frame nổ depth",
    "convex_l2@lambda_accel=0": "− làm mượt gia tốc D2 (kéo theo tắt làm mượt gốc)",
    "convex_l2@smooth_root=false": "− làm mượt quỹ đạo gốc (chỉ đổi Accel)",
    "convex_l2@fk_project=false": "− chiếu FK theo chiều dài xương Master (đổi MBLE)",
}
# Chỉ số của bảng ablation: PA/MPJPE cho độ đúng, MBLE/Accel vì có thành phần chỉ tác động lên chúng (FK, làm mượt gốc).
ABL_METS = ("pa", "mpjpe", "mble", "accel")


# Phương pháp ngoài (baseline của bài khác, vd MUC AAAI'25): không phải biến thể ablation của MAIN, nên không vào
# bảng/hình ABLATION; so sánh với mọi phương pháp ở report_all_methods.py (run_c123.py).
EXTERNAL = ("muc",)


def is_external(m):
    return m.split("@")[0].strip().lower() in EXTERNAL


# Khảo sát độ nhạy (run_gvhmr_pipeline.SENSITIVITY_METHODS): <MAIN>@<λ>=<giá trị>, đúng một khoá trong SENSITIVITY_KEYS.
# Giá trị > 0 là điểm độ nhạy (bảng/hình riêng ở report_all_methods.py, không vào ABLATION); = 0 tắt hẳn số hạng nên
# vẫn là ablation (nhưng cũng được vẽ như điểm đầu của đường độ nhạy).
SENSITIVITY_KEYS = ("lambda_accel", "lambda_ori_accel")


def sens_point(m):
    """'convex_l2@lambda_accel=0.25' -> ('lambda_accel', 0.25); không phải biến thể một-λ của MAIN -> None."""
    base, _, ov = m.partition("@")
    if base.strip().lower() != MAIN.split("@")[0] or not ov or "," in ov:
        return None
    k, sep, v = ov.partition("=")
    if not sep or k.strip() not in SENSITIVITY_KEYS:
        return None
    try:
        return k.strip(), float(v)
    except ValueError:
        return None


def is_sensitivity(m):
    p = sens_point(m)
    return p is not None and p[1] > 0


def variants(data):
    """Biến thể ablation của MAIN: mọi nhãn ngoài METHODS, trừ baseline ngoài (MUC) và điểm độ nhạy."""
    return sorted(m for m in {m for v in data.values() for m in v} - set(METHODS)
                  if not is_external(m) and not is_sensitivity(m))


def ablation_table(name, data, excl, out):
    """Mỗi biến thể so với AOTR đầy đủ trên cùng các cặp: Δ = biến thể − AOTR (gain, mm).
    Δ MG < 0 nghĩa là bỏ thành phần đó làm kết quả kém đi, tức thành phần có ích."""
    labels = variants(data)
    if not labels:
        return
    out(f"\n### ABLATION — {name}: biến thể so với {LBL} đầy đủ (Δ = biến thể − {LBL}; Δ MG < 0 = thành phần bị bỏ có ích)")
    for met in ABL_METS:
        out(f"  {met.upper()}")
        out(f"    {'biến thể':44s}{'n':>5s}{'MG':>8s}{'WG10':>8s}{'HR@1':>7s}   {'ΔMG [CI95]':>24s}  {'ΔWG10':>7s} {'ΔHR@1':>7s}")
        for lab in labels:
            keys = [k for k in data if lab in data[k] and not (met == "mpjpe" and k[:2] in excl)]
            if not keys:
                continue
            g_v = np.array([data[k][lab][met] for k in keys]); g_a = np.array([data[k][MAIN][met] for k in keys])
            dv, da = metrics(g_v), metrics(g_a)
            by = collections.defaultdict(list)
            for k, a, v in zip(keys, g_a, g_v):
                by[k[:2]].append([a, v])
            o, lo, hi = cluster_bootstrap([np.array(x) for x in by.values()],
                                          lambda rows: [rows[:, 1].mean() - rows[:, 0].mean()], B=1000)
            out(f"    {lab[:44]:44s}{len(keys):5d}{dv['MG']:+8.2f}{dv['WG10']:+8.2f}{dv['HR1']:6.1f}%"
                f"   {o[0]:+7.2f} [{lo[0]:+6.2f},{hi[0]:+6.2f}]{_abl_sig(lo[0], hi[0]):3s}"
                f"  {dv['WG10'] - da['WG10']:+7.2f} {dv['HR1'] - da['HR1']:+6.1f}%")
    out("    (* = CI95 bootstrap cụm (person, master) < 0: bỏ thành phần làm kém đi có ý nghĩa; (+) = > 0: bỏ đi lại tốt hơn)")
    for l in labels:
        if l in ABLATION_NOTES:
            out(f"      {l}: {ABLATION_NOTES[l]}")


def _abl_sig(lo, hi):
    return "*" if hi < 0 else ("(+)" if lo > 0 else "")


def ablation_macro(datasets, out):
    """Mỗi sequence một phiếu: ΔMG (biến thể − AOTR) trung bình + số sequence biến thể kém hơn AOTR."""
    labels = sorted({l for _, d, _ in datasets for l in variants(d)})
    if not labels:
        return
    out(f"\n### ABLATION MACRO: mỗi sequence trọng số bằng nhau (ΔMG = biến thể − {LBL}, mm)")
    for met in ABL_METS:
        out(f"  {met.upper()}")
        for lab in labels:
            per = []
            for name, d, excl in datasets:
                keys = [k for k in d if lab in d[k] and not (met == "mpjpe" and k[:2] in excl)]
                if keys:
                    per.append(np.mean([d[k][lab][met] - d[k][MAIN][met] for k in keys]))
            if per:
                out(f"    {lab[:44]:44s} seq={len(per):2d}  ΔMG {np.mean(per):+7.2f}   kém hơn {LBL} ở {sum(x < 0 for x in per)}/{len(per)} seq")


# ----------------------------------------------------------------------------- C2
def load_feats(path):
    F = {}
    for r in csv.DictReader(open(path)):
        F[(PERSON.get(r["split"], r["split"]), r["master"], r["slave"])] = {
            k: float(v) for k, v in r.items() if k not in ("split", "master", "slave")}
    return F


def spearman(x, y):
    rk = lambda v: np.argsort(np.argsort(v)).astype(float)
    return float(np.corrcoef(rk(x), rk(y))[0, 1])


def c2_rules(F):
    """Luật chọn slave không cần GT: {tên: điểm(k)}, chọn slave có điểm lớn nhất trong mỗi master (_pick).
    report_figs.fig_c2 có thể dùng lại hàm này để hình và bảng cùng một bộ luật."""
    return {"-jitter slave": lambda k: -F[k]["slave_jitter"],
            "ít bất đồng mono": lambda k: -F[k]["disagree_pa"],
            "bất đồng mono": lambda k: F[k]["disagree_pa"],
            "conf 2D slave": lambda k: F[k]["slave_conf"]}


def _pick(ks, score):
    """Chỉ số slave có điểm lớn nhất trong ks. Điểm NaN/inf không bao giờ được chọn
    (np.argmax coi NaN là lớn nhất, nên một đặc trưng thiếu sẽ bị chọn nhầm)."""
    s = np.array([score(k) for k in ks], float)
    s[~np.isfinite(s)] = -np.inf
    return int(np.argmax(s))


def _boot_mean(x, B=2000, seed=0):
    """Trung bình và CI95 bootstrap; mỗi phần tử của x là một master (đơn vị lấy mẫu lại)."""
    x = np.asarray(x, float)
    bs = x[np.random.default_rng(seed).integers(0, len(x), (B, len(x)))].mean(axis=1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def _boot_cluster_mean(ks, value, B=1000):
    """Trung bình value(k) trên các cặp ks, CI95 bootstrap theo cụm (person, master) như C1."""
    by = collections.defaultdict(list)
    for k in ks:
        by[k[:2]].append([value(k)])
    o, lo, hi = cluster_bootstrap([np.array(v, float) for v in by.values()], lambda rows: [rows[:, 0].mean()], B=B)
    return float(o[0]), float(lo[0]), float(hi[0])


def c2(name, data, F, out):
    keys = [k for k in data if k in F and np.isfinite(F[k]["slave_jitter"]) and F[k]["master_jitter"] > 0]
    groups = collections.defaultdict(list)
    for k in keys:
        groups[k[:2]].append(k)
    groups = {c: ks for c, ks in groups.items() if len(ks) > 3}
    out(f"\n### C2 — {name}: {len(keys)} cặp có đặc trưng, {len(groups)} master")
    rules = c2_rules(F)
    for met in ("pa", "mpjpe"):
        out(f"  {met.upper()}: chọn 1 slave cho mỗi master (gain trung bình trên các master)")
        out(f"    {'method':15s}{'ngẫu nhiên':>11s}{'oracle':>8s}  " + "  ".join(f"{r:>24s}" for r in rules))
        deltas = {}
        for m in METHODS:
            rnd, orc, pick = [], [], collections.defaultdict(list)
            d = collections.defaultdict(list)   # mỗi master: gain luật − gain chọn ngẫu nhiên (kỳ vọng)
            for ks in groups.values():
                g = np.array([data[k][m][met] for k in ks])
                rnd.append(g.mean()); orc.append(g.max())
                for rn, f in rules.items():
                    p = g[_pick(ks, f)]
                    pick[rn].append(p); d[rn].append(p - g.mean())
            deltas[m] = d
            R, O = np.mean(rnd), np.mean(orc)
            cells = []
            for rn in rules:
                p = np.array(pick[rn])
                cells.append(f"{p.mean():+.2f} ({100 * (p.mean() - R) / (O - R):+.0f}%, hỏng {int((p < 0).sum())}/{len(p)})")
            out(f"    {m:15s}{R:+11.2f}{O:+8.2f}  " + "  ".join(f"{c:>24s}" for c in cells))
        out("    Δ = gain luật − gain chọn ngẫu nhiên (mm), CI95 bootstrap theo master; "
            "* = luật tốt hơn ngẫu nhiên, (-) = kém hơn:")
        for m in METHODS:
            cells = []
            for rn in rules:
                o, lo, hi = _boot_mean(deltas[m][rn])
                cells.append(f"{o:+.2f} [{lo:+.2f},{hi:+.2f}]{sig(lo, hi):3s}")
            out(f"    {m:15s}{'':19s}  " + "  ".join(f"{c:>24s}" for c in cells))
        rho = np.nanmean([spearman([-F[k]["slave_jitter"] for k in ks], [data[k][MAIN][met] for k in ks])
                          for ks in groups.values()])
        out(f"    Spearman trong cùng master (-jitter slave, gain {LBL}) = {rho:+.2f}")
    out("  Luật tỉ lệ jitter r = jitter_slave / jitter_master  (tỉ lệ cặp PA hỏng [CI95 theo cụm (person, master)])")
    for lab, cond in (("r < 0.8", lambda r: r < 0.8), ("0.8 ≤ r < 1.2", lambda r: 0.8 <= r < 1.2),
                      ("r ≥ 1.2", lambda r: r >= 1.2)):
        ks = [k for k in keys if cond(F[k]["slave_jitter"] / F[k]["master_jitter"])]
        if ks:
            cells = []
            for m in METHODS:
                o, lo, hi = _boot_cluster_mean(ks, lambda k, m=m: float(data[k][m]["pa"] < 0))
                cells.append(f"{m} hỏng {100 * o:5.1f}% [{100 * lo:4.1f},{100 * hi:4.1f}]"
                             f" gain {np.mean([data[k][m]['pa'] for k in ks]):+.2f}")
            out(f"    {lab:14s} n={len(ks):4d}  " + "  ".join(cells))


# ----------------------------------------------------------------------------- C3
def c3_ranking(name, data, excl, out):
    out(f"\n### C3a — {name}: thứ hạng theo từng chỉ số (1 = tốt nhất)")
    for met in ("pa", "mpjpe"):
        keys = [k for k in data if not (met == "mpjpe" and k[:2] in excl)]
        d = {m: metrics([data[k][m][met] for k in keys]) for m in METHODS}
        line = []
        for crit, best_high in (("MG", True), ("WG10", True), ("HR1", False), ("HBR", False)):
            ok = [m for m in METHODS if not np.isnan(d[m][crit])]   # HBR 0/0 -> N/A, không xếp hạng
            order = sorted(ok, key=lambda m: -d[m][crit] if best_high else d[m][crit])
            na = [m for m in METHODS if m not in ok]
            line.append(f"{crit}: " + " > ".join(order) + (f" (N/A: {', '.join(na)})" if na else ""))
        flip = len({" > ".join(sorted(METHODS, key=lambda m: -d[m]["MG"])),
                    " > ".join(sorted(METHODS, key=lambda m: -d[m]["WG10"]))}) > 1
        out(f"  {met.upper():6s} " + " | ".join(line) + ("   <== MG và WG10 xếp hạng KHÁC nhau" if flip else ""))


def c3_hoe(name, ext, noext, excl, out):
    common = [k for k in ext if k in noext and k[:2] not in excl]
    out(f"\n### C3b — {name}: HOE trên {len(common)} cặp chung (EXT=1 − EXT=0)")
    if not common:
        out("  (không có cặp chung)"); return
    h = np.array([ext[k][MAIN]["mpjpe_mono"] - noext[k][MAIN]["mpjpe_mono"] for k in common])
    out(f"  mono: HOE TB {h.mean():+.1f} mm, trung vị {np.median(h):+.1f}, "
        f"MPJPE EXT=0 {np.mean([noext[k][MAIN]['mpjpe_mono'] for k in common]):.1f} -> "
        f"EXT=1 {np.mean([ext[k][MAIN]['mpjpe_mono'] for k in common]):.1f}")
    for tag, D in (("EXT=0", noext), ("EXT=1", ext)):
        d = {m: metrics([D[k][m]["mpjpe"] for k in common]) for m in METHODS}
        out(f"  {tag} MPJPE  " + "  ".join(f"{m} MG {d[m]['MG']:+.2f} HR1 {d[m]['HR1']:.1f}%" for m in METHODS)
            + "  | thứ hạng MG: " + " > ".join(sorted(METHODS, key=lambda m: -d[m]["MG"])))
    out("  (Thứ hạng khác nhau giữa EXT=0 và EXT=1 = giao thức xoay-theo-GT che mất lỗi hướng toàn cục.)")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Bảng C1/C2/C3 (từng sequence + gộp)")
    ap.add_argument("--auto", nargs="?", const="", metavar="ROOT",
                    help="tự dò mọi sequence trong ROOT (mặc định output/method_comparison; "
                         "với --gvhmr là output_gvhmr/method_comparison)")
    ap.add_argument("--gvhmr", action="store_true",
                    help="report của kết quả GVHMR trong output_gvhmr/ (tự bật --auto; --txt mặc định "
                         "<ROOT>/analysis/report_all.txt)")
    ap.add_argument("--only", nargs="+", default=None, metavar="SEQ")
    ap.add_argument("--skip-dir", nargs="+", default=[], metavar="DIRNAME")
    ap.add_argument("--seq", nargs=2, action="append", default=[], metavar=("NAME", "EXT_DIR"))
    ap.add_argument("--noext", nargs=2, action="append", default=[], metavar=("NAME", "DIR"))
    ap.add_argument("--feats", nargs=2, action="append", default=[], metavar=("NAME", "CSV"))
    ap.add_argument("--txt", help="ghi thêm ra tệp này (mặc định khi có thư mục kết quả: <out-dir>/report.txt)")
    ap.add_argument("--out-dir", metavar="DIR",
                    help="thư mục chứa MỌI tệp của report: report.txt, <seq>/{figures,tables}, all/{figures,tables}. "
                         "Hình SVG+PDF và bảng LaTeX+CSV, toàn tiếng Anh. Mặc định với --gvhmr: "
                         "<ROOT>/analysis/report_<main>; với WHAM chỉ vẽ khi có --out-dir")
    ap.add_argument("--no-figs", action="store_true", help="chỉ in bảng chữ, không vẽ hình/bảng")
    ap.add_argument("--main", default="aotr", metavar="METHOD",
                    help="phương pháp chính so với naive / adaptive_naive (mặc định aotr), "
                         "vd. convex_l2; nhãn khác trong results vào ABLATION so với nó")
    a = ap.parse_args()
    set_main(a.main)
    global INPUT_LBL
    INPUT_LBL = "GVHMR" if a.gvhmr else "WHAM"
    lines = []
    def out(s=""):
        print(s); lines.append(s)
    seqs, noext, feats = {}, {}, {}
    model = "gvhmr" if a.gvhmr else "wham"
    default_root = GVHMR_ROOT if a.gvhmr else WHAM_ROOT
    if a.auto == "" or (a.gvhmr and a.auto is None and not a.seq):
        a.auto = default_root
    figs_dir = None
    if not a.no_figs:
        figs_dir = a.out_dir or (f"{a.auto or default_root}/analysis/report_{MAIN}" if a.gvhmr else None)
    if a.gvhmr:
        if figs_dir and a.txt is None:
            a.txt = f"{figs_dir}/report.txt"
        if a.txt is None:   # pp chính khác aotr: tệp riêng, không đè report_all.txt của aotr
            tail = "" if MAIN == "aotr" else "_" + "".join(c if c.isalnum() or c in "_-" else "_" for c in MAIN)
            a.txt = f"{a.auto or default_root}/analysis/report_all{tail}.txt"
        if os.path.abspath(a.txt).startswith(os.path.abspath("output") + os.sep):
            ap.error("report GVHMR không được ghi vào output/ (kết quả WHAM); dùng đường dẫn trong output_gvhmr/")
        out("[đầu vào] GVHMR")
    if figs_dir and a.txt is None:
        a.txt = f"{figs_dir}/report.txt"
    figs = None
    if figs_dir:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import report_figs as figs
    wrong = [d for _, d in a.seq + a.noext if run_input_model(d) not in (None, model)]
    if wrong:
        ap.error(f"không trộn WHAM và GVHMR trong một report; sai loại đầu vào (--gvhmr={a.gvhmr}): {wrong}")
    if a.auto:
        seqs, noext, feats, notes = discover(a.auto, a.only, set(a.skip_dir), model)
        out(f"[auto] {a.auto}: {len(seqs)} sequence EXT=1, {len(noext)} có EXT=0 (C3b), {len(feats)} có đặc trưng (C2)")
        for n in notes:
            out(f"[auto] {n}")
    seqs.update(dict(a.seq)); noext.update(dict(a.noext)); feats.update(dict(a.feats))
    if not seqs:
        ap.error("cần --seq hoặc --auto")

    done, cover, all_tags, fcovs, mpairs = [], [], collections.defaultdict(set), [], []
    PU = {}   # pooled unmasked
    P, PF, PN, PX = {}, {}, {}, set()   # pooled data / features / EXT=0 data / excluded (seq/person, master)
    for name, d in sorted(seqs.items()):
        data, tags = load_dir(d)
        total, n_ok, bad = coverage(d, data)
        cover.append((name, d, total, n_ok, bad))
        out(f"\n================ {name}  ({d}): {len(data)} cặp đủ 3 phương pháp")
        if not data:
            out(f"  BỎ QUA: không có cặp nào status=ok, mask=masked đủ {'/'.join(METHODS)} (xem hàng lỗi ở trên).")
            continue
        for m, t in tags.items():
            all_tags[m] |= t
            if len(t) > 1:
                out(f"  CẢNH BÁO: {m} có kết quả từ {len(t)} cấu hình/commit khác nhau {sorted(t)} — "
                    "bảng đang trộn tham số; chạy lại với --fresh.")
        excl, med = mpjpe_outlier_masters(data)
        for c, m in excl.items():
            out(f"  LOẠI khỏi MPJPE: master {c} có MPJPE mono {m:.0f} mm (> {OUTLIER_FACTOR:g} x trung vị {med:.0f})"
                " -> kiểm tra extrinsic camera này")
        c1(name, data, excl, out)
        F = None
        if name in feats and not os.path.isfile(feats[name]):
            out(f"\n### C2 — {name}: BỎ QUA, không có {feats[name]}. Tạo bằng:\n"
                f"  venv311/bin/python output/method_comparison/analysis/scripts/prefusion_feats_any.py "
                f"{feats[name]} configs/{name}.yml")
        elif name in feats:
            F = load_feats(feats[name]); c2(name, data, F, out)
        else:
            root = a.auto or default_root
            out(f"\n### C2 — {name}: BỎ QUA, chưa có file đặc trưng. Tạo bằng:\n"
                f"  venv311/bin/python output/method_comparison/analysis/scripts/prefusion_feats_any.py "
                f"{root}/analysis/prefusion_features_{name}.csv configs/{name}.yml")
        c3_ranking(name, data, excl, out)
        joint_table(name, data, excl, out)
        ablation_table(name, data, excl, out)
        U = load_dir(d, "unmasked", quiet=True)[0]
        mask_table(name, data, U, excl, out)
        mpairs.append((name, data, U, excl))
        fcov = load_frame_cov(d, set(data))
        frame_cov_table(name, fcov, out)
        fcovs.append((name, fcov))
        if figs:
            units = list(fcov.values())
            groups = {p: [c for k, c in fcov.items() if k[0] == p] for p in sorted({k[0] for k in fcov})}
            figs.build_scope(sys.modules[__name__], f"{figs_dir}/{name}", name, data, excl, U=U, F=F,
                             cov_groups={**groups, "All pairs": units}, pair_map=True)
        N = load_dir(noext[name])[0] if name in noext else None
        if N is not None:
            c3_hoe(name, data, N, excl, out)
        done.append((name, data, excl))
        pk = lambda k: (f"{name}/{k[0]}", k[1], k[2])   # cụm gộp = (sequence/person, master)
        for k, v in data.items():
            P[pk(k)] = v
        PU.update({pk(k): v for k, v in U.items()})
        PX |= {(f"{name}/{c[0]}", c[1]) for c in excl}
        if F:
            PF.update({pk(k): v for k, v in F.items()})
        if N:
            PN.update({pk(k): v for k, v in N.items()})

    out("\n================ ĐỘ PHỦ (cặp thiếu chỉ bị bỏ, không làm hỏng sequence)")
    for name, d, total, n_ok, bad in cover:
        pct = f"{100 * n_ok / total:.0f}%" if total else "?"
        worst = ", ".join(f"{c}:{n}" for c, n in bad.most_common(3) if n)
        out(f"  {name:18s} {n_ok:4d}/{total or '?':>4} cặp ({pct})" + (f"   camera có unit lỗi: {worst}" if worst else ""))
    frame_cov_summary(fcovs, out)
    multi = {m: t for m, t in all_tags.items() if len(t) > 1}
    if multi:
        out("  CẢNH BÁO: các sequence dùng cấu hình khác nhau: " + "; ".join(f"{m}: {sorted(t)}" for m, t in multi.items())
            + " — chỉ gộp khi đó là cùng một bộ tham số (config_sha None = chạy trước khi có mã cấu hình).")

    abs_table("Theo sequence", done, out)
    if len(done) > 1:
        out(f"\n================ GỘP {len(done)} sequence: {len(P)} cặp "
            f"(MPJPE bỏ {len(PX)} master ngoại lai, các độ đo khác giữ)")
        c1("gộp", P, PX, out)
        if PF:
            c2(f"gộp ({len({k[0].split('/')[0] for k in PF})} sequence có đặc trưng)", P, PF, out)
        c3_ranking("gộp", P, PX, out)
        joint_table("gộp", P, PX, out)
        ablation_table("gộp", P, PX, out)
        mask_table("gộp", P, PU, PX, out)
        if PN:
            c3_hoe(f"gộp ({len({k[0].split('/')[0] for k in PN})} sequence có EXT=0)", P, PN, PX, out)
        macro_c1(done, out)
        joint_macro(done, out)
        ablation_macro(done, out)
        mask_macro(mpairs, out)
        if figs:
            rc = sys.modules[__name__]
            figs.build_scope(rc, f"{figs_dir}/all", f"All {len(done)} sequences", P, PX, U=PU, F=PF or None,
                             cov_groups={n: list(c.values()) for n, c in fcovs})
            figs.build_by_sequence(rc, f"{figs_dir}/all/figures", done)
    if a.txt:
        os.makedirs(os.path.dirname(a.txt) or ".", exist_ok=True)
        open(a.txt, "w", encoding="utf-8").write("\n".join(lines) + "\n")
        print(f"\n-> {a.txt}")
    if figs_dir:
        print(f"-> hình (SVG+PDF) và bảng (LaTeX+CSV): {figs_dir}/<sequence>/ và {figs_dir}/all/")


if __name__ == "__main__":
    main()
