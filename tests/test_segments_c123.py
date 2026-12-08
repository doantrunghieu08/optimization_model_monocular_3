"""Tệp segments gộp (preprocessing_data/segments.py, run_gvhmr_pipeline.py --segments), gom kết quả nhiều workspace
(run_c123.py) và bảng mọi phương pháp (report_all_methods.py). Chạy được không cần dữ liệu thật.

  venv311/bin/python -m unittest discover -s tests -p "test_segments_c123.py"
"""
import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "output" / "method_comparison" / "analysis" / "scripts"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SCRIPTS))

import run_c123  # noqa: E402
import run_gvhmr_pipeline as pipe  # noqa: E402
from preprocessing_data import segments as sg  # noqa: E402

REAL = ROOT / "configs" / "harmony4d_segments.yml"


COMBINED = """# Generated from Google Spreadsheet
segments:
  - name: zz1_test_aria01
    target_person: aria01
    ground_truth_dir: gt1xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    colmap_dir: col1xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    cameras: &c1
      - {id: cam01, pkl: 1pkl11aaaaaaaaaaaaaaaaaaaaaaaaaaa, tracking_result: t11xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx, keypoints_2d: {p0: k011xxxxxxxxxxxxxxxxxxxxxxxxxxxxx, p1: k111xxxxxxxxxxxxxxxxxxxxxxxxxxxxx}, image_size: [3840, 2160]}
      - {id: cam02, pkl: p12xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx, tracking_result: t12xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx, keypoints_2d: {p0: k012xxxxxxxxxxxxxxxxxxxxxxxxxxxxx, p1: k112xxxxxxxxxxxxxxxxxxxxxxxxxxxxx}, image_size: [3840, 2160]}
  - name: zz1_test_aria02
    target_person: aria02
    added_by: label_persons --persons
    ground_truth_dir: gt1xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    colmap_dir: col1xxxxxxxxxxxxxxxxxxxxxxxxxxxxx
    cameras: *c1
  - name: zz2_other_aria01
    target_person: aria01
    ground_truth_dir: GT2
    colmap_dir: COL2
    cameras:
      - {id: cam05, pkl: P25, tracking_result: T25, keypoints_2d: {p0: K025}, image_size: [1920, 1080]}
"""


class SegmentsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.src = self.d / "combined.yml"
        self.src.write_text(COMBINED, encoding="utf-8")
        self.cfg = self.d / "configs"

    def tearDown(self):
        self.tmp.cleanup()

    def test_groups_by_sequence_and_selects_by_pattern(self):
        groups, header = sg.load_segments(self.src)
        self.assertEqual(list(groups), ["zz1_test", "zz2_other"])
        self.assertEqual([s["target_person"] for s in groups["zz1_test"]], ["aria01", "aria02"])
        self.assertEqual(header, ["# Generated from Google Spreadsheet"])
        self.assertEqual(sg.select(list(groups), ["zz2*", "nope*"]), (["zz2_other"], ["nope*"]))
        self.assertEqual(sg.select(list(groups), None)[0], ["zz1_test", "zz2_other"])

    def test_render_round_trips_with_shared_camera_anchor(self):
        groups, header = sg.load_segments(self.src)
        text = sg.render("zz1_test", groups["zz1_test"], self.src, header)
        self.assertIn("cameras: &cams_zz1_test", text)
        self.assertIn("cameras: *cams_zz1_test", text)
        self.assertEqual(yaml.safe_load(text)["segments"], groups["zz1_test"])

    def test_materialize_new_same_differs_replace(self):
        res, _ = sg.materialize(self.src, ["zz1_test"], self.cfg)
        self.assertEqual([(s, st) for s, _, st, _ in res], [("zz1_test", "new")])
        path = self.cfg / "zz1_test.yml"
        # label_persons thêm *_local, người dùng thêm video: vẫn là cùng dữ liệu, không ghi đè
        c = yaml.safe_load(path.read_text())
        c["segments"][0]["cameras"][0]["pkl_local"] = "/x/cam01.pkl"
        c["segments"][0]["cameras"][0]["video"] = "VID"
        c["segments"] = c["segments"][:1]                       # chỉ aria01: người thiếu không tính là khác
        path.write_text(yaml.safe_dump(c, sort_keys=False))
        before = path.read_text()
        res, _ = sg.materialize(self.src, ["zz1_test"], self.cfg)
        self.assertEqual(res[0][2], "same")
        self.assertIn("aria02", res[0][3][0])
        self.assertEqual(path.read_text(), before)
        # Drive ID khác: không ghi đè, kê khác biệt
        c["segments"][0]["cameras"][1]["pkl"] = "OLD"
        path.write_text(yaml.safe_dump(c, sort_keys=False))
        before = path.read_text()
        res, _ = sg.materialize(self.src, ["zz1_test"], self.cfg)
        self.assertEqual(res[0][2], "differs")
        self.assertTrue(any("cam02.pkl" in x and "OLD" in x for x in res[0][3]))
        self.assertEqual(path.read_text(), before)
        # --segments-replace: cất bản cũ rồi ghi
        res, _ = sg.materialize(self.src, ["zz1_test"], self.cfg, replace=True)
        self.assertEqual(res[0][2], "replaced")
        baks = list(self.cfg.glob("zz1_test.yml.bak-*"))
        self.assertEqual(len(baks), 1)
        self.assertEqual(baks[0].read_text(), before)
        self.assertEqual(sg.diff(yaml.safe_load(path.read_text())["segments"], sg.load_segments(self.src)[0]["zz1_test"]),
                         [])

    def test_data_sha_ignores_local_keys_and_persons(self):
        segs = sg.load_segments(self.src)[0]["zz1_test"]
        local = json.loads(json.dumps(segs))
        local[0]["cameras"][0]["pkl_local"] = "/x.pkl"
        self.assertEqual(sg.data_sha(segs), sg.data_sha(local))
        self.assertEqual(sg.data_sha(segs), sg.data_sha(segs[:1]))
        local[0]["cameras"][0]["pkl"] = "NEW"
        self.assertNotEqual(sg.data_sha(segs), sg.data_sha(local))

    def test_generated_config_works_with_label_persons(self):
        from preprocessing_data import label_persons as lp
        sg.materialize(self.src, ["zz1_test"], self.cfg)
        p = self.cfg / "zz1_test.yml"
        self.assertEqual(lp.sync_person_segments(p, {"gt1xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx": ("zz1_test", ["aria01", "aria02"])}), [])
        lp.write_local_keys(p, {("drive", "1pkl11aaaaaaaaaaaaaaaaaaaaaaaaaaa"): "/x/cam01.pkl"})
        c = yaml.safe_load(p.read_text())
        self.assertEqual(c["segments"][1]["cameras"][0]["pkl_local"], "/x/cam01.pkl")   # qua alias
        self.assertEqual([s["name"] for s in lp.load_config(p)], ["zz1_test"])

    @unittest.skipUnless(REAL.is_file(), "không có configs/harmony4d_segments.yml")
    def test_real_segments_file(self):
        groups, _ = sg.load_segments(REAL)
        self.assertEqual(len(groups), 30)
        self.assertEqual({len(v) for v in groups.values()}, {2})
        for seq, segs in groups.items():
            sg.render(seq, segs, REAL)   # tự kiểm tra đọc lại khớp


class PipelineSegmentsTests(unittest.TestCase):
    def test_dry_run_writes_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "combined.yml"
            src.write_text(COMBINED, encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                pipe.main(["--segments", str(src), "--seq", "zz*", "--dry-run", "--no-report",
                           "--root", str(Path(t) / "out")])
            out = buf.getvalue()
            self.assertIn("zz1_test: config mới", out)
            self.assertIn("sẽ được tạo từ tệp segments", out)
            # phương pháp chính rồi ablation, mỗi giai đoạn một thư mục
            self.assertIn(f"ablation ({len(pipe.ABLATION_METHODS)},", out)
            self.assertIn("zz1_test_convex_ext (4 phương pháp)", out)
            self.assertIn(f"zz1_test_abl_ext ({len(pipe.ABLATION_METHODS)} phương pháp)", out)
            self.assertIn(f"độ nhạy ({len(pipe.SENSITIVITY_METHODS)},", out)
            self.assertIn(f"zz1_test_sens_ext ({len(pipe.SENSITIVITY_METHODS)} phương pháp)", out)
            # zz2_other chỉ có 1 camera: không có cặp, bỏ qua trước khi tải gì
            self.assertIn("chỉ có 1 camera: không có cặp Master/Slave nào", out)
            self.assertIn("zz2_other: bỏ qua: chỉ 1 camera, không có cặp", out)
            # --methods khác mặc định (vd run_muc_compare): không tự thêm ablation
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                pipe.main(["--segments", str(src), "--seq", "zz1*", "--dry-run", "--no-report", "--methods", "naive",
                           "--root", str(Path(t) / "out")])
            self.assertNotIn("ablation (", buf.getvalue())
            self.assertNotIn("_abl_ext", buf.getvalue())
            self.assertNotIn("_sens_ext", buf.getvalue())
            self.assertFalse((ROOT / "configs" / "zz1_test.yml").exists())
            self.assertFalse((ROOT / "configs" / "zz2_other.yml").exists())

    def test_run_stages(self):
        root = Path("/r")
        a = SimpleNamespace(smoke=False, methods=list(pipe.DEFAULT_METHODS), out_name="{seq}_convex_ext",
                            extra=[("ablation", list(pipe.ABLATION_METHODS), "{seq}_abl_ext"),
                                   ("độ nhạy", list(pipe.SENSITIVITY_METHODS), "{seq}_sens_ext")], dl_attempts={})
        st = pipe.run_stages(a, "s", root)
        self.assertEqual([(o, lab) for _, o, lab in st], [(root / "s_convex_ext", None), (root / "s_abl_ext", "ablation"),
                                                         (root / "s_sens_ext", "độ nhạy")])
        self.assertEqual([x[0].methods for x in st],
                         [pipe.DEFAULT_METHODS, pipe.ABLATION_METHODS, pipe.SENSITIVITY_METHODS])
        self.assertIs(st[1][0].dl_attempts, a.dl_attempts)          # trạng thái tải dùng chung
        self.assertEqual(a.methods, pipe.DEFAULT_METHODS)            # args gốc không bị đổi
        a.smoke = True
        (sa, o, lab), = pipe.run_stages(a, "s", root)
        self.assertEqual((o, lab), (root / "s_smoke", None))
        self.assertEqual(sa.methods, pipe.DEFAULT_METHODS + pipe.ABLATION_METHODS + pipe.SENSITIVITY_METHODS)
        a.smoke, a.extra = False, [("ablation", [], "{seq}_abl_ext")]
        self.assertEqual(len(pipe.run_stages(a, "s", root)), 1)
        # mỗi ablation là convex_l2 với đúng một khoá ghi đè hợp lệ của fusion.convex_l2
        from fusion_pipeline.convex_l2 import _validate_config
        from run_method_comparison import parse_method
        for m in pipe.ABLATION_METHODS + pipe.SENSITIVITY_METHODS:
            base, ov = parse_method(m)
            self.assertEqual((base, len(ov)), ("convex_l2", 1), m)
            full = _validate_config({})
            self.assertNotEqual(_validate_config(ov), full, m)        # thật sự đổi một tuỳ chọn

    def test_differing_config_is_kept_and_run(self):
        """Config có sẵn khác tệp segments (vd 008/010/013): không bỏ qua, chạy bằng config có sẵn, không ghi đè."""
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            src = t / "combined.yml"
            src.write_text(COMBINED, encoding="utf-8")
            with mock.patch.object(sg, "ROOT", t), mock.patch.object(pipe, "ROOT", t):
                sg.materialize(src, ["zz1_test"], "configs", log=lambda *x: None)
                cfg = t / "configs" / "zz1_test.yml"
                c = yaml.safe_load(cfg.read_text(encoding="utf-8"))
                c["segments"][0]["cameras"][1]["pkl"] = "OLDxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
                cfg.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")
                before = cfg.read_text(encoding="utf-8")
                a = SimpleNamespace(segments=str(src), seq=["zz1_test"], segments_replace=False, dry_run=False,
                                    out_name="{seq}_convex_ext", replaced_cfgs=set(), pending_cfgs=set(),
                                    kept_cfgs=[], seg_ncams={})
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    specs, skipped = pipe.segment_specs(a, t / "out")
            self.assertEqual(specs, [str(cfg)])
            self.assertEqual(skipped, [])
            self.assertEqual(a.kept_cfgs, ["zz1_test"])
            self.assertEqual(a.replaced_cfgs, set())
            self.assertEqual(cfg.read_text(encoding="utf-8"), before)
            self.assertEqual(list((t / "configs").glob("*.bak-*")), [])
            self.assertIn("GIỮ config có sẵn", buf.getvalue())

    def test_old_results_are_not_resumed_with_new_data(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "seq_convex_ext"
            out.mkdir()
            (out / "results_w0.csv").write_text("person,master,slave,status\naria01,cam01,cam02,ok\n")
            cfg = Path(t) / "c.yml"
            cfg.write_text(COMBINED)
            new = pipe.config_data_sha(cfg)
            self.assertTrue(pipe.stamp_old_data(out, "oldsha"))
            self.assertFalse(pipe.stamp_old_data(out, "other"))          # đã có data_sha: không ghi lại
            self.assertIn("data_sha oldsha", pipe.data_changed(out, cfg))
            json.dump({"data_sha": new}, open(out / "pipeline.json", "w"))
            self.assertIsNone(pipe.data_changed(out, cfg))


# ----------------------------------------------------------------------------- gom + bảng
COLS = ["segment", "sequence", "split", "person", "master", "slave", "commit", "config_sha", "ext", "status",
        "method", "mask", "frames"] + [f"{k}{s}" for k in ("pa", "mpjpe", "mble", "accel") for s in ("_mono", "")]
METHODS = ["naive", "adaptive_naive", "convex_l2", "convex_l2@static_orientation=false"]


def rows_for(methods, seed, mono_shift=0.0, quality=None):
    rng = np.random.default_rng(seed)
    out = []
    for person in ("aria01", "aria02"):
        for m_ in ("cam01", "cam02", "cam03"):
            for s_ in ("cam01", "cam02", "cam03"):
                if m_ == s_:
                    continue
                mono = {k: 50 + 10 * np.random.default_rng(hash((person, m_, s_, k)) % 2**32).random()
                        for k in ("pa", "mpjpe", "mble", "accel")}
                for mask in ("masked", "unmasked"):
                    for meth in methods:
                        q = (quality or {}).get(meth, 0.9)
                        r = {"segment": "s", "sequence": "s", "split": "all", "person": person, "master": m_,
                             "slave": s_, "commit": "c", "config_sha": "abc", "ext": True, "status": "ok",
                             "method": meth, "mask": mask, "frames": 100}
                        for k, v in mono.items():
                            r[f"{k}_mono"] = v + mono_shift
                            r[k] = v * (q + 0.05 * rng.random())
                        out.append(r)
    return out


def write_dir(d, rows, methods, ext=True, cols=None):
    d.mkdir(parents=True)
    with open(d / "results_w0.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols or COLS)
        w.writeheader()
        w.writerows(rows)
    json.dump({"methods": methods, "ext": ext, "input_model": "gvhmr", "config_sha": "abc", "brute": "configs/s.yml",
               "units_total": 12}, open(d / "run_meta.json", "w"))


JOINTS = ("neck", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
          "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle")
JCOLS = COLS + [f"{m}{s}_{j}" for m in ("pa", "mpjpe") for s in ("_mono", "") for j in JOINTS]


def with_joints(rows, bump=None):
    """Cột theo khớp như run_method_comparison ghi: khớp thứ i = sai số chung + i; bump[method] cộng thêm ở cổ tay trái."""
    for r in rows:
        for met in ("pa", "mpjpe"):
            for i, j in enumerate(JOINTS):
                r[f"{met}_mono_{j}"] = r[f"{met}_mono"] + i
                r[f"{met}_{j}"] = r[met] + i + ((bump or {}).get(r["method"], 0.0) if j == "left_wrist" else 0.0)
    return rows


class MergeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        write_dir(self.d / "gv" / "s1_convex_ext", rows_for(METHODS, 1), METHODS)
        muc = rows_for(["muc", "naive"], 2, quality={"muc": 1.05})
        for r in muc:
            if r["master"] == "cam03" and r["slave"] == "cam01" and r["person"] == "aria02":
                r["pa_mono"] += 0.5           # khác mono: phải bị loại
            elif r["master"] == "cam02":
                r["pa_mono"] += 2e-5          # khác máy: vẫn giữ
        write_dir(self.d / "muc" / "s1_muc_ext", muc, ["muc", "naive"])
        self.sources = [str(self.d / "gv" / "{seq}_convex_ext"), str(self.d / "muc" / "{seq}_muc_ext")]

    def tearDown(self):
        self.tmp.cleanup()

    def test_merge_keeps_matching_rows_only(self):
        out, rep = run_c123.merge_seq("s1", self.sources, self.d / "all", 1e-3, False)
        merged = list(csv.DictReader(open(out / "results_w_src1.csv")))
        self.assertEqual({r["method"] for r in merged}, {"muc"})            # naive đã có ở gốc
        self.assertEqual(len(merged), 2 * 12 - 2)                           # 12 cặp × 2 mask − cặp lệch mono
        drop = json.load(open(out / "merge.json"))["sources"][1]["dropped"]
        self.assertEqual(drop, {"phương pháp đã có ở nguồn trước": 24, "khác mono": 2})
        meta = json.load(open(out / "run_meta.json"))
        self.assertEqual(meta["methods"], METHODS + ["muc"])
        self.assertEqual((out / "results_w0.csv").read_bytes(),
                         (self.d / "gv" / "s1_convex_ext" / "results_w0.csv").read_bytes())
        # chạy lại: xoá đúng tệp của mình rồi ghi lại
        out2, _ = run_c123.merge_seq("s1", self.sources, self.d / "all", 1e-3, False)
        self.assertEqual(out, out2)

    def test_source_with_other_ext_is_dropped(self):
        write_dir(self.d / "muc0" / "s1_muc_ext", rows_for(["muc"], 3), ["muc"], ext=False)
        out, rep = run_c123.merge_seq("s1", [self.sources[0], str(self.d / "muc0" / "{seq}_muc_ext")],
                                      self.d / "all", 1e-3, False)
        self.assertTrue(any("BỎ cả nguồn" in ln for ln in rep))
        self.assertFalse((out / "results_w_src1.csv").exists())

    def test_foreign_output_dir_is_not_overwritten(self):
        d = self.d / "all" / "s1_all_ext"
        d.mkdir(parents=True)
        (d / "notes.txt").write_text("của người dùng")
        out, rep = run_c123.merge_seq("s1", self.sources, self.d / "all", 1e-3, False)
        self.assertIsNone(out)
        self.assertTrue((d / "notes.txt").exists())

    def test_template_seqs_and_fetch_commands(self):
        self.assertEqual(run_c123.template_seqs(self.sources[0]), ["s1"])
        a = type("A", (), {"aws_profile": "runpod", "s3_region": "EUR-IS-1", "s3_endpoint": "https://e"})()
        cmd = run_c123.fetch_cmd("s3://vol/repo/output_muc/method_comparison", "/dst", a)
        self.assertEqual(cmd[:5], ["aws", "s3", "sync", "s3://vol/repo/output_muc/method_comparison", "/dst"])
        self.assertIn("*results_w*.csv", cmd)
        self.assertEqual(cmd[-6:], ["--profile", "runpod", "--region", "EUR-IS-1", "--endpoint-url", "https://e"])
        r = run_c123.fetch_cmd("root@1.2.3.4:/workspace/x", "/dst", a)
        self.assertEqual(r[0], "rsync")
        self.assertLess(r.index("runs/"), r.index("*/"))   # loại runs/ trước khi nhận mọi thư mục
        self.assertIsNone(run_c123.fetch_cmd("/local/dir", "/dst", a))
        self.assertEqual(run_c123.template_seqs(str(self.d)), [])   # thư mục cố định (không {seq}): không dò sequence
        self.assertIn("output_gvhmr/method_comparison/{seq}_abl_ext", run_c123.DEFAULT_SOURCES)

    def test_report_all_methods_and_c123_variants(self):
        import report_all_methods as ram
        import report_c123 as rc
        out, _ = run_c123.merge_seq("s1", self.sources, self.d / "all", 1e-3, False)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            self.assertEqual(ram.main(["--seq", "s1", str(out), "--main", "convex_l2", "--out",
                                       str(self.d / "ana"), "--B", "50"]), 0)
        tab = self.d / "ana" / "all_methods_convex_l2" / "tables"
        rows = list(csv.DictReader(open(tab / "abs_pa_masked.csv")))
        self.assertEqual(rows[0]["cặp"], "11")                              # 12 cặp − 1 cặp MUC lệch mono
        cov = list(csv.DictReader(open(tab / "coverage_masked.csv")))[0]
        self.assertEqual((cov["MUC"], cov["Convex-L2"]), ("11", "12"))
        # số trong bảng = trung bình tay trên cặp chung
        data, _ = rc.load_dir(str(out), "masked", quiet=True)
        common = [v for v in data.values() if "muc" in v]
        self.assertAlmostEqual(float(rows[0]["MUC"]),
                               np.mean([v["muc"]["pa_mono"] - v["muc"]["pa"] for v in common]), places=2)
        self.assertIn("muc", {m for v in data.values() for m in v})
        self.assertEqual(rc.variants(data), ["convex_l2@static_orientation=false"])   # MUC không phải ablation
        self.assertTrue((self.d / "ana" / "report_all_methods_convex_l2.html").is_file())
        figs = {p.name for p in (self.d / "ana" / "all_methods_convex_l2" / "figs").glob("*.png")}
        self.assertEqual(figs, {"abs_pooled.png", "per_sequence_pa.png", "ecdf_gain_pa.png", "h2h_forest.png",
                                "scatter_muc.png", "ablation_forest.png"})
        abl = list(csv.DictReader(open(tab / "ablation_masked.csv")))
        self.assertEqual([r["biến thể"] for r in abl], ["Convex-L2 w/o SO(3)"])
        self.assertEqual(set(abl[0]) >= {"Δ PA-MPJPE [CI95]", "Δ MBLE [CI95]", "Δ Accel [CI95]"}, True)
        # tóm tắt đầu trang: MUC trước rồi các baseline, PA = trung bình tay trên cặp có cả MUC và đề xuất
        summ = list(csv.DictReader(open(tab / "summary_masked.csv")))
        self.assertEqual([r["so với"] for r in summ][0], "MUC")
        self.assertIn("Naive", [r["so với"] for r in summ])
        both = [v for v in data.values() if "muc" in v and "convex_l2" in v]
        self.assertEqual(summ[0]["cặp"], str(len(both)))
        trio = lambda col: [float(x) for x in summ[0][f"{col}: mono / phương pháp / Convex-L2"].split(" / ")]
        fused = lambda m, met: [v[m][f"{met}_mono"] - v[m][met] for v in both]
        self.assertAlmostEqual(trio("PA")[1], np.mean(fused("muc", "pa")), places=2)
        self.assertAlmostEqual(trio("PA")[2], np.mean(fused("convex_l2", "pa")), places=2)
        self.assertAlmostEqual(trio("PA")[0], np.mean([v["convex_l2"]["pa_mono"] for v in both]), places=2)
        self.assertAlmostEqual(trio("Accel")[1], np.mean(fused("muc", "accel")), places=2)
        self.assertAlmostEqual(trio("Accel trung vị")[1], np.median(fused("muc", "accel")), places=2)
        self.assertEqual(len(trio("MPJPE")), 3)
        page = (self.d / "ana" / "report_all_methods_convex_l2.html").read_text(encoding="utf-8")
        self.assertLess(page.index("<h2>Tóm tắt</h2>"), page.index("<h2>Hình (masked)</h2>"))
        self.assertNotIn("summary_masked", [t for t in figs])

    def test_compare_after_muc_run(self):
        """run_muc_compare.py: xong MUC thì gộp với kết quả GVHMR có ở đây (run_c123.py), trước --stop-pod."""
        ref = str(self.d / "gv" / "{seq}_convex_ext")
        a = SimpleNamespace(main="convex_l2", root="output_muc/method_comparison", out_name="{seq}_muc_ext",
                            dry_run=True)
        buf = io.StringIO()
        with mock.patch.object(run_c123, "DEFAULT_SOURCES", [ref] + run_c123.DEFAULT_SOURCES[1:]), \
                contextlib.redirect_stdout(buf):
            pipe.compare_all(a, ["s1", "s9"])
        out = buf.getvalue()
        self.assertIn("chưa có", out)
        self.assertIn("s9", out.split("chưa có")[1].splitlines()[0])        # s9 không có kết quả GVHMR: bỏ
        cmd = next(ln for ln in out.splitlines() if "run_c123.py --main" in ln)
        self.assertIn("--seq s1 ", cmd + " ")
        self.assertNotIn("s9", cmd)
        self.assertIn("--source output_muc/method_comparison/{seq}_muc_ext", cmd)   # MUC của chính lượt chạy
        self.assertIn(f"--source {ref}", cmd)
        buf = io.StringIO()
        with mock.patch.object(run_c123, "DEFAULT_SOURCES", [str(self.d / "none" / "{seq}_x")]), \
                contextlib.redirect_stdout(buf):
            pipe.compare_all(a, ["s1"])
        self.assertIn("--fetch", buf.getvalue())                             # workspace GPU riêng: chỉ in lệnh
        self.assertNotIn("run_c123.py --main", buf.getvalue())

    def test_sensitivity_table_and_figure(self):
        import report_all_methods as ram
        import report_c123 as rc
        abl, sens = ["convex_l2@lambda_accel=0"], ["convex_l2@lambda_accel=0.25", "convex_l2@lambda_accel=4",
                                                   "convex_l2@lambda_ori_accel=16"]
        write_dir(self.d / "gv" / "s1_abl_ext", rows_for(abl, 3), abl)
        write_dir(self.d / "gv" / "s1_sens_ext", rows_for(sens, 4), sens)
        src = [self.sources[0], str(self.d / "gv" / "{seq}_abl_ext"), str(self.d / "gv" / "{seq}_sens_ext")]
        out, _ = run_c123.merge_seq("s1", src, self.d / "all", 1e-3, False)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ram.main(["--seq", "s1", str(out), "--main", "convex_l2", "--out", str(self.d / "ana"),
                                       "--B", "50"]), 0)
        tab = self.d / "ana" / "all_methods_convex_l2" / "tables"
        rows = list(csv.DictReader(open(tab / "sensitivity_masked.csv")))
        # λ=0 của ablation là điểm đầu đường λ_accel; đề xuất nằm ở giá trị mặc định của configs/pipeline.yml
        self.assertEqual([(r["tham số"].split()[0], r["giá trị"]) for r in rows],
                         [("λ_accel", "0"), ("λ_accel", "0.25"), ("λ_accel", "1 (mặc định)"), ("λ_accel", "4"),
                          ("λ_ori", "4 (mặc định)"), ("λ_ori", "16")])
        self.assertEqual(rows[2]["Δ PA-MPJPE [CI95]"], "0")
        self.assertEqual(rows[1]["× mặc định"], "×0.25")
        # độ nhạy không lẫn vào ablation (bảng ablation, variants của report_c123)
        ab = [r["biến thể"] for r in csv.DictReader(open(tab / "ablation_masked.csv"))]
        self.assertEqual(sorted(ab), ["Convex-L2 w/o SO(3)", "Convex-L2 w/o temporal term"])
        data, _ = rc.load_dir(str(out), "masked", quiet=True)
        self.assertEqual(rc.variants(data), ["convex_l2@lambda_accel=0", "convex_l2@static_orientation=false"])
        self.assertEqual((ram.role(sens[0]), ram.role(abl[0])), ("độ nhạy", "ablation"))
        figs = {p.name for p in (self.d / "ana" / "all_methods_convex_l2" / "figs").glob("*.png")}
        self.assertTrue({"sensitivity_lambda.png", "ablation_forest.png"} <= figs)

    def test_joint_tables_figures_and_peek(self):
        """Bảng/hình theo khớp của report_all_methods và peek_progress --joints đọc cột <met>_<khớp> có sẵn."""
        import peek_progress
        import report_all_methods as ram
        main = with_joints(rows_for(METHODS, 1))
        var = ["convex_l2@use_prior=false", "convex_l2@lambda_accel=4"]
        # biến thể = convex_l2 y hệt, riêng cổ tay trái kém hơn 3 mm (use_prior) / tốt hơn 1 mm (λ_accel=4)
        vrows = [dict(r, method=v) for v in var for r in rows_for(METHODS, 1) if r["method"] == "convex_l2"]
        vrows = with_joints(vrows, {var[0]: 3.0, var[1]: -1.0})
        write_dir(self.d / "gj" / "s1_convex_ext", main, METHODS, cols=JCOLS)
        write_dir(self.d / "gj" / "s1_abl_ext", [r for r in vrows if r["method"] == var[0]], var[:1], cols=JCOLS)
        write_dir(self.d / "gj" / "s1_sens_ext", [r for r in vrows if r["method"] == var[1]], var[1:], cols=JCOLS)
        src = [str(self.d / "gj" / f"{{seq}}_{x}_ext") for x in ("convex", "abl", "sens")]
        out, _ = run_c123.merge_seq("s1", src, self.d / "allj", 1e-3, False)
        with contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(ram.main(["--seq", "s1", str(out), "--main", "convex_l2", "--out", str(self.d / "anaj"),
                                       "--B", "50"]), 0)
        tab = self.d / "anaj" / "all_methods_convex_l2" / "tables"
        absr = list(csv.DictReader(open(tab / "joints_pa_masked.csv")))
        self.assertEqual(len(absr), 13)
        self.assertAlmostEqual(float(absr[1]["mono"]) - float(absr[0]["mono"]), 1.0, places=2)
        self.assertNotIn("Convex-L2 w/o reliability priors", absr[0])          # biến thể ở bảng riêng
        varr = {r["khớp"]: r for r in csv.DictReader(open(tab / "joints_var_pa_masked.csv"))}
        self.assertEqual((varr["cổ tay trái"]["w/o reliability priors"], varr["cổ tay trái"]["λ_accel=4"]),
                         ("+3.00", "-1.00"))
        self.assertEqual(varr["cổ (giữa 2 vai)"]["w/o reliability priors"], "0.00")
        figs = {p.name for p in (self.d / "anaj" / "all_methods_convex_l2" / "figs").glob("*.png")}
        self.assertTrue({"joints_abs.png", "joints_variants.png"} <= figs)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            peek_progress.main(["s1", "--root", str(self.d / "gj"), "--joints", "--metric", "pa"])
        lines = [ln.split() for ln in buf.getvalue().splitlines()]
        wrist = [ln for ln in lines if ln[:2] == ["L", "wrist"]]
        self.assertEqual(len(wrist), 3)                       # bộ chính, abl, sens
        self.assertEqual((wrist[1][-1], wrist[2][-1]), ("+3.00", "-1.00"))
        # nhiều sequence: s2 cùng số cặp, cổ tay trái +5 / -3 -> gộp theo cặp ra +4 / -2; mẫu 's*' mở ra s1, s2
        v2 = with_joints([dict(r, method=v) for v in var for r in rows_for(METHODS, 1) if r["method"] == "convex_l2"],
                         {var[0]: 5.0, var[1]: -3.0})
        write_dir(self.d / "gj" / "s2_convex_ext", main, METHODS, cols=JCOLS)
        write_dir(self.d / "gj" / "s2_abl_ext", [r for r in v2 if r["method"] == var[0]], var[:1], cols=JCOLS)
        write_dir(self.d / "gj" / "s2_sens_ext", [r for r in v2 if r["method"] == var[1]], var[1:], cols=JCOLS)
        for args in (["s1", "s2"], ["s*"]):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                peek_progress.main(args + ["--root", str(self.d / "gj"), "--joints", "--metric", "pa"])
            out_ = buf.getvalue()
            self.assertIn("GOP 2 sequence", out_)
            self.assertEqual(out_.count("=> 2/2 sequence xong"), 2)
            wrist = [ln.split() for ln in out_.splitlines() if ln.split()[:2] == ["L", "wrist"]]
            self.assertEqual((wrist[1][-1], wrist[2][-1]), ("+4.00", "-2.00"))


if __name__ == "__main__":
    unittest.main()
