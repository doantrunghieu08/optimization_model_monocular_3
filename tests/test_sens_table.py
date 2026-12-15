"""sens_table.py: gom <seq>_sens_ext thành bảng độ nhạy (dữ liệu giả, không cần kết quả thật)."""
import contextlib
import csv
import io
import json
import os
import tempfile
import unittest

import numpy as np

import sens_table as st

COLS = ["person", "master", "slave", "method", "mask", "pa_mono", "pa", "mpjpe_mono", "mpjpe", "accel_mono", "accel",
        "status"]
CAMS = [f"cam{i:02d}" for i in range(1, 6)]
SHIFT = {"convex_l2": 0.0, "convex_l2@lambda_accel=0.25": -0.1, "convex_l2@lambda_accel=4": 0.5,
         "convex_l2@lambda_ori_accel=1": 0.0, "convex_l2@lambda_ori_accel=16": 0.2}


def make(root, name, methods, n_slaves=4, ext=False, sha="abc", commit="c1", total=20):
    """5 master x n_slaves cặp; sai số của mỗi biến thể = mốc + SHIFT."""
    d = os.path.join(root, name)
    os.makedirs(d)
    with open(os.path.join(d, "results_w0.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, COLS)
        w.writeheader()
        for i, m in enumerate(CAMS):
            for j, s in enumerate([c for c in CAMS if c != m][:n_slaves]):
                for meth in methods:
                    for mask in st.MASKS:
                        e = 40 + i + j + SHIFT[meth]
                        w.writerow(dict(person="aria01", master=m, slave=s, method=meth, mask=mask, status="ok",
                                        pa_mono=60, pa=e, mpjpe_mono=100, mpjpe=e + 50, accel_mono=50, accel=e - 20))
    json.dump({"units_total": total, "ext": ext, "config_sha": sha, "commit": commit, "config": "configs/pipeline.yml"},
              open(os.path.join(d, "run_meta.json"), "w"))


class SensTable(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root, self.out = os.path.join(t.name, "r"), os.path.join(t.name, "o")
        os.makedirs(self.root)

    def run_it(self, *argv):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            st.main(["--root", self.root, "--out", self.out, "--B", "200", *argv])
        return buf.getvalue(), json.load(open(os.path.join(self.out, "sens_meta.json"), encoding="utf-8"))

    def test_delta_and_table(self):
        make(self.root, "s1_sens_ext", st.METHODS)
        self.run_it("--seq", "s1")
        r = {(x["mask"], x["metric"], x["method"]): x
             for x in csv.DictReader(open(os.path.join(self.out, "sensitivity.csv")))}
        for m, d in SHIFT.items():
            self.assertAlmostEqual(float(r["masked", "pa", m]["delta"]), d, places=4)
        self.assertEqual(r["masked", "pa", "convex_l2"]["pairs"], "20")
        t = open(os.path.join(self.out, "tab_sensitivity.tex"), encoding="utf-8").read()
        self.assertIn(r"$\lambda = 4$ & \textbf{+0.50} & \textbf{+0.50}", t)
        self.assertIn(r"$\lambda_o = 1$ & 0 & 0 & 0", t)
        self.assertIn("CÓ cờ depth", t)
        for name in ("tab_sensitivity.tex", "tab_sensitivity_ci.tex"):
            s = open(os.path.join(self.out, name), encoding="utf-8").read()
            self.assertEqual(s.count("{"), s.count("}"))

    def test_baseline_from_main_dir(self):
        make(self.root, "s1_sens_ext", st.METHODS[1:])
        make(self.root, "s1_convex_ext", ["convex_l2"])
        _, info = self.run_it("--seq", "s1")
        self.assertTrue(info["s1"]["used"])
        self.assertEqual(info["s1"]["base"], "s1_convex_ext")

    def test_baseline_refused_when_run_differs(self):
        make(self.root, "ok_sens_ext", st.METHODS)
        make(self.root, "s1_sens_ext", st.METHODS[1:])
        make(self.root, "s1_convex_ext", ["convex_l2"], ext=True)
        _, info = self.run_it("--seq", "ok", "s1")
        self.assertFalse(info["s1"]["used"])
        self.assertIn("thiếu mốc", info["s1"]["note"])

    def test_unfinished_and_missing_sequences_are_left_out(self):
        make(self.root, "ok_sens_ext", st.METHODS)
        make(self.root, "half_sens_ext", st.METHODS, n_slaves=2)
        text, info = self.run_it("--seq", "ok", "half", "none")
        self.assertEqual([s for s, i in info.items() if i["used"]], ["ok"])
        self.assertIn("CHƯA ĐỦ SEQUENCE", text)
        _, info = self.run_it("--seq", "ok", "half", "--allow-partial")
        self.assertTrue(info["half"]["used"])

    def test_nothing_usable_exits(self):
        with self.assertRaises(SystemExit):
            self.run_it("--seq", "none")

    def test_rebuild_from_zip(self):
        make(self.root, "s1_sens_ext", st.METHODS)
        self.run_it("--seq", "s1")
        first = open(os.path.join(self.out, "tab_sensitivity_ci.tex"), encoding="utf-8").read()
        zip_path, self.root = self.out + ".zip", "/khong/co"
        self.out += "2"
        self.run_it("--from", zip_path)
        self.assertEqual(first, open(os.path.join(self.out, "tab_sensitivity_ci.tex"), encoding="utf-8").read())

    def test_merge_two_machines(self):
        make(self.root, "a_sens_ext", st.METHODS)
        self.run_it("--seq", "*")
        z1, base = self.out + ".zip", self.out
        make(self.root, "b_sens_ext", st.METHODS)
        self.out = base + "2"
        _, info = self.run_it("--seq", "*")
        self.assertEqual(sorted(info), ["a", "b"])
        z2, self.out = self.out + ".zip", base + "3"
        _, info = self.run_it("--from", z1, z2)
        self.assertEqual({s: i["src"].split(",")[0] for s, i in info.items()}, {"a": "o.zip", "b": "o2.zip"})
        r = {(x["mask"], x["metric"], x["method"]): x
             for x in csv.DictReader(open(os.path.join(self.out, "sensitivity.csv")))}
        self.assertEqual(r["masked", "pa", "convex_l2"]["pairs"], "40")   # a không bị đếm hai lần
        _, info = self.run_it("--from", z1, z2, "--seq", "b")
        self.assertEqual(list(info), ["b"])

    def test_finished_copy_wins_over_unfinished(self):
        make(self.root, "a_sens_ext", st.METHODS, n_slaves=2)
        with self.assertRaises(SystemExit):
            self.run_it("--seq", "a")
        z1, root, base = self.out + ".zip", self.root, self.out
        self.root, self.out = root + "2", base + "2"
        make(self.root, "a_sens_ext", st.METHODS)
        self.run_it("--seq", "a")
        z2, self.out = self.out + ".zip", base + "3"
        _, info = self.run_it("--from", z1, z2)
        self.assertEqual((info["a"]["used"], info["a"]["src"]), (True, "o2.zip"))

    def test_different_config_gives_no_table(self):
        make(self.root, "a_sens_ext", st.METHODS)
        make(self.root, "b_sens_ext", st.METHODS)
        self.run_it("--seq", "a", "b")
        make(self.root, "c_sens_ext", st.METHODS, sha="khac")
        with self.assertRaises(SystemExit):
            self.run_it("--seq", "*")
        self.assertFalse(os.path.exists(os.path.join(self.out, "tab_sensitivity.tex")))   # bảng cũ cũng bị xoá
        self.assertIn("LỖI", open(os.path.join(self.out, "check.txt"), encoding="utf-8").read())

    def test_ref_finds_changed_labels(self):
        make(self.root, "a_sens_ext", st.METHODS)
        make(self.root, "a_masked_ext0", ["convex_l2"])
        self.assertIn("20 cặp chung, khớp", self.run_it("--seq", "a", "--ref", self.root)[0])
        p = os.path.join(self.root, "a_masked_ext0", "results_w0.csv")
        t = open(p, encoding="utf-8").read()
        open(p, "w", encoding="utf-8").write(t.replace("cam01,cam02,convex_l2,masked,60", "cam01,cam02,convex_l2,masked,61"))
        self.assertIn("1 cặp ở mono (vd aria01 cam01 cam02)", self.run_it("--seq", "a", "--ref", self.root)[0])

    def test_outlier_master_dropped_from_mpjpe_only(self):
        pairs = {}
        for i, m in enumerate(CAMS):
            for s in CAMS:
                if s != m:
                    for meth in st.METHODS:
                        pairs["s", "p", m, s, "masked", meth] = [60, 50, 1000 if i == 0 else 100, 90, 5, 4]
        self.assertEqual(len(st.matrix(pairs, "masked", "pa")[0]), 20)
        clus, mono, _ = st.matrix(pairs, "masked", "mpjpe")
        self.assertEqual((len(clus), float(np.max(mono))), (16, 100.0))


if __name__ == "__main__":
    unittest.main()
