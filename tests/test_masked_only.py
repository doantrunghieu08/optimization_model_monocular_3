"""--masked-only / --unmasked-only (run_method_comparison.py run, run_gvhmr_pipeline.py): mỗi cặp chỉ chấm masked
(hoặc chỉ unmasked), bỏ lần chấm kia; không resume thư mục đã chạy với lựa chọn khác. Chạy được không cần dữ liệu thật.

  venv311/bin/python -m unittest discover -s tests -p "test_masked_only.py"
"""
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_gvhmr_pipeline as pipe  # noqa: E402
import run_method_comparison as rmc  # noqa: E402


def combined_segments():
    """Tệp segments giả của test_segments_c123 (zz1_test: 2 camera, zz2_other: 1 camera)."""
    spec = importlib.util.spec_from_file_location("_seg_tests", ROOT / "tests" / "test_segments_c123.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COMBINED


class ScoringTests(unittest.TestCase):
    def test_score_masks(self):
        m = {"path": ["m.json"], "margin_mm": 10.0}
        self.assertEqual(rmc.score_masks(m), [("masked", m), ("unmasked", None)])   # mặc định: như trước
        self.assertEqual(rmc.score_masks(m, masked_only=True), [("masked", m)])
        self.assertEqual(rmc.score_masks(None), [("unmasked", None)])               # không --mask: chỉ unmasked

    def test_masked_only_needs_mask(self):
        a = SimpleNamespace(masked_only=True, mask=None)
        with self.assertRaises(SystemExit) as e:
            rmc.cmd_run(a)
        self.assertIn("--masked-only needs --mask", str(e.exception))

    def test_resume_refuses_other_choice(self):
        rmc.check_mask_mode({}, False, "o")                       # thư mục cũ (không có khoá) = chấm cả hai
        rmc.check_mask_mode({"masked_only": True}, True, "o")
        for prev, now in (({}, True), ({"masked_only": False}, True), ({"masked_only": True}, False)):
            with self.assertRaises(SystemExit):
                rmc.check_mask_mode(prev, now, "o")

    def test_cli_flag(self):
        with tempfile.TemporaryDirectory() as t:
            argv = ["run_method_comparison.py", "run", "--brute", str(Path(t) / "none.yml"), "--masked-only"]
            old = sys.argv
            try:
                sys.argv = argv
                with self.assertRaises(SystemExit) as e:   # dừng ngay ở kiểm tra --mask, trước khi đọc --brute
                    rmc.main()
            finally:
                sys.argv = old
            self.assertIn("needs --mask", str(e.exception))


class PipelineTests(unittest.TestCase):
    def test_worker_cmd(self):
        a = SimpleNamespace(methods=["convex_l2"], fusion_config=None, masked_only=True)
        self.assertIn("--masked-only", pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2))
        a.masked_only = False
        self.assertNotIn("--masked-only", pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2))
        del a.masked_only   # namespace cũ (test khác, run_muc_compare) không có khoá
        self.assertNotIn("--masked-only", pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2))

    def test_conflict(self):
        self.assertIsNone(pipe.masked_only_conflict({}, False, "o"))
        self.assertIsNone(pipe.masked_only_conflict(None, False, "o"))
        self.assertIsNone(pipe.masked_only_conflict({"masked_only": True}, True, "o"))
        self.assertIn("--masked-only", pipe.masked_only_conflict({}, True, "o"))
        self.assertIn("chỉ chấm masked", pipe.masked_only_conflict({"masked_only": True}, False, "o"))

    def test_dry_run_plan_says_what_is_scored(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "combined.yml"
            src.write_text(combined_segments(), encoding="utf-8")
            for extra, want in ((["--masked-only"], "chấm: chỉ masked (--masked-only)"),
                                ([], "chấm: masked (chính) + unmasked")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    pipe.main(["--segments", str(src), "--seq", "zz1*", "--dry-run", "--no-report",
                               "--root", str(Path(t) / "out"), *extra])
                self.assertIn(want, buf.getvalue())

    def test_smoke_resume_conflict_stops_before_workers(self):
        """run_stage: thư mục đã có cặp xong với pipeline.json chấm cả hai, lần này --masked-only -> DỪNG, không chạy."""
        import json
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "s_convex_ext"
            out.mkdir()
            (out / "results_w0.csv").write_text("person,master,slave,status\naria01,cam01,cam02,ok\n")
            (out / "pipeline.json").write_text(json.dumps({"n_workers": 1, "methods": ["convex_l2"]}))
            a = SimpleNamespace(methods=["convex_l2"], masked_only=True, workers=1, dry_run=False, smoke=False, runs_dir="",
                                no_run=False)
            logs, summary = [], []
            orig_log, orig_unit = pipe.log, pipe.smoke_unit
            pipe.log = lambda *m: logs.append(" ".join(map(str, m)))
            pipe.smoke_unit = lambda cfg: (None, 2, None)
            try:
                st = pipe.run_stage(a, "s", "c.yml", "m.json", out, Path(t), 1, 8.0, [], summary)
            finally:
                pipe.log, pipe.smoke_unit = orig_log, orig_unit
            self.assertEqual(st, "fail", logs)
            self.assertTrue(any("DỪNG" in ln and "--masked-only" in ln for ln in logs), logs)
            self.assertEqual(summary[-1][1], "khác --masked-only")


class UnmaskedOnlyTests(unittest.TestCase):
    """--unmasked-only: ngược với --masked-only (chỉ hàng unmasked); hai cờ loại trừ nhau."""

    def test_score_masks(self):
        m = {"path": ["m.json"], "margin_mm": 10.0}
        self.assertEqual(rmc.score_masks(m, unmasked_only=True), [("unmasked", None)])
        self.assertEqual(rmc.score_masks(None, unmasked_only=True), [("unmasked", None)])

    def test_flags_exclude_each_other(self):
        with self.assertRaises(SystemExit) as e:
            rmc.cmd_run(SimpleNamespace(masked_only=True, unmasked_only=True, mask=["m.json"]))
        self.assertIn("exclude each other", str(e.exception))
        old, err = sys.argv, io.StringIO()
        try:
            sys.argv = ["run_method_comparison.py", "run", "--brute", "x.yml", "--masked-only", "--unmasked-only"]
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(err):   # argparse: nhóm loại trừ
                rmc.main()
        finally:
            sys.argv = old
        self.assertIn("not allowed with", err.getvalue())
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            pipe.main(["--seq", "x", "--masked-only", "--unmasked-only", "--dry-run"])

    def test_resume_refuses_other_choice(self):
        rmc.check_mask_mode({"unmasked_only": True}, False, "o", unmasked_only=True)
        for prev, mo, uo in (({}, False, True), ({"masked_only": True}, False, True),
                             ({"unmasked_only": True}, False, False), ({"unmasked_only": True}, True, False)):
            with self.assertRaises(SystemExit) as e:
                rmc.check_mask_mode(prev, mo, "o", unmasked_only=uo)
            self.assertIn("resuming would", str(e.exception))

    def test_worker_cmd(self):
        a = SimpleNamespace(methods=["convex_l2"], fusion_config=None, unmasked_only=True)
        cmd = pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2)
        self.assertIn("--unmasked-only", cmd)
        self.assertNotIn("--masked-only", cmd)

    def test_conflict(self):
        self.assertIsNone(pipe.masked_only_conflict({"unmasked_only": True}, False, "o", unmasked_only=True))
        self.assertIn("--unmasked-only", pipe.masked_only_conflict({}, False, "o", unmasked_only=True))
        self.assertIn("--unmasked-only", pipe.masked_only_conflict({"masked_only": True}, False, "o", unmasked_only=True))
        self.assertIn("chỉ chấm unmasked", pipe.masked_only_conflict({"unmasked_only": True}, False, "o"))
        self.assertIn("chỉ chấm unmasked", pipe.masked_only_conflict({"unmasked_only": True}, True, "o"))

    def test_dry_run_plan(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "combined.yml"
            src.write_text(combined_segments(), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                pipe.main(["--segments", str(src), "--seq", "zz1*", "--dry-run", "--no-report",
                           "--root", str(Path(t) / "out"), "--unmasked-only"])
            self.assertIn("chấm: chỉ unmasked (--unmasked-only)", buf.getvalue())
            self.assertIn("--unmasked-only", buf.getvalue())   # lệnh worker in ra trong kế hoạch

    def test_report_writes_summaries_instead_of_c123(self):
        a = SimpleNamespace(report_mode="c123", unmasked_only=True, dry_run=True, report_only_run=True, main="convex_l2")
        logs = []
        orig = pipe.log
        pipe.log = lambda *m: logs.append(" ".join(map(str, m)))
        try:
            pipe.report(a, Path("root"), [("s1", Path("root/s1_convex_ext")), ("s2", Path("root/s2_convex_ext"))])
        finally:
            pipe.log = orig
        text = "\n".join(logs)
        self.assertEqual(text.count("run_method_comparison.py summarize --out"), 2, text)
        self.assertNotIn("--main", text)   # lệnh c123_all.py --main ... không được gọi

    def test_smoke_resume_conflict_label(self):
        import json
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "s_convex_ext"
            out.mkdir()
            (out / "results_w0.csv").write_text("person,master,slave,status\naria01,cam01,cam02,ok\n")
            (out / "pipeline.json").write_text(json.dumps({"n_workers": 1, "methods": ["convex_l2"], "masked_only": True}))
            a = SimpleNamespace(methods=["convex_l2"], masked_only=False, unmasked_only=True, workers=1, dry_run=False,
                                smoke=False, runs_dir="", no_run=False)
            logs, summary = [], []
            orig_log, orig_unit = pipe.log, pipe.smoke_unit
            pipe.log = lambda *m: logs.append(" ".join(map(str, m)))
            pipe.smoke_unit = lambda cfg: (None, 2, None)
            try:
                st = pipe.run_stage(a, "s", "c.yml", "m.json", out, Path(t), 1, 8.0, [], summary)
            finally:
                pipe.log, pipe.smoke_unit = orig_log, orig_unit
            self.assertEqual(st, "fail", logs)
            self.assertTrue(any("DỪNG" in ln and "chỉ chấm masked" in ln for ln in logs), logs)
            self.assertEqual(summary[-1][1], "khác --unmasked-only")


if __name__ == "__main__":
    unittest.main()
